// SPDX-License-Identifier: MIT
//! Clean-room Sega Saturn HLE CD-ROM Block (`0x0580_0000..=0x058F_FFFF`, A-Bus CS2) reusing
//! `wasmulator-cdrom-drive` (`.cue/.bin`, `.chd`, `.iso`, multi-disc hot-swap, Red Book CD-DA):
//! - Host registers `DTR`, `HIRQ`, `HIRQMASK`, `CR1..CR4`.
//! - 24 Filters + 24 Partitions + `200`-sector buffer pool.
//! - Full HLE command suite (`GetCdStatus`, `GetHwInfo`, `GetToc`, `GetSessionInfo`,
//!   `InitializeCdSystem`, `EndDataTransfer`, `PlayDisc`, `SeekDisc`, `ScanDisc`,
//!   `SetCdDeviceConnection`, `SetFilterRange`/`Mode`/`Subheader`/`Connection`, `ResetSelector`,
//!   `GetBufferSize`, `GetSectorNumber`, `CalculateActualSize`, `GetActualSize`, `GetSectorInfo`,
//!   `SetSectorLength`, `GetSectorData`, `DeleteSectorData`, `GetThenDeleteSectorData`,
//!   `PutSectorData`, `CopySectorData`, `MoveSectorData`, ISO9660 file commands, and
//!   `AuthenticateDevice` / `GetAuthenticationStatus`).
//! - Red Book CD-DA decoding (`588` stereo `i16` frames per `2352`-byte sector @ `44.1 kHz`)
//!   routed straight into SCSP `EXTS[0..1]`.

use serde::{Deserialize, Serialize};
use wasmulator_cdrom_drive::{
    decode_cdda_sector_stereo, strip_iso_version, CdImage, DiscTray, Iso9660Fs, TrackMode,
    TraySnapshot, CDDA_STEREO_SAMPLES_PER_SECTOR, PREGAP_SECTORS, RAW_SECTOR_SIZE, USER_DATA_SIZE,
};

/// Number of Saturn CD Block hardware filters and buffer partitions (`24`).
pub const CD_NUM_FILTERS: usize = 24;
/// Total sector capacity of the Saturn CD Block buffer pool (`200` sectors).
pub const CD_MAX_BUFFER_SECTORS: usize = 200;

/// CD Block MMIO register offsets relative to `0x0589_0000` (with `DTR` at `0x0580_0000..0x0588_FFFF`).
pub mod cd_reg {
    pub const HIRQ: u32 = 0x08;
    pub const HIRQMASK: u32 = 0x0C;
    pub const CR1: u32 = 0x18;
    pub const CR2: u32 = 0x1C;
    pub const CR3: u32 = 0x20;
    pub const CR4: u32 = 0x24;
}

/// CD Block `HIRQ` interrupt status bitmasks.
pub mod hirq {
    pub const CMOK: u16 = 1 << 0;
    pub const DRDY: u16 = 1 << 1;
    pub const CSCT: u16 = 1 << 2;
    pub const BFUL: u16 = 1 << 3;
    pub const PEND: u16 = 1 << 4;
    pub const DCHG: u16 = 1 << 5;
    pub const ESEL: u16 = 1 << 6;
    pub const EHST: u16 = 1 << 7;
    pub const ECPY: u16 = 1 << 8;
    pub const EFLS: u16 = 1 << 9;
    pub const SCDQ: u16 = 1 << 10;
    pub const MPED: u16 = 1 << 11;
    pub const MPCM: u16 = 1 << 12;
    pub const MPST: u16 = 1 << 13;
}

/// Saturn CD Block drive status codes (upper nibble of `CR1 >> 8`).
pub mod cd_status {
    pub const BUSY: u8 = 0x00;
    pub const PAUSE: u8 = 0x01;
    pub const STANDBY: u8 = 0x02;
    pub const PLAY: u8 = 0x03;
    pub const SEEK: u8 = 0x04;
    pub const SCAN: u8 = 0x05;
    pub const OPEN: u8 = 0x06;
    pub const NO_DISC: u8 = 0x07;
    pub const RETRY: u8 = 0x08;
    pub const ERROR: u8 = 0x09;
    pub const FATAL: u8 = 0x0A;
}

/// One CD Block selector filter (`0..24`).
#[derive(Copy, Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CdFilter {
    pub start_fad: u32,
    pub range: u32,
    pub mode: u8,
    pub file_num: u8,
    pub channel: u8,
    pub submode_mask: u8,
    pub submode_val: u8,
    pub coding_mask: u8,
    pub coding_val: u8,
    /// Destination partition/filter on match (`0..23`, `0xFF` = discard).
    pub c_true: u8,
    /// Destination filter on mismatch (`0..23`, `0xFF` = discard).
    pub c_false: u8,
}

impl CdFilter {
    pub const fn new(index: u8) -> Self {
        Self {
            start_fad: 0,
            range: 0,
            mode: 0,
            file_num: 0,
            channel: 0,
            submode_mask: 0,
            submode_val: 0,
            coding_mask: 0,
            coding_val: 0,
            c_true: index,
            c_false: 0xFF,
        }
    }

    #[inline]
    pub const fn matches_fad(&self, fad: u32) -> bool {
        if (self.mode & 0x40) == 0 {
            return true;
        }
        fad >= self.start_fad && fad < self.start_fad.saturating_add(self.range)
    }
}

/// One buffered sector stored in a CD Block partition.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CdBufferedSector {
    pub fad: u32,
    pub file_num: u8,
    pub channel: u8,
    pub submode: u8,
    pub coding: u8,
    pub data: Vec<u8>,
}

/// One CD Block ISO9660 directory entry cached for HLE `0x70..=0x74` filesystem commands.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CdIsoEntry {
    pub name: String,
    pub fad: u32,
    pub size: u32,
    pub is_dir: bool,
}

/// Active DTR host transfer mode.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum DtrMode {
    #[default]
    Idle,
    Read,
    ReadThenDelete {
        part: u8,
        spos: u16,
        snum: u16,
    },
    Write {
        part: u8,
        sector_size: usize,
        expected_bytes: usize,
    },
}

/// Serializable SaveState snapshot of [`CdBlock`] (excludes backing `DiscTray` disc bytes).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CdBlockSnapshot {
    pub tray: TraySnapshot,
    pub hirq: u16,
    pub hirq_mask: u16,
    pub cr: [u16; 4],
    pub status: u8,
    pub auth_status: u16,
    pub cur_fad: u32,
    pub start_fad: u32,
    pub end_fad: u32,
    pub repeat_count: u8,
    pub cur_repeat: u8,
    pub cd_dev_conn: u8,
    pub last_buf_dest: u8,
    pub get_sector_len: usize,
    pub put_sector_len: usize,
    pub calc_actual_words: u32,
    pub filters: Vec<CdFilter>,
    pub partitions: Vec<Vec<CdBufferedSector>>,
    pub dtr_buf: Vec<u8>,
    pub dtr_cursor: usize,
    pub dtr_mode: DtrMode,
    #[serde(default)]
    pub cur_dir_lba: u32,
    #[serde(default)]
    pub cur_dir_size: u32,
    #[serde(default)]
    pub cur_dir_offset: usize,
    pub cdda_playing: bool,
    pub cdda_fad: u32,
    pub cdda_sample_idx: usize,
    pub sectors_read: u64,
    pub sector_step_accum: u32,
}

/// Clean-room Sega Saturn HLE CD-ROM Block backed by `wasmulator-cdrom-drive`.
pub struct CdBlock {
    pub tray: DiscTray,
    pub hirq: u16,
    pub hirq_mask: u16,
    pub cr: [u16; 4],
    pub status: u8,
    /// `0` = unauthenticated, `1` = Audio CD, `2` = Saturn Data CD.
    pub auth_status: u16,
    pub cur_fad: u32,
    pub start_fad: u32,
    pub end_fad: u32,
    pub repeat_count: u8,
    pub cur_repeat: u8,
    /// Filter index connected to CD drive output (`0..23`, `0xFF` = disconnected).
    pub cd_dev_conn: u8,
    pub last_buf_dest: u8,
    pub get_sector_len: usize,
    pub put_sector_len: usize,
    pub calc_actual_words: u32,
    pub filters: Vec<CdFilter>,
    pub partitions: Vec<Vec<CdBufferedSector>>,
    pub dtr_buf: Vec<u8>,
    pub dtr_cursor: usize,
    pub dtr_mode: DtrMode,
    /// Cached ISO9660 directory listing for HLE `0x70..=0x74` commands.
    iso_dir: Vec<CdIsoEntry>,
    /// Active ISO9660 directory extent LBA, size, and read offset (tracked across `0x70`/`0x71`).
    cur_dir_lba: u32,
    cur_dir_size: u32,
    cur_dir_offset: usize,
    /// Red Book CD-DA playback state.
    pub cdda_playing: bool,
    pub cdda_fad: u32,
    pub cdda_sample_idx: usize,
    cdda_pcm: Vec<(i16, i16)>,
    pub sectors_read: u64,
    pub sector_step_accum: u32,
}

impl Default for CdBlock {
    fn default() -> Self {
        Self::new()
    }
}

impl CdBlock {
    pub fn new() -> Self {
        let filters = (0..CD_NUM_FILTERS)
            .map(|i| CdFilter::new(i as u8))
            .collect();
        let partitions = (0..CD_NUM_FILTERS).map(|_| Vec::new()).collect();
        let mut this = Self {
            tray: DiscTray::new(),
            hirq: hirq::CMOK | hirq::EFLS | hirq::ESEL | hirq::EHST | hirq::ECPY,
            hirq_mask: 0xFFFF,
            cr: [0; 4],
            status: cd_status::NO_DISC,
            auth_status: 0,
            cur_fad: PREGAP_SECTORS,
            start_fad: PREGAP_SECTORS,
            end_fad: PREGAP_SECTORS,
            repeat_count: 0,
            cur_repeat: 0,
            cd_dev_conn: 0xFF,
            last_buf_dest: 0xFF,
            get_sector_len: USER_DATA_SIZE,
            put_sector_len: USER_DATA_SIZE,
            calc_actual_words: 0,
            filters,
            partitions,
            dtr_buf: Vec::new(),
            dtr_cursor: 0,
            dtr_mode: DtrMode::Idle,
            iso_dir: Vec::new(),
            cur_dir_lba: 0,
            cur_dir_size: 0,
            cur_dir_offset: 0,
            cdda_playing: false,
            cdda_fad: PREGAP_SECTORS,
            cdda_sample_idx: 0,
            cdda_pcm: Vec::new(),
            sectors_read: 0,
            sector_step_accum: 0,
        };
        this.write_status_response();
        this
    }

    pub fn reset(&mut self) {
        self.hirq = hirq::CMOK | hirq::EFLS | hirq::ESEL | hirq::EHST | hirq::ECPY;
        self.hirq_mask = 0xFFFF;
        self.cur_fad = PREGAP_SECTORS;
        self.start_fad = PREGAP_SECTORS;
        self.end_fad = PREGAP_SECTORS;
        self.repeat_count = 0;
        self.cur_repeat = 0;
        self.cd_dev_conn = 0xFF;
        self.last_buf_dest = 0xFF;
        self.get_sector_len = USER_DATA_SIZE;
        self.put_sector_len = USER_DATA_SIZE;
        self.calc_actual_words = 0;
        for (i, f) in self.filters.iter_mut().enumerate() {
            *f = CdFilter::new(i as u8);
        }
        for p in &mut self.partitions {
            p.clear();
        }
        self.dtr_buf.clear();
        self.dtr_cursor = 0;
        self.dtr_mode = DtrMode::Idle;
        self.cdda_playing = false;
        self.cdda_fad = PREGAP_SECTORS;
        self.cdda_sample_idx = 0;
        self.cdda_pcm.clear();
        self.sector_step_accum = 0;

        if self.tray.has_disc() {
            self.status = cd_status::PAUSE;
            self.auth_status = self.detect_disc_auth_type();
            self.refresh_root_iso_dir();
        } else {
            self.status = cd_status::NO_DISC;
            self.auth_status = 0;
            self.iso_dir.clear();
            self.cur_dir_lba = 0;
            self.cur_dir_size = 0;
            self.cur_dir_offset = 0;
        }
        self.write_status_response();
    }

    pub fn mount_disc(&mut self, disc: Box<dyn CdImage>) {
        self.tray = DiscTray::with_disc(disc);
        self.status = cd_status::PAUSE;
        self.auth_status = self.detect_disc_auth_type();
        self.cur_fad = PREGAP_SECTORS;
        self.cdda_playing = false;
        self.cdda_pcm.clear();
        self.refresh_root_iso_dir();
        self.write_status_response();
    }

    pub fn hot_swap_disc(&mut self, disc: Box<dyn CdImage>) {
        let _ = self.tray.mount_hot_swap(disc);
        self.hirq |= hirq::DCHG;
        self.status = cd_status::PAUSE;
        self.auth_status = self.detect_disc_auth_type();
        self.cur_fad = PREGAP_SECTORS;
        self.cdda_playing = false;
        self.cdda_pcm.clear();
        self.refresh_root_iso_dir();
        self.write_status_response();
    }

    pub fn eject_disc(&mut self) {
        self.tray.eject();
        self.hirq |= hirq::DCHG;
        self.status = cd_status::OPEN;
        self.auth_status = 0;
        self.cdda_playing = false;
        self.cdda_pcm.clear();
        self.iso_dir.clear();
        self.cur_dir_lba = 0;
        self.cur_dir_size = 0;
        self.cur_dir_offset = 0;
        self.write_status_response();
    }

    #[inline]
    pub fn has_disc(&self) -> bool {
        self.tray.has_disc()
    }

    /// Total sectors currently occupied across all 24 buffer partitions.
    pub fn used_sectors(&self) -> usize {
        self.partitions.iter().map(Vec::len).sum()
    }

    /// Free sectors remaining in the 200-sector CD Block buffer pool.
    pub fn free_sectors(&self) -> usize {
        CD_MAX_BUFFER_SECTORS.saturating_sub(self.used_sectors())
    }

    fn detect_disc_auth_type(&self) -> u16 {
        let Ok(disc) = self.tray.active_disc() else {
            return 0;
        };
        let has_data = disc
            .toc()
            .tracks
            .iter()
            .any(|t| !matches!(t.mode, TrackMode::Audio));
        if has_data {
            2 // Saturn Data CD
        } else {
            1 // Audio CD
        }
    }

    // ---- MMIO Accessors (`0x0580_0000..=0x058F_FFFF`) ----

    pub fn read_u16(&mut self, addr: u32) -> u16 {
        if (addr & 0x000F_0000) < 0x0009_0000 {
            return self.read_dtr_u16();
        }
        match addr & 0x3C {
            cd_reg::HIRQ => self.hirq,
            cd_reg::HIRQMASK => self.hirq_mask,
            cd_reg::CR1 => self.cr[0],
            cd_reg::CR2 => self.cr[1],
            cd_reg::CR3 => self.cr[2],
            cd_reg::CR4 => self.cr[3],
            _ => 0,
        }
    }

    pub fn read_u32(&mut self, addr: u32) -> u32 {
        if (addr & 0x000F_0000) < 0x0009_0000 {
            let hi = u32::from(self.read_dtr_u16());
            let lo = u32::from(self.read_dtr_u16());
            return (hi << 16) | lo;
        }
        u32::from(self.read_u16(addr))
    }

    pub fn write_u16(&mut self, addr: u32, val: u16) {
        if (addr & 0x000F_0000) < 0x0009_0000 {
            self.write_dtr_u16(val);
            return;
        }
        match addr & 0x3C {
            cd_reg::HIRQ => {
                // Write 0 to clear bits; CMOK bit 0 cannot be cleared while idle unless command starts.
                self.hirq &= val;
            }
            cd_reg::HIRQMASK => {
                self.hirq_mask = val;
            }
            cd_reg::CR1 => self.cr[0] = val,
            cd_reg::CR2 => self.cr[1] = val,
            cd_reg::CR3 => self.cr[2] = val,
            cd_reg::CR4 => {
                self.cr[3] = val;
                self.execute_command();
            }
            _ => {}
        }
    }

    pub fn write_u32(&mut self, addr: u32, val: u32) {
        if (addr & 0x000F_0000) < 0x0009_0000 {
            self.write_dtr_u16((val >> 16) as u16);
            self.write_dtr_u16(val as u16);
            return;
        }
        self.write_u16(addr, val as u16);
    }

    fn read_dtr_u16(&mut self) -> u16 {
        if self.dtr_cursor + 2 <= self.dtr_buf.len() {
            let w = u16::from_be_bytes([
                self.dtr_buf[self.dtr_cursor],
                self.dtr_buf[self.dtr_cursor + 1],
            ]);
            self.dtr_cursor += 2;
            w
        } else if self.dtr_cursor < self.dtr_buf.len() {
            let hi = self.dtr_buf[self.dtr_cursor];
            self.dtr_cursor += 1;
            u16::from(hi) << 8
        } else {
            0
        }
    }

    fn write_dtr_u16(&mut self, val: u16) {
        if let DtrMode::Write { expected_bytes, .. } = self.dtr_mode {
            if self.dtr_buf.len() < expected_bytes {
                let b = val.to_be_bytes();
                self.dtr_buf.push(b[0]);
                if self.dtr_buf.len() < expected_bytes {
                    self.dtr_buf.push(b[1]);
                }
            }
        }
    }

    // ---- Command Execution (`CR1..CR4`) ----

    fn write_status_response(&mut self) {
        let track = self.track_for_fad(self.cur_fad);
        let ctrl_adr = self.ctrl_adr_for_fad(self.cur_fad);
        self.cr[0] = (u16::from(self.status) << 8) | u16::from(ctrl_adr);
        self.cr[1] = (u16::from(track) << 8) | 0x01; // index = 1
        self.cr[2] = (((self.cur_fad >> 16) & 0xFF) as u16) | (u16::from(self.cur_repeat) << 8);
        self.cr[3] = (self.cur_fad & 0xFFFF) as u16;
    }

    fn track_for_fad(&self, fad: u32) -> u8 {
        let lba = fad.saturating_sub(PREGAP_SECTORS);
        self.tray
            .active_disc()
            .ok()
            .and_then(|d| d.track_at_lba(lba))
            .map(|t| t.number)
            .unwrap_or(1)
    }

    fn ctrl_adr_for_fad(&self, fad: u32) -> u8 {
        let lba = fad.saturating_sub(PREGAP_SECTORS);
        let is_audio = self
            .tray
            .active_disc()
            .ok()
            .and_then(|d| d.track_at_lba(lba))
            .is_some_and(|t| matches!(t.mode, TrackMode::Audio));
        if is_audio {
            0x01 // Audio, ADR=1
        } else {
            0x41 // Data, ADR=1
        }
    }

    fn resolve_pos_arg(
        &self,
        hi_word: u16,
        lo_word: u16,
        default_fad: u32,
        is_end: bool,
    ) -> u32 {
        let hi_byte = (hi_word & 0xFF) as u8;
        let raw = (u32::from(hi_byte) << 16) | u32::from(lo_word);
        if raw == 0x00FF_FFFF {
            return default_fad;
        }
        if (hi_byte & 0x80) != 0 {
            // Direct FAD (bit 7 = 1)
            raw & 0x007F_FFFF
        } else if hi_byte == 0 {
            // Track / Index mode (`hi_byte == 0`):
            // - `idx == 0`: track pregap start (`start_lba + 150`)
            // - `is_end && idx >= 99` (e.g. `Index 99` = `0x63` / `0x99` / `0xFF`): track end (`end_lba + 150`)
            // - otherwise (`idx >= 1`): track `INDEX 01` (`index1_lba + 150`)
            let trk = ((lo_word >> 8) & 0xFF) as u8;
            let idx = (lo_word & 0xFF) as u8;
            if let Ok(disc) = self.tray.active_disc() {
                if trk == 0 || trk == 0xFF {
                    return if is_end {
                        disc.total_sectors().saturating_add(PREGAP_SECTORS)
                    } else {
                        default_fad
                    };
                }
                if let Some(t) = disc.toc().tracks.iter().find(|t| t.number == trk) {
                    let lba = if is_end && idx >= 99 {
                        t.end_lba
                    } else if idx == 0 {
                        t.start_lba
                    } else {
                        t.index1_lba
                    };
                    return lba.saturating_add(PREGAP_SECTORS);
                }
            }
            PREGAP_SECTORS
        } else {
            raw & 0x007F_FFFF
        }
    }

    fn execute_command(&mut self) {
        let cmd = (self.cr[0] >> 8) as u8;
        let c0 = self.cr[0];
        let c1 = self.cr[1];
        let c2 = self.cr[2];
        let c3 = self.cr[3];

        match cmd {
            // 0x00: Get CD Status
            0x00 => {
                self.write_status_response();
            }
            // 0x01: Get Hardware Info
            0x01 => {
                self.cr[0] = u16::from(self.status) << 8;
                self.cr[1] = 0x0002; // HW flags: no MPEG card
                self.cr[2] = 0x0002; // Version
                self.cr[3] = 0x0000;
            }
            // 0x02: Get TOC (102 × 4 bytes = 408 bytes via DTR)
            0x02 => {
                self.build_toc_dtr();
                self.cr[0] = u16::from(self.status) << 8;
                self.cr[1] = 204; // 204 × 16-bit words (408 bytes)
                self.cr[2] = 0;
                self.cr[3] = 0;
                self.hirq |= hirq::DRDY;
            }
            // 0x03: Get Session Info
            0x03 => {
                let sess = (c0 & 0xFF) as u8;
                let total_fad = self
                    .tray
                    .active_disc()
                    .map(|d| d.total_sectors().saturating_add(PREGAP_SECTORS))
                    .unwrap_or(PREGAP_SECTORS);
                self.cr[0] = u16::from(self.status) << 8;
                if sess == 0 {
                    self.cr[1] = 0;
                    self.cr[2] = 0x0100 | (((total_fad >> 16) & 0xFF) as u16);
                    self.cr[3] = (total_fad & 0xFFFF) as u16;
                } else {
                    self.cr[1] = 0;
                    self.cr[2] = 0x0100;
                    self.cr[3] = PREGAP_SECTORS as u16;
                }
            }
            // 0x04: Initialize CD System
            0x04 => {
                let flags = c0 & 0xFF;
                if (flags & 0x01) != 0 {
                    for p in &mut self.partitions {
                        p.clear();
                    }
                    self.dtr_buf.clear();
                    self.dtr_cursor = 0;
                    self.dtr_mode = DtrMode::Idle;
                }
                self.cdda_playing = false;
                if self.tray.has_disc() {
                    self.status = cd_status::PAUSE;
                }
                self.hirq |= hirq::EFLS;
                self.write_status_response();
            }
            // 0x06: End Data Transfer
            0x06 => {
                let words_xfer = (self.dtr_cursor / 2) as u32;
                match self.dtr_mode {
                    DtrMode::ReadThenDelete { part, spos, snum } => {
                        self.delete_sectors(usize::from(part), usize::from(spos), usize::from(snum));
                    }
                    DtrMode::Write {
                        part, sector_size, ..
                    } => {
                        let p_idx = usize::from(part).min(CD_NUM_FILTERS - 1);
                        let mut off = 0usize;
                        let step = sector_size.max(USER_DATA_SIZE);
                        while off < self.dtr_buf.len() && self.free_sectors() > 0 {
                            let end = (off + step).min(self.dtr_buf.len());
                            let mut data = self.dtr_buf[off..end].to_vec();
                            data.resize(step, 0);
                            self.partitions[p_idx].push(CdBufferedSector {
                                fad: self.cur_fad,
                                file_num: 0,
                                channel: 0,
                                submode: 0,
                                coding: 0,
                                data,
                            });
                            off += step;
                        }
                    }
                    _ => {}
                }
                self.dtr_mode = DtrMode::Idle;
                self.dtr_buf.clear();
                self.dtr_cursor = 0;
                self.hirq &= !hirq::DRDY;
                self.hirq |= hirq::EHST;
                self.cr[0] = (u16::from(self.status) << 8) | (((words_xfer >> 16) & 0xFF) as u16);
                self.cr[1] = (words_xfer & 0xFFFF) as u16;
                self.cr[2] = 0;
                self.cr[3] = 0;
            }
            // 0x10: Play Disc
            0x10 => {
                if !self.tray.has_disc() {
                    self.status = cd_status::NO_DISC;
                    self.write_status_response();
                } else {
                    let start = self.resolve_pos_arg(c0, c1, self.cur_fad, false);
                    let disc_end_fad = self
                        .tray
                        .active_disc()
                        .map(|d| d.total_sectors().saturating_add(PREGAP_SECTORS))
                        .unwrap_or(start.saturating_add(1));
                    let len_or_end = if (c2 & 0xFF) == 0xFF && c3 == 0xFFFF {
                        disc_end_fad
                    } else if (c2 & 0x80) != 0 {
                        // FAD length
                        let count = ((u32::from(c2 & 0x7F)) << 16) | u32::from(c3);
                        start.saturating_add(count)
                    } else {
                        self.resolve_pos_arg(c2, c3, disc_end_fad, true)
                    };
                    self.start_fad = start.max(PREGAP_SECTORS);
                    self.cur_fad = self.start_fad;
                    self.end_fad = len_or_end.max(self.start_fad.saturating_add(1));
                    let play_mode = ((c2 >> 8) & 0xFF) as u8;
                    if play_mode != 0xFF {
                        self.repeat_count = play_mode & 0x0F;
                    }
                    self.cur_repeat = 0;
                    self.status = cd_status::PLAY;

                    let lba = self.cur_fad.saturating_sub(PREGAP_SECTORS);
                    let is_audio = self
                        .tray
                        .active_disc()
                        .ok()
                        .and_then(|d| d.track_at_lba(lba))
                        .is_some_and(|t| matches!(t.mode, TrackMode::Audio));
                    self.cdda_playing = is_audio;
                    if is_audio {
                        self.cdda_fad = self.cur_fad;
                        self.cdda_pcm.clear();
                        self.cdda_sample_idx = 0;
                    }
                    self.write_status_response();
                }
            }
            // 0x11: Seek Disc
            0x11 => {
                if self.tray.has_disc() {
                    let target = self.resolve_pos_arg(c0, c1, self.cur_fad, false);
                    self.cur_fad = target.max(PREGAP_SECTORS);
                    self.status = cd_status::PAUSE;
                    self.cdda_playing = false;
                }
                self.write_status_response();
            }
            // 0x12: Scan Disc
            0x12 => {
                if self.tray.has_disc() {
                    self.status = cd_status::SCAN;
                }
                self.write_status_response();
            }
            // 0x20: Get Subcode Q/RW
            0x20 => {
                let is_rw = (c0 & 1) != 0;
                let byte_len = if is_rw { 24 } else { 10 };
                let mut buf = vec![0u8; byte_len];
                if !is_rw {
                    buf[0] = self.ctrl_adr_for_fad(self.cur_fad);
                    buf[1] = self.track_for_fad(self.cur_fad);
                    buf[2] = 1;
                    buf[6] = ((self.cur_fad >> 16) & 0xFF) as u8;
                    buf[7] = ((self.cur_fad >> 8) & 0xFF) as u8;
                    buf[8] = (self.cur_fad & 0xFF) as u8;
                }
                self.dtr_buf = buf;
                self.dtr_cursor = 0;
                self.dtr_mode = DtrMode::Read;
                self.hirq |= hirq::DRDY;
                self.cr[0] = u16::from(self.status) << 8;
                self.cr[1] = (byte_len / 2) as u16;
                self.cr[2] = 0;
                self.cr[3] = 0;
            }
            // 0x30: Set CD Device Connection
            0x30 => {
                let fno = (c2 >> 8) as u8;
                self.cd_dev_conn = if usize::from(fno) < CD_NUM_FILTERS {
                    fno
                } else {
                    0xFF
                };
                self.hirq |= hirq::ESEL;
                self.write_status_response();
            }
            // 0x31: Get CD Device Connection
            0x31 => {
                self.cr[0] = u16::from(self.status) << 8;
                self.cr[1] = 0;
                self.cr[2] = u16::from(self.cd_dev_conn) << 8;
                self.cr[3] = 0;
            }
            // 0x32: Get Last Buffer Destination
            0x32 => {
                self.cr[0] = u16::from(self.status) << 8;
                self.cr[1] = 0;
                self.cr[2] = u16::from(self.last_buf_dest) << 8;
                self.cr[3] = 0;
            }
            // 0x40: Set Filter Range
            0x40 => {
                let fno = (c2 >> 8) as usize;
                if fno < CD_NUM_FILTERS {
                    self.filters[fno].start_fad = ((u32::from(c0 & 0xFF)) << 16) | u32::from(c1);
                    self.filters[fno].range = ((u32::from(c2 & 0xFF)) << 16) | u32::from(c3);
                }
                self.hirq |= hirq::ESEL;
                self.write_status_response();
            }
            // 0x41: Get Filter Range
            0x41 => {
                let fno = ((c2 >> 8) as usize).min(CD_NUM_FILTERS - 1);
                let f = self.filters[fno];
                self.cr[0] = (u16::from(self.status) << 8) | (((f.start_fad >> 16) & 0xFF) as u16);
                self.cr[1] = (f.start_fad & 0xFFFF) as u16;
                self.cr[2] = ((f.range >> 16) & 0xFF) as u16;
                self.cr[3] = (f.range & 0xFFFF) as u16;
            }
            // 0x42: Set Filter Subheader Conditions
            0x42 => {
                let fno = (c2 >> 8) as usize;
                if fno < CD_NUM_FILTERS {
                    let f = &mut self.filters[fno];
                    f.channel = (c0 & 0xFF) as u8;
                    f.submode_mask = (c1 >> 8) as u8;
                    f.coding_mask = (c1 & 0xFF) as u8;
                    f.file_num = (c2 & 0xFF) as u8;
                    f.submode_val = (c3 >> 8) as u8;
                    f.coding_val = (c3 & 0xFF) as u8;
                }
                self.hirq |= hirq::ESEL;
                self.write_status_response();
            }
            // 0x43: Get Filter Subheader Conditions
            0x43 => {
                let fno = ((c2 >> 8) as usize).min(CD_NUM_FILTERS - 1);
                let f = self.filters[fno];
                self.cr[0] = (u16::from(self.status) << 8) | u16::from(f.channel);
                self.cr[1] = (u16::from(f.submode_mask) << 8) | u16::from(f.coding_mask);
                self.cr[2] = u16::from(f.file_num);
                self.cr[3] = (u16::from(f.submode_val) << 8) | u16::from(f.coding_val);
            }
            // 0x44: Set Filter Mode
            0x44 => {
                let fno = (c2 >> 8) as usize;
                if fno < CD_NUM_FILTERS {
                    let mode = (c0 & 0xFF) as u8;
                    if (mode & 0x80) != 0 {
                        self.filters[fno] = CdFilter::new(fno as u8);
                    } else {
                        self.filters[fno].mode = mode;
                    }
                }
                self.hirq |= hirq::ESEL;
                self.write_status_response();
            }
            // 0x45: Get Filter Mode
            0x45 => {
                let fno = ((c2 >> 8) as usize).min(CD_NUM_FILTERS - 1);
                self.cr[0] = (u16::from(self.status) << 8) | u16::from(self.filters[fno].mode);
                self.cr[1] = 0;
                self.cr[2] = 0;
                self.cr[3] = 0;
            }
            // 0x46: Set Filter Connection
            0x46 => {
                let flags = (c0 & 0xFF) as u8;
                let fno = (c2 >> 8) as usize;
                if fno < CD_NUM_FILTERS {
                    if (flags & 0x01) != 0 {
                        self.filters[fno].c_true = (c1 >> 8) as u8;
                    }
                    if (flags & 0x02) != 0 {
                        self.filters[fno].c_false = (c1 & 0xFF) as u8;
                    }
                }
                self.hirq |= hirq::ESEL;
                self.write_status_response();
            }
            // 0x47: Get Filter Connection
            0x47 => {
                let fno = ((c2 >> 8) as usize).min(CD_NUM_FILTERS - 1);
                let f = self.filters[fno];
                self.cr[0] = u16::from(self.status) << 8;
                self.cr[1] = (u16::from(f.c_true) << 8) | u16::from(f.c_false);
                self.cr[2] = 0;
                self.cr[3] = 0;
            }
            // 0x48: Reset Selector
            0x48 => {
                let flags = (c0 & 0xFF) as u8;
                if flags == 0 {
                    let sel = (c2 >> 8) as usize;
                    if sel < CD_NUM_FILTERS {
                        self.partitions[sel].clear();
                    }
                } else {
                    if (flags & 0x04) != 0 {
                        for p in &mut self.partitions {
                            p.clear();
                        }
                    }
                    if (flags & 0x08) != 0 {
                        self.cd_dev_conn = 0xFF;
                    }
                    if (flags & 0x10) != 0 {
                        for (i, f) in self.filters.iter_mut().enumerate() {
                            f.c_true = i as u8;
                            f.c_false = 0xFF;
                        }
                    }
                    if (flags & 0x20) != 0 {
                        for f in &mut self.filters {
                            f.mode = 0;
                            f.start_fad = 0;
                            f.range = 0;
                        }
                    }
                }
                self.hirq |= hirq::ESEL;
                self.write_status_response();
            }
            // 0x50: Get Buffer Size
            0x50 => {
                self.cr[0] = u16::from(self.status) << 8;
                self.cr[1] = self.free_sectors() as u16;
                self.cr[2] = (CD_NUM_FILTERS as u16) << 8;
                self.cr[3] = CD_MAX_BUFFER_SECTORS as u16;
            }
            // 0x51: Get Sector Number
            0x51 => {
                let part = (c2 >> 8) as usize;
                let count = self.partitions.get(part).map(Vec::len).unwrap_or(0) as u16;
                self.cr[0] = u16::from(self.status) << 8;
                self.cr[1] = 0;
                self.cr[2] = 0;
                self.cr[3] = count;
            }
            // 0x52: Calculate Actual Size
            0x52 => {
                let spos = usize::from(c1);
                let part = (c2 >> 8) as usize;
                let snum = usize::from(c3);
                let words = self.calc_partition_words(part, spos, snum);
                self.calc_actual_words = words;
                self.hirq |= hirq::ESEL;
                self.write_status_response();
            }
            // 0x53: Get Actual Size
            0x53 => {
                self.cr[0] =
                    (u16::from(self.status) << 8) | (((self.calc_actual_words >> 16) & 0xFF) as u16);
                self.cr[1] = (self.calc_actual_words & 0xFFFF) as u16;
                self.cr[2] = 0;
                self.cr[3] = 0;
            }
            // 0x54: Get Sector Info
            0x54 => {
                let spos = usize::from(c1 & 0xFF);
                let part = (c2 >> 8) as usize;
                if let Some(sec) = self.partitions.get(part).and_then(|p| p.get(spos)) {
                    self.cr[0] =
                        (u16::from(self.status) << 8) | (((sec.fad >> 16) & 0xFF) as u16);
                    self.cr[1] = (sec.fad & 0xFFFF) as u16;
                    self.cr[2] = (u16::from(sec.file_num) << 8) | u16::from(sec.channel);
                    self.cr[3] = (u16::from(sec.submode) << 8) | u16::from(sec.coding);
                } else {
                    self.cr[0] = u16::from(cd_status::ERROR) << 8;
                    self.cr[1] = 0;
                    self.cr[2] = 0;
                    self.cr[3] = 0;
                }
            }
            // 0x60: Set Sector Length
            0x60 => {
                let decode_len = |code: u8| -> Option<usize> {
                    match code {
                        0 => Some(2048),
                        1 => Some(2336),
                        2 => Some(2340),
                        3 => Some(2352),
                        _ => None,
                    }
                };
                if let Some(l) = decode_len((c0 & 0xFF) as u8) {
                    self.get_sector_len = l;
                }
                if let Some(l) = decode_len((c1 >> 8) as u8) {
                    self.put_sector_len = l;
                }
                self.hirq |= hirq::ESEL;
                self.write_status_response();
            }
            // 0x61: Get Sector Data / 0x63: Get Then Delete Sector Data
            0x61 | 0x63 => {
                let spos = c1;
                let part = (c2 >> 8) as u8;
                let snum = c3;
                self.prepare_sector_read_dtr(usize::from(part), usize::from(spos), usize::from(snum));
                self.dtr_mode = if cmd == 0x63 {
                    DtrMode::ReadThenDelete { part, spos, snum }
                } else {
                    DtrMode::Read
                };
                self.hirq |= hirq::DRDY | hirq::EHST;
                self.write_status_response();
            }
            // 0x62: Delete Sector Data
            0x62 => {
                let spos = usize::from(c1);
                let part = (c2 >> 8) as usize;
                let snum = usize::from(c3);
                self.delete_sectors(part, spos, snum);
                self.hirq |= hirq::EHST;
                self.write_status_response();
            }
            // 0x64: Put Sector Data
            0x64 => {
                let part = (c2 >> 8) as u8;
                let snum = usize::from(c3);
                self.dtr_buf.clear();
                self.dtr_cursor = 0;
                self.dtr_mode = DtrMode::Write {
                    part,
                    sector_size: self.put_sector_len,
                    expected_bytes: snum.saturating_mul(self.put_sector_len),
                };
                self.hirq |= hirq::DRDY | hirq::EHST;
                self.write_status_response();
            }
            // 0x65: Copy Sector Data / 0x66: Move Sector Data
            0x65 | 0x66 => {
                let dst_filter = (c0 & 0xFF) as usize;
                let spos = usize::from(c1);
                let src_part = (c2 >> 8) as usize;
                let snum = usize::from(c3);
                let dst_part = self
                    .filters
                    .get(dst_filter)
                    .map(|f| usize::from(f.c_true))
                    .unwrap_or(dst_filter);
                if src_part < CD_NUM_FILTERS && dst_part < CD_NUM_FILTERS && src_part != dst_part {
                    let take = snum.min(self.partitions[src_part].len().saturating_sub(spos));
                    let cloned: Vec<CdBufferedSector> = self.partitions[src_part]
                        [spos..spos + take]
                        .to_vec();
                    for sec in cloned {
                        if self.free_sectors() > 0 || cmd == 0x66 {
                            self.partitions[dst_part].push(sec);
                        }
                    }
                    if cmd == 0x66 {
                        self.delete_sectors(src_part, spos, take);
                    }
                }
                self.hirq |= hirq::ECPY;
                self.write_status_response();
            }
            // 0x67: Get Copy Error
            0x67 => {
                self.cr[0] = u16::from(self.status) << 8;
                self.cr[1] = 0;
                self.cr[2] = 0;
                self.cr[3] = 0;
            }
            // 0x70: Change Directory
            0x70 => {
                let fid = ((u32::from(c2 & 0xFF)) << 16) | u32::from(c3);
                if fid == 0x00FF_FFFF {
                    self.refresh_root_iso_dir();
                } else if let Some(entry) = self.iso_dir.get(fid as usize).cloned() {
                    if entry.is_dir {
                        let lba = entry.fad.saturating_sub(PREGAP_SECTORS);
                        self.refresh_iso_dir_at(lba, entry.size);
                    }
                }
                self.cur_dir_offset = 0;
                self.hirq |= hirq::EFLS;
                self.write_status_response();
            }
            // 0x71: Read Directory
            0x71 => {
                let fid = ((u32::from(c2 & 0xFF)) << 16) | u32::from(c3);
                if self.cur_dir_size > 0 {
                    self.refresh_iso_dir_at(self.cur_dir_lba, self.cur_dir_size);
                } else {
                    self.refresh_root_iso_dir();
                }
                self.cur_dir_offset = if fid == 0x00FF_FFFF {
                    0
                } else {
                    (fid as usize).min(self.iso_dir.len())
                };
                self.hirq |= hirq::EFLS;
                self.write_status_response();
            }
            // 0x72: Get File System Scope
            0x72 => {
                let start = self.cur_dir_offset.max(2).min(self.iso_dir.len());
                let count = self.iso_dir.len().saturating_sub(start).min(254) as u16;
                self.cr[0] = u16::from(self.status) << 8;
                self.cr[1] = count;
                self.cr[2] = 0x0100;
                self.cr[3] = start as u16;
                self.hirq |= hirq::EFLS;
            }
            // 0x73: Get File Info
            0x73 => {
                let fid = ((u32::from(c2 & 0xFF)) << 16) | u32::from(c3);
                self.dtr_buf.clear();
                if fid == 0x00FF_FFFF {
                    let start = self.cur_dir_offset.max(2).min(self.iso_dir.len());
                    let end = self.iso_dir.len().min(start + 254);
                    let entries = self.iso_dir[start..end].to_vec();
                    for (idx, entry) in entries.iter().enumerate() {
                        self.push_cd_file_info(entry, (start + idx) as u8);
                    }
                } else if let Some(entry) = self.iso_dir.get(fid as usize).cloned() {
                    self.push_cd_file_info(&entry, fid as u8);
                }
                self.dtr_cursor = 0;
                self.dtr_mode = DtrMode::Read;
                self.cr[0] = u16::from(self.status) << 8;
                self.cr[1] = (self.dtr_buf.len() / 2) as u16;
                self.cr[2] = 0;
                self.cr[3] = 0;
                self.hirq |= hirq::DRDY | hirq::EFLS;
            }
            // 0x74: Read File
            0x74 => {
                let offset_secs = ((u32::from(c0 & 0xFF)) << 16) | u32::from(c1);
                let fno = (c2 >> 8) as u8;
                let fid = (((u32::from(c2 & 0xFF)) << 16) | u32::from(c3)) as usize;
                if let Some(entry) = self.iso_dir.get(fid).cloned() {
                    let secs = entry.size.div_ceil(USER_DATA_SIZE as u32);
                    let start = entry.fad.saturating_add(offset_secs);
                    let end = entry.fad.saturating_add(secs.max(1));
                    self.cd_dev_conn = fno;
                    self.start_fad = start;
                    self.cur_fad = start;
                    self.end_fad = end;
                    self.status = cd_status::PLAY;
                    self.cdda_playing = false;
                }
                self.hirq |= hirq::EFLS;
                self.write_status_response();
            }
            // 0x75: Abort File
            0x75 => {
                self.status = if self.tray.has_disc() {
                    cd_status::PAUSE
                } else {
                    cd_status::NO_DISC
                };
                self.cdda_playing = false;
                self.hirq |= hirq::EFLS;
                self.write_status_response();
            }
            // 0xE0: Authenticate Device (clean-room HLE disc check)
            0xE0 => {
                self.auth_status = self.detect_disc_auth_type();
                self.hirq |= hirq::EFLS;
                self.write_status_response();
            }
            // 0xE1: Get Authentication Status
            0xE1 => {
                self.cr[0] = u16::from(self.status) << 8;
                self.cr[1] = self.auth_status;
                self.cr[2] = 0;
                self.cr[3] = 0;
            }
            _ => {
                self.write_status_response();
            }
        }

        self.hirq |= hirq::CMOK;
    }

    fn push_cd_file_info(&mut self, entry: &CdIsoEntry, fid: u8) {
        // 12-byte Saturn CD Block file info record: [FAD: u32 BE][Size: u32 BE][Gap, Unit, Fid, Attr]
        self.dtr_buf.extend_from_slice(&entry.fad.to_be_bytes());
        self.dtr_buf.extend_from_slice(&entry.size.to_be_bytes());
        self.dtr_buf.push(0);
        self.dtr_buf.push(0);
        self.dtr_buf.push(fid);
        self.dtr_buf.push(if entry.is_dir { 0x02 } else { 0x00 });
    }

    fn build_toc_dtr(&mut self) {
        // 102 × 4 bytes = 408 bytes: 99 track slots + First Track + Last Track + Lead-Out.
        self.dtr_buf.clear();
        self.dtr_buf.reserve(408);
        let mut entries = [0xFFFF_FFFFu32; 102];

        if let Ok(disc) = self.tray.active_disc() {
            let toc = disc.toc();
            let mut first_trk: u8 = 1;
            let mut last_trk: u8 = 1;
            if let Some(first) = toc.tracks.first() {
                first_trk = first.number;
            }
            if let Some(last) = toc.tracks.last() {
                last_trk = last.number;
            }
            for tr in &toc.tracks {
                if tr.number >= 1 && tr.number <= 99 {
                    let ctrl = if matches!(tr.mode, TrackMode::Audio) {
                        0x01u32
                    } else {
                        0x41u32
                    };
                    let fad = tr.index1_lba.saturating_add(PREGAP_SECTORS) & 0x00FF_FFFF;
                    entries[(tr.number - 1) as usize] = (ctrl << 24) | fad;
                }
            }
            let first_ctrl = if toc
                .tracks
                .first()
                .is_some_and(|t| matches!(t.mode, TrackMode::Audio))
            {
                0x01u32
            } else {
                0x41u32
            };
            let last_ctrl = if toc
                .tracks
                .last()
                .is_some_and(|t| matches!(t.mode, TrackMode::Audio))
            {
                0x01u32
            } else {
                0x41u32
            };
            entries[99] = (first_ctrl << 24) | (u32::from(first_trk) << 16);
            entries[100] = (last_ctrl << 24) | (u32::from(last_trk) << 16);
            let leadout_fad = toc.total_sectors.saturating_add(PREGAP_SECTORS) & 0x00FF_FFFF;
            entries[101] = (0x41u32 << 24) | leadout_fad;
        }

        for word in entries {
            self.dtr_buf.extend_from_slice(&word.to_be_bytes());
        }
        self.dtr_cursor = 0;
        self.dtr_mode = DtrMode::Read;
    }

    fn calc_partition_words(&self, part: usize, spos: usize, snum: usize) -> u32 {
        let Some(p) = self.partitions.get(part) else {
            return 0;
        };
        let start = if spos == 0xFFFF { 0 } else { spos };
        let avail = p.len().saturating_sub(start);
        let count = if snum == 0xFFFF {
            avail
        } else {
            snum.min(avail)
        };
        let total_bytes: usize = p[start..start + count]
            .iter()
            .map(|s| s.data.len().min(self.get_sector_len))
            .sum();
        (total_bytes / 2) as u32
    }

    fn prepare_sector_read_dtr(&mut self, part: usize, spos: usize, snum: usize) {
        self.dtr_buf.clear();
        self.dtr_cursor = 0;
        let Some(p) = self.partitions.get(part) else {
            return;
        };
        let start = if spos == 0xFFFF { 0 } else { spos };
        let avail = p.len().saturating_sub(start);
        let count = if snum == 0xFFFF {
            avail
        } else {
            snum.min(avail)
        };
        let sec_len = self.get_sector_len;
        for sec in &p[start..start + count] {
            if sec.data.len() >= sec_len {
                self.dtr_buf.extend_from_slice(&sec.data[..sec_len]);
            } else {
                self.dtr_buf.extend_from_slice(&sec.data);
                let pad = sec_len - sec.data.len();
                self.dtr_buf.resize(self.dtr_buf.len() + pad, 0);
            }
        }
    }

    fn delete_sectors(&mut self, part: usize, spos: usize, snum: usize) {
        let Some(p) = self.partitions.get_mut(part) else {
            return;
        };
        let start = if spos == 0xFFFF { 0 } else { spos };
        if start >= p.len() {
            return;
        }
        let end = if snum == 0xFFFF {
            p.len()
        } else {
            start.saturating_add(snum).min(p.len())
        };
        p.drain(start..end);
    }

    /// Advances periodic Subcode-Q (`HIRQ.SCDQ`) and reads data sectors during `PLAY` mode at
    /// 2× CD-ROM speed (~150 sectors/sec, ~2–3/frame) through connected filters into partitions.
    pub fn step_data_frame(&mut self, is_pal: bool) {
        if !self.tray.has_disc() {
            return;
        }
        // Real Saturn SH-1 CD Block asserts periodic Subcode-Q ready (~75 Hz, >= 1x/frame)
        // whenever a disc is mounted and spinning (including PAUSE, STANDBY, SEEK, SCAN, PLAY).
        if !matches!(self.status, cd_status::OPEN | cd_status::NO_DISC) {
            self.hirq |= hirq::SCDQ;
        }
        if self.status != cd_status::PLAY || self.cdda_playing {
            return;
        }
        // 2x CD-ROM = 150 sectors/sec -> 2.5 sectors/frame (NTSC 60Hz) or 3 sectors/frame (PAL 50Hz).
        let rate_num = if is_pal { 30 } else { 25 };
        self.sector_step_accum += rate_num;
        let to_read = self.sector_step_accum / 10;
        self.sector_step_accum %= 10;

        for _ in 0..to_read {
            if self.status != cd_status::PLAY || self.cdda_playing {
                break;
            }
            if self.free_sectors() == 0 {
                self.hirq |= hirq::BFUL;
                break;
            }
            let fad = self.cur_fad;
            if fad >= self.end_fad {
                if self.repeat_count == 0x0F || self.cur_repeat < self.repeat_count {
                    self.cur_repeat = self.cur_repeat.saturating_add(1);
                    self.cur_fad = self.start_fad;
                    continue;
                }
                self.status = cd_status::PAUSE;
                self.hirq |= hirq::PEND;
                break;
            }

            let lba = fad.saturating_sub(PREGAP_SECTORS);
            let mut sector_bytes = vec![0u8; self.get_sector_len];
            let read_ok = if self.get_sector_len == USER_DATA_SIZE {
                let mut tmp = [0u8; USER_DATA_SIZE];
                if self.tray.read_sector_data(lba, &mut tmp).is_ok() {
                    sector_bytes.copy_from_slice(&tmp);
                    true
                } else {
                    false
                }
            } else {
                let mut raw = [0u8; RAW_SECTOR_SIZE];
                if self.tray.read_sector_2352(lba, &mut raw).is_ok() {
                    let off = RAW_SECTOR_SIZE.saturating_sub(self.get_sector_len);
                    sector_bytes.copy_from_slice(&raw[off..off + self.get_sector_len]);
                    true
                } else {
                    false
                }
            };

            if read_ok {
                self.sectors_read = self.sectors_read.wrapping_add(1);
                self.route_sector_through_filters(fad, sector_bytes);
                self.hirq |= hirq::CSCT | hirq::SCDQ;
            }
            self.cur_fad = self.cur_fad.wrapping_add(1);
            if self.cur_fad >= self.end_fad && self.repeat_count == 0 {
                self.status = cd_status::PAUSE;
                self.hirq |= hirq::PEND;
            }
        }
    }

    fn route_sector_through_filters(&mut self, fad: u32, data: Vec<u8>) {
        let mut cur = self.cd_dev_conn;
        let mut guard = 0usize;
        while usize::from(cur) < CD_NUM_FILTERS && guard < CD_NUM_FILTERS {
            guard += 1;
            let f = self.filters[usize::from(cur)];
            if f.matches_fad(fad) {
                let dst = usize::from(f.c_true);
                if dst < CD_NUM_FILTERS && self.free_sectors() > 0 {
                    self.partitions[dst].push(CdBufferedSector {
                        fad,
                        file_num: 0,
                        channel: 0,
                        submode: 0,
                        coding: 0,
                        data,
                    });
                    self.last_buf_dest = dst as u8;
                }
                return;
            }
            cur = f.c_false;
        }
    }

    /// Produces one `44.1 kHz` Red Book CD-DA stereo `(i16, i16)` sample for SCSP `EXTS`.
    pub fn step_cdda_sample(&mut self) -> (i16, i16) {
        if !self.cdda_playing || self.status != cd_status::PLAY || !self.tray.has_disc() {
            return (0, 0);
        }
        if self.cdda_sample_idx >= self.cdda_pcm.len() {
            if self.cdda_fad >= self.end_fad {
                if self.repeat_count == 0x0F || self.cur_repeat < self.repeat_count {
                    self.cur_repeat = self.cur_repeat.saturating_add(1);
                    self.cdda_fad = self.start_fad;
                    self.cur_fad = self.start_fad;
                } else {
                    self.cdda_playing = false;
                    self.status = cd_status::PAUSE;
                    self.hirq |= hirq::PEND;
                    return (0, 0);
                }
            }
            let lba = self.cdda_fad.saturating_sub(PREGAP_SECTORS);
            let mut raw = [0u8; RAW_SECTOR_SIZE];
            if self.tray.read_sector_2352(lba, &mut raw).is_ok() {
                let mut pcm = [(0i16, 0i16); CDDA_STEREO_SAMPLES_PER_SECTOR];
                decode_cdda_sector_stereo(&raw, &mut pcm);
                self.cdda_pcm.clear();
                self.cdda_pcm.extend_from_slice(&pcm);
                self.cdda_sample_idx = 0;
                self.sectors_read = self.sectors_read.wrapping_add(1);
                self.cdda_fad = self.cdda_fad.wrapping_add(1);
                self.cur_fad = self.cdda_fad;
                self.hirq |= hirq::SCDQ;
            } else {
                self.cdda_playing = false;
                self.status = cd_status::PAUSE;
                return (0, 0);
            }
        }
        let sample = self.cdda_pcm[self.cdda_sample_idx];
        self.cdda_sample_idx += 1;
        sample
    }

    fn refresh_root_iso_dir(&mut self) {
        self.iso_dir.clear();
        self.cur_dir_lba = 0;
        self.cur_dir_size = 0;
        self.cur_dir_offset = 0;
        let Ok(disc) = self.tray.active_disc_mut() else {
            return;
        };
        let Ok(pvd) = Iso9660Fs::read_pvd(disc) else {
            return;
        };
        let root_lba = pvd.root_directory.lba;
        let root_size = pvd.root_directory.size;
        self.refresh_iso_dir_at(root_lba, root_size);
    }

    fn refresh_iso_dir_at(&mut self, dir_lba: u32, dir_size: u32) {
        self.iso_dir.clear();
        self.cur_dir_lba = dir_lba;
        self.cur_dir_size = dir_size;
        let Ok(disc) = self.tray.active_disc_mut() else {
            return;
        };
        let sector_count = dir_size.div_ceil(USER_DATA_SIZE as u32).clamp(1, 32);
        let mut sector = [0u8; USER_DATA_SIZE];
        let mut dot_entry: Option<CdIsoEntry> = None;
        let mut dotdot_entry: Option<CdIsoEntry> = None;
        let mut children: Vec<CdIsoEntry> = Vec::new();

        for s in 0..sector_count {
            if disc
                .read_sector_data(dir_lba.saturating_add(s), &mut sector)
                .is_err()
            {
                break;
            }
            let mut pos = 0usize;
            while pos < USER_DATA_SIZE {
                let rec_len = sector[pos] as usize;
                if rec_len == 0 {
                    break;
                }
                if rec_len < 34 || pos + rec_len > USER_DATA_SIZE {
                    break;
                }
                let rec = &sector[pos..pos + rec_len];
                let lba = u32::from_le_bytes([rec[2], rec[3], rec[4], rec[5]]);
                let size = u32::from_le_bytes([rec[10], rec[11], rec[12], rec[13]]);
                let is_dir = (rec[25] & 0x02) != 0;
                let nlen = rec[32] as usize;
                if 33 + nlen <= rec_len {
                    let raw_name = &rec[33..33 + nlen];
                    if raw_name == [0x00] {
                        dot_entry = Some(CdIsoEntry {
                            name: String::from("."),
                            fad: lba.saturating_add(PREGAP_SECTORS),
                            size,
                            is_dir: true,
                        });
                    } else if raw_name == [0x01] {
                        dotdot_entry = Some(CdIsoEntry {
                            name: String::from(".."),
                            fad: lba.saturating_add(PREGAP_SECTORS),
                            size,
                            is_dir: true,
                        });
                    } else {
                        let raw_str: String = raw_name
                            .iter()
                            .map(|&b| if b.is_ascii() { b as char } else { '_' })
                            .collect();
                        children.push(CdIsoEntry {
                            name: strip_iso_version(&raw_str).to_string(),
                            fad: lba.saturating_add(PREGAP_SECTORS),
                            size,
                            is_dir,
                        });
                    }
                }
                pos += rec_len;
            }
        }

        let fallback_self = CdIsoEntry {
            name: String::from("."),
            fad: dir_lba.saturating_add(PREGAP_SECTORS),
            size: dir_size,
            is_dir: true,
        };
        let fallback_parent = CdIsoEntry {
            name: String::from(".."),
            fad: dir_lba.saturating_add(PREGAP_SECTORS),
            size: dir_size,
            is_dir: true,
        };
        self.iso_dir.push(dot_entry.unwrap_or(fallback_self));
        self.iso_dir.push(dotdot_entry.unwrap_or(fallback_parent));
        self.iso_dir.extend(children);
    }

    pub fn snapshot(&self) -> CdBlockSnapshot {
        CdBlockSnapshot {
            tray: self.tray.save_snapshot(),
            hirq: self.hirq,
            hirq_mask: self.hirq_mask,
            cr: self.cr,
            status: self.status,
            auth_status: self.auth_status,
            cur_fad: self.cur_fad,
            start_fad: self.start_fad,
            end_fad: self.end_fad,
            repeat_count: self.repeat_count,
            cur_repeat: self.cur_repeat,
            cd_dev_conn: self.cd_dev_conn,
            last_buf_dest: self.last_buf_dest,
            get_sector_len: self.get_sector_len,
            put_sector_len: self.put_sector_len,
            calc_actual_words: self.calc_actual_words,
            filters: self.filters.clone(),
            partitions: self.partitions.clone(),
            dtr_buf: self.dtr_buf.clone(),
            dtr_cursor: self.dtr_cursor,
            dtr_mode: self.dtr_mode,
            cur_dir_lba: self.cur_dir_lba,
            cur_dir_size: self.cur_dir_size,
            cur_dir_offset: self.cur_dir_offset,
            cdda_playing: self.cdda_playing,
            cdda_fad: self.cdda_fad,
            cdda_sample_idx: self.cdda_sample_idx,
            sectors_read: self.sectors_read,
            sector_step_accum: self.sector_step_accum,
        }
    }

    pub fn restore_snapshot(&mut self, snap: CdBlockSnapshot) {
        let _ = self.tray.restore_snapshot(&snap.tray);
        self.hirq = snap.hirq;
        self.hirq_mask = snap.hirq_mask;
        self.cr = snap.cr;
        self.status = snap.status;
        self.auth_status = snap.auth_status;
        self.cur_fad = snap.cur_fad;
        self.start_fad = snap.start_fad;
        self.end_fad = snap.end_fad;
        self.repeat_count = snap.repeat_count;
        self.cur_repeat = snap.cur_repeat;
        self.cd_dev_conn = snap.cd_dev_conn;
        self.last_buf_dest = snap.last_buf_dest;
        self.get_sector_len = snap.get_sector_len.max(2048);
        self.put_sector_len = snap.put_sector_len.max(2048);
        self.calc_actual_words = snap.calc_actual_words;
        self.filters = snap.filters;
        if self.filters.len() != CD_NUM_FILTERS {
            self.filters = (0..CD_NUM_FILTERS)
                .map(|i| CdFilter::new(i as u8))
                .collect();
        }
        self.partitions = snap.partitions;
        if self.partitions.len() != CD_NUM_FILTERS {
            self.partitions = (0..CD_NUM_FILTERS).map(|_| Vec::new()).collect();
        }
        self.dtr_buf = snap.dtr_buf;
        self.dtr_cursor = snap.dtr_cursor;
        self.dtr_mode = snap.dtr_mode;
        self.cur_dir_lba = snap.cur_dir_lba;
        self.cur_dir_size = snap.cur_dir_size;
        self.cur_dir_offset = snap.cur_dir_offset;
        self.cdda_playing = snap.cdda_playing;
        self.cdda_fad = snap.cdda_fad;
        self.cdda_sample_idx = snap.cdda_sample_idx;
        self.cdda_pcm.clear();
        self.sectors_read = snap.sectors_read;
        self.sector_step_accum = snap.sector_step_accum;
        if self.cur_dir_size > 0 {
            self.refresh_iso_dir_at(self.cur_dir_lba, self.cur_dir_size);
        } else {
            self.refresh_root_iso_dir();
        }
    }
}
