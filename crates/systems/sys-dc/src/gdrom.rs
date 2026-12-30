// SPDX-License-Identifier: MIT
//! Clean-room Sega Dreamcast G1-ATA GD-ROM Controller (`0x005F_7000..=0x005F_70FF`) and
//! G1 DMA Engine (`0x005F_7400..=0x005F_74FF`) backed by `wasmulator-cdrom-drive`:
//! - Streams `.gdi`, `.chd` (including `CHGD` GD-ROM), and `.cdi`/ISO9660 images directly over
//!   synchronous [`wasmulator_core_api::BlockStorage`].
//! - Implements G1-ATA PIO registers, 12-byte Sega Packet Interface (SPI) commands (`GET_TOC`,
//!   `GET_SESSION`, `CD_READ`, `CD_PLAY`, `CD_SEEK`, `GET_STATUS`, `GET_SCD`, `REQ_MODE`,
//!   `SET_MODE`, `REQ_ERROR`, `INIT_GDROM`), G1 DMA into SH-4 Main RAM, and Red Book CD-DA
//!   44.1 kHz stereo playback routed into Yamaha AICA `EXTS`.

use serde::{Deserialize, Serialize};
use wasmulator_cdrom_drive::{
    read_cdda_sector_stereo, CdImage, DiscTray, TraySnapshot, CDDA_STEREO_SAMPLES_PER_SECTOR,
    PREGAP_SECTORS, RAW_SECTOR_SIZE, USER_DATA_SIZE,
};

/// G1-ATA GD-ROM register offsets (relative to `0x005F_7000`).
pub mod ata_reg {
    pub const ALT_STATUS_DEV_CTRL: u32 = 0x18;
    pub const DATA: u32 = 0x80;
    pub const ERROR_FEATURES: u32 = 0x84;
    pub const INT_REASON_SEC_CNT: u32 = 0x88;
    pub const SEC_NUM: u32 = 0x8C;
    pub const BYTE_CNT_LO: u32 = 0x90;
    pub const BYTE_CNT_HI: u32 = 0x94;
    pub const DRIVE_SEL: u32 = 0x98;
    pub const STATUS_CMD: u32 = 0x9C;
}

/// G1 DMA MMIO register offsets (relative to `0x005F_7400`).
pub mod g1_reg {
    pub const SB_GDSTAR: u32 = 0x04;
    pub const SB_GDLEN: u32 = 0x08;
    pub const SB_GDDIR: u32 = 0x0C;
    pub const SB_GDEN: u32 = 0x14;
    pub const SB_GDST: u32 = 0x18;
    pub const SB_G1RRC: u32 = 0x80;
    pub const SB_G1RWC: u32 = 0x84;
    pub const SB_G1FRC: u32 = 0x88;
    pub const SB_G1FWC: u32 = 0x8C;
    pub const SB_G1CRC: u32 = 0x90;
    pub const SB_G1CWC: u32 = 0x94;
    pub const SB_G1GDRC: u32 = 0xA0;
    pub const SB_G1GDWC: u32 = 0xA4;
    pub const SB_G1SYSM: u32 = 0xB0;
    pub const SB_G1CRDYC: u32 = 0xB4;
    pub const SB_GDAPRO: u32 = 0xB8;
    pub const SB_GDSTARD: u32 = 0xF4;
    pub const SB_GDLEND: u32 = 0xF8;
}

/// ATA status register bits (`0x5F709C` / `0x5F7018`).
pub mod ata_status {
    pub const CHECK: u8 = 1 << 0;
    pub const DRQ: u8 = 1 << 3;
    pub const DSC: u8 = 1 << 4;
    pub const DRDY: u8 = 1 << 6;
    pub const BSY: u8 = 1 << 7;
}

/// Dreamcast GD-ROM drive status codes reported in `SEC_NUM` bits `3..=0`.
pub mod drive_status {
    pub const BUSY: u8 = 0;
    pub const PAUSE: u8 = 1;
    pub const STANDBY: u8 = 2;
    pub const PLAY: u8 = 3;
    pub const SEEK: u8 = 4;
    pub const SCAN: u8 = 5;
    pub const OPEN: u8 = 6;
    pub const NODISC: u8 = 7;
}

/// Dreamcast disc format codes reported in `SEC_NUM` bits `7..=4`.
pub mod disc_format {
    pub const CDDA: u8 = 0x00;
    pub const CDROM: u8 = 0x10;
    pub const CDROM_XA: u8 = 0x20;
    pub const GDROM: u8 = 0x80;
}

/// Sega Packet Interface (SPI) 12-byte command opcodes.
pub mod spi {
    pub const TEST_UNIT_READY: u8 = 0x00;
    pub const REQ_STAT: u8 = 0x10;
    pub const REQ_MODE: u8 = 0x11;
    pub const SET_MODE: u8 = 0x12;
    pub const REQ_ERROR: u8 = 0x13;
    pub const GET_TOC: u8 = 0x14;
    pub const GET_SESSION: u8 = 0x15;
    pub const CD_PLAY: u8 = 0x20;
    pub const CD_SEEK: u8 = 0x21;
    pub const CD_SCAN: u8 = 0x22;
    pub const CD_READ: u8 = 0x30;
    pub const GET_SCD: u8 = 0x40;
    pub const REQ_SECURITY: u8 = 0x70;
    pub const INIT_GDROM: u8 = 0x71;
}

/// Internal PIO transfer phase for ATA `PACKET (0xA0)`.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum GdromPhase {
    #[default]
    Idle,
    AwaitPacket,
    PioDataRead,
    PioDataWrite,
    DmaDataRead,
}

/// Guest-only serializable snapshot of [`GdromController`] (never embeds disc image bytes).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct GdromSnapshot {
    pub tray: TraySnapshot,
    pub phase: GdromPhase,
    pub status: u8,
    pub error: u8,
    pub features: u8,
    pub int_reason: u8,
    pub sec_num: u8,
    pub byte_count: u16,
    pub drive_sel: u8,
    pub dev_ctrl: u8,
    pub irq_pending: bool,
    pub packet_buf: [u8; 12],
    pub packet_pos: usize,
    pub data_buf: Vec<u8>,
    pub data_pos: usize,
    pub sector_size: u16,
    pub sense_key: u8,
    pub sense_asc: u8,
    // G1 DMA registers
    pub gdstar: u32,
    pub gdlen: u32,
    pub gddir: u32,
    pub gden: u32,
    pub gdst: u32,
    pub gdlend: u32,
    pub g1sysm: u32,
    pub gdapro: u32,
    // Red Book CD-DA audio playback state
    pub cdda_playing: bool,
    pub cdda_paused: bool,
    pub cdda_current_fad: u32,
    pub cdda_end_fad: u32,
    pub cdda_repeat: u8,
    pub cdda_sample_idx: u16,
    pub sectors_read: u64,
}

/// Clean-room Dreamcast G1-ATA GD-ROM controller + G1 DMA + Red Book CD-DA audio streamer.
pub struct GdromController {
    pub tray: DiscTray,
    pub phase: GdromPhase,
    pub status: u8,
    pub error: u8,
    pub features: u8,
    pub int_reason: u8,
    pub sec_num: u8,
    pub byte_count: u16,
    pub drive_sel: u8,
    pub dev_ctrl: u8,
    pub irq_pending: bool,
    packet_buf: [u8; 12],
    packet_pos: usize,
    data_buf: Vec<u8>,
    data_pos: usize,
    pub sector_size: u16,
    pub sense_key: u8,
    pub sense_asc: u8,
    // G1 DMA registers
    pub gdstar: u32,
    pub gdlen: u32,
    pub gddir: u32,
    pub gden: u32,
    pub gdst: u32,
    pub gdlend: u32,
    pub g1sysm: u32,
    pub gdapro: u32,
    // CD-DA audio playback
    pub cdda_playing: bool,
    pub cdda_paused: bool,
    pub cdda_current_fad: u32,
    pub cdda_end_fad: u32,
    pub cdda_repeat: u8,
    cdda_sample_idx: u16,
    cdda_sector_pcm: [(i16, i16); CDDA_STEREO_SAMPLES_PER_SECTOR],
    cdda_cached_fad: u32,
    pub sectors_read: u64,
}

impl Default for GdromController {
    fn default() -> Self {
        Self::new()
    }
}

impl GdromController {
    pub fn new() -> Self {
        let mut ctrl = Self {
            tray: DiscTray::new(),
            phase: GdromPhase::Idle,
            status: ata_status::DRDY | ata_status::DSC,
            error: 0,
            features: 0,
            int_reason: 0x03,
            sec_num: drive_status::NODISC,
            byte_count: 0,
            drive_sel: 0,
            dev_ctrl: 0,
            irq_pending: false,
            packet_buf: [0u8; 12],
            packet_pos: 0,
            data_buf: Vec::new(),
            data_pos: 0,
            sector_size: USER_DATA_SIZE as u16,
            sense_key: 0,
            sense_asc: 0,
            gdstar: 0,
            gdlen: 0,
            gddir: 1,
            gden: 0,
            gdst: 0,
            gdlend: 0,
            g1sysm: 0,
            gdapro: 0,
            cdda_playing: false,
            cdda_paused: false,
            cdda_current_fad: PREGAP_SECTORS,
            cdda_end_fad: PREGAP_SECTORS,
            cdda_repeat: 0,
            cdda_sample_idx: 0,
            cdda_sector_pcm: [(0, 0); CDDA_STEREO_SAMPLES_PER_SECTOR],
            cdda_cached_fad: u32::MAX,
            sectors_read: 0,
        };
        ctrl.refresh_sec_num();
        ctrl
    }

    pub fn reset(&mut self) {
        self.phase = GdromPhase::Idle;
        self.status = ata_status::DRDY | ata_status::DSC;
        self.error = 0;
        self.features = 0;
        self.int_reason = 0x03;
        self.byte_count = 0;
        self.drive_sel = 0;
        self.dev_ctrl = 0;
        self.irq_pending = false;
        self.packet_buf = [0u8; 12];
        self.packet_pos = 0;
        self.data_buf.clear();
        self.data_pos = 0;
        self.sector_size = USER_DATA_SIZE as u16;
        self.sense_key = 0;
        self.sense_asc = 0;
        self.gdstar = 0;
        self.gdlen = 0;
        self.gddir = 1;
        self.gden = 0;
        self.gdst = 0;
        self.gdlend = 0;
        self.cdda_playing = false;
        self.cdda_paused = false;
        self.cdda_current_fad = PREGAP_SECTORS;
        self.cdda_end_fad = PREGAP_SECTORS;
        self.cdda_repeat = 0;
        self.cdda_sample_idx = 0;
        self.cdda_sector_pcm.fill((0, 0));
        self.cdda_cached_fad = u32::MAX;
        self.sectors_read = 0;
        self.refresh_sec_num();
    }

    pub fn mount_disc(&mut self, disc: Box<dyn CdImage>) {
        self.tray = DiscTray::with_disc(disc);
        self.cdda_playing = false;
        self.cdda_paused = false;
        self.cdda_cached_fad = u32::MAX;
        self.refresh_sec_num();
    }

    pub fn hot_swap_disc(&mut self, disc: Box<dyn CdImage>) {
        let _ = self.tray.mount_hot_swap(disc);
        self.cdda_playing = false;
        self.cdda_paused = false;
        self.cdda_cached_fad = u32::MAX;
        self.refresh_sec_num();
    }

    pub fn eject_disc(&mut self) {
        self.tray = DiscTray::new();
        self.cdda_playing = false;
        self.cdda_paused = false;
        self.cdda_cached_fad = u32::MAX;
        self.refresh_sec_num();
    }

    #[inline]
    pub fn has_disc(&self) -> bool {
        self.tray.has_disc()
    }

    pub fn disc_format_nibble(&self) -> u8 {
        if let Ok(disc) = self.tray.active_disc() {
            let toc = disc.toc();
            // High-density GD-ROM discs have Track 3 starting at LBA 45000 (or >= 3 tracks).
            if toc.tracks.iter().any(|t| t.start_lba >= 45_000) {
                disc_format::GDROM
            } else if toc.tracks.iter().any(|t| t.mode.is_data()) {
                disc_format::CDROM_XA
            } else {
                disc_format::CDDA
            }
        } else {
            0
        }
    }

    fn refresh_sec_num(&mut self) {
        let fmt = self.disc_format_nibble();
        let st = if self.tray.is_lid_open() {
            drive_status::OPEN
        } else if !self.tray.has_disc() {
            drive_status::NODISC
        } else if self.cdda_playing && !self.cdda_paused {
            drive_status::PLAY
        } else {
            drive_status::PAUSE
        };
        self.sec_num = fmt | (st & 0x0F);
    }

    /// Reads user data (`2048` B) or raw (`2352` B) sectors starting at `fad` (`LBA = fad - 150`).
    pub fn read_sectors_fad(&mut self, start_fad: u32, count: u32, raw_2352: bool) -> Vec<u8> {
        let stride = if raw_2352 {
            RAW_SECTOR_SIZE
        } else {
            USER_DATA_SIZE
        };
        let n = count.min(2048) as usize;
        let mut out = vec![0u8; n * stride];
        let base_lba = start_fad.saturating_sub(PREGAP_SECTORS);
        for i in 0..n {
            let lba = base_lba.wrapping_add(i as u32);
            let dst = &mut out[i * stride..(i + 1) * stride];
            if raw_2352 {
                let mut sec = [0u8; RAW_SECTOR_SIZE];
                if self.tray.read_sector_2352(lba, &mut sec).is_ok() {
                    dst.copy_from_slice(&sec);
                }
            } else {
                let mut sec = [0u8; USER_DATA_SIZE];
                if self.tray.read_sector_data(lba, &mut sec).is_ok() {
                    dst.copy_from_slice(&sec);
                }
            }
            self.sectors_read = self.sectors_read.wrapping_add(1);
        }
        out
    }

    /// Builds the 408-byte Dreamcast GD-ROM TOC (`0x14 GET_TOC` / HLE `GDROM_READ_TOC`).
    pub fn build_toc_bytes(&self, high_density: bool) -> [u8; 408] {
        let mut toc_bytes = [0xFFu8; 408];
        let Ok(disc) = self.tray.active_disc() else {
            return toc_bytes;
        };
        let toc = disc.toc();
        let has_hd = toc.tracks.iter().any(|t| t.start_lba >= 45_000);
        let mut first_track: Option<(u8, u8)> = None;
        let mut last_track: Option<(u8, u8)> = None;
        let mut leadout_fad = 0u32;

        for tr in &toc.tracks {
            let is_hd_track = tr.start_lba >= 45_000;
            if high_density && has_hd && !is_hd_track {
                continue;
            }
            if !high_density && is_hd_track {
                continue;
            }
            let idx = usize::from(tr.number.saturating_sub(1));
            if idx < 99 {
                let ctrl: u8 = if tr.mode.is_data() { 0x41 } else { 0x01 };
                let fad = tr.start_lba.saturating_add(PREGAP_SECTORS);
                // Entry word: [ctrl_adr: u8 in bits 31..24 | FAD: 24-bit in bits 23..0]
                let entry = (u32::from(ctrl) << 24) | (fad & 0x00FF_FFFF);
                toc_bytes[idx * 4..idx * 4 + 4].copy_from_slice(&entry.to_le_bytes());
                if first_track.is_none() {
                    first_track = Some((tr.number, ctrl));
                }
                last_track = Some((tr.number, ctrl));
                let tr_end = tr.end_lba.saturating_add(PREGAP_SECTORS);
                if tr_end > leadout_fad {
                    leadout_fad = tr_end;
                }
            }
        }
        if leadout_fad == 0 {
            leadout_fad = toc.total_sectors.saturating_add(PREGAP_SECTORS);
        }
        if let Some((num, ctrl)) = first_track {
            let word = (u32::from(ctrl) << 24) | (u32::from(num) << 16);
            toc_bytes[396..400].copy_from_slice(&word.to_le_bytes());
        }
        if let Some((num, ctrl)) = last_track {
            let word = (u32::from(ctrl) << 24) | (u32::from(num) << 16);
            toc_bytes[400..404].copy_from_slice(&word.to_le_bytes());
        }
        let leadout = (0x41u32 << 24) | (leadout_fad & 0x00FF_FFFF);
        toc_bytes[404..408].copy_from_slice(&leadout.to_le_bytes());
        toc_bytes
    }

    /// Builds the 6-byte Dreamcast GD-ROM / MIL-CD session descriptor (`0x15 GET_SESSION` /
    /// HLE `CMD_GETSES`):
    /// - `session == 0`: total session count + lead-out FAD
    /// - `session >= 1`: first track number of that session + starting FAD (`start_lba + 150`)
    pub fn build_session_bytes(&mut self, session: u8) -> [u8; 6] {
        let mut buf = [0u8; 6];
        self.refresh_sec_num();
        buf[0] = self.sec_num & 0x0F;
        if let Ok(disc) = self.tray.active_disc() {
            let toc = disc.toc();
            if session == 0 {
                let sessions = toc.session_count();
                buf[2] = sessions;
                let end_fad = toc.total_sectors.saturating_add(PREGAP_SECTORS);
                buf[3] = ((end_fad >> 16) & 0xFF) as u8;
                buf[4] = ((end_fad >> 8) & 0xFF) as u8;
                buf[5] = (end_fad & 0xFF) as u8;
            } else {
                let target = toc.first_track_of_session(session).or_else(|| {
                    if session == 2 {
                        toc.tracks
                            .iter()
                            .find(|t| t.start_lba >= 45_000)
                            .or_else(|| toc.tracks.last())
                    } else {
                        toc.tracks.first()
                    }
                });
                if let Some(tr) = target {
                    let fad = tr.start_lba.saturating_add(PREGAP_SECTORS);
                    buf[2] = tr.number;
                    buf[3] = ((fad >> 16) & 0xFF) as u8;
                    buf[4] = ((fad >> 8) & 0xFF) as u8;
                    buf[5] = (fad & 0xFF) as u8;
                }
            }
        }
        buf
    }

    /// Starts Red Book CD-DA audio playback from `start_fad` to `end_fad`.
    pub fn start_cdda(&mut self, start_fad: u32, end_fad: u32, repeat: u8) {
        self.cdda_current_fad = start_fad.max(PREGAP_SECTORS);
        self.cdda_end_fad = end_fad.max(self.cdda_current_fad);
        self.cdda_repeat = repeat;
        self.cdda_playing = true;
        self.cdda_paused = false;
        self.cdda_sample_idx = 0;
        self.cdda_cached_fad = u32::MAX;
        self.refresh_sec_num();
    }

    /// Stops CD-DA playback.
    pub fn stop_cdda(&mut self) {
        self.cdda_playing = false;
        self.cdda_paused = false;
        self.refresh_sec_num();
    }

    /// Steps one `44.1 kHz` Red Book CD-DA stereo sample for Yamaha AICA `EXTS[0..1]`.
    pub fn step_cdda_sample(&mut self) -> (i16, i16) {
        if !self.cdda_playing || self.cdda_paused || !self.tray.has_disc() {
            return (0, 0);
        }
        if self.cdda_current_fad >= self.cdda_end_fad {
            if self.cdda_repeat > 0 {
                self.cdda_repeat = self.cdda_repeat.saturating_sub(1);
                self.cdda_sample_idx = 0;
            } else {
                self.cdda_playing = false;
                self.refresh_sec_num();
                return (0, 0);
            }
        }
        if self.cdda_cached_fad != self.cdda_current_fad {
            let lba = self.cdda_current_fad.saturating_sub(PREGAP_SECTORS);
            if let Ok(disc) = self.tray.active_disc_mut() {
                if read_cdda_sector_stereo(disc, lba, &mut self.cdda_sector_pcm).is_err() {
                    self.cdda_sector_pcm.fill((0, 0));
                }
            } else {
                self.cdda_sector_pcm.fill((0, 0));
            }
            self.cdda_cached_fad = self.cdda_current_fad;
        }
        let idx = usize::from(self.cdda_sample_idx);
        let sample = self.cdda_sector_pcm.get(idx).copied().unwrap_or((0, 0));
        self.cdda_sample_idx += 1;
        if usize::from(self.cdda_sample_idx) >= CDDA_STEREO_SAMPLES_PER_SECTOR {
            self.cdda_sample_idx = 0;
            self.cdda_current_fad = self.cdda_current_fad.wrapping_add(1);
            if self.cdda_current_fad >= self.cdda_end_fad {
                self.cdda_playing = false;
                self.refresh_sec_num();
            }
        }
        sample
    }

    // ---- G1-ATA Register Access (`0x005F_7000..=0x005F_70FF`) ----

    pub fn ata_read_u16(&mut self, offset: u32) -> u16 {
        match offset & 0xFF {
            ata_reg::DATA => self.pio_read_u16(),
            ata_reg::ALT_STATUS_DEV_CTRL => u16::from(self.status),
            ata_reg::ERROR_FEATURES => u16::from(self.error),
            ata_reg::INT_REASON_SEC_CNT => u16::from(self.int_reason),
            ata_reg::SEC_NUM => {
                self.refresh_sec_num();
                u16::from(self.sec_num)
            }
            ata_reg::BYTE_CNT_LO => self.byte_count & 0xFF,
            ata_reg::BYTE_CNT_HI => self.byte_count >> 8,
            ata_reg::DRIVE_SEL => u16::from(self.drive_sel),
            ata_reg::STATUS_CMD => {
                // Reading STATUS acknowledges the G1 GD-ROM external IRQ.
                self.irq_pending = false;
                u16::from(self.status)
            }
            _ => 0,
        }
    }

    pub fn ata_write_u16(&mut self, offset: u32, val: u16) {
        let b = (val & 0xFF) as u8;
        match offset & 0xFF {
            ata_reg::ALT_STATUS_DEV_CTRL => {
                self.dev_ctrl = b;
                if (b & 0x04) != 0 {
                    // SRST soft reset
                    self.phase = GdromPhase::Idle;
                    self.status = ata_status::DRDY | ata_status::DSC;
                    self.data_buf.clear();
                    self.data_pos = 0;
                }
            }
            ata_reg::DATA => self.pio_write_u16(val),
            ata_reg::ERROR_FEATURES => self.features = b,
            ata_reg::INT_REASON_SEC_CNT => self.int_reason = b,
            ata_reg::SEC_NUM => self.sec_num = b,
            ata_reg::BYTE_CNT_LO => self.byte_count = (self.byte_count & 0xFF00) | u16::from(b),
            ata_reg::BYTE_CNT_HI => {
                self.byte_count = (self.byte_count & 0x00FF) | (u16::from(b) << 8)
            }
            ata_reg::DRIVE_SEL => self.drive_sel = b,
            ata_reg::STATUS_CMD => self.execute_ata_command(b),
            _ => {}
        }
    }

    fn execute_ata_command(&mut self, cmd_byte: u8) {
        self.error = 0;
        match cmd_byte {
            0x08 => {
                // DEVICE_RESET
                self.phase = GdromPhase::Idle;
                self.status = ata_status::DRDY | ata_status::DSC;
                self.int_reason = 0x01;
                self.data_buf.clear();
                self.data_pos = 0;
                self.refresh_sec_num();
            }
            0xA0 => {
                // PACKET: prepare to receive 12-byte SPI command packet via 6 × u16 writes to DATA.
                self.phase = GdromPhase::AwaitPacket;
                self.packet_pos = 0;
                self.packet_buf = [0u8; 12];
                self.status = ata_status::DRDY | ata_status::DSC | ata_status::DRQ;
                self.int_reason = 0x01; // CoD=1, IO=0 (host -> drive command)
            }
            0xEF => {
                // SET_FEATURES (DMA / PIO transfer mode)
                self.phase = GdromPhase::Idle;
                self.status = ata_status::DRDY | ata_status::DSC;
                self.int_reason = 0x03;
                self.raise_irq();
            }
            0xA1 => {
                // IDENTIFY_PACKET_DEVICE: 512-byte clean-room GD-ROM identify block
                let mut id = vec![0u8; 512];
                id[0] = 0x85;
                id[1] = 0x80;
                let model = b"WASMULATOR GD-ROM DRIVE                 ";
                id[54..54 + model.len()].copy_from_slice(model);
                self.begin_pio_read(id);
            }
            _ => {
                self.phase = GdromPhase::Idle;
                self.status = ata_status::DRDY | ata_status::DSC;
                self.int_reason = 0x03;
                self.raise_irq();
            }
        }
    }

    fn pio_write_u16(&mut self, val: u16) {
        match self.phase {
            GdromPhase::AwaitPacket => {
                let bytes = val.to_le_bytes();
                if self.packet_pos + 2 <= 12 {
                    self.packet_buf[self.packet_pos] = bytes[0];
                    self.packet_buf[self.packet_pos + 1] = bytes[1];
                    self.packet_pos += 2;
                }
                if self.packet_pos >= 12 {
                    let pkt = self.packet_buf;
                    self.execute_spi_packet(&pkt);
                }
            }
            GdromPhase::PioDataWrite => {
                let bytes = val.to_le_bytes();
                if self.data_pos + 2 <= self.data_buf.len() {
                    self.data_buf[self.data_pos] = bytes[0];
                    self.data_buf[self.data_pos + 1] = bytes[1];
                    self.data_pos += 2;
                }
                if self.data_pos >= self.data_buf.len() {
                    self.finish_command();
                }
            }
            _ => {}
        }
    }

    fn pio_read_u16(&mut self) -> u16 {
        if self.phase != GdromPhase::PioDataRead || self.data_pos >= self.data_buf.len() {
            return 0;
        }
        let lo = self.data_buf[self.data_pos];
        let hi = self.data_buf.get(self.data_pos + 1).copied().unwrap_or(0);
        self.data_pos += 2;
        if self.data_pos >= self.data_buf.len() {
            self.finish_command();
        }
        u16::from_le_bytes([lo, hi])
    }

    fn execute_spi_packet(&mut self, pkt: &[u8; 12]) {
        let dma_mode = (self.features & 1) != 0;
        match pkt[0] {
            spi::TEST_UNIT_READY | spi::REQ_SECURITY | spi::INIT_GDROM => {
                self.finish_command();
            }
            spi::REQ_STAT => {
                let req_len = usize::from(pkt[4]).max(10);
                let mut buf = vec![0u8; req_len];
                self.refresh_sec_num();
                buf[0] = self.sec_num & 0x0F;
                buf[1] = self.sec_num & 0xF0;
                buf[2] = 0x41;
                buf[3] = 1; // track 1
                let fad = self.cdda_current_fad;
                buf[5] = ((fad >> 16) & 0xFF) as u8;
                buf[6] = ((fad >> 8) & 0xFF) as u8;
                buf[7] = (fad & 0xFF) as u8;
                self.begin_pio_read(buf);
            }
            spi::REQ_MODE => {
                let req_len = usize::from(pkt[4]).max(10);
                let mut buf = vec![0u8; req_len];
                if req_len >= 10 {
                    buf[8..10].copy_from_slice(&self.sector_size.to_be_bytes());
                }
                self.begin_pio_read(buf);
            }
            spi::SET_MODE => {
                let len = usize::from(pkt[4]).max(10);
                self.data_buf = vec![0u8; len];
                self.data_pos = 0;
                self.phase = GdromPhase::PioDataWrite;
                self.byte_count = len as u16;
                self.status = ata_status::DRDY | ata_status::DSC | ata_status::DRQ;
                self.int_reason = 0x00;
            }
            spi::REQ_ERROR => {
                let req_len = usize::from(pkt[4]).max(10);
                let mut buf = vec![0u8; req_len];
                if req_len >= 10 {
                    buf[0] = 0xF0;
                    buf[2] = self.sense_key;
                    buf[8] = self.sense_asc;
                }
                self.sense_key = 0;
                self.sense_asc = 0;
                self.begin_pio_read(buf);
            }
            spi::GET_TOC => {
                let high_density = (pkt[1] & 1) != 0;
                let max_len = usize::from(u16::from_be_bytes([pkt[3], pkt[4]])).min(408);
                let toc = self.build_toc_bytes(high_density);
                let len = if max_len == 0 { 408 } else { max_len };
                self.begin_pio_read(toc[..len].to_vec());
            }
            spi::GET_SESSION => {
                let buf = self.build_session_bytes(pkt[2]);
                let max_len = usize::from(pkt[4]).clamp(1, 6);
                self.begin_pio_read(buf[..max_len].to_vec());
            }
            spi::CD_PLAY => {
                let param_type = pkt[1] & 7;
                if param_type == 1 {
                    let start_fad = (u32::from(pkt[2]) << 16)
                        | (u32::from(pkt[3]) << 8)
                        | u32::from(pkt[4]);
                    let end_fad = (u32::from(pkt[8]) << 16)
                        | (u32::from(pkt[9]) << 8)
                        | u32::from(pkt[10]);
                    self.start_cdda(start_fad, end_fad, pkt[6] & 0x0F);
                } else if param_type == 7 {
                    self.cdda_paused = false;
                    self.refresh_sec_num();
                }
                self.finish_command();
            }
            spi::CD_SEEK => {
                let param_type = pkt[1] & 7;
                if param_type == 1 {
                    self.cdda_current_fad = (u32::from(pkt[2]) << 16)
                        | (u32::from(pkt[3]) << 8)
                        | u32::from(pkt[4]);
                    self.cdda_paused = true;
                } else if param_type == 3 {
                    self.cdda_paused = true;
                } else if param_type == 4 {
                    self.stop_cdda();
                }
                self.refresh_sec_num();
                self.finish_command();
            }
            spi::CD_SCAN => {
                self.finish_command();
            }
            spi::CD_READ => {
                let raw_2352 = (pkt[1] & 0x0E) == 0x0E || self.sector_size == RAW_SECTOR_SIZE as u16;
                let start_fad =
                    (u32::from(pkt[2]) << 16) | (u32::from(pkt[3]) << 8) | u32::from(pkt[4]);
                let count =
                    (u32::from(pkt[8]) << 16) | (u32::from(pkt[9]) << 8) | u32::from(pkt[10]);
                let data = self.read_sectors_fad(start_fad, count.max(1), raw_2352);
                if dma_mode {
                    self.data_buf = data;
                    self.data_pos = 0;
                    self.phase = GdromPhase::DmaDataRead;
                    self.status = ata_status::DRDY | ata_status::DSC | ata_status::DRQ;
                    self.int_reason = 0x02;
                } else {
                    self.begin_pio_read(data);
                }
            }
            spi::GET_SCD => {
                let req_len = usize::from(u16::from_be_bytes([pkt[3], pkt[4]])).clamp(4, 100);
                let mut buf = vec![0u8; req_len];
                if req_len >= 14 {
                    buf[1] = if self.cdda_playing && !self.cdda_paused {
                        0x11 // audio play in progress
                    } else if self.cdda_paused {
                        0x12 // paused
                    } else {
                        0x15 // no status
                    };
                    buf[3] = 14;
                    let fad = self.cdda_current_fad;
                    buf[4] = 0x01;
                    buf[5] = 1;
                    buf[6] = 1;
                    buf[8] = ((fad >> 16) & 0xFF) as u8;
                    buf[9] = ((fad >> 8) & 0xFF) as u8;
                    buf[10] = (fad & 0xFF) as u8;
                }
                self.begin_pio_read(buf);
            }
            _ => {
                self.finish_command();
            }
        }
    }

    fn begin_pio_read(&mut self, buf: Vec<u8>) {
        self.byte_count = buf.len().min(u16::MAX as usize) as u16;
        self.data_buf = buf;
        self.data_pos = 0;
        self.phase = GdromPhase::PioDataRead;
        self.status = ata_status::DRDY | ata_status::DSC | ata_status::DRQ;
        self.int_reason = 0x02; // CoD=0, IO=1 (drive -> host data)
        self.raise_irq();
    }

    fn finish_command(&mut self) {
        self.phase = GdromPhase::Idle;
        self.status = ata_status::DRDY | ata_status::DSC;
        self.int_reason = 0x03; // CoD=1, IO=1 (command complete)
        self.byte_count = 0;
        self.raise_irq();
    }

    #[inline]
    fn raise_irq(&mut self) {
        if (self.dev_ctrl & 0x02) == 0 {
            self.irq_pending = true;
        }
    }

    // ---- G1 DMA Register Access (`0x005F_7400..=0x005F_74FF`) ----

    pub fn g1_read_u32(&self, offset: u32) -> u32 {
        match offset & 0xFF {
            g1_reg::SB_GDSTAR => self.gdstar,
            g1_reg::SB_GDLEN => self.gdlen,
            g1_reg::SB_GDDIR => self.gddir,
            g1_reg::SB_GDEN => self.gden,
            g1_reg::SB_GDST => self.gdst,
            g1_reg::SB_G1SYSM => self.g1sysm,
            g1_reg::SB_GDAPRO => self.gdapro,
            g1_reg::SB_GDSTARD => self.gdstar.wrapping_add(self.gdlend),
            g1_reg::SB_GDLEND => self.gdlend,
            _ => 0,
        }
    }

    /// Writes a 32-bit G1 DMA register. Returns `true` if G1 DMA should execute immediately.
    pub fn g1_write_u32(&mut self, offset: u32, val: u32) -> bool {
        match offset & 0xFF {
            g1_reg::SB_GDSTAR => {
                self.gdstar = val & 0x1FFF_FFE0;
                false
            }
            g1_reg::SB_GDLEN => {
                self.gdlen = val & 0x01FF_FFFF;
                false
            }
            g1_reg::SB_GDDIR => {
                self.gddir = val & 1;
                false
            }
            g1_reg::SB_GDEN => {
                self.gden = val & 1;
                false
            }
            g1_reg::SB_GDST => {
                if (val & 1) != 0 && (self.gden & 1) != 0 {
                    self.gdst = 1;
                    true
                } else {
                    self.gdst = 0;
                    false
                }
            }
            g1_reg::SB_GDAPRO => {
                self.gdapro = val;
                false
            }
            _ => false,
        }
    }

    /// Executes a pending G1 GD-ROM DMA transfer into SH-4 Main RAM (`16 MiB`).
    pub fn execute_g1_dma<F>(&mut self, main_ram: &mut [u8], mut mark_ram_dirty: F) -> bool
    where
        F: FnMut(usize, usize),
    {
        if (self.gden & 1) == 0 || (self.gdst & 1) == 0 {
            return false;
        }
        let ram_len = main_ram.len();
        if ram_len == 0 {
            self.gdst = 0;
            return false;
        }
        let ram_mask = ram_len - 1;
        let avail = self.data_buf.len().saturating_sub(self.data_pos);
        let req = if self.gdlen == 0 {
            avail
        } else {
            (self.gdlen as usize).min(avail)
        };

        let dst_start = (self.gdstar as usize) & ram_mask;
        for i in 0..req {
            let a = dst_start.wrapping_add(i) & ram_mask;
            main_ram[a] = self.data_buf[self.data_pos + i];
        }
        self.data_pos += req;
        self.gdlend = req as u32;
        if req > 0 {
            mark_ram_dirty(dst_start, req);
        }
        if self.data_pos >= self.data_buf.len() {
            self.finish_command();
        }
        self.gdst = 0;
        true
    }

    pub fn save_snapshot(&self) -> GdromSnapshot {
        GdromSnapshot {
            tray: self.tray.save_snapshot(),
            phase: self.phase,
            status: self.status,
            error: self.error,
            features: self.features,
            int_reason: self.int_reason,
            sec_num: self.sec_num,
            byte_count: self.byte_count,
            drive_sel: self.drive_sel,
            dev_ctrl: self.dev_ctrl,
            irq_pending: self.irq_pending,
            packet_buf: self.packet_buf,
            packet_pos: self.packet_pos,
            data_buf: self.data_buf.clone(),
            data_pos: self.data_pos,
            sector_size: self.sector_size,
            sense_key: self.sense_key,
            sense_asc: self.sense_asc,
            gdstar: self.gdstar,
            gdlen: self.gdlen,
            gddir: self.gddir,
            gden: self.gden,
            gdst: self.gdst,
            gdlend: self.gdlend,
            g1sysm: self.g1sysm,
            gdapro: self.gdapro,
            cdda_playing: self.cdda_playing,
            cdda_paused: self.cdda_paused,
            cdda_current_fad: self.cdda_current_fad,
            cdda_end_fad: self.cdda_end_fad,
            cdda_repeat: self.cdda_repeat,
            cdda_sample_idx: self.cdda_sample_idx,
            sectors_read: self.sectors_read,
        }
    }

    pub fn restore_snapshot(&mut self, snap: GdromSnapshot) {
        let _ = self.tray.restore_snapshot(&snap.tray);
        self.phase = snap.phase;
        self.status = snap.status;
        self.error = snap.error;
        self.features = snap.features;
        self.int_reason = snap.int_reason;
        self.sec_num = snap.sec_num;
        self.byte_count = snap.byte_count;
        self.drive_sel = snap.drive_sel;
        self.dev_ctrl = snap.dev_ctrl;
        self.irq_pending = snap.irq_pending;
        self.packet_buf = snap.packet_buf;
        self.packet_pos = snap.packet_pos;
        self.data_buf = snap.data_buf;
        self.data_pos = snap.data_pos;
        self.sector_size = snap.sector_size;
        self.sense_key = snap.sense_key;
        self.sense_asc = snap.sense_asc;
        self.gdstar = snap.gdstar;
        self.gdlen = snap.gdlen;
        self.gddir = snap.gddir;
        self.gden = snap.gden;
        self.gdst = snap.gdst;
        self.gdlend = snap.gdlend;
        self.g1sysm = snap.g1sysm;
        self.gdapro = snap.gdapro;
        self.cdda_playing = snap.cdda_playing;
        self.cdda_paused = snap.cdda_paused;
        self.cdda_current_fad = snap.cdda_current_fad;
        self.cdda_end_fad = snap.cdda_end_fad;
        self.cdda_repeat = snap.cdda_repeat;
        self.cdda_sample_idx = snap.cdda_sample_idx;
        self.cdda_cached_fad = u32::MAX;
        self.sectors_read = snap.sectors_read;
    }
}
