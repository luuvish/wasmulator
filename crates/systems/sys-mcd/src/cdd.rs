// SPDX-License-Identifier: MIT
//! Clean-room Sega Mega-CD CD Drive (CDD) Serial Controller, Red Book CD-DA Audio Streamer,
//! Hardware Fader (`$FF8034`), and Subcode Ring Buffer (`$FF8068..=$FF806A` / `$FF8100..=$FF817F`)
//! reusing Phase 8 `wasmulator-cdrom-drive` (`.cue`/`.bin`/`.chd`/`.iso`/`.m3u` + hot-swap).

use serde::{Deserialize, Serialize};
use wasmulator_cdrom_drive::{
    bcd_to_u8, decode_cdda_sector_stereo, u8_to_bcd, CdImage, DiscTray, LidState, Msf, TrackMode,
    TraySnapshot, CDDA_STEREO_SAMPLES_PER_SECTOR, RAW_SECTOR_SIZE, SUBCHANNEL_SIZE,
};

use crate::cdc::McdCdc;
use crate::profile::{MCD_CDD_SECTOR_HZ, MCD_SUB_M68K_CLOCK_HZ};

/// CDD drive state nibbles (`RS0`).
pub mod cdd_status {
    pub const STOPPED: u8 = 0x0;
    pub const PLAYING: u8 = 0x1;
    pub const SEEKING: u8 = 0x2;
    pub const SCANNING: u8 = 0x3;
    pub const PAUSED: u8 = 0x4;
    pub const TRAY_OPEN: u8 = 0x5;
    pub const READING_TOC: u8 = 0x9;
    pub const NO_DISC: u8 = 0xB;
}

/// CDD serial command nibbles (`TC0`).
pub mod cdd_cmd {
    pub const NOP: u8 = 0x0;
    pub const STOP: u8 = 0x1;
    pub const REQUEST: u8 = 0x2;
    pub const PLAY: u8 = 0x3;
    pub const SEEK: u8 = 0x4;
    pub const PAUSE: u8 = 0x6;
    pub const RESUME: u8 = 0x7;
    pub const FAST_FORWARD: u8 = 0x8;
    pub const FAST_REVERSE: u8 = 0x9;
    pub const TRACK_SKIP: u8 = 0xA;
    pub const CLOSE_TRAY: u8 = 0xC;
    pub const OPEN_TRAY: u8 = 0xD;
}

/// CDD `REQUEST` subcommand codes (`TC3`).
pub mod cdd_req {
    pub const ABS_TIME: u8 = 0x0;
    pub const REL_TIME: u8 = 0x1;
    pub const TRACK_NUM: u8 = 0x2;
    pub const DISC_LENGTH: u8 = 0x3;
    pub const FIRST_LAST_TRACK: u8 = 0x4;
    pub const TRACK_START: u8 = 0x5;
    pub const ERROR_INFO: u8 = 0x6;
}

/// Maximum hardware CD-DA fader volume (`0x0400` = `1024` = `0 dB` unity gain).
pub const CDD_FADER_MAX_VOLUME: u16 = 0x0400;

/// Subcode buffer size (`64` × 16-bit words = `128` bytes at `$FF8100..=$FF817F`).
pub const MCD_SUBCODE_WORDS: usize = 64;

/// Stereo FIFO ring buffer capacity for Red Book CD-DA (`2048` stereo frames, power of two).
pub const CDDA_RING_FRAMES: usize = 2048;
const CDDA_RING_MASK: usize = CDDA_RING_FRAMES - 1;

/// Result of advancing the CDD by `sub_cycles` (`12.5 MHz`).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct CddTickEvents {
    /// Assert Sub 68k `INT4` (`CDD` 75 Hz communication IRQ).
    pub irq_cdd: bool,
    /// Assert Sub 68k `INT5` (`CDC` sector decode IRQ).
    pub irq_cdc: bool,
    /// Assert Sub 68k `INT6` (`SUBCODE` buffer IRQ).
    pub irq_subcode: bool,
}

/// Deterministic guest-only SaveState snapshot of [`McdCdd`] (excludes disc bytes).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct McdCddSaveState {
    pub tray: TraySnapshot,
    pub status: u8,
    pub report_mode: u8,
    pub requested_track: u8,
    pub current_lba: u32,
    pub end_lba: Option<u32>,
    pub repeat_track: bool,
    pub hock: bool,
    pub drs: bool,
    pub dts: bool,
    pub rs: [u8; 10],
    pub tc: [u8; 10],
    pub fader_reg: u16,
    pub fader_volume: u16,
    pub fader_target: u16,
    pub fader_step: u16,
    pub sector_cycle_accum: u64,
    pub cdda_samples: Vec<i16>,
    pub cdda_pos: usize,
    pub cdda_current: (i16, i16),
    pub subcode_buf: Vec<u16>,
    pub subcode_addr: u16,
    pub subcode_irq_enabled: bool,
    pub sector_ticks: u64,
}

/// Clean-room Sega Mega-CD CD Drive (CDD) + Red Book CD-DA + Hardware Fader.
pub struct McdCdd {
    pub tray: DiscTray,
    /// Drive state nibble (`cdd_status::*`).
    pub status: u8,
    /// Active status reporting mode (`cdd_req::*`).
    pub report_mode: u8,
    /// Track number queried by `cdd_req::TRACK_START`.
    pub requested_track: u8,
    /// Current optical head LBA.
    pub current_lba: u32,
    /// Optional end LBA for `MSCPLAY1` / `ROMREADN` bounded runs.
    pub end_lba: Option<u32>,
    /// Repeat current track when reaching track end (`MSCPLAYR`).
    pub repeat_track: bool,

    /// Gate Array `$FF8036` (`CDD_CONTROL`): `HOCK` (bit 2), `DRS` (bit 1), `DTS` (bit 0).
    pub hock: bool,
    pub drs: bool,
    pub dts: bool,
    /// 10-nibble receive status (`$FF8038..=$FF8041`).
    pub rs: [u8; 10],
    /// 10-nibble transmit command (`$FF8042..=$FF804B`).
    pub tc: [u8; 10],

    /// Hardware CD-DA fader (`$FF8034`): target volume `0..=1024`, live ramped volume `0..=1024`.
    pub fader_reg: u16,
    pub fader_volume: u16,
    pub fader_target: u16,
    pub fader_step: u16,

    /// Exact rational `75 Hz` accumulator (`accum += sub_cycles * 75`, step on `>= 12_500_000`).
    pub sector_cycle_accum: u64,

    /// Stereo FIFO ring buffer of decoded Red Book CD-DA `i16` frames (`2048 × 2`).
    pub cdda_ring: Vec<i16>,
    /// Next stereo frame index to read from `cdda_ring` (`0..CDDA_RING_FRAMES`).
    pub cdda_ring_read: usize,
    /// Next stereo frame index to write into `cdda_ring` (`0..CDDA_RING_FRAMES`).
    pub cdda_ring_write: usize,
    /// Number of unread stereo frames currently buffered in `cdda_ring` (`0..=CDDA_RING_FRAMES`).
    pub cdda_ring_len: usize,
    /// Most recently latched post-fader CD-DA stereo sample `(L, R)`.
    pub cdda_current: (i16, i16),

    /// Subcode ring buffer (`64` words at `$FF8100..=$FF817F`) & address pointer (`$FF8068`).
    pub subcode_buf: [u16; MCD_SUBCODE_WORDS],
    pub subcode_addr: u16,
    pub subcode_irq_enabled: bool,

    /// Total 75 Hz CDD sector ticks processed (telemetry).
    pub sector_ticks: u64,
}

impl Default for McdCdd {
    fn default() -> Self {
        Self::new()
    }
}

impl McdCdd {
    pub fn new() -> Self {
        let mut cdd = Self {
            tray: DiscTray::new(),
            status: cdd_status::NO_DISC,
            report_mode: cdd_req::ABS_TIME,
            requested_track: 1,
            current_lba: 0,
            end_lba: None,
            repeat_track: false,
            hock: false,
            drs: false,
            dts: false,
            rs: [0; 10],
            tc: [0; 10],
            fader_reg: CDD_FADER_MAX_VOLUME << 4,
            fader_volume: CDD_FADER_MAX_VOLUME,
            fader_target: CDD_FADER_MAX_VOLUME,
            fader_step: 64,
            sector_cycle_accum: 0,
            cdda_ring: vec![0i16; CDDA_RING_FRAMES * 2],
            cdda_ring_read: 0,
            cdda_ring_write: 0,
            cdda_ring_len: 0,
            cdda_current: (0, 0),
            subcode_buf: [0; MCD_SUBCODE_WORDS],
            subcode_addr: 0,
            subcode_irq_enabled: false,
            sector_ticks: 0,
        };
        cdd.refresh_status_nibbles();
        cdd
    }

    pub fn reset(&mut self) {
        self.status = if self.tray.has_disc() {
            cdd_status::STOPPED
        } else if self.tray.is_lid_open() {
            cdd_status::TRAY_OPEN
        } else {
            cdd_status::NO_DISC
        };
        self.report_mode = cdd_req::ABS_TIME;
        self.requested_track = 1;
        self.current_lba = 0;
        self.end_lba = None;
        self.repeat_track = false;
        self.hock = false;
        self.drs = false;
        self.dts = false;
        self.tc = [0; 10];
        self.fader_reg = CDD_FADER_MAX_VOLUME << 4;
        self.fader_volume = CDD_FADER_MAX_VOLUME;
        self.fader_target = CDD_FADER_MAX_VOLUME;
        self.fader_step = 64;
        self.sector_cycle_accum = 0;
        self.clear_cdda_ring();
        self.subcode_buf.fill(0);
        self.subcode_addr = 0;
        self.subcode_irq_enabled = false;
        self.sector_ticks = 0;
        self.refresh_status_nibbles();
    }

    /// Mounts a fresh disc (replacing the tray's disc pool) and marks it ready.
    pub fn mount_disc(&mut self, disc: Box<dyn CdImage>) {
        self.tray = DiscTray::with_disc(disc);
        self.status = cdd_status::STOPPED;
        self.current_lba = 0;
        self.end_lba = None;
        self.refresh_status_nibbles();
    }

    /// Clears the CD-DA stereo FIFO ring and resets the latched output to silence.
    #[inline]
    pub fn clear_cdda_ring(&mut self) {
        if self.cdda_ring.len() != CDDA_RING_FRAMES * 2 {
            self.cdda_ring.resize(CDDA_RING_FRAMES * 2, 0);
        }
        self.cdda_ring.fill(0);
        self.cdda_ring_read = 0;
        self.cdda_ring_write = 0;
        self.cdda_ring_len = 0;
        self.cdda_current = (0, 0);
    }

    fn push_cdda_sector(&mut self, stereo: &[(i16, i16); CDDA_STEREO_SAMPLES_PER_SECTOR]) {
        if self.cdda_ring.len() != CDDA_RING_FRAMES * 2 {
            self.cdda_ring.resize(CDDA_RING_FRAMES * 2, 0);
        }
        for &(l, r) in stereo {
            if self.cdda_ring_len == CDDA_RING_FRAMES {
                self.cdda_ring_read = (self.cdda_ring_read + 1) & CDDA_RING_MASK;
            } else {
                self.cdda_ring_len += 1;
            }
            let w = self.cdda_ring_write * 2;
            self.cdda_ring[w] = l;
            self.cdda_ring[w + 1] = r;
            self.cdda_ring_write = (self.cdda_ring_write + 1) & CDDA_RING_MASK;
        }
    }

    /// Hot-swaps a new disc without resetting CPU/RAM.
    pub fn hot_swap_disc(&mut self, disc: Box<dyn CdImage>) {
        let _ = self.tray.mount_hot_swap(disc);
        self.status = cdd_status::STOPPED;
        self.current_lba = 0;
        self.end_lba = None;
        self.clear_cdda_ring();
        self.refresh_status_nibbles();
    }

    /// Ejects the current disc cleanly.
    pub fn eject(&mut self) {
        self.tray.eject();
        self.status = cdd_status::NO_DISC;
        self.clear_cdda_ring();
        self.refresh_status_nibbles();
    }

    // ---- Register Access (`$FF8034..=$FF804B`, `$FF8068..=$FF806A`) ----

    /// Reads `$FF8034` (`CDD_FADER`). `EFDT` (bit 15) is `0` once the brief serial DAC transfer
    /// completes (never held `1` across multi-tick HLE ramps or after direct register writes).
    #[inline]
    pub const fn read_fader16(&self) -> u16 {
        let clamped = if self.fader_volume > CDD_FADER_MAX_VOLUME {
            CDD_FADER_MAX_VOLUME
        } else {
            self.fader_volume
        };
        clamped << 4
    }

    /// Writes `$FF8034` (`CDD_FADER`): bits `14..4` set volume `0..=1024`, snapping immediately
    /// and leaving `EFDT = 0` so BYO BIOS polling loops complete immediately.
    #[inline]
    pub fn write_fader16(&mut self, val: u16) {
        self.fader_reg = val;
        let clamped = ((val >> 4) & 0x07FF).min(CDD_FADER_MAX_VOLUME);
        self.fader_target = clamped;
        self.fader_volume = clamped;
    }

    /// Immediately snaps fader volume (`_CDBIOS` `FDRSET`) or sets fade target + step (`FDRCHG`).
    #[inline]
    pub fn set_fader_immediate(&mut self, target: u16) {
        let clamped = target.min(CDD_FADER_MAX_VOLUME);
        self.fader_target = clamped;
        self.fader_volume = clamped;
        self.fader_reg = clamped << 4;
    }

    #[inline]
    pub fn start_fade(&mut self, target: u16, step_per_tick: u16) {
        let clamped = target.min(CDD_FADER_MAX_VOLUME);
        self.fader_target = clamped;
        self.fader_step = step_per_tick.max(1);
        self.fader_reg = clamped << 4;
    }

    /// Returns `true` when the optical head is positioned on a CD-ROM data track (`D/M = 1`)
    /// rather than a Red Book CD-DA audio track (`D/M = 0`).
    #[inline]
    pub fn is_data_mode(&self) -> bool {
        if self.tray.lid_state() == LidState::Open || !self.tray.has_disc() {
            return false;
        }
        self.tray
            .active_disc()
            .ok()
            .and_then(|d| d.track_at_lba(self.current_lba))
            .is_some_and(|t| !matches!(t.mode, TrackMode::Audio))
    }

    /// Reads `$FF8036` (`CDD_CONTROL`): bit 8 = `D/M` (1=Data, 0=Audio), bit 2 = `HOCK`,
    /// bit 1 = `DRS`, bit 0 = `DTS`.
    #[inline]
    pub fn read_control16(&self) -> u16 {
        (if self.is_data_mode() { 0x0100 } else { 0 })
            | (if self.hock { 0x0004 } else { 0 })
            | (if self.drs { 0x0002 } else { 0 })
            | (if self.dts { 0x0001 } else { 0 })
    }

    /// Writes `$FF8036` (`CDD_CONTROL`).
    #[inline]
    pub fn write_control16(&mut self, val: u16) {
        self.hock = (val & 0x0004) != 0;
        if (val & 0x0001) != 0 {
            self.dts = true;
        }
    }

    /// Reads one 16-bit pair of `RS` status nibbles (`idx = 0..5` -> `$FF8038..=$FF8040`).
    #[inline]
    pub const fn read_rs16(&self, pair_idx: usize) -> u16 {
        let i = (pair_idx % 5) * 2;
        ((self.rs[i] as u16) << 8) | (self.rs[i + 1] as u16)
    }

    /// Reads one 16-bit pair of `TC` command nibbles (`idx = 0..5` -> `$FF8042..=$FF804A`).
    #[inline]
    pub const fn read_tc16(&self, pair_idx: usize) -> u16 {
        let i = (pair_idx % 5) * 2;
        ((self.tc[i] as u16) << 8) | (self.tc[i + 1] as u16)
    }

    /// Writes one byte into `TC[0..10]` (`$FF8042..=$FF804B`). Writing `TC9` (`idx == 9`) latches
    /// `DTS = true` so the command executes cleanly on the next 75 Hz CDD service cycle.
    #[inline]
    pub fn write_tc_byte(&mut self, idx: usize, val: u8) {
        if idx < 10 {
            self.tc[idx] = val & 0x0F;
            if idx == 9 {
                self.dts = true;
            }
        }
    }

    /// Reads `$FF8068` (`SUBCODE_ADDR`).
    #[inline]
    pub const fn read_subcode_addr16(&self) -> u16 {
        self.subcode_addr & 0x007E
    }

    /// Writes `$FF806A` (`SUBCODE_CTRL` — bit 7 enables `INT6` subcode IRQ).
    #[inline]
    pub fn write_subcode_ctrl16(&mut self, val: u16) {
        self.subcode_irq_enabled = (val & 0x0080) != 0;
    }

    #[inline]
    pub const fn read_subcode_word(&self, idx: usize) -> u16 {
        self.subcode_buf[idx & (MCD_SUBCODE_WORDS - 1)]
    }

    // ---- Direct HLE Control Helpers (`_CDBIOS`) ----

    /// Starts reading data sectors at `start_lba` (optionally bounded to `count` sectors).
    pub fn hle_start_data_read(&mut self, start_lba: u32, count: Option<u32>) -> bool {
        if !self.tray.has_disc() {
            return false;
        }
        self.current_lba = start_lba;
        self.end_lba = count.map(|c| start_lba.saturating_add(c));
        self.repeat_track = false;
        self.status = cdd_status::PLAYING;
        self.report_mode = cdd_req::ABS_TIME;
        self.refresh_status_nibbles();
        true
    }

    /// Starts playing Red Book CD-DA track `track_num` (1-based) from its `INDEX 01` LBA.
    pub fn hle_play_audio_track(&mut self, track_num: u8, repeat: bool) -> bool {
        let Ok(disc) = self.tray.active_disc() else {
            return false;
        };
        let Some(track) = disc.toc().track(track_num) else {
            return false;
        };
        self.current_lba = track.index1_lba;
        self.end_lba = Some(track.end_lba);
        self.repeat_track = repeat;
        self.status = cdd_status::PLAYING;
        self.report_mode = cdd_req::ABS_TIME;
        self.clear_cdda_ring();
        self.refresh_status_nibbles();
        true
    }

    /// Seeks to `lba` and pauses cleanly.
    pub fn hle_seek_lba(&mut self, lba: u32) -> bool {
        if !self.tray.has_disc() {
            return false;
        }
        self.current_lba = lba;
        self.end_lba = None;
        self.status = cdd_status::PAUSED;
        self.refresh_status_nibbles();
        true
    }

    /// Stops playback / data read.
    pub fn hle_stop(&mut self) {
        self.status = if self.tray.has_disc() {
            cdd_status::STOPPED
        } else {
            cdd_status::NO_DISC
        };
        self.end_lba = None;
        self.repeat_track = false;
        self.clear_cdda_ring();
        self.refresh_status_nibbles();
    }

    // ---- 75 Hz Sector Cadence & Serial Protocol Execution ----

    /// Advances the CDD by `sub_cycles` (`12.5 MHz`), servicing 75 Hz commands, data sector
    /// delivery into `cdc`, Red Book CD-DA decoding, hardware fader ramping, and subcode updates.
    pub fn tick(&mut self, sub_cycles: u32, cdc: &mut McdCdc) -> CddTickEvents {
        let mut events = CddTickEvents::default();
        self.sector_cycle_accum = self
            .sector_cycle_accum
            .saturating_add(u64::from(sub_cycles) * u64::from(MCD_CDD_SECTOR_HZ));

        let threshold = u64::from(MCD_SUB_M68K_CLOCK_HZ);
        while self.sector_cycle_accum >= threshold {
            self.sector_cycle_accum -= threshold;
            self.sector_ticks = self.sector_ticks.wrapping_add(1);

            // 1. Ramp hardware CD-DA fader volume smoothly toward `fader_target`.
            if self.fader_volume < self.fader_target {
                self.fader_volume = self
                    .fader_volume
                    .saturating_add(self.fader_step.max(1))
                    .min(self.fader_target);
            } else if self.fader_volume > self.fader_target {
                self.fader_volume = self
                    .fader_volume
                    .saturating_sub(self.fader_step.max(1))
                    .max(self.fader_target);
            }

            // 2. Process any pending 10-nibble TC serial command.
            if self.dts {
                self.dts = false;
                self.process_command();
            }

            // 3. Service active playback / sector streaming at 75 Hz.
            if self.status == cdd_status::PLAYING && self.tray.has_disc() {
                let total_sectors = self.tray.active_disc().map_or(0, CdImage::total_sectors);
                let lba = self.current_lba;

                if let Some(end) = self.end_lba {
                    if lba >= end {
                        if self.repeat_track {
                            if let Ok(disc) = self.tray.active_disc() {
                                if let Some(tr) = disc.track_at_lba(lba.saturating_sub(1)) {
                                    self.current_lba = tr.index1_lba;
                                } else {
                                    self.status = cdd_status::PAUSED;
                                }
                            }
                        } else {
                            self.status = cdd_status::PAUSED;
                            self.end_lba = None;
                        }
                    }
                }

                if self.status == cdd_status::PLAYING && self.current_lba < total_sectors {
                    let read_lba = self.current_lba;
                    let is_audio = self
                        .tray
                        .active_disc()
                        .ok()
                        .and_then(|d| d.track_at_lba(read_lba))
                        .is_some_and(|t| matches!(t.mode, TrackMode::Audio));

                    let mut raw = [0u8; RAW_SECTOR_SIZE];
                    if self.tray.read_sector_2352(read_lba, &mut raw).is_ok() {
                        if is_audio {
                            let mut stereo = [(0i16, 0i16); CDDA_STEREO_SAMPLES_PER_SECTOR];
                            decode_cdda_sector_stereo(&raw, &mut stereo);
                            self.push_cdda_sector(&stereo);
                        } else {
                            // Data sector: clear CD-DA audio and feed into Sanyo LC89510 CDC!
                            self.clear_cdda_ring();
                            if cdc.receive_data_sector(&raw) {
                                events.irq_cdc = true;
                            }
                        }

                        // Populate P-W subcode ring buffer (`96` bytes -> `48` words) and always
                        // signal `INT6` (enabled solely by `$FF8033` `IEN6` bit 6 on real HW).
                        let mut sub = [0u8; SUBCHANNEL_SIZE];
                        if self.tray.read_sector_subchannel(read_lba, &mut sub).is_ok() {
                            for w in 0..(SUBCHANNEL_SIZE / 2) {
                                let idx = ((usize::from(self.subcode_addr) >> 1) + w)
                                    & (MCD_SUBCODE_WORDS - 1);
                                self.subcode_buf[idx] =
                                    u16::from_be_bytes([sub[w * 2], sub[w * 2 + 1]]);
                            }
                            self.subcode_addr =
                                ((usize::from(self.subcode_addr) + SUBCHANNEL_SIZE) & 0x7E) as u16;
                            events.irq_subcode = true;
                        }
                    }

                    self.current_lba = self.current_lba.saturating_add(1);
                    if self.current_lba >= total_sectors {
                        self.status = cdd_status::PAUSED;
                    }
                }
            } else {
                self.cdda_current = (0, 0);
            }

            // 4. Refresh 10-nibble status response `RS0..RS9`, clear `DRS` (`0` = status ready),
            //    and assert `INT4` (`CDD`) if `HOCK`.
            self.refresh_status_nibbles();
            self.drs = false;
            if self.hock {
                events.irq_cdd = true;
            }
        }

        events
    }

    /// Consumes one `44,100 Hz` Red Book CD-DA stereo sample from the FIFO ring scaled by the
    /// hardware fader volume, returning normalized `(-1.0..=1.0)` `(left, right)`.
    #[inline]
    pub fn step_cdda_sample_f32(&mut self) -> (f32, f32) {
        if self.status != cdd_status::PLAYING {
            self.cdda_current = (0, 0);
            return (0.0, 0.0);
        }
        if self.cdda_ring_len == 0 {
            // Hold last sample across momentary 1-sample phase alignment (zero pop).
            return self.current_cdda_f32();
        }
        let idx = self.cdda_ring_read * 2;
        self.cdda_ring_read = (self.cdda_ring_read + 1) & CDDA_RING_MASK;
        self.cdda_ring_len -= 1;
        let raw_l = i32::from(self.cdda_ring[idx]);
        let raw_r = i32::from(self.cdda_ring[idx + 1]);
        let vol = i32::from(self.fader_volume.min(CDD_FADER_MAX_VOLUME));
        let att_l = ((raw_l * vol) >> 10) as i16;
        let att_r = ((raw_r * vol) >> 10) as i16;
        self.cdda_current = (att_l, att_r);
        (
            f32::from(att_l) * (1.0 / 32_768.0),
            f32::from(att_r) * (1.0 / 32_768.0),
        )
    }

    /// Returns the most recently emitted post-fader CD-DA stereo sample `(f32, f32)`.
    #[inline]
    pub fn current_cdda_f32(&self) -> (f32, f32) {
        (
            f32::from(self.cdda_current.0) * (1.0 / 32_768.0),
            f32::from(self.cdda_current.1) * (1.0 / 32_768.0),
        )
    }

    fn process_command(&mut self) {
        // Verify 4-bit complement checksum in `TC9`.
        let sum: u8 = self.tc[0..9].iter().copied().sum();
        let expected_chk = (!sum) & 0x0F;
        if self.tc[9] != expected_chk && self.tc[0] != cdd_cmd::NOP {
            // Accept both inverted checksum (~sum & 0xF) and direct sum for permissive homebrew,
            // only rejecting clearly malformed packets if neither matches.
            if self.tc[9] != (sum & 0x0F) {
                return;
            }
        }

        let cmd = self.tc[0] & 0x0F;
        match cmd {
            cdd_cmd::NOP => {}
            cdd_cmd::STOP => {
                self.hle_stop();
            }
            cdd_cmd::REQUEST => {
                self.report_mode = self.tc[3] & 0x0F;
                if self.report_mode == cdd_req::TRACK_START {
                    let bcd = (self.tc[4] << 4) | (self.tc[5] & 0x0F);
                    self.requested_track = bcd_to_u8(bcd).unwrap_or(1).max(1);
                }
            }
            cdd_cmd::PLAY => {
                if self.tray.has_disc() {
                    if let Some(lba) = decode_tc_msf_lba(&self.tc) {
                        self.current_lba = lba;
                    }
                    self.end_lba = None;
                    self.repeat_track = false;
                    self.status = cdd_status::PLAYING;
                    self.report_mode = cdd_req::ABS_TIME;
                }
            }
            cdd_cmd::SEEK => {
                if self.tray.has_disc() {
                    if let Some(lba) = decode_tc_msf_lba(&self.tc) {
                        self.current_lba = lba;
                    }
                    self.status = cdd_status::PAUSED;
                    self.report_mode = cdd_req::ABS_TIME;
                }
            }
            cdd_cmd::PAUSE => {
                if self.tray.has_disc() {
                    self.status = cdd_status::PAUSED;
                }
            }
            cdd_cmd::RESUME => {
                if self.tray.has_disc() {
                    self.status = cdd_status::PLAYING;
                }
            }
            cdd_cmd::FAST_FORWARD => {
                if self.tray.has_disc() {
                    self.current_lba = self.current_lba.saturating_add(75);
                    self.status = cdd_status::SCANNING;
                }
            }
            cdd_cmd::FAST_REVERSE => {
                if self.tray.has_disc() {
                    self.current_lba = self.current_lba.saturating_sub(75);
                    self.status = cdd_status::SCANNING;
                }
            }
            cdd_cmd::TRACK_SKIP => {
                if let Ok(disc) = self.tray.active_disc() {
                    let dir_back = (self.tc[3] & 0x01) != 0;
                    let delta = u32::from(((self.tc[4] & 0x0F) << 4) | (self.tc[5] & 0x0F)).max(1);
                    let cur_track = disc.track_at_lba(self.current_lba).map_or(1, |t| t.number);
                    let next_track = if dir_back {
                        cur_track.saturating_sub(delta as u8).max(1)
                    } else {
                        cur_track
                            .saturating_add(delta as u8)
                            .min(disc.toc().last_track())
                    };
                    if let Some(tr) = disc.toc().track(next_track) {
                        self.current_lba = tr.index1_lba;
                    }
                }
            }
            cdd_cmd::OPEN_TRAY => {
                self.tray.open_lid();
                self.status = cdd_status::TRAY_OPEN;
            }
            cdd_cmd::CLOSE_TRAY => {
                self.tray.close_lid();
                self.status = if self.tray.has_disc() {
                    cdd_status::STOPPED
                } else {
                    cdd_status::NO_DISC
                };
            }
            _ => {}
        }
    }

    fn refresh_status_nibbles(&mut self) {
        self.rs = [0; 10];
        if self.tray.lid_state() == LidState::Open {
            self.status = cdd_status::TRAY_OPEN;
        } else if !self.tray.has_disc() {
            self.status = cdd_status::NO_DISC;
        }

        self.rs[0] = self.status & 0x0F;
        self.rs[1] = self.report_mode & 0x0F;

        if let Ok(disc) = self.tray.active_disc() {
            let toc = disc.toc();
            let cur_track = disc.track_at_lba(self.current_lba);
            let is_data = cur_track.is_some_and(|t| !matches!(t.mode, TrackMode::Audio));
            // RS8 flags nibble: bit 2 (`0x04`) = Data track vs Audio track.
            self.rs[8] = if is_data { 0x04 } else { 0x00 };

            match self.report_mode {
                cdd_req::ABS_TIME => {
                    let msf = Msf::from_lba(self.current_lba);
                    write_rs_msf(&mut self.rs, msf);
                }
                cdd_req::REL_TIME => {
                    let rel =
                        cur_track.map_or(0, |t| self.current_lba.saturating_sub(t.index1_lba));
                    let msf = Msf::from_relative_lba(rel);
                    write_rs_msf(&mut self.rs, msf);
                }
                cdd_req::TRACK_NUM => {
                    let tr_num = cur_track.map_or(1, |t| t.number);
                    let bcd = u8_to_bcd(tr_num.min(99)).unwrap_or(0x01);
                    self.rs[2] = bcd >> 4;
                    self.rs[3] = bcd & 0x0F;
                    self.rs[4] = 0;
                    self.rs[5] = 1; // Index 01
                }
                cdd_req::DISC_LENGTH => {
                    let msf = Msf::from_lba(toc.total_sectors);
                    write_rs_msf(&mut self.rs, msf);
                }
                cdd_req::FIRST_LAST_TRACK => {
                    let first = u8_to_bcd(toc.first_track().min(99)).unwrap_or(0x01);
                    let last = u8_to_bcd(toc.last_track().min(99)).unwrap_or(0x01);
                    self.rs[2] = first >> 4;
                    self.rs[3] = first & 0x0F;
                    self.rs[4] = last >> 4;
                    self.rs[5] = last & 0x0F;
                }
                cdd_req::TRACK_START => {
                    if let Some(tr) = toc.track(self.requested_track) {
                        let msf = Msf::from_lba(tr.index1_lba);
                        write_rs_msf(&mut self.rs, msf);
                        // Mega-CD quirk: bit 3 of `RS6` indicates a data track in TOC query!
                        if !matches!(tr.mode, TrackMode::Audio) {
                            self.rs[6] |= 0x08;
                        }
                        // RS8 carries the lower BCD digit of the requested track number (`0..=9`).
                        self.rs[8] = u8_to_bcd(self.requested_track.min(99)).unwrap_or(0) & 0x0F;
                    }
                }
                _ => {}
            }
        }

        // Compute 4-bit one's-complement checksum into RS9 (`(!sum(RS0..RS8)) & 0xF`).
        let sum: u8 = self.rs[0..9].iter().copied().sum();
        self.rs[9] = (!sum) & 0x0F;
    }

    // ---- SaveState ----

    pub fn save_state(&self) -> McdCddSaveState {
        // Linearize only the `cdda_ring_len` unread stereo frames for compact bit-exact snapshots.
        let mut linear = Vec::with_capacity(self.cdda_ring_len * 2);
        for i in 0..self.cdda_ring_len {
            let idx = ((self.cdda_ring_read + i) & CDDA_RING_MASK) * 2;
            linear.push(self.cdda_ring[idx]);
            linear.push(self.cdda_ring[idx + 1]);
        }
        McdCddSaveState {
            tray: self.tray.save_snapshot(),
            status: self.status,
            report_mode: self.report_mode,
            requested_track: self.requested_track,
            current_lba: self.current_lba,
            end_lba: self.end_lba,
            repeat_track: self.repeat_track,
            hock: self.hock,
            drs: self.drs,
            dts: self.dts,
            rs: self.rs,
            tc: self.tc,
            fader_reg: self.fader_reg,
            fader_volume: self.fader_volume,
            fader_target: self.fader_target,
            fader_step: self.fader_step,
            sector_cycle_accum: self.sector_cycle_accum,
            cdda_samples: linear,
            cdda_pos: 0,
            cdda_current: self.cdda_current,
            subcode_buf: self.subcode_buf.to_vec(),
            subcode_addr: self.subcode_addr,
            subcode_irq_enabled: self.subcode_irq_enabled,
            sector_ticks: self.sector_ticks,
        }
    }

    pub fn load_state(&mut self, st: &McdCddSaveState) {
        let _ = self.tray.restore_snapshot(&st.tray);
        self.status = st.status;
        self.report_mode = st.report_mode;
        self.requested_track = st.requested_track;
        self.current_lba = st.current_lba;
        self.end_lba = st.end_lba;
        self.repeat_track = st.repeat_track;
        self.hock = st.hock;
        self.drs = st.drs;
        self.dts = st.dts;
        self.rs = st.rs;
        self.tc = st.tc;
        self.fader_reg = st.fader_reg;
        self.fader_volume = st.fader_volume.min(CDD_FADER_MAX_VOLUME);
        self.fader_target = st.fader_target.min(CDD_FADER_MAX_VOLUME);
        self.fader_step = st.fader_step.max(1);
        self.sector_cycle_accum = st.sector_cycle_accum;
        self.clear_cdda_ring();
        let n_frames = (st.cdda_samples.len() / 2).min(CDDA_RING_FRAMES);
        let n_i16 = n_frames * 2;
        self.cdda_ring[..n_i16].copy_from_slice(&st.cdda_samples[..n_i16]);
        self.cdda_ring_read = 0;
        self.cdda_ring_write = n_frames & CDDA_RING_MASK;
        self.cdda_ring_len = n_frames;
        self.cdda_current = st.cdda_current;
        self.subcode_buf.fill(0);
        let ns = st.subcode_buf.len().min(MCD_SUBCODE_WORDS);
        self.subcode_buf[..ns].copy_from_slice(&st.subcode_buf[..ns]);
        self.subcode_addr = st.subcode_addr & 0x7E;
        self.subcode_irq_enabled = st.subcode_irq_enabled;
        self.sector_ticks = st.sector_ticks;
    }
}

#[inline]
fn write_rs_msf(rs: &mut [u8; 10], msf: Msf) {
    let m = u8_to_bcd(msf.minute.min(99)).unwrap_or(0);
    let s = u8_to_bcd(msf.second.min(59)).unwrap_or(0);
    let f = u8_to_bcd(msf.frame.min(74)).unwrap_or(0);
    rs[2] = m >> 4;
    rs[3] = m & 0x0F;
    rs[4] = s >> 4;
    rs[5] = s & 0x0F;
    rs[6] = f >> 4;
    rs[7] = f & 0x0F;
}

#[inline]
fn decode_tc_msf_lba(tc: &[u8; 10]) -> Option<u32> {
    let m = bcd_to_u8((tc[2] << 4) | (tc[3] & 0x0F))?;
    let s = bcd_to_u8((tc[4] << 4) | (tc[5] & 0x0F))?;
    let f = bcd_to_u8((tc[6] << 4) | (tc[7] & 0x0F))?;
    let msf = Msf::new(m, s, f).ok()?;
    Some(msf.to_lba().unwrap_or(0))
}
