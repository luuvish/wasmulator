// SPDX-License-Identifier: MIT
//! Clean-room PS1 CD-ROM Controller (`0x1F80_1800..=0x1F80_1803`) wrapping
//! `wasmulator-cdrom-drive::DiscTray`:
//! - Full banked Index `0..=3` registers (Status, Command/Response FIFO, Param/Data FIFO,
//!   Request, Interrupt Enable/Flag, Audio Volume Mixing Matrix)
//! - Complete `INT1..INT5` state machine (`Getstat`, `Setloc`, `Play`, `Forward`, `Backward`,
//!   `ReadN`, `MotorOn`, `Stop`, `Pause`, `Init`, `Mute`, `Demute`, `Setfilter`, `Setmode`,
//!   `Getparam`, `GetlocL`, `GetlocP`, `SetSession`, `GetTN`, `GetTD`, `SeekL`, `SeekP`,
//!   `Test(0x20/0x22)`, `GetID`, `ReadS`, `Reset`, `ReadTOC`)
//! - 1× (`75 Hz`) / 2× (`150 Hz`) sector streaming, XA-ADPCM filtering & 44.1 kHz zig-zag
//!   resampling into SPU, Red Book CD-DA audio playback into SPU, and multi-disc hot-swap
//!   lid-open/close state transitions.

use serde::{Deserialize, Serialize};
use std::collections::VecDeque;
use wasmulator_cdrom_drive::{
    bcd_to_u8, decode_cdda_sector_stereo, extract_form2_data_2324, parse_xa_subheader, u8_to_bcd,
    xa_submode, CdError, CdImage, DiscTray, Msf, TrackMode, TraySnapshot, XaAdpcmDecoder,
    CDDA_STEREO_SAMPLES_PER_SECTOR, PREGAP_SECTORS, RAW_SECTOR_SIZE, USER_DATA_SIZE,
};

use crate::profile::PSX_CPU_CLOCK_HZ;

/// PS1 Interrupt bit for CD-ROM Controller (`IRQ2`).
pub const IRQ_CDROM: u32 = 1 << 2;

/// 1× CD-ROM sector period in R3000A cycles (`33_868_800 / 75 = 451_584`).
const CYCLES_PER_SECTOR_1X: u32 = PSX_CPU_CLOCK_HZ / 75;
/// 2× CD-ROM sector period in R3000A cycles (`33_868_800 / 150 = 225_792`).
const CYCLES_PER_SECTOR_2X: u32 = PSX_CPU_CLOCK_HZ / 150;
/// Short command acknowledgment latency (`~25_000` cycles ≈ 0.74 ms).
const CMD_ACK_CYCLES: u32 = 25_000;
/// Secondary completion latency (`INT2`, `~60_000` cycles ≈ 1.77 ms).
const CMD_COMPLETE_CYCLES: u32 = 60_000;

/// Active drive motor / playback state.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum DriveActivity {
    #[default]
    Idle,
    Seeking,
    Reading,
    PlayingCdda,
}

/// Pending scheduled interrupt response entry (`INT1..INT5`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PendingIrq {
    irq_type: u8,
    response: Vec<u8>,
    delay_cycles: u32,
}

/// Pure guest-only serializable snapshot of [`PsxCdrom`] (excludes host disc storage).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PsxCdromSnapshot {
    pub index: u8,
    pub irq_enable: u8,
    pub irq_flag: u8,
    pub request_reg: u8,
    pub mode: u8,
    pub filter_file: u8,
    pub filter_channel: u8,
    pub muted: bool,
    pub adp_muted: bool,
    pub motor_on: bool,
    pub is_pal_region: bool,
    pub target_lba: u32,
    pub current_lba: u32,
    pub setloc_pending: bool,
    pub activity: DriveActivity,
    pub sector_timer: u32,
    pub vol_ll: u8,
    pub vol_lr: u8,
    pub vol_rl: u8,
    pub vol_rr: u8,
    pub pending_vol_ll: u8,
    pub pending_vol_lr: u8,
    pub pending_vol_rl: u8,
    pub pending_vol_rr: u8,
    pub param_fifo: VecDeque<u8>,
    pub response_fifo: VecDeque<u8>,
    pub data_fifo: Vec<u8>,
    pub data_pos: usize,
    pub last_sector_buf: Vec<u8>,
    pub last_header: [u8; 8],
    pub pending_irqs: VecDeque<PendingIrq>,
    pub xa_decoder: XaAdpcmDecoder,
    pub audio_fifo: VecDeque<(i16, i16)>,
    pub tray: TraySnapshot,
}

/// Complete PS1 CD-ROM Controller (`0x1F80_1800..=0x1F80_1803`).
pub struct PsxCdrom {
    pub tray: DiscTray,
    index: u8,
    irq_enable: u8,
    irq_flag: u8,
    request_reg: u8,
    mode: u8,
    filter_file: u8,
    filter_channel: u8,
    muted: bool,
    adp_muted: bool,
    motor_on: bool,
    pub is_pal_region: bool,
    target_lba: u32,
    current_lba: u32,
    setloc_pending: bool,
    activity: DriveActivity,
    sector_timer: u32,
    vol_ll: u8,
    vol_lr: u8,
    vol_rl: u8,
    vol_rr: u8,
    pending_vol_ll: u8,
    pending_vol_lr: u8,
    pending_vol_rl: u8,
    pending_vol_rr: u8,
    param_fifo: VecDeque<u8>,
    response_fifo: VecDeque<u8>,
    data_fifo: Vec<u8>,
    data_pos: usize,
    last_sector_buf: Vec<u8>,
    last_header: [u8; 8],
    pending_irqs: VecDeque<PendingIrq>,
    xa_decoder: XaAdpcmDecoder,
    audio_fifo: VecDeque<(i16, i16)>,
}

impl Default for PsxCdrom {
    fn default() -> Self {
        Self::new()
    }
}

impl PsxCdrom {
    pub fn new() -> Self {
        Self {
            tray: DiscTray::new(),
            index: 0,
            irq_enable: 0x1F,
            irq_flag: 0,
            request_reg: 0,
            mode: 0,
            filter_file: 0,
            filter_channel: 0,
            muted: false,
            adp_muted: false,
            motor_on: false,
            is_pal_region: false,
            target_lba: 0,
            current_lba: 0,
            setloc_pending: false,
            activity: DriveActivity::Idle,
            sector_timer: 0,
            vol_ll: 0x80,
            vol_lr: 0x00,
            vol_rl: 0x00,
            vol_rr: 0x80,
            pending_vol_ll: 0x80,
            pending_vol_lr: 0x00,
            pending_vol_rl: 0x00,
            pending_vol_rr: 0x80,
            param_fifo: VecDeque::with_capacity(16),
            response_fifo: VecDeque::with_capacity(16),
            data_fifo: Vec::new(),
            data_pos: 0,
            last_sector_buf: Vec::new(),
            last_header: [0; 8],
            pending_irqs: VecDeque::new(),
            xa_decoder: XaAdpcmDecoder::new(),
            audio_fifo: VecDeque::with_capacity(8192),
        }
    }

    pub fn reset(&mut self) {
        self.index = 0;
        self.irq_enable = 0x1F;
        self.irq_flag = 0;
        self.request_reg = 0;
        self.mode = 0;
        self.filter_file = 0;
        self.filter_channel = 0;
        self.muted = false;
        self.adp_muted = false;
        self.motor_on = self.tray.has_disc();
        self.target_lba = 0;
        self.current_lba = 0;
        self.setloc_pending = false;
        self.activity = DriveActivity::Idle;
        self.sector_timer = 0;
        self.vol_ll = 0x80;
        self.vol_lr = 0x00;
        self.vol_rl = 0x00;
        self.vol_rr = 0x80;
        self.pending_vol_ll = 0x80;
        self.pending_vol_lr = 0x00;
        self.pending_vol_rl = 0x00;
        self.pending_vol_rr = 0x80;
        self.param_fifo.clear();
        self.response_fifo.clear();
        self.data_fifo.clear();
        self.data_pos = 0;
        self.last_sector_buf.clear();
        self.last_header = [0; 8];
        self.pending_irqs.clear();
        self.xa_decoder.reset();
        self.audio_fifo.clear();
    }

    /// Mounts a fresh disc (replacing the disc tray) on boot/mount.
    pub fn mount_disc(&mut self, disc: Box<dyn CdImage>) {
        self.tray = DiscTray::with_disc(disc);
        self.motor_on = true;
    }

    /// Hot-swaps a new disc into the tray without resetting CPU/RAM, cycling lid open->close so
    /// guest titles detect `Getstat` bit 4 (`shell_open`).
    pub fn hot_swap_disc(&mut self, disc: Box<dyn CdImage>) -> usize {
        self.activity = DriveActivity::Idle;
        self.sector_timer = 0;
        self.data_fifo.clear();
        self.data_pos = 0;
        self.audio_fifo.clear();
        self.xa_decoder.reset();
        let slot = self.tray.mount_hot_swap(disc);
        self.motor_on = self.tray.has_disc();
        slot
    }

    /// Captures a deterministic SaveState snapshot.
    pub fn save_state(&self) -> PsxCdromSnapshot {
        PsxCdromSnapshot {
            index: self.index,
            irq_enable: self.irq_enable,
            irq_flag: self.irq_flag,
            request_reg: self.request_reg,
            mode: self.mode,
            filter_file: self.filter_file,
            filter_channel: self.filter_channel,
            muted: self.muted,
            adp_muted: self.adp_muted,
            motor_on: self.motor_on,
            is_pal_region: self.is_pal_region,
            target_lba: self.target_lba,
            current_lba: self.current_lba,
            setloc_pending: self.setloc_pending,
            activity: self.activity,
            sector_timer: self.sector_timer,
            vol_ll: self.vol_ll,
            vol_lr: self.vol_lr,
            vol_rl: self.vol_rl,
            vol_rr: self.vol_rr,
            pending_vol_ll: self.pending_vol_ll,
            pending_vol_lr: self.pending_vol_lr,
            pending_vol_rl: self.pending_vol_rl,
            pending_vol_rr: self.pending_vol_rr,
            param_fifo: self.param_fifo.clone(),
            response_fifo: self.response_fifo.clone(),
            data_fifo: self.data_fifo.clone(),
            data_pos: self.data_pos,
            last_sector_buf: self.last_sector_buf.clone(),
            last_header: self.last_header,
            pending_irqs: self.pending_irqs.clone(),
            xa_decoder: self.xa_decoder.clone(),
            audio_fifo: self.audio_fifo.clone(),
            tray: self.tray.save_snapshot(),
        }
    }

    /// Restores controller state from a [`PsxCdromSnapshot`].
    pub fn load_state(&mut self, snap: &PsxCdromSnapshot) {
        self.index = snap.index & 3;
        self.irq_enable = snap.irq_enable & 0x1F;
        self.irq_flag = snap.irq_flag & 0x1F;
        self.request_reg = snap.request_reg;
        self.mode = snap.mode;
        self.filter_file = snap.filter_file;
        self.filter_channel = snap.filter_channel;
        self.muted = snap.muted;
        self.adp_muted = snap.adp_muted;
        self.motor_on = snap.motor_on;
        self.is_pal_region = snap.is_pal_region;
        self.target_lba = snap.target_lba;
        self.current_lba = snap.current_lba;
        self.setloc_pending = snap.setloc_pending;
        self.activity = snap.activity;
        self.sector_timer = snap.sector_timer;
        self.vol_ll = snap.vol_ll;
        self.vol_lr = snap.vol_lr;
        self.vol_rl = snap.vol_rl;
        self.vol_rr = snap.vol_rr;
        self.pending_vol_ll = snap.pending_vol_ll;
        self.pending_vol_lr = snap.pending_vol_lr;
        self.pending_vol_rl = snap.pending_vol_rl;
        self.pending_vol_rr = snap.pending_vol_rr;
        self.param_fifo = snap.param_fifo.clone();
        self.response_fifo = snap.response_fifo.clone();
        self.data_fifo = snap.data_fifo.clone();
        self.data_pos = snap.data_pos;
        self.last_sector_buf = snap.last_sector_buf.clone();
        self.last_header = snap.last_header;
        self.pending_irqs = snap.pending_irqs.clone();
        self.xa_decoder = snap.xa_decoder.clone();
        self.audio_fifo = snap.audio_fifo.clone();
        let _ = self.tray.restore_snapshot(&snap.tray);
    }

    /// Returns `true` if `IRQ2` is currently asserted.
    #[inline]
    pub const fn irq_asserted(&self) -> bool {
        (self.irq_flag & self.irq_enable & 0x1F) != 0
    }

    /// Pops one 44.1 kHz mixed stereo `(L, R)` sample from the CD-DA / XA-ADPCM FIFO for SPU.
    #[inline]
    pub fn pop_audio_sample(&mut self) -> (i16, i16) {
        let Some((raw_l, raw_r)) = self.audio_fifo.pop_front() else {
            return (0, 0);
        };
        if self.muted {
            return (0, 0);
        }
        let l = (i32::from(raw_l) * i32::from(self.vol_ll)
            + i32::from(raw_r) * i32::from(self.vol_rl))
            >> 7;
        let r = (i32::from(raw_l) * i32::from(self.vol_lr)
            + i32::from(raw_r) * i32::from(self.vol_rr))
            >> 7;
        (
            l.clamp(i16::MIN as i32, i16::MAX as i32) as i16,
            r.clamp(i16::MIN as i32, i16::MAX as i32) as i16,
        )
    }

    /// Returns remaining stereo samples queued in the CD audio FIFO (for telemetry/tests).
    #[inline]
    pub fn audio_fifo_len(&self) -> usize {
        self.audio_fifo.len()
    }

    /// Computes hardware `stat` status byte returned by CD-ROM commands.
    fn stat_byte(&self, shell_open: bool) -> u8 {
        let mut s = 0u8;
        if self.motor_on && self.tray.has_disc() {
            s |= 0x02; // Motor On
        }
        if shell_open {
            s |= 0x10; // Shell Open
        }
        match self.activity {
            DriveActivity::Idle => {}
            DriveActivity::Seeking => s |= 0x40,
            DriveActivity::Reading => s |= 0x20,
            DriveActivity::PlayingCdda => s |= 0x80,
        }
        s
    }

    #[inline]
    fn data_fifo_has_bytes(&self) -> bool {
        (self.request_reg & 0x80) != 0 && self.data_pos < self.data_fifo.len()
    }

    /// Reads one byte from the CD-ROM Data FIFO (CPU or DMA3).
    pub fn read_data_byte(&mut self) -> u8 {
        if self.data_pos < self.data_fifo.len() {
            let b = self.data_fifo[self.data_pos];
            self.data_pos += 1;
            b
        } else {
            0
        }
    }

    /// Reads one 32-bit little-endian word from the CD-ROM Data FIFO (DMA3).
    pub fn dma_read_u32(&mut self) -> u32 {
        let b0 = self.read_data_byte();
        let b1 = self.read_data_byte();
        let b2 = self.read_data_byte();
        let b3 = self.read_data_byte();
        u32::from_le_bytes([b0, b1, b2, b3])
    }

    /// Reads a byte from `0x1F80_1800..=0x1F80_1803`.
    pub fn read8(&mut self, addr: u32) -> u8 {
        match addr & 3 {
            0 => self.read_status(),
            1 => self.response_fifo.pop_front().unwrap_or(0),
            2 => self.read_data_byte(),
            3 => match self.index {
                0 | 2 => self.irq_enable | 0xE0,
                _ => self.irq_flag | 0xE0,
            },
            _ => 0,
        }
    }

    /// Side-effect-free peek for debugger.
    pub fn peek8(&self, addr: u32) -> u8 {
        match addr & 3 {
            0 => self.read_status(),
            1 => self.response_fifo.front().copied().unwrap_or(0),
            2 => self.data_fifo.get(self.data_pos).copied().unwrap_or(0),
            3 => match self.index {
                0 | 2 => self.irq_enable | 0xE0,
                _ => self.irq_flag | 0xE0,
            },
            _ => 0,
        }
    }

    #[inline]
    fn read_status(&self) -> u8 {
        let mut s = self.index & 0x03;
        if !self.audio_fifo.is_empty() {
            s |= 1 << 2; // ADPBUSY
        }
        if self.param_fifo.is_empty() {
            s |= 1 << 3; // PRMEMPT
        }
        if self.param_fifo.len() < 16 {
            s |= 1 << 4; // PRMWRDY
        }
        if !self.response_fifo.is_empty() {
            s |= 1 << 5; // RSLRRDY
        }
        if self.data_fifo_has_bytes() {
            s |= 1 << 6; // DRQSTS
        }
        if !self.pending_irqs.is_empty() {
            s |= 1 << 7; // BUSYSTS
        }
        s
    }

    /// Writes a byte to `0x1F80_1800..=0x1F80_1803`; returns `IRQ_CDROM` if an IRQ fired.
    pub fn write8(&mut self, addr: u32, val: u8) -> u32 {
        let prev_irq = self.irq_asserted();
        match (addr & 3, self.index) {
            (0, _) => {
                self.index = val & 0x03;
            }
            (1, 0) => {
                self.execute_command(val);
            }
            (1, 3) => {
                self.pending_vol_rr = val;
            }
            (2, 0) => {
                if self.param_fifo.len() < 16 {
                    self.param_fifo.push_back(val);
                }
            }
            (2, 1) => {
                self.irq_enable = val & 0x1F;
            }
            (2, 2) => {
                self.pending_vol_ll = val;
            }
            (2, 3) => {
                self.pending_vol_rl = val;
            }
            (3, 0) => {
                self.request_reg = val;
                if (val & 0x80) != 0 {
                    if self.data_pos >= self.data_fifo.len() && !self.last_sector_buf.is_empty() {
                        self.data_fifo = self.last_sector_buf.clone();
                        self.data_pos = 0;
                    }
                } else {
                    self.data_pos = self.data_fifo.len();
                }
            }
            (3, 1) => {
                // Acknowledge interrupt flags
                self.irq_flag &= !(val & 0x1F);
                if (val & 0x40) != 0 {
                    self.param_fifo.clear();
                }
            }
            (3, 2) => {
                self.pending_vol_lr = val;
            }
            (3, 3) => {
                self.adp_muted = (val & 0x01) != 0;
                if (val & 0x20) != 0 {
                    self.vol_ll = self.pending_vol_ll;
                    self.vol_lr = self.pending_vol_lr;
                    self.vol_rl = self.pending_vol_rl;
                    self.vol_rr = self.pending_vol_rr;
                }
            }
            _ => {}
        }

        if !prev_irq && self.irq_asserted() {
            IRQ_CDROM
        } else {
            0
        }
    }

    fn push_irq(&mut self, irq_type: u8, response: Vec<u8>, delay_cycles: u32) {
        self.pending_irqs.push_back(PendingIrq {
            irq_type,
            response,
            delay_cycles,
        });
    }

    fn pop_param(&mut self) -> u8 {
        self.param_fifo.pop_front().unwrap_or(0)
    }

    fn execute_command(&mut self, cmd: u8) {
        match cmd {
            // 0x01: Getstat
            0x01 => {
                let shell = self.tray.acknowledge_shell_open();
                let st = self.stat_byte(shell);
                self.push_irq(3, vec![st], CMD_ACK_CYCLES);
            }
            // 0x02: Setloc(amm, ass, asect)
            0x02 => {
                let mm = bcd_to_u8(self.pop_param()).unwrap_or(0);
                let ss = bcd_to_u8(self.pop_param()).unwrap_or(2);
                let ff = bcd_to_u8(self.pop_param()).unwrap_or(0);
                if let Ok(msf) = Msf::new(mm, ss, ff) {
                    self.target_lba = msf.to_lba().unwrap_or(0);
                    self.setloc_pending = true;
                    let st = self.stat_byte(self.tray.is_shell_open_latched());
                    self.push_irq(3, vec![st], CMD_ACK_CYCLES);
                } else {
                    let st = self.stat_byte(self.tray.is_shell_open_latched()) | 0x01;
                    self.push_irq(5, vec![st, 0x10], CMD_ACK_CYCLES);
                }
            }
            // 0x03: Play([track])
            0x03 => {
                if let Some(track_bcd) = self.param_fifo.pop_front() {
                    let track_num = bcd_to_u8(track_bcd).unwrap_or(0);
                    if track_num > 0 {
                        if let Ok(disc) = self.tray.active_disc() {
                            if let Some(tr) = disc.toc().track(track_num) {
                                self.target_lba = tr.start_lba;
                                self.setloc_pending = true;
                            }
                        }
                    }
                }
                if self.setloc_pending {
                    self.current_lba = self.target_lba;
                    self.setloc_pending = false;
                }
                if self.tray.has_disc() {
                    self.motor_on = true;
                    self.activity = DriveActivity::PlayingCdda;
                    self.sector_timer = CYCLES_PER_SECTOR_1X;
                    let st = self.stat_byte(self.tray.is_shell_open_latched());
                    self.push_irq(3, vec![st], CMD_ACK_CYCLES);
                } else {
                    let st = self.stat_byte(self.tray.is_shell_open_latched()) | 0x01;
                    self.push_irq(5, vec![st, 0x80], CMD_ACK_CYCLES);
                }
            }
            // 0x04 / 0x05: Forward / Backward
            0x04 | 0x05 => {
                let st = self.stat_byte(self.tray.is_shell_open_latched());
                self.push_irq(3, vec![st], CMD_ACK_CYCLES);
            }
            // 0x06 ReadN / 0x1B ReadS
            0x06 | 0x1B => {
                if self.setloc_pending {
                    self.current_lba = self.target_lba;
                    self.setloc_pending = false;
                }
                if self.tray.has_disc() {
                    self.motor_on = true;
                    self.activity = DriveActivity::Reading;
                    self.sector_timer = self.sector_period_cycles();
                    let st = self.stat_byte(self.tray.is_shell_open_latched());
                    self.push_irq(3, vec![st], CMD_ACK_CYCLES);
                } else {
                    let st = self.stat_byte(self.tray.is_shell_open_latched()) | 0x01;
                    self.push_irq(5, vec![st, 0x80], CMD_ACK_CYCLES);
                }
            }
            // 0x07: MotorOn
            0x07 => {
                let st1 = self.stat_byte(self.tray.is_shell_open_latched());
                self.motor_on = self.tray.has_disc();
                let st2 = self.stat_byte(self.tray.is_shell_open_latched());
                self.push_irq(3, vec![st1], CMD_ACK_CYCLES);
                self.push_irq(2, vec![st2], CMD_COMPLETE_CYCLES);
            }
            // 0x08: Stop
            0x08 => {
                let st1 = self.stat_byte(self.tray.is_shell_open_latched());
                self.activity = DriveActivity::Idle;
                self.motor_on = false;
                self.sector_timer = 0;
                let st2 = self.stat_byte(self.tray.is_shell_open_latched());
                self.push_irq(3, vec![st1], CMD_ACK_CYCLES);
                self.push_irq(2, vec![st2], CMD_COMPLETE_CYCLES);
            }
            // 0x09: Pause
            0x09 => {
                let st1 = self.stat_byte(self.tray.is_shell_open_latched());
                self.activity = DriveActivity::Idle;
                self.sector_timer = 0;
                let st2 = self.stat_byte(self.tray.is_shell_open_latched());
                self.push_irq(3, vec![st1], CMD_ACK_CYCLES);
                self.push_irq(2, vec![st2], CMD_COMPLETE_CYCLES);
            }
            // 0x0A: Init
            0x0A => {
                let st1 = self.stat_byte(self.tray.is_shell_open_latched());
                self.mode = 0;
                self.activity = DriveActivity::Idle;
                self.sector_timer = 0;
                self.motor_on = self.tray.has_disc();
                self.xa_decoder.reset();
                let st2 = self.stat_byte(self.tray.is_shell_open_latched());
                self.push_irq(3, vec![st1], CMD_ACK_CYCLES);
                self.push_irq(2, vec![st2], CMD_COMPLETE_CYCLES);
            }
            // 0x0B: Mute
            0x0B => {
                self.muted = true;
                let st = self.stat_byte(self.tray.is_shell_open_latched());
                self.push_irq(3, vec![st], CMD_ACK_CYCLES);
            }
            // 0x0C: Demute
            0x0C => {
                self.muted = false;
                let st = self.stat_byte(self.tray.is_shell_open_latched());
                self.push_irq(3, vec![st], CMD_ACK_CYCLES);
            }
            // 0x0D: Setfilter(file, channel)
            0x0D => {
                self.filter_file = self.pop_param();
                self.filter_channel = self.pop_param();
                let st = self.stat_byte(self.tray.is_shell_open_latched());
                self.push_irq(3, vec![st], CMD_ACK_CYCLES);
            }
            // 0x0E: Setmode(mode)
            0x0E => {
                self.mode = self.pop_param();
                let st = self.stat_byte(self.tray.is_shell_open_latched());
                self.push_irq(3, vec![st], CMD_ACK_CYCLES);
            }
            // 0x0F: Getparam
            0x0F => {
                let st = self.stat_byte(self.tray.is_shell_open_latched());
                self.push_irq(
                    3,
                    vec![st, self.mode, 0x00, self.filter_file, self.filter_channel],
                    CMD_ACK_CYCLES,
                );
            }
            // 0x10: GetlocL (last data sector 4-byte header + 4-byte XA subheader)
            0x10 => {
                self.push_irq(3, self.last_header.to_vec(), CMD_ACK_CYCLES);
            }
            // 0x11: GetlocP (track, index, rel M:S:F, abs M:S:F in BCD)
            0x11 => {
                let abs_msf = Msf::from_lba(self.current_lba);
                let (track, rel_lba) = self
                    .tray
                    .active_disc()
                    .ok()
                    .and_then(|d| {
                        d.track_at_lba(self.current_lba)
                            .map(|t| (t.number, self.current_lba.saturating_sub(t.start_lba)))
                    })
                    .unwrap_or((1, self.current_lba));
                let rel_msf = Msf::from_relative_lba(rel_lba);
                self.push_irq(
                    3,
                    vec![
                        u8_to_bcd(track).unwrap_or(1),
                        0x01,
                        u8_to_bcd(rel_msf.minute).unwrap_or(0),
                        u8_to_bcd(rel_msf.second).unwrap_or(0),
                        u8_to_bcd(rel_msf.frame).unwrap_or(0),
                        u8_to_bcd(abs_msf.minute).unwrap_or(0),
                        u8_to_bcd(abs_msf.second).unwrap_or(2),
                        u8_to_bcd(abs_msf.frame).unwrap_or(0),
                    ],
                    CMD_ACK_CYCLES,
                );
            }
            // 0x12: SetSession
            0x12 => {
                let _session = self.pop_param();
                let st = self.stat_byte(self.tray.is_shell_open_latched());
                self.push_irq(3, vec![st], CMD_ACK_CYCLES);
                self.push_irq(2, vec![st], CMD_COMPLETE_CYCLES);
            }
            // 0x13: GetTN (first and last track numbers in BCD)
            0x13 => {
                let st = self.stat_byte(self.tray.is_shell_open_latched());
                let (first, last) = self
                    .tray
                    .active_disc()
                    .map(|d| (d.toc().first_track(), d.toc().last_track()))
                    .unwrap_or((1, 1));
                self.push_irq(
                    3,
                    vec![
                        st,
                        u8_to_bcd(first).unwrap_or(1),
                        u8_to_bcd(last).unwrap_or(1),
                    ],
                    CMD_ACK_CYCLES,
                );
            }
            // 0x14: GetTD(track) (0 = lead-out MSF, 1..N = track start MSF)
            0x14 => {
                let track_num = bcd_to_u8(self.pop_param()).unwrap_or(0);
                let st = self.stat_byte(self.tray.is_shell_open_latched());
                if let Ok(disc) = self.tray.active_disc() {
                    let lba_opt = if track_num == 0 {
                        Some(disc.toc().total_sectors)
                    } else {
                        disc.toc().track(track_num).map(|t| t.start_lba)
                    };
                    if let Some(lba) = lba_opt {
                        let msf = Msf::from_lba(lba);
                        self.push_irq(
                            3,
                            vec![
                                st,
                                u8_to_bcd(msf.minute).unwrap_or(0),
                                u8_to_bcd(msf.second).unwrap_or(2),
                            ],
                            CMD_ACK_CYCLES,
                        );
                    } else {
                        self.push_irq(5, vec![st | 0x01, 0x10], CMD_ACK_CYCLES);
                    }
                } else {
                    self.push_irq(5, vec![st | 0x01, 0x80], CMD_ACK_CYCLES);
                }
            }
            // 0x15 SeekL / 0x16 SeekP
            0x15 | 0x16 => {
                if self.setloc_pending {
                    self.current_lba = self.target_lba;
                    self.setloc_pending = false;
                }
                self.activity = DriveActivity::Seeking;
                let st1 = self.stat_byte(self.tray.is_shell_open_latched());
                self.activity = DriveActivity::Idle;
                let st2 = self.stat_byte(self.tray.is_shell_open_latched());
                self.push_irq(3, vec![st1], CMD_ACK_CYCLES);
                self.push_irq(2, vec![st2], CMD_COMPLETE_CYCLES);
            }
            // 0x19: Test(sub)
            0x19 => {
                let sub = self.pop_param();
                match sub {
                    // Subfunction 0x20: controller BIOS date & version
                    0x20 => {
                        self.push_irq(3, vec![0x95, 0x05, 0x16, 0xC1], CMD_ACK_CYCLES);
                    }
                    // Subfunction 0x22: controller region ASCII string
                    0x22 => {
                        let region_bytes = if self.is_pal_region {
                            b"for Europe".to_vec()
                        } else {
                            b"for U/C".to_vec()
                        };
                        self.push_irq(3, region_bytes, CMD_ACK_CYCLES);
                    }
                    _ => {
                        let st = self.stat_byte(self.tray.is_shell_open_latched());
                        self.push_irq(3, vec![st], CMD_ACK_CYCLES);
                    }
                }
            }
            // 0x1A: GetID
            0x1A => {
                let st = self.stat_byte(self.tray.is_shell_open_latched());
                self.push_irq(3, vec![st], CMD_ACK_CYCLES);
                if !self.tray.has_disc() {
                    self.push_irq(
                        5,
                        vec![0x08, 0x40, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00],
                        CMD_COMPLETE_CYCLES,
                    );
                } else {
                    let is_audio_only = self
                        .tray
                        .active_disc()
                        .ok()
                        .and_then(|d| d.toc().track(1))
                        .is_some_and(|t| t.mode == TrackMode::Audio);
                    if is_audio_only {
                        self.push_irq(
                            5,
                            vec![st | 0x01, 0x90, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00],
                            CMD_COMPLETE_CYCLES,
                        );
                    } else {
                        let region_char = if self.is_pal_region { b'E' } else { b'A' };
                        self.push_irq(
                            2,
                            vec![st, 0x00, 0x20, 0x00, b'S', b'C', b'E', region_char],
                            CMD_COMPLETE_CYCLES,
                        );
                    }
                }
            }
            // 0x1C: Reset
            0x1C => {
                let st = self.stat_byte(self.tray.is_shell_open_latched());
                self.push_irq(3, vec![st], CMD_ACK_CYCLES);
                self.reset();
            }
            // 0x1E: ReadTOC
            0x1E => {
                let st = self.stat_byte(self.tray.is_shell_open_latched());
                self.push_irq(3, vec![st], CMD_ACK_CYCLES);
                self.push_irq(2, vec![st], CMD_COMPLETE_CYCLES);
            }
            // Unimplemented/NOP commands return INT5 illegal command cleanly.
            _ => {
                let st = self.stat_byte(self.tray.is_shell_open_latched()) | 0x01;
                self.push_irq(5, vec![st, 0x40], CMD_ACK_CYCLES);
            }
        }
        self.param_fifo.clear();
    }

    #[inline]
    fn sector_period_cycles(&self) -> u32 {
        if (self.mode & 0x80) != 0 {
            CYCLES_PER_SECTOR_2X
        } else {
            CYCLES_PER_SECTOR_1X
        }
    }

    /// Advances CD-ROM timers, pending INT delivery, and active sector/audio streaming.
    /// Returns `IRQ_CDROM` when `IRQ2` asserts on a newly delivered interrupt.
    pub fn tick(&mut self, cpu_cycles: u32) -> u32 {
        let prev_irq = self.irq_asserted();

        // 1. Deliver next pending command IRQ when `irq_flag` is clear.
        if (self.irq_flag & 0x07) == 0 {
            if let Some(front) = self.pending_irqs.front_mut() {
                if cpu_cycles >= front.delay_cycles {
                    let ready = self.pending_irqs.pop_front().unwrap();
                    self.response_fifo.clear();
                    for b in ready.response {
                        self.response_fifo.push_back(b);
                    }
                    self.irq_flag = (self.irq_flag & !0x07) | (ready.irq_type & 0x07);
                } else {
                    front.delay_cycles -= cpu_cycles;
                }
            }
        }

        // 2. Step continuous reading or CD-DA audio streaming.
        match self.activity {
            DriveActivity::Reading | DriveActivity::PlayingCdda => {
                if cpu_cycles >= self.sector_timer {
                    let period = if self.activity == DriveActivity::PlayingCdda {
                        CYCLES_PER_SECTOR_1X
                    } else {
                        self.sector_period_cycles()
                    };
                    self.sector_timer = period;
                    self.process_next_sector();
                } else {
                    self.sector_timer -= cpu_cycles;
                }
            }
            DriveActivity::Idle | DriveActivity::Seeking => {}
        }

        if !prev_irq && self.irq_asserted() {
            IRQ_CDROM
        } else {
            0
        }
    }

    fn process_next_sector(&mut self) {
        let lba = self.current_lba;
        let mut raw = [0u8; RAW_SECTOR_SIZE];
        match self.tray.read_sector_2352(lba, &mut raw) {
            Ok(()) => {
                self.current_lba = self.current_lba.saturating_add(1);
            }
            Err(CdError::LidOpen) | Err(CdError::NoDisc) => {
                self.activity = DriveActivity::Idle;
                let st = self.stat_byte(true) | 0x01;
                self.push_irq(5, vec![st, 0x80], 1);
                return;
            }
            Err(_) => {
                // End of disc -> pause cleanly
                self.activity = DriveActivity::Idle;
                let st = self.stat_byte(self.tray.is_shell_open_latched());
                self.push_irq(4, vec![st], 1);
                return;
            }
        }

        if self.activity == DriveActivity::PlayingCdda {
            let mut pairs = [(0i16, 0i16); CDDA_STEREO_SAMPLES_PER_SECTOR];
            decode_cdda_sector_stereo(&raw, &mut pairs);
            for sample in pairs {
                if self.audio_fifo.len() < 16_384 {
                    self.audio_fifo.push_back(sample);
                }
            }
            // CD-DA report mode (mode bit 2)
            if (self.mode & 0x04) != 0 {
                let st = self.stat_byte(self.tray.is_shell_open_latched());
                let msf = Msf::from_lba(lba);
                self.push_irq(
                    1,
                    vec![
                        st,
                        0x01,
                        0x01,
                        u8_to_bcd(msf.minute).unwrap_or(0),
                        u8_to_bcd(msf.second).unwrap_or(2),
                        u8_to_bcd(msf.frame).unwrap_or(0),
                        0x00,
                        0x00,
                    ],
                    1,
                );
            }
            return;
        }

        // Data / XA-ADPCM Reading mode (`ReadN` / `ReadS`)
        // Record 4-byte sector header (12..16) + 4-byte XA subheader (16..20) for GetlocL.
        self.last_header[0..4].copy_from_slice(&raw[12..16]);
        self.last_header[4..8].copy_from_slice(&raw[16..20]);

        let sub = parse_xa_subheader(&raw);
        let is_mode2 = raw[15] == 2;
        let is_xa_audio_sector = is_mode2
            && (sub.submode & xa_submode::AUDIO) != 0
            && (sub.submode & xa_submode::REALTIME) != 0
            && (sub.submode & xa_submode::FORM2) != 0;

        // Check XA-ADPCM playback (`mode` bit 6 = XA-ADPCM enable)
        if (self.mode & 0x40) != 0 && is_xa_audio_sector {
            let filter_enabled = (self.mode & 0x08) != 0;
            let filter_match = !filter_enabled
                || (sub.file == self.filter_file && sub.channel == self.filter_channel);
            if filter_match && !self.adp_muted {
                let form2 = extract_form2_data_2324(&raw);
                let mut pcm = Vec::with_capacity(2352);
                self.xa_decoder
                    .decode_form2_sector_44100(form2, sub.codinginfo, &mut pcm);
                for s in pcm {
                    if self.audio_fifo.len() < 16_384 {
                        self.audio_fifo.push_back(s);
                    }
                }
            }
            // XA audio sectors are consumed by the audio decoder and do NOT trigger INT1 data reads.
            return;
        }

        // Regular data sector (Mode 1 or Mode 2 Form 1/2): populate sector buffer & fire INT1.
        let whole_sector = (self.mode & 0x20) != 0;
        self.last_sector_buf.clear();
        if whole_sector {
            // 2340 bytes starting immediately after the 12-byte sync pattern
            self.last_sector_buf.extend_from_slice(&raw[12..2352]);
        } else if is_mode2 {
            self.last_sector_buf
                .extend_from_slice(&raw[24..24 + USER_DATA_SIZE]);
        } else {
            self.last_sector_buf
                .extend_from_slice(&raw[16..16 + USER_DATA_SIZE]);
        }
        if (self.request_reg & 0x80) != 0 {
            self.data_fifo = self.last_sector_buf.clone();
            self.data_pos = 0;
        }
        let st = self.stat_byte(self.tray.is_shell_open_latched());
        self.push_irq(1, vec![st], 1);
    }

    /// Helper returning the starting LBA including standard 150-sector pregap offset.
    #[inline]
    pub const fn pregap_sectors() -> u32 {
        PREGAP_SECTORS
    }
}
