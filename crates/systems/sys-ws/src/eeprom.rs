// SPDX-License-Identifier: MIT
//! Clean-room WonderSwan Serial EEPROM (`93LCx6`, `128 B` / `1 KiB` / `2 KiB`) controller for
//! both Internal SoC EEPROM (`$BA..$BE`) and External Cartridge EEPROM (`$C4..$C8`), plus the
//! Bandai cartridge **Seiko S-3511A** Real-Time Clock (`$CA`/`$CB`) with 100% deterministic
//! master-cycle calendar advancement (zero host wall-clock reads!).

use alloc::vec;
use alloc::vec::Vec;
use serde::{Deserialize, Serialize};

use crate::profile::WS_MASTER_CLOCK_HZ;

/// Tagged 16-byte Seiko S-3511A RTC persistence tail appended to Slot 1 save payloads.
pub const WS_RTC_TAIL_MAGIC: [u8; 4] = *b"WSRT";
pub const WS_RTC_TAIL_BYTES: usize = 16;

/// Serializable guest-only snapshot of a [`WsEepromController`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct WsEepromSaveState {
    pub data: Vec<u8>,
    pub addr_bits: u8,
    pub is_internal: bool,
    pub data_reg: u16,
    pub cmd_reg: u16,
    pub write_enabled: bool,
    pub write_protected: bool,
    pub read_ready: bool,
    pub write_ready: bool,
    pub dirty: bool,
}

/// Clean-room WonderSwan Microwire parallel-register EEPROM controller (`93LC46` / `93LC66` / `93LC86`).
///
/// Register interface (internal `$BA..$BE`, external cart `$C4..$C8`):
/// - `+0/+1`: `DATA` (`u16` LE)
/// - `+2/+3`: `CMD` (`u16` LE) — `128 B`: 6-bit word addr (`op = bits 7..6`); `1 KiB`/`2 KiB`: 10-bit addr (`op = bits 11..10`)
/// - `+4`: `CTRL / STATUS` (`u8`) — write `0x10` READ, `0x20` WRITE, `0x40` CMD, `0x80` internal lock;
///   read bit 0 = read ready, bit 1 = write ready, bit 7 = lock.
#[derive(Clone, Debug)]
pub struct WsEepromController {
    pub data: Vec<u8>,
    pub addr_bits: u8,
    pub is_internal: bool,
    pub data_reg: u16,
    pub cmd_reg: u16,
    pub write_enabled: bool,
    pub write_protected: bool,
    pub read_ready: bool,
    pub write_ready: bool,
    pub dirty: bool,
}

impl WsEepromController {
    /// Creates a new EEPROM controller of `size_bytes` (`128`, `1024`, or `2048`).
    pub fn new(size_bytes: usize, is_internal: bool) -> Self {
        let norm_size = match size_bytes {
            0..=128 => 128,
            129..=1024 => 1024,
            _ => 2048,
        };
        let addr_bits = if norm_size <= 128 { 6 } else { 10 };
        let mut ctrl = Self {
            data: vec![0xFFu8; norm_size],
            addr_bits,
            is_internal,
            data_reg: 0,
            cmd_reg: 0,
            write_enabled: false,
            write_protected: false,
            read_ready: true,
            write_ready: true,
            dirty: false,
        };
        if is_internal {
            ctrl.init_clean_room_owner_profile();
        }
        ctrl
    }

    /// Populates the internal EEPROM owner profile with clean-room deterministic defaults
    /// (`WASMULATOR`, 2000-01-01, splash skipped, max volume — zero proprietary strings).
    pub fn init_clean_room_owner_profile(&mut self) {
        self.data.fill(0x00);
        // Owner name (16 bytes at `$60..$6F`, WonderSwan charset: space=0, '0'..'9'=1..10, 'A'..'Z'=11..36).
        let name = b"WASMULATOR      ";
        for (i, &ch) in name.iter().enumerate() {
            let code = match ch {
                b'0'..=b'9' => ch - b'0' + 1,
                b'A'..=b'Z' => ch - b'A' + 11,
                _ => 0,
            };
            if 0x60 + i < self.data.len() {
                self.data[0x60 + i] = code;
            }
        }
        // Birth year 2000 (BCD 0x20, 0x00), month 0x01, day 0x01, sex 0, blood 0.
        if self.data.len() >= 0x80 {
            self.data[0x70] = 0x20;
            self.data[0x71] = 0x00;
            self.data[0x72] = 0x01;
            self.data[0x73] = 0x01;
            self.data[0x74] = 0x00;
            self.data[0x75] = 0x00;
            // Boot flags / contrast / speaker volume (clean-room post-boot values).
            self.data[0x76] = 0x00;
            self.data[0x77] = 0x03;
            self.data[0x7C] = 0x01;
            self.data[0x7D] = 0x03;
        }
        self.dirty = false;
    }

    /// Resets transient controller registers while preserving stored EEPROM data.
    pub fn reset_interface(&mut self) {
        self.data_reg = 0;
        self.cmd_reg = 0;
        self.write_enabled = false;
        self.write_protected = false;
        self.read_ready = true;
        self.write_ready = true;
    }

    #[inline]
    pub fn word_count(&self) -> usize {
        self.data.len() / 2
    }

    #[inline]
    pub fn read_word(&self, word_addr: usize) -> u16 {
        let count = self.word_count();
        if count == 0 {
            return 0xFFFF;
        }
        let idx = (word_addr % count) * 2;
        u16::from_le_bytes([self.data[idx], self.data[idx + 1]])
    }

    #[inline]
    fn is_word_protected(&self, word_addr: usize) -> bool {
        if !self.is_internal || !self.write_protected {
            return false;
        }
        // Internal EEPROM write-protect covers owner profile words (`$30..=$3F` Mono / `$30..=$7F` Color).
        word_addr >= 0x30
    }

    #[inline]
    pub fn write_word(&mut self, word_addr: usize, val: u16) {
        let count = self.word_count();
        if count == 0 {
            return;
        }
        let wrapped = word_addr % count;
        if self.is_word_protected(wrapped) {
            return;
        }
        let idx = wrapped * 2;
        let [lo, hi] = val.to_le_bytes();
        if self.data[idx] != lo || self.data[idx + 1] != hi {
            self.data[idx] = lo;
            self.data[idx + 1] = hi;
            self.dirty = true;
        }
    }

    #[inline]
    pub fn read_data_lo(&self) -> u8 {
        self.data_reg as u8
    }

    #[inline]
    pub fn read_data_hi(&self) -> u8 {
        (self.data_reg >> 8) as u8
    }

    #[inline]
    pub fn write_data_lo(&mut self, val: u8) {
        self.data_reg = (self.data_reg & 0xFF00) | u16::from(val);
    }

    #[inline]
    pub fn write_data_hi(&mut self, val: u8) {
        self.data_reg = (self.data_reg & 0x00FF) | (u16::from(val) << 8);
    }

    #[inline]
    pub fn read_cmd_lo(&self) -> u8 {
        self.cmd_reg as u8
    }

    #[inline]
    pub fn read_cmd_hi(&self) -> u8 {
        (self.cmd_reg >> 8) as u8
    }

    #[inline]
    pub fn write_cmd_lo(&mut self, val: u8) {
        self.cmd_reg = (self.cmd_reg & 0xFF00) | u16::from(val);
    }

    #[inline]
    pub fn write_cmd_hi(&mut self, val: u8) {
        self.cmd_reg = (self.cmd_reg & 0x00FF) | (u16::from(val) << 8);
    }

    #[inline]
    pub fn read_status(&self) -> u8 {
        let mut s = 0u8;
        if self.read_ready {
            s |= 0x01;
        }
        if self.write_ready {
            s |= 0x02;
        }
        if self.is_internal && self.write_protected {
            s |= 0x80;
        }
        s
    }

    /// Executes an EEPROM control write (`$BE` internal / `$C8` external).
    ///
    /// Real WonderSwan Microwire EEPROM hardware validates the start bit (`1 << (addr_bits + 2)`)
    /// and 2-bit opcode uniformly across strobes:
    /// - `0x10` (READ): `op == 0b10` (READ)
    /// - `0x20` (WRITE): `op == 0b01` (WRITE) or `op == 0b00, ext == 0b01` (WRAL)
    /// - `0x40` (SHORT): `op == 0b00` (`00`=EWDS, `10`=ERAL, `11`=EWEN) or `op == 0b11` (ERASE)
    /// - `0x80`: internal write-protect lock (`$BE`) / external abort (`$C8`)
    /// - Simultaneous control bits (`count_ones() != 1`) abort / no-op.
    pub fn write_ctrl(&mut self, val: u8) {
        if self.is_internal && (val & 0x80) != 0 {
            self.write_protected = true;
        }

        let cmd_bits = val & 0xF0;
        if cmd_bits.count_ones() != 1 {
            return;
        }

        let start_bit: u16 = 1u16 << (self.addr_bits + 2);
        let has_start = (self.cmd_reg & start_bit) != 0;
        let addr_mask: u16 = (1u16 << self.addr_bits) - 1;
        let addr = usize::from(self.cmd_reg & addr_mask);
        let op = ((self.cmd_reg >> self.addr_bits) & 0x03) as u8;
        let ext = ((self.cmd_reg >> (self.addr_bits - 2)) & 0x03) as u8;

        match cmd_bits {
            0x10 => {
                // READ strobe: requires Microwire start bit + READ opcode (`10`)
                if has_start && op == 0b10 {
                    self.data_reg = self.read_word(addr);
                } else {
                    self.data_reg = 0xFFFF;
                }
                self.read_ready = true;
                self.write_ready = true;
            }
            0x20 => {
                // WRITE / WRAL strobe: requires Microwire start bit + WRITE (`01`) or WRAL (`00/01`)
                if has_start && self.write_enabled {
                    if op == 0b01 {
                        self.write_word(addr, self.data_reg);
                    } else if op == 0b00 && ext == 0b01 {
                        let fill_val = self.data_reg;
                        let n = self.word_count();
                        for w in 0..n {
                            self.write_word(w, fill_val);
                        }
                    }
                }
                self.write_ready = true;
            }
            0x40 => {
                // SHORT / ERASE / EWEN / EWDS / ERAL strobe (no 16-bit data phase)
                if has_start {
                    match op {
                        0b00 => match ext {
                            0b00 => self.write_enabled = false, // EWDS
                            0b10 => {
                                // ERAL
                                if self.write_enabled {
                                    let n = self.word_count();
                                    for w in 0..n {
                                        self.write_word(w, 0xFFFF);
                                    }
                                }
                            }
                            0b11 => self.write_enabled = true, // EWEN
                            _ => {}                            // WRAL requires 0x20 WRITE strobe
                        },
                        0b11 if self.write_enabled => {
                            // ERASE
                            self.write_word(addr, 0xFFFF);
                        }
                        _ => {}
                    }
                }
                self.write_ready = true;
            }
            0x80 => {
                // Internal write-protect lock (already latched above) or External Abort
            }
            _ => {}
        }
    }

    pub fn load_raw_bytes(&mut self, bytes: &[u8]) {
        let n = bytes.len().min(self.data.len());
        self.data[..n].copy_from_slice(&bytes[..n]);
        self.dirty = false;
    }

    pub fn save_state(&self) -> WsEepromSaveState {
        WsEepromSaveState {
            data: self.data.clone(),
            addr_bits: self.addr_bits,
            is_internal: self.is_internal,
            data_reg: self.data_reg,
            cmd_reg: self.cmd_reg,
            write_enabled: self.write_enabled,
            write_protected: self.write_protected,
            read_ready: self.read_ready,
            write_ready: self.write_ready,
            dirty: self.dirty,
        }
    }

    pub fn load_state(&mut self, st: &WsEepromSaveState) {
        self.data = st.data.clone();
        self.addr_bits = st.addr_bits;
        self.is_internal = st.is_internal;
        self.data_reg = st.data_reg;
        self.cmd_reg = st.cmd_reg;
        self.write_enabled = st.write_enabled;
        self.write_protected = st.write_protected;
        self.read_ready = st.read_ready;
        self.write_ready = st.write_ready;
        self.dirty = st.dirty;
    }
}

/// Guest-only deterministic SaveState snapshot of [`SeikoS3511aRtc`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct WsRtcSaveState {
    pub present: bool,
    pub status: u8,
    pub year: u8,
    pub month: u8,
    pub day: u8,
    pub dow: u8,
    pub hour: u8,
    pub minute: u8,
    pub second: u8,
    pub alarm_hour: u8,
    pub alarm_minute: u8,
    pub int_ctrl: u8,
    pub cmd_reg: u8,
    pub xfer_buf: [u8; 8],
    pub xfer_len: u8,
    pub xfer_idx: u8,
    pub xfer_is_read: bool,
    pub cycle_accum: u32,
    pub alarm_irq_pending: bool,
    pub dirty: bool,
}

/// Clean-room Seiko **S-3511A** WonderSwan Cartridge Real-Time Clock (`$CA` cmd/status, `$CB` data).
///
/// Strictly deterministic: advances solely from emulated `3.072 MHz` master cycles (never reads
/// host wall-clock time).
#[derive(Clone, Debug)]
pub struct SeikoS3511aRtc {
    pub present: bool,
    /// Status register:
    /// - bit 7 (`0x80`): `POWER` flag (read-only, cleared on status read or reset)
    /// - bit 6 (`0x40`): `24H` mode
    /// - bit 5 (`0x20`): `INT1AE` (Alarm interrupt enable)
    /// - bit 4 (`0x10`): `INT1ME` (Per-minute interrupt enable)
    /// - bit 3 (`0x08`): `INT1FE` (Selected frequency interrupt enable)
    pub status: u8,
    /// Calendar fields in binary (`year`: `0..=99` representing `2000..=2099`).
    pub year: u8,
    pub month: u8,
    pub day: u8,
    pub dow: u8,
    pub hour: u8,
    pub minute: u8,
    pub second: u8,
    pub alarm_hour: u8,
    pub alarm_minute: u8,
    pub int_ctrl: u8,
    pub cmd_reg: u8,
    pub xfer_buf: [u8; 8],
    pub xfer_len: u8,
    pub xfer_idx: u8,
    pub xfer_is_read: bool,
    pub cycle_accum: u32,
    pub alarm_irq_pending: bool,
    pub dirty: bool,
}

impl Default for SeikoS3511aRtc {
    fn default() -> Self {
        Self::new(false)
    }
}

impl SeikoS3511aRtc {
    /// Creates a deterministic RTC initialized to `2000-01-01 00:00:00` (Saturday, 24h mode).
    pub fn new(present: bool) -> Self {
        Self {
            present,
            // Power-on flag (bit 7) + 24-hour mode (bit 6); bit 7 clears on first status read.
            status: if present { 0xC0 } else { 0x40 },
            year: 0,
            month: 1,
            day: 1,
            dow: 6,
            hour: 0,
            minute: 0,
            second: 0,
            alarm_hour: 0,
            alarm_minute: 0,
            int_ctrl: 0,
            cmd_reg: 0x10,
            xfer_buf: [0; 8],
            xfer_len: 0,
            xfer_idx: 0,
            xfer_is_read: false,
            cycle_accum: 0,
            alarm_irq_pending: false,
            dirty: false,
        }
    }

    /// Resets serial command transfer state while keeping calendar time intact.
    pub fn reset_interface(&mut self) {
        self.cmd_reg = 0x10;
        self.xfer_buf = [0; 8];
        self.xfer_len = 0;
        self.xfer_idx = 0;
        self.xfer_is_read = false;
        self.alarm_irq_pending = false;
    }

    /// Performs Seiko S-3511A software reset command (`$CA = 0x10`).
    pub fn soft_reset_clock(&mut self) {
        self.status = 0x40;
        self.year = 0;
        self.month = 1;
        self.day = 1;
        self.dow = 6;
        self.hour = 0;
        self.minute = 0;
        self.second = 0;
        self.alarm_hour = 0;
        self.alarm_minute = 0;
        self.int_ctrl = 0;
        self.cycle_accum = 0;
        self.alarm_irq_pending = false;
        self.dirty = true;
    }

    #[inline]
    const fn to_bcd(v: u8) -> u8 {
        ((v / 10) << 4) | (v % 10)
    }

    #[inline]
    const fn from_bcd(v: u8) -> u8 {
        ((v >> 4) & 0x0F).saturating_mul(10) + (v & 0x0F)
    }

    /// Encodes `hour` (`0..=23`) in Seiko S-3511A BCD format.
    /// Note: Real S-3511A sets bit 7 (`0x80` = PM) for `hour >= 12` in BOTH 12h AND 24h modes.
    #[inline]
    const fn encode_hour_bcd(&self, hour: u8) -> u8 {
        let pm_bit = if hour >= 12 { 0x80 } else { 0x00 };
        if (self.status & 0x40) != 0 {
            Self::to_bcd(hour) | pm_bit
        } else {
            let h12 = match hour % 12 {
                0 => 12,
                h => h,
            };
            Self::to_bcd(h12) | pm_bit
        }
    }

    /// Decodes a Seiko S-3511A BCD hour byte to `0..=23`.
    #[inline]
    fn decode_hour_bcd(&self, raw_h: u8) -> u8 {
        if (self.status & 0x40) != 0 {
            Self::from_bcd(raw_h & 0x3F).min(23)
        } else {
            let pm = (raw_h & 0x80) != 0;
            let h12 = Self::from_bcd(raw_h & 0x1F).clamp(1, 12) % 12;
            if pm {
                h12 + 12
            } else {
                h12
            }
        }
    }

    #[inline]
    const fn days_in_month(year: u8, month: u8) -> u8 {
        match month {
            1 | 3 | 5 | 7 | 8 | 10 | 12 => 31,
            4 | 6 | 9 | 11 => 30,
            2 => {
                if year.is_multiple_of(4) {
                    29
                } else {
                    28
                }
            }
            _ => 30,
        }
    }

    /// Advances calendar deterministically by `master_cycles` (`3.072 MHz`).
    /// Returns `true` if an RTC alarm interrupt fired during this slice.
    #[inline]
    pub fn tick_cycles(&mut self, master_cycles: u32) -> bool {
        if !self.present {
            return false;
        }
        self.cycle_accum = self.cycle_accum.saturating_add(master_cycles);
        let mut fired = false;
        while self.cycle_accum >= WS_MASTER_CLOCK_HZ {
            self.cycle_accum -= WS_MASTER_CLOCK_HZ;
            self.increment_one_second();
            // S-3511A INT1AE alarm enable is bit 5 (`0x20`).
            if (self.status & 0x20) != 0 {
                if self.second == 0
                    && self.hour == self.alarm_hour
                    && self.minute == self.alarm_minute
                {
                    self.alarm_irq_pending = true;
                    fired = true;
                } else if self.hour != self.alarm_hour || self.minute != self.alarm_minute {
                    self.alarm_irq_pending = false;
                }
            } else {
                self.alarm_irq_pending = false;
            }
        }
        fired
    }

    fn increment_one_second(&mut self) {
        self.second += 1;
        if self.second < 60 {
            return;
        }
        self.second = 0;
        self.minute += 1;
        if self.minute < 60 {
            return;
        }
        self.minute = 0;
        self.hour += 1;
        if self.hour < 24 {
            return;
        }
        self.hour = 0;
        self.dow = (self.dow + 1) % 7;
        self.day += 1;
        if self.day <= Self::days_in_month(self.year, self.month) {
            return;
        }
        self.day = 1;
        self.month += 1;
        if self.month <= 12 {
            return;
        }
        self.month = 1;
        self.year = (self.year + 1) % 100;
    }

    /// Reads `$CA` (RTC Command / Status).
    #[inline]
    pub fn read_ctrl(&self) -> u8 {
        if !self.present {
            return 0xFF;
        }
        // Bit 7 = Ready (always ready immediately in instant-transfer emulation).
        0x80 | (self.cmd_reg & 0x1F)
    }

    /// Writes `$CA` (RTC Command).
    pub fn write_ctrl(&mut self, val: u8) {
        if !self.present {
            return;
        }
        self.cmd_reg = val;
        if (val & 0xF0) != 0x10 {
            return;
        }
        let cmd = (val >> 1) & 0x07;
        let is_read = (val & 0x01) != 0;
        self.xfer_idx = 0;
        self.xfer_is_read = is_read;

        match (cmd, is_read) {
            (0, false) => {
                // Reset RTC
                self.soft_reset_clock();
                self.xfer_len = 0;
            }
            (1, false) => {
                // Write 1-byte status register
                self.xfer_len = 1;
            }
            (1, true) => {
                // Read 1-byte status register; POWER flag (bit 7) clears on read
                self.xfer_buf[0] = self.status;
                self.status &= !0x80;
                self.xfer_len = 1;
            }
            (2, false) => {
                // Write 7-byte Date/Time (`0x14`)
                self.xfer_len = 7;
            }
            (2, true) => {
                // Read 7-byte Date/Time (`0x15`, BCD with 24h PM bit 7)
                self.xfer_buf[0] = Self::to_bcd(self.year);
                self.xfer_buf[1] = Self::to_bcd(self.month);
                self.xfer_buf[2] = Self::to_bcd(self.day);
                self.xfer_buf[3] = self.dow & 0x07;
                self.xfer_buf[4] = self.encode_hour_bcd(self.hour);
                self.xfer_buf[5] = Self::to_bcd(self.minute);
                self.xfer_buf[6] = Self::to_bcd(self.second);
                self.xfer_len = 7;
            }
            (3, false) => {
                // Write 3-byte Time-Only `[hour, minute, second]` (`0x16`)
                self.xfer_len = 3;
            }
            (3, true) => {
                // Read 3-byte Time-Only `[hour, minute, second]` (`0x17`)
                self.xfer_buf[0] = self.encode_hour_bcd(self.hour);
                self.xfer_buf[1] = Self::to_bcd(self.minute);
                self.xfer_buf[2] = Self::to_bcd(self.second);
                self.xfer_len = 3;
            }
            (4, false) => {
                // Write INT1 / Alarm (`0x18`): 1 byte in freq/minute mode (`INT1FE`/`INT1ME`),
                // 2 bytes `[hour, minute]` in alarm mode (`INT1AE` / default).
                self.xfer_len = if (self.status & 0x18) != 0 { 1 } else { 2 };
            }
            (4, true) => {
                // Read INT1 / Alarm (`0x19`)
                if (self.status & 0x18) != 0 {
                    self.xfer_buf[0] = self.int_ctrl;
                    self.xfer_len = 1;
                } else {
                    self.xfer_buf[0] = self.encode_hour_bcd(self.alarm_hour);
                    self.xfer_buf[1] = Self::to_bcd(self.alarm_minute);
                    self.xfer_len = 2;
                }
            }
            _ => {
                self.xfer_len = 0;
            }
        }
    }

    /// Reads `$CB` (RTC Data port).
    pub fn read_data(&mut self) -> u8 {
        if !self.present {
            return 0xFF;
        }
        if self.xfer_is_read && self.xfer_idx < self.xfer_len {
            let b = self.xfer_buf[usize::from(self.xfer_idx)];
            self.xfer_idx += 1;
            b
        } else {
            0x00
        }
    }

    /// Writes `$CB` (RTC Data port).
    pub fn write_data(&mut self, val: u8) {
        if !self.present || self.xfer_is_read || self.xfer_idx >= self.xfer_len {
            return;
        }
        self.xfer_buf[usize::from(self.xfer_idx)] = val;
        self.xfer_idx += 1;
        if self.xfer_idx == self.xfer_len {
            let cmd = (self.cmd_reg >> 1) & 0x07;
            match cmd {
                1 => {
                    // Bits 6..3 (`24H`, `INT1AE`, `INT1ME`, `INT1FE`) are writable; bit 7 (`POWER`) is RO.
                    self.status = (self.status & 0x80) | (self.xfer_buf[0] & 0x78);
                    if (self.status & 0x20) == 0 {
                        self.alarm_irq_pending = false;
                    }
                    self.dirty = true;
                }
                2 => {
                    self.year = Self::from_bcd(self.xfer_buf[0]).min(99);
                    self.month = Self::from_bcd(self.xfer_buf[1]).clamp(1, 12);
                    let max_d = Self::days_in_month(self.year, self.month);
                    self.day = Self::from_bcd(self.xfer_buf[2]).clamp(1, max_d);
                    self.dow = self.xfer_buf[3] % 7;
                    self.hour = self.decode_hour_bcd(self.xfer_buf[4]);
                    self.minute = Self::from_bcd(self.xfer_buf[5] & 0x7F).min(59);
                    self.second = Self::from_bcd(self.xfer_buf[6] & 0x7F).min(59);
                    self.dirty = true;
                }
                3 => {
                    // 3-byte Time-Only write (`0x16`)
                    self.hour = self.decode_hour_bcd(self.xfer_buf[0]);
                    self.minute = Self::from_bcd(self.xfer_buf[1] & 0x7F).min(59);
                    self.second = Self::from_bcd(self.xfer_buf[2] & 0x7F).min(59);
                    self.dirty = true;
                }
                4 => {
                    // INT1 / Alarm write (`0x18`)
                    if self.xfer_len == 1 {
                        self.int_ctrl = self.xfer_buf[0];
                    } else {
                        self.alarm_hour = self.decode_hour_bcd(self.xfer_buf[0]);
                        self.alarm_minute = Self::from_bcd(self.xfer_buf[1] & 0x7F).min(59);
                        self.alarm_irq_pending = false;
                    }
                    self.dirty = true;
                }
                _ => {}
            }
        }
    }

    /// Serializes a compact 16-byte tagged RTC persistence tail for Slot 1 saves.
    pub fn export_tail_bytes(&self) -> [u8; WS_RTC_TAIL_BYTES] {
        let mut out = [0u8; WS_RTC_TAIL_BYTES];
        out[0..4].copy_from_slice(&WS_RTC_TAIL_MAGIC);
        out[4] = self.status;
        out[5] = self.year;
        out[6] = self.month;
        out[7] = self.day;
        out[8] = self.dow;
        out[9] = self.hour;
        out[10] = self.minute;
        out[11] = self.second;
        out[12] = self.alarm_hour;
        out[13] = self.alarm_minute;
        let cyc_div = (self.cycle_accum / 64) as u16;
        out[14..16].copy_from_slice(&cyc_div.to_le_bytes());
        out
    }

    /// Restores calendar state from a 16-byte tagged `WSRT` tail if magic matches.
    pub fn load_tail_bytes(&mut self, tail: &[u8]) -> bool {
        if tail.len() < WS_RTC_TAIL_BYTES || tail[0..4] != WS_RTC_TAIL_MAGIC {
            return false;
        }
        self.status = tail[4];
        self.year = tail[5].min(99);
        self.month = tail[6].clamp(1, 12);
        let max_d = Self::days_in_month(self.year, self.month);
        self.day = tail[7].clamp(1, max_d);
        self.dow = tail[8] % 7;
        self.hour = tail[9].min(23);
        self.minute = tail[10].min(59);
        self.second = tail[11].min(59);
        self.alarm_hour = tail[12].min(23);
        self.alarm_minute = tail[13].min(59);
        let cyc_div = u16::from_le_bytes([tail[14], tail[15]]);
        self.cycle_accum = u32::from(cyc_div) * 64;
        self.dirty = false;
        true
    }

    pub fn save_state(&self) -> WsRtcSaveState {
        WsRtcSaveState {
            present: self.present,
            status: self.status,
            year: self.year,
            month: self.month,
            day: self.day,
            dow: self.dow,
            hour: self.hour,
            minute: self.minute,
            second: self.second,
            alarm_hour: self.alarm_hour,
            alarm_minute: self.alarm_minute,
            int_ctrl: self.int_ctrl,
            cmd_reg: self.cmd_reg,
            xfer_buf: self.xfer_buf,
            xfer_len: self.xfer_len,
            xfer_idx: self.xfer_idx,
            xfer_is_read: self.xfer_is_read,
            cycle_accum: self.cycle_accum,
            alarm_irq_pending: self.alarm_irq_pending,
            dirty: self.dirty,
        }
    }

    pub fn load_state(&mut self, st: &WsRtcSaveState) {
        self.present = st.present;
        self.status = st.status;
        self.year = st.year;
        self.month = st.month;
        self.day = st.day;
        self.dow = st.dow;
        self.hour = st.hour;
        self.minute = st.minute;
        self.second = st.second;
        self.alarm_hour = st.alarm_hour;
        self.alarm_minute = st.alarm_minute;
        self.int_ctrl = st.int_ctrl;
        self.cmd_reg = st.cmd_reg;
        self.xfer_buf = st.xfer_buf;
        self.xfer_len = st.xfer_len;
        self.xfer_idx = st.xfer_idx;
        self.xfer_is_read = st.xfer_is_read;
        self.cycle_accum = st.cycle_accum;
        self.alarm_irq_pending = st.alarm_irq_pending;
        self.dirty = st.dirty;
    }
}
