// SPDX-License-Identifier: MIT
//! Clean-room NDS Local Loopback Wi-Fi Stub (`$0480_0000..$0480_FFFF`).
//!
//! Responds cleanly to hardware Baseband/RF/MAC probes, `W_POWER*`, `W_MODE*`, `W_RANDOM`,
//! `W_IF`/`W_IE`, microsecond timers, and loopback TX/scan requests so commercial and homebrew
//! games checking Wi-Fi presence proceed without stalling.

use serde::{Deserialize, Serialize};

/// Size of onboard NDS Wi-Fi RAM (`8 KiB` at `$0480_4000..$0480_5FFF`).
pub const WIFI_RAM_BYTES: usize = 8 * 1024;
/// Standard NDS Wi-Fi hardware ID (`W_ID` = `0x1440`).
pub const WIFI_HARDWARE_ID: u16 = 0x1440;

/// Wi-Fi interrupt flag bits (`W_IF` / `W_IE`).
pub mod wifi_irq {
    pub const RX_COMPLETE: u16 = 1 << 0;
    pub const TX_COMPLETE: u16 = 1 << 1;
    pub const RX_EVENT_INC: u16 = 1 << 2;
    pub const TX_ERROR_INC: u16 = 1 << 3;
    pub const RX_COUNT_OVERFLOW: u16 = 1 << 4;
    pub const TX_START: u16 = 1 << 7;
    pub const POST_BEACON: u16 = 1 << 13;
    pub const BEACON_TIMER: u16 = 1 << 14;
    pub const WAKEUP: u16 = 1 << 15;
}

/// Clean-room Local Loopback Wi-Fi hardware register & RAM stub (`$0480_0000..$0480_FFFF`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct NdsWifiStub {
    pub w_mode_rst: u16,
    pub w_mode_wep: u16,
    pub w_if: u16,
    pub w_ie: u16,
    pub w_macaddr: [u16; 3],
    pub w_bssid: [u16; 3],
    pub w_aid_low: u16,
    pub w_aid_full: u16,
    pub w_tx_retrylimit: u16,
    pub w_rxcnt: u16,
    pub w_wepcnt: u16,
    pub w_power_us: u16,
    pub w_power_tx: u16,
    pub w_powerstate: u16,
    pub w_powerforce: u16,
    pub w_random: u16,
    pub w_rxbuf_begin: u16,
    pub w_rxbuf_end: u16,
    pub w_rxbuf_wrcsr: u16,
    pub w_rxbuf_wr_addr: u16,
    pub w_rxbuf_rd_addr: u16,
    pub w_rxbuf_readcsr: u16,
    pub w_rxbuf_count: u16,
    pub w_rxbuf_gap: u16,
    pub w_rxbuf_gapdisp: u16,
    #[serde(default)]
    pub w_txbuf_wr_addr: u16,
    #[serde(default)]
    pub w_txbuf_count: u16,
    #[serde(default)]
    pub w_txbuf_gap: u16,
    #[serde(default)]
    pub w_txbuf_cmd: u16,
    #[serde(default)]
    pub w_txbuf_loc: [u16; 3],
    pub w_txreq: u16,
    pub w_txstat: u16,
    pub w_us_countcnt: u16,
    pub w_us_comparecnt: u16,
    pub w_us_count: u64,
    pub w_us_compare: u64,
    #[serde(default)]
    pub w_config_122: u16,
    #[serde(default)]
    pub w_config_124: u16,
    #[serde(default)]
    pub w_config_128: u16,
    #[serde(default)]
    pub w_config_130: u16,
    #[serde(default)]
    pub w_config_132: u16,
    #[serde(default)]
    pub w_post_beacon: u16,
    pub w_bb_write: u16,
    pub w_bb_read: u16,
    pub w_rf_cnt: u16,
    pub w_rf_data1: u16,
    pub w_rf_data2: u16,
    pub w_config: [u16; 16],
    /// Baseband 256-byte register bank (`bb_regs[0x00] = 0x6D` chip ID).
    pub bb_regs: Vec<u8>,
    /// 8 KiB Wi-Fi RAM (`$0480_4000..$0480_5FFF`).
    pub wifi_ram: Vec<u8>,
}

impl Default for NdsWifiStub {
    fn default() -> Self {
        Self::new()
    }
}

impl NdsWifiStub {
    pub fn new() -> Self {
        let mut bb_regs = vec![0u8; 256];
        // Standard NDS Baseband chip identifier so init probes pass cleanly.
        bb_regs[0x00] = 0x6D;
        bb_regs[0x4D] = 0x00;
        bb_regs[0x5D] = 0x01;
        bb_regs[0x64] = 0xFF;

        Self {
            w_mode_rst: 0,
            w_mode_wep: 0,
            w_if: 0,
            w_ie: 0,
            // Neutral locally-administered MAC (`02:57:4D:4C:54:01`)
            w_macaddr: [0x5702, 0x4C4D, 0x0154],
            w_bssid: [0; 3],
            w_aid_low: 0,
            w_aid_full: 0,
            w_tx_retrylimit: 0x0707,
            w_rxcnt: 0,
            w_wepcnt: 0,
            w_power_us: 0x0001,
            w_power_tx: 0,
            w_powerstate: 0x0200, // Powered / idle ready
            w_powerforce: 0,
            w_random: 0x05A3,
            w_rxbuf_begin: 0x4000,
            w_rxbuf_end: 0x4800,
            w_rxbuf_wrcsr: 0,
            w_rxbuf_wr_addr: 0,
            w_rxbuf_rd_addr: 0,
            w_rxbuf_readcsr: 0,
            w_rxbuf_count: 0,
            w_rxbuf_gap: 0,
            w_rxbuf_gapdisp: 0,
            w_txbuf_wr_addr: 0,
            w_txbuf_count: 0,
            w_txbuf_gap: 0,
            w_txbuf_cmd: 0,
            w_txbuf_loc: [0; 3],
            w_txreq: 0,
            w_txstat: 0,
            w_us_countcnt: 0,
            w_us_comparecnt: 0,
            w_us_count: 0,
            w_us_compare: 0,
            w_config_122: 0,
            w_config_124: 0,
            w_config_128: 0,
            w_config_130: 0,
            w_config_132: 0,
            w_post_beacon: 0,
            w_bb_write: 0,
            w_bb_read: 0,
            w_rf_cnt: 0,
            w_rf_data1: 0,
            w_rf_data2: 0,
            w_config: [0; 16],
            bb_regs,
            wifi_ram: vec![0u8; WIFI_RAM_BYTES],
        }
    }

    pub fn reset(&mut self) {
        *self = Self::new();
    }

    /// Returns `true` when any enabled Wi-Fi interrupt flag is pending (`(W_IF & W_IE) != 0`).
    #[inline]
    pub const fn pending_irq(&self) -> bool {
        (self.w_if & self.w_ie) != 0
    }

    /// Advances the internal Wi-Fi microsecond counter (drives clean scan/beacon timeouts).
    pub fn tick_us(&mut self, delta_us: u64) {
        if (self.w_us_countcnt & 1) == 0 || delta_us == 0 {
            return;
        }
        let prev = self.w_us_count;
        self.w_us_count = self.w_us_count.wrapping_add(delta_us);
        if (self.w_us_comparecnt & 1) != 0
            && prev < self.w_us_compare
            && self.w_us_count >= self.w_us_compare
        {
            self.w_if |= wifi_irq::BEACON_TIMER;
        }
    }

    /// Steps the clean-room 11-bit LFSR used by `W_RANDOM` (`$0480_0044`).
    #[inline]
    fn step_random(&mut self) -> u16 {
        let mut r = self.w_random & 0x07FF;
        if r == 0 {
            r = 0x05A3;
        }
        let fb = ((r >> 10) ^ (r >> 8)) & 1;
        r = ((r << 1) | fb) & 0x07FF;
        self.w_random = r;
        r
    }

    /// Completes any TX slot that is both enabled in `W_TXREQ` and armed (bit 15 set)
    /// in its corresponding `W_TXBUF_*` register.
    ///
    /// Hardware keeps `W_TXREQ_READ` bits latched until explicitly cleared via
    /// `W_TXREQ_RESET` (`0x0AC`), so this only clears bit 15 on each completed buffer
    /// register and never clears `w_txreq` or raises a spurious `TX_COMPLETE` IRQ for
    /// unarmed slots.
    fn try_complete_armed_tx(&mut self) {
        let txreq = self.w_txreq;
        let [loc1, loc2, loc3] = &mut self.w_txbuf_loc;
        let slots: [(u16, &mut u16); 4] = [
            (0x0001, loc1),                  // LOC1 (0x0A0)
            (0x0002, &mut self.w_txbuf_cmd), // CMD  (0x090)
            (0x0004, loc2),                  // LOC2 (0x0A4)
            (0x0008, loc3),                  // LOC3 (0x0A8)
        ];
        let mut completed = false;
        for (slot_bit, buf_reg) in slots {
            if (txreq & slot_bit) != 0 && (*buf_reg & 0x8000) != 0 {
                *buf_reg &= !0x8000;
                completed = true;
            }
        }
        if completed {
            self.w_txstat = 0x0001;
            self.w_if |= wifi_irq::TX_COMPLETE;
        }
    }

    /// Reads a 16-bit register or Wi-Fi RAM word at offset `addr & 0xFFFF` (`$0480_0000..$0480_FFFF`).
    pub fn read16(&mut self, offset: u32) -> u16 {
        // Mirror `$0480_8000..$0480_FFFF` -> `$0480_0000..$0480_7FFF`
        let off = (offset & 0x7FFE) as usize;
        // 8 KiB Wi-Fi RAM (`0x4000..0x5FFF`, mirrored at `0x6000..0x7FFF` / `0xC000..0xFFFF`)
        if (0x4000..0x8000).contains(&off) {
            let ram_off = off & (WIFI_RAM_BYTES - 1);
            return u16::from_le_bytes([self.wifi_ram[ram_off], self.wifi_ram[ram_off + 1]]);
        }

        let reg = off & 0x0FFF;
        match reg {
            0x000 => WIFI_HARDWARE_ID,
            0x004 => self.w_mode_rst,
            0x006 => self.w_mode_wep & 0x003F,
            0x010 => self.w_if,
            0x012 => self.w_ie,
            0x018 => self.w_macaddr[0],
            0x01A => self.w_macaddr[1],
            0x01C => self.w_macaddr[2],
            0x020 => self.w_bssid[0],
            0x022 => self.w_bssid[1],
            0x024 => self.w_bssid[2],
            0x028 => self.w_aid_low & 0x000F,
            0x02A => self.w_aid_full & 0x07FF,
            0x02C => self.w_tx_retrylimit,
            0x030 => self.w_rxcnt,
            0x032 => self.w_wepcnt,
            0x034 => self.w_rxbuf_wr_addr & 0x0FFE,
            0x036 => self.w_power_us,
            0x038 => self.w_power_tx,
            0x03C => self.w_powerstate,
            0x040 => self.w_powerforce,
            0x044 => self.step_random(),
            0x050 => self.w_rxbuf_begin,
            0x052 => self.w_rxbuf_end,
            0x054 => self.w_rxbuf_wrcsr,
            0x056 => self.w_rxbuf_wr_addr & 0x0FFE,
            0x058 => self.w_rxbuf_rd_addr & 0x1FFE,
            0x05A => self.w_rxbuf_readcsr & 0x0FFE,
            0x05C => self.w_rxbuf_count & 0x0FFF,
            0x060 => self.w_rxbuf_rd_addr & 0x1FFE, // W_RXBUF_RD_DATA stub
            0x062 => self.w_rxbuf_gap & 0x1FFE,
            0x064 => self.w_rxbuf_gapdisp & 0x0FFF,
            0x068 => self.w_txbuf_wr_addr & 0x1FFE,
            0x06C => self.w_txbuf_count & 0x0FFF,
            0x074 => self.w_txbuf_gap & 0x1FFE,
            0x090 => self.w_txbuf_cmd,
            0x0A0 => self.w_txbuf_loc[0],
            0x0A4 => self.w_txbuf_loc[1],
            0x0A8 => self.w_txbuf_loc[2],
            0x0B0 => (self.w_txreq & 0x000F) | 0x0010, // W_TXREQ_READ (bit 4 always 1)
            0x0B6 => 0x0000, // W_TXBUSY: loopback TX completes immediately
            0x0B8 => self.w_txstat,
            0x0E8 => self.w_us_countcnt,
            0x0EA => self.w_us_comparecnt,
            0x0F8 => (self.w_us_count & 0xFFFF) as u16,
            0x0FA => ((self.w_us_count >> 16) & 0xFFFF) as u16,
            0x0FC => ((self.w_us_count >> 32) & 0xFFFF) as u16,
            0x0FE => ((self.w_us_count >> 48) & 0xFFFF) as u16,
            0x122 => self.w_config_122,
            0x124 => self.w_config_124,
            0x128 => self.w_config_128,
            0x130 => self.w_config_130 & 0x0FFF,
            0x132 => self.w_config_132 & 0x8FFF,
            0x134 => self.w_post_beacon,
            0x140..=0x156 => {
                let idx = (reg - 0x140) >> 1;
                self.w_config.get(idx).copied().unwrap_or(0)
            }
            0x15A => self.w_bb_write,
            0x15C => self.w_bb_read,
            0x15E => 0x0000, // W_BB_BUSY = ready
            0x17C => self.w_rf_data2,
            0x17E => self.w_rf_data1,
            0x180 => 0x0000, // W_RF_BUSY = ready
            0x184 => self.w_rf_cnt,
            0x19C => 0x0000, // W_RF_STATUS = idle/ready
            _ => 0,
        }
    }

    /// Writes a 16-bit register or Wi-Fi RAM word at offset `addr & 0xFFFF`.
    pub fn write16(&mut self, offset: u32, val: u16) {
        // Mirror `$0480_8000..$0480_FFFF` -> `$0480_0000..$0480_7FFF`
        let off = (offset & 0x7FFE) as usize;
        if (0x4000..0x8000).contains(&off) {
            let ram_off = off & (WIFI_RAM_BYTES - 1);
            let le = val.to_le_bytes();
            self.wifi_ram[ram_off] = le[0];
            self.wifi_ram[ram_off + 1] = le[1];
            return;
        }

        let reg = off & 0x0FFF;
        match reg {
            0x004 => self.w_mode_rst = val,
            0x006 => self.w_mode_wep = val & 0x003F,
            // W_IF: write 1 bits to acknowledge/clear flags
            0x010 => self.w_if &= !val,
            0x012 => self.w_ie = val,
            0x018 => self.w_macaddr[0] = val,
            0x01A => self.w_macaddr[1] = val,
            0x01C => self.w_macaddr[2] = val,
            0x020 => self.w_bssid[0] = val,
            0x022 => self.w_bssid[1] = val,
            0x024 => self.w_bssid[2] = val,
            0x028 => self.w_aid_low = val & 0x000F,
            0x02A => self.w_aid_full = val & 0x07FF,
            0x02C => self.w_tx_retrylimit = val,
            0x030 => self.w_rxcnt = val,
            0x032 => self.w_wepcnt = val,
            0x036 => {
                self.w_power_us = val;
                if (val & 1) == 0 {
                    // Powered on: assert ready state (`0x0000` active or `0x0200` awake)
                    self.w_powerstate = 0x0000;
                }
            }
            0x038 => self.w_power_tx = val,
            0x03C => {
                // Bit 0 requests wakeup -> clear sleep bit 9 and raise wakeup IRQ
                if (val & 0x0001) != 0 {
                    self.w_powerstate = 0x0000;
                    self.w_if |= wifi_irq::WAKEUP;
                }
            }
            0x040 => {
                self.w_powerforce = val;
                if (val & 0x8000) != 0 {
                    self.w_powerstate = if (val & 1) != 0 { 0x0200 } else { 0x0000 };
                }
            }
            0x050 => self.w_rxbuf_begin = val,
            0x052 => self.w_rxbuf_end = val,
            0x056 => self.w_rxbuf_wr_addr = val & 0x0FFE,
            0x058 => self.w_rxbuf_rd_addr = val & 0x1FFE,
            0x05A => self.w_rxbuf_readcsr = val & 0x0FFE,
            0x05C => self.w_rxbuf_count = val & 0x0FFF,
            0x062 => self.w_rxbuf_gap = val & 0x1FFE,
            0x064 => self.w_rxbuf_gapdisp = val & 0x0FFF,
            0x068 => self.w_txbuf_wr_addr = val & 0x1FFE,
            0x06C => self.w_txbuf_count = val & 0x0FFF,
            0x074 => self.w_txbuf_gap = val & 0x1FFE,
            0x090 => {
                self.w_txbuf_cmd = val;
                self.try_complete_armed_tx();
            }
            0x0A0 => {
                self.w_txbuf_loc[0] = val;
                self.try_complete_armed_tx();
            }
            0x0A4 => {
                self.w_txbuf_loc[1] = val;
                self.try_complete_armed_tx();
            }
            0x0A8 => {
                self.w_txbuf_loc[2] = val;
                self.try_complete_armed_tx();
            }
            0x0AC => self.w_txreq &= !(val & 0x000F),
            0x0AE => {
                self.w_txreq |= val & 0x000F;
                self.try_complete_armed_tx();
            }
            0x0E8 => self.w_us_countcnt = val,
            0x0EA => self.w_us_comparecnt = val,
            0x0F0 => self.w_us_compare = (self.w_us_compare & !0xFFFF) | (val as u64),
            0x0F2 => {
                self.w_us_compare = (self.w_us_compare & !(0xFFFFu64 << 16)) | ((val as u64) << 16)
            }
            0x0F4 => {
                self.w_us_compare = (self.w_us_compare & !(0xFFFFu64 << 32)) | ((val as u64) << 32)
            }
            0x0F6 => {
                self.w_us_compare = (self.w_us_compare & !(0xFFFFu64 << 48)) | ((val as u64) << 48)
            }
            0x122 => self.w_config_122 = val,
            0x124 => self.w_config_124 = val,
            0x128 => self.w_config_128 = val,
            0x130 => self.w_config_130 = val & 0x0FFF,
            0x132 => self.w_config_132 = val & 0x8FFF,
            0x134 => self.w_post_beacon = val,
            0x140..=0x156 => {
                let idx = (reg - 0x140) >> 1;
                if let Some(slot) = self.w_config.get_mut(idx) {
                    *slot = val;
                }
            }
            // Baseband register transfer (`W_BB_CNT`):
            // bits 0..7 = BB register index, bits 12..15 = direction (5 = write, 6 = read)
            0x158 => {
                let idx = (val & 0xFF) as usize;
                let dir = (val >> 12) & 0x0F;
                match dir {
                    5 => {
                        // Preserve read-only BB chip ID at index 0x00
                        if idx != 0x00 && idx < self.bb_regs.len() {
                            self.bb_regs[idx] = (self.w_bb_write & 0xFF) as u8;
                        }
                    }
                    6 => {
                        self.w_bb_read = self.bb_regs.get(idx).copied().unwrap_or(0) as u16;
                    }
                    _ => {}
                }
            }
            0x15A => self.w_bb_write = val & 0xFF,
            0x17C => self.w_rf_data2 = val,
            0x17E => self.w_rf_data1 = val,
            0x184 => self.w_rf_cnt = val,
            // W_IF_SET (`0x21C`) allows software/self-test to force IRQ flags
            0x21C => self.w_if |= val,
            _ => {}
        }
    }

    #[inline]
    pub fn read32(&mut self, offset: u32) -> u32 {
        let a = offset & !3;
        let lo = self.read16(a) as u32;
        let hi = self.read16(a + 2) as u32;
        lo | (hi << 16)
    }

    #[inline]
    pub fn write32(&mut self, offset: u32, val: u32) {
        let a = offset & !3;
        self.write16(a, (val & 0xFFFF) as u16);
        self.write16(a + 2, ((val >> 16) & 0xFFFF) as u16);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wifi_stub_init_bb_rf_random_loopback_tx_and_savestate() {
        let mut wifi = NdsWifiStub::new();

        // Hardware ID & Baseband chip ID probe (`0x00` -> `0x6D`)
        assert_eq!(wifi.read16(0x000), WIFI_HARDWARE_ID);
        wifi.write16(0x158, 0x6000); // Read BB reg 0x00
        assert_eq!(wifi.read16(0x15E), 0); // Not busy
        assert_eq!(wifi.read16(0x15C), 0x6D);

        // Baseband register write + readback
        wifi.write16(0x15A, 0xAB);
        wifi.write16(0x158, 0x5012); // Write BB reg 0x12
        wifi.write16(0x158, 0x6012); // Read BB reg 0x12
        assert_eq!(wifi.read16(0x15C), 0xAB);

        // W_RANDOM produces non-constant deterministic sequence
        let r0 = wifi.read16(0x044);
        let r1 = wifi.read16(0x044);
        let r2 = wifi.read16(0x044);
        assert_ne!(r0, r1);
        assert_ne!(r1, r2);

        // Power wake + loopback TX raises IRQ when W_IE enabled
        wifi.write16(0x012, wifi_irq::TX_COMPLETE | wifi_irq::WAKEUP);
        wifi.write16(0x03C, 0x0001); // Wakeup
        assert!(wifi.pending_irq());
        wifi.write16(0x010, wifi_irq::WAKEUP); // Ack
        assert!(!wifi.pending_irq());

        // Enabling TXREQ without an armed buffer must NOT raise TX_COMPLETE
        wifi.write16(0x0AE, 0x0001); // Enable LOC1 slot
        assert!(!wifi.pending_irq());
        assert_eq!(wifi.read16(0x0B0), 0x0011); // W_TXREQ_READ latches bit 0 + always-1 bit 4
        assert_eq!(wifi.read16(0x0B6), 0x0000); // W_TXBUSY: ready

        // Arming W_TXBUF_LOC1 completes TX, clears bit 15, raises TX_COMPLETE, keeps TXREQ latched
        wifi.write16(0x0A0, 0x8000 | 0x0100);
        assert!(wifi.pending_irq());
        assert_eq!(wifi.read16(0x0A0), 0x0100);
        assert_eq!(wifi.read16(0x0B0), 0x0011);
        assert_eq!(wifi.read16(0x0B6), 0x0000);
        assert_eq!(wifi.read16(0x0B8), 0x0001);
        wifi.write16(0x010, wifi_irq::TX_COMPLETE);
        assert!(!wifi.pending_irq());
        wifi.write16(0x0AC, 0x0001); // Clear LOC1 TXREQ bit
        assert_eq!(wifi.read16(0x0B0), 0x0010);

        // Wi-Fi RAM read/write (including 0x8000 mirror -> 0xC000) & microsecond scan timer
        wifi.write32(0x4010, 0x1234_5678);
        assert_eq!(wifi.read32(0x4010), 0x1234_5678);
        assert_eq!(wifi.read32(0xC010), 0x1234_5678);
        wifi.write16(0x0E8, 1);
        wifi.write16(0x0EA, 1);
        wifi.write16(0x0F0, 100);
        wifi.write16(0x012, wifi_irq::BEACON_TIMER);
        wifi.tick_us(150);
        assert!(wifi.pending_irq());

        // Populate newly added MAC registers before SaveState round-trip
        wifi.write16(0x068, 0x1FFE);
        wifi.write16(0x06C, 0x0ABC);
        wifi.write16(0x074, 0x1234);
        wifi.write16(0x122, 0xCAFE);
        wifi.write16(0x124, 0xBEEF);
        wifi.write16(0x128, 0xDEAD);
        wifi.write16(0x130, 0x0555);
        wifi.write16(0x132, 0x8AAA);
        wifi.write16(0x134, 0x4321);

        // Serde SaveState round-trip
        let encoded = postcard::to_allocvec(&wifi).unwrap();
        let decoded: NdsWifiStub = postcard::from_bytes(&encoded).unwrap();
        assert_eq!(decoded, wifi);
    }

    #[test]
    fn wifi_stub_nitro_sdk_wl_init_27_reg_mac_self_test() {
        /// Exact 27-register table verified by NITRO-SDK `WL_Init` MAC self-test.
        const WL_INIT_MAC_REGS: [(u32, u16); 27] = [
            (0x0006, 0x003F), // W_MODE_WEP
            (0x0018, 0xFFFF), // W_MACADDR[0]
            (0x001A, 0xFFFF), // W_MACADDR[1]
            (0x001C, 0xFFFF), // W_MACADDR[2]
            (0x0020, 0xFFFF), // W_BSSID[0]
            (0x0022, 0xFFFF), // W_BSSID[1]
            (0x0024, 0xFFFF), // W_BSSID[2]
            (0x002A, 0x07FF), // W_AID_FULL
            (0x0050, 0xFFFF), // W_RXBUF_BEGIN
            (0x0052, 0xFFFF), // W_RXBUF_END
            (0x0056, 0x0FFE), // W_RXBUF_WR_ADDR
            (0x0058, 0x1FFE), // W_RXBUF_RD_ADDR
            (0x005A, 0x0FFE), // W_RXBUF_READCSR
            (0x005C, 0x0FFF), // W_RXBUF_COUNT
            (0x0062, 0x1FFE), // W_RXBUF_GAP
            (0x0064, 0x0FFF), // W_RXBUF_GAPDISP
            (0x0068, 0x1FFE), // W_TXBUF_WR_ADDR
            (0x006C, 0x0FFF), // W_TXBUF_COUNT
            (0x0074, 0x1FFE), // W_TXBUF_GAP
            (0x0122, 0xFFFF), // W_CONFIG_122
            (0x0124, 0xFFFF), // W_CONFIG_124
            (0x0128, 0xFFFF), // W_CONFIG_128
            (0x0130, 0x0FFF), // W_CONFIG_130
            (0x0132, 0x8FFF), // W_CONFIG_132
            (0x0134, 0xFFFF), // W_POST_BEACON
            (0x0140, 0xFFFF), // W_CONFIG[0]
            (0x0142, 0xFFFF), // W_CONFIG[1]
        ];

        let mut wifi = NdsWifiStub::new();

        // Uniform pattern passes: 0xFFFF, 0x5A5A, 0xA5A5, 0x0000 via 0x0480_8000 mirror
        for &pattern in &[0xFFFFu16, 0x5A5A, 0xA5A5, 0x0000] {
            for &(reg, _) in &WL_INIT_MAC_REGS {
                wifi.write16(0x8000 | reg, pattern);
            }
            for &(reg, mask) in &WL_INIT_MAC_REGS {
                let expected = pattern & mask;
                assert_eq!(
                    wifi.read16(0x8000 | reg),
                    expected,
                    "mirror readback mismatch at reg 0x{reg:04X} for pattern 0x{pattern:04X}"
                );
                assert_eq!(
                    wifi.read16(reg),
                    expected,
                    "base readback mismatch at reg 0x{reg:04X} for pattern 0x{pattern:04X}"
                );
            }
        }

        // Distinct per-register pass (`0x1234 + i * 0x1234`) verifies zero aliasing across all 27 regs
        for (i, &(reg, _)) in WL_INIT_MAC_REGS.iter().enumerate() {
            let pattern = 0x1234u16.wrapping_add((i as u16).wrapping_mul(0x1234));
            wifi.write16(0x8000 | reg, pattern);
        }
        for (i, &(reg, mask)) in WL_INIT_MAC_REGS.iter().enumerate() {
            let pattern = 0x1234u16.wrapping_add((i as u16).wrapping_mul(0x1234));
            assert_eq!(
                wifi.read16(0x8000 | reg),
                pattern & mask,
                "distinct pattern mismatch at reg 0x{reg:04X} (index {i})"
            );
        }

        // Final zeroing pass
        for &(reg, _) in &WL_INIT_MAC_REGS {
            wifi.write16(0x8000 | reg, 0x0000);
        }
        for &(reg, _) in &WL_INIT_MAC_REGS {
            assert_eq!(wifi.read16(0x8000 | reg), 0x0000);
        }
    }

    #[test]
    fn wifi_stub_txreq_arming_and_no_spurious_tx_complete_irq() {
        let mut wifi = NdsWifiStub::new();
        wifi.write16(0x012, wifi_irq::TX_COMPLETE);

        // Initial W_TXREQ_READ always has bit 4 set (`0x0010`), W_TXBUSY is 0
        assert_eq!(wifi.read16(0x0B0), 0x0010);
        assert_eq!(wifi.read16(0x0B6), 0x0000);

        // Order of Ecclesia ISR scenario: setting W_TXREQ_SET = 0x0002 with no armed buffer
        // latches W_TXREQ_READ = 0x0012 and must NOT raise TX_COMPLETE.
        wifi.write16(0x0AE, 0x0002);
        assert_eq!(wifi.read16(0x0B0), 0x0012);
        assert_eq!(wifi.read16(0x0B6), 0x0000);
        assert!(!wifi.pending_irq());
        assert_eq!(wifi.read16(0x010) & wifi_irq::TX_COMPLETE, 0);

        // Arming W_TXBUF_CMD (`0x090`) completes TX, clears bit 15, sets TX_COMPLETE & TXSTAT,
        // and preserves W_TXREQ_READ == 0x0012.
        wifi.write16(0x090, 0x8000 | 0x0240);
        assert!(wifi.pending_irq());
        assert_eq!(
            wifi.read16(0x010) & wifi_irq::TX_COMPLETE,
            wifi_irq::TX_COMPLETE
        );
        assert_eq!(wifi.read16(0x090), 0x0240);
        assert_eq!(wifi.read16(0x0B8), 0x0001);
        assert_eq!(wifi.read16(0x0B0), 0x0012);
        assert_eq!(wifi.read16(0x0B6), 0x0000);

        // After acking W_IF, writing W_TXREQ_SET = 0x0002 again must NOT re-trigger TX_COMPLETE
        wifi.write16(0x010, wifi_irq::TX_COMPLETE);
        assert!(!wifi.pending_irq());
        wifi.write16(0x0AE, 0x0002);
        assert!(!wifi.pending_irq());
        assert_eq!(wifi.read16(0x0B0), 0x0012);

        // Clearing bit 1 via W_TXREQ_RESET restores 0x0010 (bit 4 stays 1)
        wifi.write16(0x0AC, 0x0002);
        assert_eq!(wifi.read16(0x0B0), 0x0010);

        // Verify all 4 TX slots when armed BEFORE W_TXREQ_SET, including 0x0A8 == W_TXBUF_LOC3
        const TX_SLOTS: [(u16, u32, u16); 4] = [
            (0x0001, 0x0A0, 0x0110), // LOC1
            (0x0002, 0x090, 0x0220), // CMD
            (0x0004, 0x0A4, 0x0330), // LOC2
            (0x0008, 0x0A8, 0x0440), // LOC3 (must not alias W_TXREQ)
        ];
        for &(slot_bit, buf_reg, addr) in &TX_SLOTS {
            // Arming buffer while W_TXREQ bit is clear leaves bit 15 armed and raises no IRQ
            wifi.write16(buf_reg, 0x8000 | addr);
            assert!(!wifi.pending_irq());
            assert_eq!(wifi.read16(buf_reg), 0x8000 | addr);
            assert_eq!(wifi.read16(0x0B0), 0x0010);

            // Setting W_TXREQ_SET completes the armed slot
            wifi.write16(0x0AE, slot_bit);
            assert!(wifi.pending_irq());
            assert_eq!(wifi.read16(buf_reg), addr);
            assert_eq!(wifi.read16(0x0B0), 0x0010 | slot_bit);
            assert_eq!(wifi.read16(0x0B6), 0x0000);
            assert_eq!(wifi.read16(0x0B8), 0x0001);

            // Ack and reset slot
            wifi.write16(0x010, wifi_irq::TX_COMPLETE);
            assert!(!wifi.pending_irq());
            wifi.write16(0x0AC, slot_bit);
            assert_eq!(wifi.read16(0x0B0), 0x0010);
        }

        // Upper bits of W_TXREQ_SET / W_TXREQ_RESET are masked to 0x000F
        wifi.write16(0x0AE, 0xFFF0);
        assert_eq!(wifi.read16(0x0B0), 0x0010);
        assert!(!wifi.pending_irq());
        wifi.write16(0x0AC, 0x0010);
        assert_eq!(wifi.read16(0x0B0), 0x0010);
    }
}
