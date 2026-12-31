// SPDX-License-Identifier: MIT
//! SNK Neo Geo 2-Player Arcade Stick, Coin/Service/Test, and MVS DIP switch input encoder.
//!
//! Decodes canonical 128B [`InputFrame::pad_buttons`]`[0..2]` using the locked Phase 17
//! [`neogeo_button_bits`] bitmask into active-LOW Neo Geo I/O registers:
//! - `$300000` (`REG_P1CNT`): P1 Up/Down/Left/Right/A/B/C/D
//! - `$300001` (`REG_DIPSW`): MVS 8-bit DIP switches
//! - `$300081` (`REG_SYSTYPE`): Hardware system type & MVS active-LOW Test switch (bit 7 = `!TEST`)
//! - `$320001` (`REG_STATUS_A`): Coin 1/2, Service, and `μPD4990A` RTC `TP`/`DATA_OUT`
//! - `$340000` (`REG_P2CNT`): P2 Up/Down/Left/Right/A/B/C/D
//! - `$380000` (`REG_STATUS_B`): P1/P2 Start/Select, Memory Card presence/WP, AES/MVS flag

use serde::{Deserialize, Serialize};
use wasmulator_core_api::InputFrame;

use crate::profile::{neogeo_button_bits, NeoGeoMachineMode};

/// Latched Neo Geo 2-player digital controller & cabinet switch state.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct NeoGeoInput {
    pub p1_buttons: u32,
    pub p2_buttons: u32,
    pub poutput: u8,
}

impl NeoGeoInput {
    pub const fn new() -> Self {
        Self {
            p1_buttons: 0,
            p2_buttons: 0,
            poutput: 0,
        }
    }

    pub fn reset(&mut self) {
        self.p1_buttons = 0;
        self.p2_buttons = 0;
        self.poutput = 0;
    }

    /// Latches P1 and P2 locked Neo Geo button bitmasks from the per-frame [`InputFrame`].
    #[inline]
    pub fn latch_input(&mut self, input: &InputFrame) {
        self.p1_buttons = input.pad_buttons[0];
        self.p2_buttons = input.pad_buttons[1];
    }

    /// Encodes a player's 8-bit active-LOW stick+action register (`$300000` P1 / `$340000` P2):
    /// `bit0=Up, 1=Down, 2=Left, 3=Right, 4=A, 5=B, 6=C, 7=D` (`0` = pressed, `1` = released).
    #[inline]
    const fn encode_pad_byte(bits: u32) -> u8 {
        let pressed = (bits & 0xFF) as u8;
        !pressed
    }

    /// `$300000` (`REG_P1CNT`): Player 1 active-LOW stick + A/B/C/D.
    #[inline]
    pub const fn read_p1cnt(&self) -> u8 {
        Self::encode_pad_byte(self.p1_buttons)
    }

    /// `$340000` (`REG_P2CNT`): Player 2 active-LOW stick + A/B/C/D.
    #[inline]
    pub const fn read_p2cnt(&self) -> u8 {
        Self::encode_pad_byte(self.p2_buttons)
    }

    /// `$300001` (`REG_DIPSW`): active-LOW MVS hardware DIP switches (`0xFF` on AES).
    #[inline]
    pub const fn read_dipsw(&self, mode: NeoGeoMachineMode, dip_switches: u8) -> u8 {
        if !mode.is_mvs() {
            return 0xFF;
        }
        !dip_switches
    }

    /// `$300081` (`REG_SYSTYPE`): active-LOW MVS Test button on bit 7, bit 6 = `0`, bits 5..0 = `0x3F`.
    #[inline]
    pub const fn read_systype(&self, mode: NeoGeoMachineMode) -> u8 {
        if mode.is_mvs() && (self.p1_buttons & neogeo_button_bits::TEST) != 0 {
            0x3F
        } else {
            0xBF
        }
    }

    /// `$320001` (`REG_STATUS_A`): Coin 1/2, Service (active-LOW on MVS), plus RTC `TP`/`DATA_OUT`.
    #[inline]
    pub const fn read_status_a(&self, mode: NeoGeoMachineMode, rtc_bits_7_6: u8) -> u8 {
        let mut lo = 0x3Fu8; // bits 5..0 default high (unpressed)
        if mode.is_mvs() {
            if (self.p1_buttons & neogeo_button_bits::COIN) != 0 {
                lo &= !0x01; // Coin 1
            }
            if (self.p2_buttons & neogeo_button_bits::COIN) != 0 {
                lo &= !0x02; // Coin 2
            }
            if (self.p1_buttons & neogeo_button_bits::SERVICE) != 0 {
                lo &= !0x04; // Service button
            }
        }
        (rtc_bits_7_6 & 0xC0) | lo
    }

    /// `$380000` (`REG_STATUS_B`): P1/P2 Start/Select (active-LOW), Memory Card sense, AES/MVS bit.
    /// - Bit 0: P1 Start (`0` = pressed)
    /// - Bit 1: P1 Select (`0` = pressed)
    /// - Bit 2: P2 Start (`0` = pressed)
    /// - Bit 3: P2 Select (`0` = pressed)
    /// - Bits 4..5: Memory Card inserted (`00` = inserted, `11` = absent)
    /// - Bit 6: Memory Card write-protect (`0` = writable, `1` = protected)
    /// - Bit 7: System Type (`0` = AES Home Console, `1` = MVS Arcade System)
    #[inline]
    pub const fn read_status_b(&self, mode: NeoGeoMachineMode, memcard_inserted: bool) -> u8 {
        let mut v = 0x0Fu8; // Start/Select default released (1)
        if (self.p1_buttons & neogeo_button_bits::START) != 0 {
            v &= !0x01;
        }
        if (self.p1_buttons & neogeo_button_bits::SELECT) != 0 {
            v &= !0x02;
        }
        if (self.p2_buttons & neogeo_button_bits::START) != 0 {
            v &= !0x04;
        }
        if (self.p2_buttons & neogeo_button_bits::SELECT) != 0 {
            v &= !0x08;
        }
        if !memcard_inserted {
            v |= 0x30; // Both card-detect pins high = no card inserted
        }
        if mode.is_mvs() {
            v |= 0x80; // Bit 7 = 1 for MVS arcade hardware
        }
        v
    }
}
