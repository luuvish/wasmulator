// SPDX-License-Identifier: MIT
//! SuperGrafx HuC6202 Video Priority Controller (VPC):
//! - Dual HuC6270 VDC (`VDC1` + `VDC2`) priority and dual-window (`W1`, `W2`) compositor
//! - Registers at hardware bank `$FF`, `$0008..=$000F`:
//!   - `$0008` / `$0009`: 4 priority zones (outside W1&W2, inside W1 only, inside W2 only, inside both)
//!   - `$000A..=$000B`: Window 1 horizontal threshold (`W1`, 10-bit)
//!   - `$000C..=$000D`: Window 2 horizontal threshold (`W2`, 10-bit)
//!   - `$000E`: Direct `ST0`/`ST1`/`ST2` VDC routing selector (`0` = VDC1, `1` = VDC2)

use serde::{Deserialize, Serialize};

use crate::vdc::VdcPixel;

/// Serializable HuC6202 VPC state.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct VpcSaveState {
    pub priority: [u8; 2],
    pub window1: u16,
    pub window2: u16,
    pub st_select: u8,
}

/// Clean-room SuperGrafx HuC6202 Video Priority Controller.
#[derive(Clone, Debug)]
pub struct Vpc {
    /// Priority registers (`$0008` = zones 0..1, `$0009` = zones 2..3).
    /// Power-on default `[0x11, 0x11]` enables VDC1 only in all 4 zones (PC Engine compat).
    pub priority: [u8; 2],
    /// Window 1 horizontal threshold (`$000A..=$000B`, 10-bit).
    pub window1: u16,
    /// Window 2 horizontal threshold (`$000C..=$000D`, 10-bit).
    pub window2: u16,
    /// Direct `ST0`/`ST1`/`ST2` routing bit (`$000E` bit 0: `0` = VDC1, `1` = VDC2).
    pub st_select: u8,
}

impl Default for Vpc {
    fn default() -> Self {
        Self::new()
    }
}

impl Vpc {
    pub const fn new() -> Self {
        Self {
            priority: [0x11, 0x11],
            window1: 0,
            window2: 0,
            st_select: 0,
        }
    }

    pub fn reset(&mut self) {
        self.priority = [0x11, 0x11];
        self.window1 = 0;
        self.window2 = 0;
        self.st_select = 0;
    }

    /// Returns `true` if `ST0`/`ST1`/`ST2` currently route to `VDC2` (`$000E` bit 0 == 1).
    #[inline]
    pub const fn st_targets_vdc2(&self) -> bool {
        (self.st_select & 0x01) != 0
    }

    /// CPU read from VPC register (`$0008..=$000F`, decoded by `offset & 7`).
    #[inline]
    pub const fn read(&self, offset: u16) -> u8 {
        match offset & 0x07 {
            0 => self.priority[0],
            1 => self.priority[1],
            2 => (self.window1 & 0x00FF) as u8,
            3 => ((self.window1 >> 8) & 0x03) as u8,
            4 => (self.window2 & 0x00FF) as u8,
            5 => ((self.window2 >> 8) & 0x03) as u8,
            6 => self.st_select & 0x01,
            _ => 0xFF,
        }
    }

    /// CPU write to VPC register (`$0008..=$000F`, decoded by `offset & 7`).
    #[inline]
    pub fn write(&mut self, offset: u16, val: u8) {
        match offset & 0x07 {
            0 => self.priority[0] = val,
            1 => self.priority[1] = val,
            2 => self.window1 = (self.window1 & 0x0300) | u16::from(val),
            3 => self.window1 = (self.window1 & 0x00FF) | (u16::from(val & 0x03) << 8),
            4 => self.window2 = (self.window2 & 0x0300) | u16::from(val),
            5 => self.window2 = (self.window2 & 0x00FF) | (u16::from(val & 0x03) << 8),
            6 => self.st_select = val & 0x01,
            _ => {}
        }
    }

    /// Returns the 4-bit zone descriptor nibble for horizontal pixel `x`:
    /// - Zone 0 (`priority[0] & 0x0F`): outside W1 and outside W2
    /// - Zone 1 (`priority[0] >> 4`): inside W1 and outside W2
    /// - Zone 2 (`priority[1] & 0x0F`): outside W1 and inside W2
    /// - Zone 3 (`priority[1] >> 4`): inside W1 and inside W2
    #[inline(always)]
    pub fn zone_nibble(&self, x: u16) -> u8 {
        let pos = x.saturating_add(0x40);
        let in_w1 = self.window1 >= 0x40 && pos < self.window1;
        let in_w2 = self.window2 >= 0x40 && pos < self.window2;
        match (in_w1, in_w2) {
            (false, false) => self.priority[0] & 0x0F,
            (true, false) => (self.priority[0] >> 4) & 0x0F,
            (false, true) => self.priority[1] & 0x0F,
            (true, true) => (self.priority[1] >> 4) & 0x0F,
        }
    }

    /// Composites one pixel from `VDC1` and `VDC2` according to the active VPC window zone
    /// and returns the winning VCE 9-bit palette index (`0..=511`).
    #[inline(always)]
    pub fn composite_pixel(&self, x: u16, p1: VdcPixel, p2: VdcPixel) -> u16 {
        let zone = self.zone_nibble(x);
        let vdc1_en = (zone & 0x01) != 0;
        let vdc2_en = (zone & 0x02) != 0;
        let mode = (zone >> 2) & 0x03;

        let op1 = vdc1_en && p1.opaque;
        let op2 = vdc2_en && p2.opaque;

        match (op1, op2) {
            (false, false) => 0,
            (true, false) => p1.palette_index,
            (false, true) => p2.palette_index,
            (true, true) => {
                // Exact HuC6202 2-input priority gate:
                // - mode 0 / 3: SP1 > BG1 > SP2 > BG2 (VDC1 always wins)
                // - mode 1:     SP1 > SP2 > BG1 > BG2 (VDC2 sprites beat VDC1 BG)
                // - mode 2:     BG1 > BG2 > SP1 > SP2 (VDC2 BG beats VDC1 sprites)
                let vdc2_wins = (mode == 1 && !p1.is_sprite && p2.is_sprite)
                    || (mode == 2 && p1.is_sprite && !p2.is_sprite);
                if vdc2_wins {
                    p2.palette_index
                } else {
                    p1.palette_index
                }
            }
        }
    }

    pub fn save_state(&self) -> VpcSaveState {
        VpcSaveState {
            priority: self.priority,
            window1: self.window1,
            window2: self.window2,
            st_select: self.st_select,
        }
    }

    pub fn load_state(&mut self, st: &VpcSaveState) {
        self.priority = st.priority;
        self.window1 = st.window1 & 0x03FF;
        self.window2 = st.window2 & 0x03FF;
        self.st_select = st.st_select & 0x01;
    }
}
