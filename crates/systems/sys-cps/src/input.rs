// SPDX-License-Identifier: MIT
//! Capcom CPS-1 / CPS-2 2P/4P arcade input port encoder, DIP switch bank, and exact
//! TATE `90°`/`270°` D-pad control rotation matching `apps/web/src/worker/cps-control.ts`.

use serde::{Deserialize, Serialize};
use wasmulator_core_api::InputFrame;

use crate::profile::{cps_button_bits, CpsConfig, CpsRegion, CpsRotation};

/// Rotates CPS D-pad bits (`0:UP, 1:DOWN, 2:LEFT, 3:RIGHT`) for TATE vertical screen modes
/// while preserving all action and system bits (`4..31`) verbatim.
///
/// Exact 1:1 parity with `apps/web/src/worker/cps-control.ts::rotateCpsDpadBits`:
/// - `TateCw` (`90°` CW): `UP -> LEFT`, `RIGHT -> UP`, `DOWN -> RIGHT`, `LEFT -> DOWN`
/// - `TateCcw` (`270°` CCW): `UP -> RIGHT`, `RIGHT -> DOWN`, `DOWN -> LEFT`, `LEFT -> UP`
#[inline]
pub const fn rotate_cps_dpad_bits(
    buttons: u32,
    rotation: CpsRotation,
    tate_rotate_controls: bool,
) -> u32 {
    if !tate_rotate_controls || matches!(rotation, CpsRotation::Normal) {
        return buttons;
    }
    let non_dpad = buttons & !cps_button_bits::DPAD_MASK;
    let up = (buttons & cps_button_bits::UP) != 0;
    let down = (buttons & cps_button_bits::DOWN) != 0;
    let left = (buttons & cps_button_bits::LEFT) != 0;
    let right = (buttons & cps_button_bits::RIGHT) != 0;

    let mut rotated = 0u32;
    match rotation {
        CpsRotation::Normal => return buttons,
        CpsRotation::TateCw => {
            if up {
                rotated |= cps_button_bits::LEFT;
            }
            if right {
                rotated |= cps_button_bits::UP;
            }
            if down {
                rotated |= cps_button_bits::RIGHT;
            }
            if left {
                rotated |= cps_button_bits::DOWN;
            }
        }
        CpsRotation::TateCcw => {
            if up {
                rotated |= cps_button_bits::RIGHT;
            }
            if right {
                rotated |= cps_button_bits::DOWN;
            }
            if down {
                rotated |= cps_button_bits::LEFT;
            }
            if left {
                rotated |= cps_button_bits::UP;
            }
        }
    }
    non_dpad | rotated
}

/// Serializable snapshot of latched CPS arcade input ports and DIP switches.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct CpsInputSaveState {
    pub effective_pads: [u32; 4],
    pub dip_a: u8,
    pub dip_b: u8,
    pub dip_c: u8,
    pub players: u8,
    pub region: CpsRegion,
    pub coin_counter: [u32; 4],
    pub coin_lockout: u8,
}

/// Capcom CPS-1 / CPS-2 arcade I/O controller (`active-LOW` hardware logic: `0 = pressed`).
#[derive(Clone, Debug)]
pub struct CpsInput {
    /// Post-rotation effective button bitmasks for Players 1..=4 (`0..=3`).
    pub effective_pads: [u32; 4],
    pub dip_a: u8,
    pub dip_b: u8,
    pub dip_c: u8,
    pub players: u8,
    pub region: CpsRegion,
    pub coin_counter: [u32; 4],
    pub coin_lockout: u8,
}

impl Default for CpsInput {
    fn default() -> Self {
        Self::new(CpsConfig::default())
    }
}

impl CpsInput {
    pub const fn new(cfg: CpsConfig) -> Self {
        Self {
            effective_pads: [0; 4],
            dip_a: cfg.dip_a,
            dip_b: cfg.dip_b,
            dip_c: cfg.dip_c,
            players: CpsConfig::normalize_players(cfg.players),
            region: cfg.region,
            coin_counter: [0; 4],
            coin_lockout: 0,
        }
    }

    pub fn sync_config(&mut self, cfg: CpsConfig) {
        self.dip_a = cfg.dip_a;
        self.dip_b = cfg.dip_b;
        self.dip_c = cfg.dip_c;
        self.players = CpsConfig::normalize_players(cfg.players);
        self.region = cfg.region;
    }

    pub fn reset(&mut self) {
        self.effective_pads = [0; 4];
        self.coin_counter = [0; 4];
        self.coin_lockout = 0;
    }

    /// Latches the canonical 128-byte [`InputFrame`] for this frame, applying TATE D-pad
    /// rotation when enabled and gating P3/P4 to `0` in 2-player cabinet mode.
    #[inline]
    pub fn latch_input(&mut self, frame: &InputFrame, cfg: CpsConfig) {
        self.sync_config(cfg);
        let rot = cfg.rotation;
        let rot_ctrl = cfg.tate_rotate_controls;
        self.effective_pads[0] = rotate_cps_dpad_bits(frame.pad_buttons[0], rot, rot_ctrl);
        self.effective_pads[1] = rotate_cps_dpad_bits(frame.pad_buttons[1], rot, rot_ctrl);
        if self.players == 4 {
            self.effective_pads[2] = rotate_cps_dpad_bits(frame.pad_buttons[2], rot, rot_ctrl);
            self.effective_pads[3] = rotate_cps_dpad_bits(frame.pad_buttons[3], rot, rot_ctrl);
        } else {
            self.effective_pads[2] = 0;
            self.effective_pads[3] = 0;
        }
    }

    /// Encodes a player's 4-way stick + 3 primary buttons (`LP/MP/HP`) as an active-LOW byte:
    /// - bit 0: Right
    /// - bit 1: Left
    /// - bit 2: Down
    /// - bit 3: Up
    /// - bit 4: LP (Button 1)
    /// - bit 5: MP (Button 2)
    /// - bit 6: HP (Button 3)
    /// - bit 7: `extra_bit_pressed` (e.g., Start on P3/P4, or `false` -> `1` idle)
    #[inline]
    fn encode_stick_and_punches(pad: u32, extra_bit_pressed: bool) -> u8 {
        let mut out = 0xFFu8;
        if (pad & cps_button_bits::RIGHT) != 0 {
            out &= !(1 << 0);
        }
        if (pad & cps_button_bits::LEFT) != 0 {
            out &= !(1 << 1);
        }
        if (pad & cps_button_bits::DOWN) != 0 {
            out &= !(1 << 2);
        }
        if (pad & cps_button_bits::UP) != 0 {
            out &= !(1 << 3);
        }
        if (pad & cps_button_bits::LP) != 0 {
            out &= !(1 << 4);
        }
        if (pad & cps_button_bits::MP) != 0 {
            out &= !(1 << 5);
        }
        if (pad & cps_button_bits::HP) != 0 {
            out &= !(1 << 6);
        }
        if extra_bit_pressed {
            out &= !(1 << 7);
        }
        out
    }

    /// Player 1 stick + LP/MP/HP active-LOW byte (odd/low byte of `$800000` / `$804000`).
    #[inline]
    pub fn read_p1_byte(&self) -> u8 {
        Self::encode_stick_and_punches(self.effective_pads[0], false)
    }

    /// Player 2 stick + LP/MP/HP active-LOW byte (even/high byte of `$800000` / `$804000`).
    #[inline]
    pub fn read_p2_byte(&self) -> u8 {
        Self::encode_stick_and_punches(self.effective_pads[1], false)
    }

    /// Player 3 stick + LP/MP/HP + Start3 active-LOW byte (idle `0xFF` in 2P mode).
    #[inline]
    pub fn read_p3_byte(&self) -> u8 {
        if self.players < 4 {
            return 0xFF;
        }
        let p3 = self.effective_pads[2];
        Self::encode_stick_and_punches(p3, (p3 & cps_button_bits::START) != 0)
    }

    /// Player 4 stick + LP/MP/HP + Start4 active-LOW byte (idle `0xFF` in 2P mode).
    #[inline]
    pub fn read_p4_byte(&self) -> u8 {
        if self.players < 4 {
            return 0xFF;
        }
        let p4 = self.effective_pads[3];
        Self::encode_stick_and_punches(p4, (p4 & cps_button_bits::START) != 0)
    }

    /// 6-button fighting Kick harness byte (`P1 LK/MK/HK` in bits `0..=2`, `P2 LK/MK/HK` in bits `4..=6`, active-LOW).
    #[inline]
    pub fn read_kick_p1_p2_byte(&self) -> u8 {
        let mut out = 0xFFu8;
        let p1 = self.effective_pads[0];
        let p2 = self.effective_pads[1];
        if (p1 & cps_button_bits::LK) != 0 {
            out &= !(1 << 0);
        }
        if (p1 & cps_button_bits::MK) != 0 {
            out &= !(1 << 1);
        }
        if (p1 & cps_button_bits::HK) != 0 {
            out &= !(1 << 2);
        }
        if (p2 & cps_button_bits::LK) != 0 {
            out &= !(1 << 4);
        }
        if (p2 & cps_button_bits::MK) != 0 {
            out &= !(1 << 5);
        }
        if (p2 & cps_button_bits::HK) != 0 {
            out &= !(1 << 6);
        }
        out
    }

    /// P3/P4 Kick harness + Coin3/Coin4 byte (`P3 LK/MK/HK/COIN` in `0..=3`, `P4 LK/MK/HK/COIN` in `4..=7`, active-LOW).
    #[inline]
    pub fn read_kick_p3_p4_byte(&self) -> u8 {
        if self.players < 4 {
            return 0xFF;
        }
        let mut out = 0xFFu8;
        let p3 = self.effective_pads[2];
        let p4 = self.effective_pads[3];
        if (p3 & cps_button_bits::LK) != 0 {
            out &= !(1 << 0);
        }
        if (p3 & cps_button_bits::MK) != 0 {
            out &= !(1 << 1);
        }
        if (p3 & cps_button_bits::HK) != 0 {
            out &= !(1 << 2);
        }
        if (p3 & cps_button_bits::COIN) != 0 {
            out &= !(1 << 3);
        }
        if (p4 & cps_button_bits::LK) != 0 {
            out &= !(1 << 4);
        }
        if (p4 & cps_button_bits::MK) != 0 {
            out &= !(1 << 5);
        }
        if (p4 & cps_button_bits::HK) != 0 {
            out &= !(1 << 6);
        }
        if (p4 & cps_button_bits::COIN) != 0 {
            out &= !(1 << 7);
        }
        out
    }

    /// CPS-2 Player 1 Kick harness byte (`$804011` odd/low byte of `$804010` in 2P mode):
    /// bits `0..=2` = P1 `LK/MK/HK` (active-LOW), bits `3..=7` = `1`.
    #[inline]
    pub fn read_cps2_p1_kick_byte(&self) -> u8 {
        let mut out = 0xFFu8;
        let p1 = self.effective_pads[0];
        if (p1 & cps_button_bits::LK) != 0 {
            out &= !(1 << 0);
        }
        if (p1 & cps_button_bits::MK) != 0 {
            out &= !(1 << 1);
        }
        if (p1 & cps_button_bits::HK) != 0 {
            out &= !(1 << 2);
        }
        out
    }

    /// CPS-2 Player 2 Kick harness byte (`$804010` even/high byte of `$804010` in 2P mode):
    /// bits `0..=2` (word bits `8..=10`) = P2 `LK/MK/HK` (active-LOW), bits `3..=7` = `1`.
    #[inline]
    pub fn read_cps2_p2_kick_byte(&self) -> u8 {
        let mut out = 0xFFu8;
        let p2 = self.effective_pads[1];
        if (p2 & cps_button_bits::LK) != 0 {
            out &= !(1 << 0);
        }
        if (p2 & cps_button_bits::MK) != 0 {
            out &= !(1 << 1);
        }
        if (p2 & cps_button_bits::HK) != 0 {
            out &= !(1 << 2);
        }
        out
    }

    /// CPS-2 `IN1` high byte (`$804010` even): P2 kicks in 2P mode, or Player 4 in 4P mode.
    #[inline]
    pub fn read_cps2_in1_hi_byte(&self) -> u8 {
        if self.players == 4 {
            self.read_p4_byte()
        } else {
            self.read_cps2_p2_kick_byte()
        }
    }

    /// CPS-2 `IN1` low byte (`$804011` odd): P1 kicks in 2P mode, or Player 3 in 4P mode.
    #[inline]
    pub fn read_cps2_in1_lo_byte(&self) -> u8 {
        if self.players == 4 {
            self.read_p3_byte()
        } else {
            self.read_cps2_p1_kick_byte()
        }
    }

    /// System inputs byte (`$800018` / `$804021` low byte of `$804020`, active-LOW):
    /// - bit 0: Coin 1
    /// - bit 1: Coin 2
    /// - bit 2: Service (P1 bit 12)
    /// - bit 3: unused (`1`)
    /// - bit 4: Start 1
    /// - bit 5: Start 2
    /// - bit 6: Test (P1 bit 13)
    /// - bit 7: unused (`1`)
    #[inline]
    pub fn read_system_byte(&self) -> u8 {
        let mut out = 0xFFu8;
        let p1 = self.effective_pads[0];
        let p2 = self.effective_pads[1];
        if (p1 & cps_button_bits::COIN) != 0 {
            out &= !(1 << 0);
        }
        if (p2 & cps_button_bits::COIN) != 0 {
            out &= !(1 << 1);
        }
        if (p1 & cps_button_bits::SERVICE) != 0 {
            out &= !(1 << 2);
        }
        if (p1 & cps_button_bits::START) != 0 {
            out &= !(1 << 4);
        }
        if (p2 & cps_button_bits::START) != 0 {
            out &= !(1 << 5);
        }
        if (p1 & cps_button_bits::TEST) != 0 {
            out &= !(1 << 6);
        }
        out
    }

    /// CPS-2 `IN2` high byte (`$804020` even, word bits `15..8`) / QSound EEPROM status byte:
    /// - bit 0: 93C46 EEPROM `DO` pin (`1` = high / ready)
    /// - bit 1: Test switch (active-LOW)
    /// - bit 2: Service switch (active-LOW)
    /// - bits 3..=7: `1` (active-LOW Volume Up/Down idle so QSound digital volume never mutes)
    #[inline]
    pub fn read_cps2_aux_byte(&self, eeprom_do: bool) -> u8 {
        let mut out = 0xFEu8;
        if eeprom_do {
            out |= 0x01;
        }
        let p1 = self.effective_pads[0];
        if (p1 & cps_button_bits::TEST) != 0 {
            out &= !(1 << 1);
        }
        if (p1 & cps_button_bits::SERVICE) != 0 {
            out &= !(1 << 2);
        }
        out
    }

    /// Records coin counter / lockout write (`$800030` / `$804040`).
    #[inline]
    pub fn write_coin_control(&mut self, val: u8) {
        let prev = self.coin_lockout;
        self.coin_lockout = val;
        // Increment software counters on rising edge of bits 0..3
        for ch in 0..4usize {
            let mask = 1u8 << ch;
            if (prev & mask) == 0 && (val & mask) != 0 {
                self.coin_counter[ch] = self.coin_counter[ch].wrapping_add(1);
            }
        }
    }

    pub const fn save_state(&self) -> CpsInputSaveState {
        CpsInputSaveState {
            effective_pads: self.effective_pads,
            dip_a: self.dip_a,
            dip_b: self.dip_b,
            dip_c: self.dip_c,
            players: self.players,
            region: self.region,
            coin_counter: self.coin_counter,
            coin_lockout: self.coin_lockout,
        }
    }

    pub fn load_state(&mut self, st: &CpsInputSaveState) {
        self.effective_pads = st.effective_pads;
        self.dip_a = st.dip_a;
        self.dip_b = st.dip_b;
        self.dip_c = st.dip_c;
        self.players = CpsConfig::normalize_players(st.players);
        self.region = st.region;
        self.coin_counter = st.coin_counter;
        self.coin_lockout = st.coin_lockout;
    }
}
