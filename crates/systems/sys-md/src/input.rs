// SPDX-License-Identifier: MIT
//! Sega Mega Drive / Genesis I/O Controller (`$A10000..=$A1001F`):
//! - Port 1, Port 2, and EXT (Port 3) DATA/CTRL and serial TX/RX/S-CTRL registers
//! - TH-strobed 3-button and 6-button (`A/B/C/X/Y/Z/Start/Mode`) controller state machines
//!   with authentic ~1.5 ms scanline timeout counter reset
//! - 4-Player multitap support: **Sega Team Player** (TH/TR nibble handshake) and
//!   **EA 4-Way Play** (Port 2 selector + Port 1 data) wired to 128B `InputFrame` players `0..4`
//! - External `TH` falling-edge IRQ2 signaling (`CTRL` bit 7).

use serde::{Deserialize, Serialize};
use wasmulator_core_api::{button_bits, InputFrame};

use crate::profile::{MdEffectiveRegion, MdPadMode};

/// Scanlines without a `TH` edge before a 6-button pad resets its state counter to 0 (~1.5 ms).
const SIX_BUTTON_TIMEOUT_LINES: u8 = 25;

/// Multitap selection mode.
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum MdMultitapMode {
    /// Automatically detects Sega Team Player (`CTRL1 & 0x60 == 0x60`) and EA 4-Way Play
    /// (`CTRL2 == 0x7F` & `(DATA2 & 0x0F) == 0x0C`), otherwise operates as standard 2P pads.
    #[default]
    Auto = 0,
    /// Standard 2-player direct pads on Port 1 & Port 2.
    None = 1,
    /// Force Sega Team Player 4P protocol on Port 1.
    TeamPlayer = 2,
    /// Force EA 4-Way Play 4P protocol across Port 1 & Port 2.
    Ea4WayPlay = 3,
}

/// Decoded active-high button bitfield for a single Mega Drive controller.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct MdPadButtons {
    pub up: bool,
    pub down: bool,
    pub left: bool,
    pub right: bool,
    pub a: bool,
    pub b: bool,
    pub c: bool,
    pub x: bool,
    pub y: bool,
    pub z: bool,
    pub start: bool,
    pub mode: bool,
}

impl MdPadButtons {
    /// Unpacks a player's 32-bit `InputFrame::pad_buttons[player]` word using the locked `#105`
    /// mapping (`C` -> `button_bits::R` = `1 << 9`).
    #[inline]
    pub const fn from_input_word(bits: u32) -> Self {
        Self {
            up: (bits & button_bits::UP) != 0,
            down: (bits & button_bits::DOWN) != 0,
            left: (bits & button_bits::LEFT) != 0,
            right: (bits & button_bits::RIGHT) != 0,
            a: (bits & button_bits::A) != 0,
            b: (bits & button_bits::B) != 0,
            c: (bits & button_bits::R) != 0,
            x: (bits & button_bits::X) != 0,
            y: (bits & button_bits::Y) != 0,
            z: (bits & button_bits::Z) != 0,
            start: (bits & button_bits::START) != 0,
            mode: (bits & button_bits::MODE) != 0,
        }
    }

    /// Low 4 bits `[Right, Left, Down, Up]` active-LOW (`0` = pressed, `1` = released).
    #[inline]
    const fn dpad_nibble_low(self) -> u8 {
        let mut v = 0x0Fu8;
        if self.up {
            v &= !0x01;
        }
        if self.down {
            v &= !0x02;
        }
        if self.left {
            v &= !0x04;
        }
        if self.right {
            v &= !0x08;
        }
        v
    }

    /// `[Start, A, C, B]` nibble active-LOW (used by Team Player nibble 1).
    #[inline]
    const fn sacb_nibble_low(self) -> u8 {
        let mut v = 0x0Fu8;
        if self.b {
            v &= !0x01;
        }
        if self.c {
            v &= !0x02;
        }
        if self.a {
            v &= !0x04;
        }
        if self.start {
            v &= !0x08;
        }
        v
    }

    /// `[Mode, X, Y, Z]` nibble active-LOW (used by 6-button phase 6 and Team Player nibble 2).
    #[inline]
    const fn mxyz_nibble_low(self) -> u8 {
        let mut v = 0x0Fu8;
        if self.z {
            v &= !0x01;
        }
        if self.y {
            v &= !0x02;
        }
        if self.x {
            v &= !0x04;
        }
        if self.mode {
            v &= !0x08;
        }
        v
    }

    /// `[C, B, Right, Left, Down, Up]` (`bits 5..0`, active-LOW).
    #[inline]
    const fn th_high_6bits(self) -> u8 {
        let mut v = self.dpad_nibble_low() | 0x30;
        if self.b {
            v &= !0x10;
        }
        if self.c {
            v &= !0x20;
        }
        v
    }

    /// `[Start, A, 0, 0, Down, Up]` (`bits 5..0`, active-LOW).
    #[inline]
    const fn th_low_6bits(self) -> u8 {
        let mut v = 0x33u8;
        if self.up {
            v &= !0x01;
        }
        if self.down {
            v &= !0x02;
        }
        if self.a {
            v &= !0x10;
        }
        if self.start {
            v &= !0x20;
        }
        v
    }

    /// `[Start, A, 0, 0, 0, 0]` (`bits 5..0`, 6-button phase 5 detection signature).
    #[inline]
    const fn th_low_detect_6btn(self) -> u8 {
        let mut v = 0x30u8;
        if self.a {
            v &= !0x10;
        }
        if self.start {
            v &= !0x20;
        }
        v
    }

    /// `[C, B, Mode, X, Y, Z]` (`bits 5..0`, 6-button phase 6 extra buttons).
    #[inline]
    const fn th_high_extra_6btn(self) -> u8 {
        let mut v = self.mxyz_nibble_low() | 0x30;
        if self.b {
            v &= !0x10;
        }
        if self.c {
            v &= !0x20;
        }
        v
    }

    /// `[Start, A, 1, 1, 1, 1]` (`bits 5..0`, 6-button phase 7).
    #[inline]
    const fn th_low_phase7_6btn(self) -> u8 {
        let mut v = 0x3Fu8;
        if self.a {
            v &= !0x10;
        }
        if self.start {
            v &= !0x20;
        }
        v
    }
}

/// Per-port 3/6-button TH counter state machine.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct PadPortState {
    /// Current 6-button handshake phase (`0..=7`).
    /// Even phases correspond to `TH = 1`, odd phases to `TH = 0`.
    phase: u8,
    /// Scanlines remaining before `phase` resets to `0`.
    timeout_lines: u8,
    /// Previous driven `TH` logic level (`true` = high, `false` = low).
    prev_th: bool,
}

impl PadPortState {
    const fn new() -> Self {
        Self {
            phase: 0,
            timeout_lines: 0,
            prev_th: true,
        }
    }

    #[inline]
    fn on_th_update(&mut self, th_high: bool) {
        if th_high != self.prev_th {
            self.prev_th = th_high;
            self.timeout_lines = SIX_BUTTON_TIMEOUT_LINES;
            if !th_high {
                // Falling edge (1 -> 0): advance to odd phase (1, 3, 5, 7)
                self.phase = match self.phase {
                    0 => 1,
                    2 => 3,
                    4 => 5,
                    6 => 7,
                    other => other | 1,
                };
            } else {
                // Rising edge (0 -> 1): advance to even phase (2, 4, 6, 0)
                self.phase = match self.phase {
                    1 => 2,
                    3 => 4,
                    5 => 6,
                    _ => 0,
                };
            }
        }
    }

    #[inline]
    fn tick_scanline(&mut self) {
        if self.timeout_lines > 0 {
            self.timeout_lines -= 1;
            if self.timeout_lines == 0 {
                self.phase = 0;
            }
        }
    }

    #[inline]
    fn read_6bits(&self, buttons: MdPadButtons, mode: MdPadMode, th_high: bool) -> u8 {
        if !mode.is_six_button() {
            return if th_high {
                buttons.th_high_6bits()
            } else {
                buttons.th_low_6bits()
            };
        }
        match (th_high, self.phase) {
            (true, 6) => buttons.th_high_extra_6btn(),
            (true, _) => buttons.th_high_6bits(),
            (false, 5) => buttons.th_low_detect_6btn(),
            (false, 7) => buttons.th_low_phase7_6btn(),
            (false, _) => buttons.th_low_6bits(),
        }
    }
}

/// Sega Team Player 4-player nibble streaming state machine.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct TeamPlayerState {
    /// Current nibble index (`0..=23`) in the Team Player transfer packet.
    index: u8,
    /// Previous `TH` output level.
    prev_th: bool,
    /// Previous `TR` output level.
    prev_tr: bool,
    /// Active handshake state (`true` after `TH` transitions `1 -> 0`).
    active: bool,
}

impl TeamPlayerState {
    const fn new() -> Self {
        Self {
            index: 0,
            prev_th: true,
            prev_tr: true,
            active: false,
        }
    }

    fn on_port_write(&mut self, th_high: bool, tr_high: bool) {
        if th_high {
            // TH = 1 resets Team Player back to idle header state.
            self.active = false;
            self.index = 0;
        } else {
            if self.prev_th {
                // TH falling edge (1 -> 0) starts packet streaming at index 0.
                self.active = true;
                self.index = 0;
            } else if self.active && tr_high != self.prev_tr {
                // Each TR toggle clocks out the next 4-bit nibble.
                self.index = self.index.saturating_add(1).min(24);
            }
        }
        self.prev_th = th_high;
        self.prev_tr = tr_high;
    }

    /// Reads the current Team Player data pins (`bit 4 = TL`, `bits 3..0 = D3..D0`).
    fn read_5bits(
        &self,
        players: &[MdPadButtons; 4],
        pad_mode: MdPadMode,
        th_high: bool,
        tr_high: bool,
    ) -> u8 {
        if th_high {
            // Idle identification: TL = 1, D3..D0 = 0x3 (when TR=1) or 0xF (when TR=0).
            return if tr_high { 0x13 } else { 0x1F };
        }
        // During active transfer, TL mirrors TR to signal nibble ready.
        let tl_bit = if tr_high { 0x10 } else { 0x00 };
        let nibble = self.packet_nibble(players, pad_mode);
        tl_bit | (nibble & 0x0F)
    }

    fn packet_nibble(&self, players: &[MdPadButtons; 4], pad_mode: MdPadMode) -> u8 {
        let pad_type = if pad_mode.is_six_button() {
            0x01u8
        } else {
            0x00u8
        };
        match self.index {
            // Initial state right after TH 1->0 before first TR toggle: 0x0F ack
            0 => 0x0F,
            // Team Player ID bytes (0x00, 0x00)
            1 | 2 => 0x00,
            // Connected pad type per port A..D (0 = 3-btn, 1 = 6-btn)
            3..=6 => pad_type,
            // Per-player data nibbles (2 nibbles each for 3-btn, 3 nibbles each for 6-btn)
            idx => {
                let nibbles_per_pad = if pad_mode.is_six_button() { 3u8 } else { 2u8 };
                let rel = idx - 7;
                let player_idx = usize::from(rel / nibbles_per_pad);
                let field = rel % nibbles_per_pad;
                if player_idx >= 4 {
                    return 0x0F;
                }
                let p = players[player_idx];
                match field {
                    0 => p.dpad_nibble_low(),
                    1 => p.sacb_nibble_low(),
                    _ => p.mxyz_nibble_low(),
                }
            }
        }
    }
}

/// Guest-only deterministic SaveState snapshot of [`MdIoController`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct MdInputSaveState {
    pub data: [u8; 3],
    pub ctrl: [u8; 3],
    pub tx: [u8; 3],
    pub rx: [u8; 3],
    pub sctrl: [u8; 3],
    pub pad_mode: MdPadMode,
    pub multitap_mode: MdMultitapMode,
    pub players: [MdPadButtons; 4],
    pub pad_states: [PadPortState; 4],
    pub team_player: TeamPlayerState,
    pub ext_irq_pending: bool,
}

/// Complete Sega Mega Drive `$A10000..=$A1001F` I/O and controller interface.
#[derive(Clone, Debug)]
pub struct MdIoController {
    /// Port 1, Port 2, EXT (Port 3) output data latches (`$A10003/$A10005/$A10007`).
    data: [u8; 3],
    /// Port 1, Port 2, EXT direction & TH-IRQ control (`$A10009/$A1000B/$A1000D`).
    ctrl: [u8; 3],
    /// Serial TX registers (`$A1000F/$A10015/$A1001B`).
    tx: [u8; 3],
    /// Serial RX registers (`$A10011/$A10017/$A1001D`).
    rx: [u8; 3],
    /// Serial control registers (`$A10013/$A10019/$A1001F`).
    sctrl: [u8; 3],
    /// Active 3-button or 6-button pad mode.
    pub pad_mode: MdPadMode,
    /// Multitap detection / override mode.
    pub multitap_mode: MdMultitapMode,
    /// Live unpacked 4-player button state from 128B `InputFrame`.
    players: [MdPadButtons; 4],
    /// Per-player 6-button TH handshake state machines (`0..4`).
    pad_states: [PadPortState; 4],
    /// Sega Team Player nibble stream state machine.
    team_player: TeamPlayerState,
    /// External `TH` falling-edge IRQ2 latch (checked with VDP `R11` bit 3 `IE2`).
    pub ext_irq_pending: bool,
}

impl Default for MdIoController {
    fn default() -> Self {
        Self::new()
    }
}

impl MdIoController {
    pub const fn new() -> Self {
        Self {
            data: [0x7F; 3],
            ctrl: [0x00; 3],
            tx: [0xFF; 3],
            rx: [0x00; 3],
            sctrl: [0x00; 3],
            pad_mode: MdPadMode::SixButton,
            multitap_mode: MdMultitapMode::Auto,
            players: [MdPadButtons::from_input_word(0); 4],
            pad_states: [PadPortState::new(); 4],
            team_player: TeamPlayerState::new(),
            ext_irq_pending: false,
        }
    }

    pub fn reset(&mut self) {
        let pad_mode = self.pad_mode;
        let multitap_mode = self.multitap_mode;
        *self = Self::new();
        self.pad_mode = pad_mode;
        self.multitap_mode = multitap_mode;
    }

    /// Latches all 4 players from the canonical 128-byte [`InputFrame`].
    #[inline]
    pub fn latch_input(&mut self, frame: &InputFrame) {
        for (i, slot) in self.players.iter_mut().enumerate() {
            *slot = MdPadButtons::from_input_word(frame.pad_buttons[i]);
        }
    }

    /// Returns the latched 4-player Mega Drive button states.
    #[inline]
    pub const fn players(&self) -> &[MdPadButtons; 4] {
        &self.players
    }

    /// Returns the Port 1, Port 2, and EXT output data latches (`$A10003/$A10005/$A10007`).
    #[inline]
    pub const fn data_regs(&self) -> &[u8; 3] {
        &self.data
    }

    /// Returns the Port 1, Port 2, and EXT direction/IRQ control registers (`$A10009/$A1000B/$A1000D`).
    #[inline]
    pub const fn ctrl_regs(&self) -> &[u8; 3] {
        &self.ctrl
    }

    /// Advances 6-button timeout counters by 1 scanline.
    #[inline]
    pub fn tick_scanline(&mut self) {
        for st in &mut self.pad_states {
            st.tick_scanline();
        }
    }

    #[inline]
    fn effective_th(&self, port: usize) -> bool {
        // Pin TH (bit 6) is pulled high when configured as input (`ctrl & 0x40 == 0`).
        if (self.ctrl[port] & 0x40) != 0 {
            (self.data[port] & 0x40) != 0
        } else {
            true
        }
    }

    #[inline]
    fn effective_tr(&self, port: usize) -> bool {
        if (self.ctrl[port] & 0x20) != 0 {
            (self.data[port] & 0x20) != 0
        } else {
            true
        }
    }

    #[inline]
    fn is_ea_4way_active(&self) -> bool {
        match self.multitap_mode {
            MdMultitapMode::Ea4WayPlay => true,
            MdMultitapMode::Auto => self.ctrl[1] == 0x7F && (self.data[1] & 0x0F) == 0x0C,
            MdMultitapMode::None | MdMultitapMode::TeamPlayer => false,
        }
    }

    #[inline]
    fn is_team_player_active(&self) -> bool {
        match self.multitap_mode {
            MdMultitapMode::TeamPlayer => true,
            MdMultitapMode::Auto => !self.is_ea_4way_active() && (self.ctrl[0] & 0x60) == 0x60,
            MdMultitapMode::None | MdMultitapMode::Ea4WayPlay => false,
        }
    }

    /// Reads an I/O register byte (`reg_idx = (addr >> 1) & 0x0F`, covering `$A10000..=$A1001F`).
    #[inline]
    pub fn read_reg(&self, reg_idx: u8, region: MdEffectiveRegion) -> u8 {
        self.read_reg_with_expansion(reg_idx, region, false)
    }

    /// Reads an I/O register byte (`reg_idx = (addr >> 1) & 0x0F`), reporting `FCD = 0` in
    /// Version Register `$A10001` when `expansion_attached == true` (Sega Mega-CD attached).
    pub fn read_reg_with_expansion(
        &self,
        reg_idx: u8,
        region: MdEffectiveRegion,
        expansion_attached: bool,
    ) -> u8 {
        match reg_idx {
            0x00 => region.version_register_with_expansion(expansion_attached),
            0x01 => self.read_port_data(0),
            0x02 => self.read_port_data(1),
            0x03 => self.read_port_data(2),
            0x04 => self.ctrl[0],
            0x05 => self.ctrl[1],
            0x06 => self.ctrl[2],
            0x07 => self.tx[0],
            0x08 => self.rx[0],
            0x09 => self.sctrl[0],
            0x0A => self.tx[1],
            0x0B => self.rx[1],
            0x0C => self.sctrl[1],
            0x0D => self.tx[2],
            0x0E => self.rx[2],
            0x0F => self.sctrl[2],
            _ => 0xFF,
        }
    }

    /// Writes an I/O register byte (`reg_idx = (addr >> 1) & 0x0F`).
    pub fn write_reg(&mut self, reg_idx: u8, val: u8) {
        match reg_idx {
            0x01..=0x03 => {
                let port = usize::from(reg_idx - 1);
                let prev_th = self.effective_th(port);
                self.data[port] = val;
                self.after_port_pin_change(port, prev_th);
            }
            0x04..=0x06 => {
                let port = usize::from(reg_idx - 4);
                let prev_th = self.effective_th(port);
                self.ctrl[port] = val;
                self.after_port_pin_change(port, prev_th);
            }
            0x07 => self.tx[0] = val,
            0x09 => self.sctrl[0] = val & 0xF8,
            0x0A => self.tx[1] = val,
            0x0C => self.sctrl[1] = val & 0xF8,
            0x0D => self.tx[2] = val,
            0x0F => self.sctrl[2] = val & 0xF8,
            _ => {}
        }
    }

    fn after_port_pin_change(&mut self, port: usize, prev_th: bool) {
        let th_high = self.effective_th(port);
        // External TH falling-edge IRQ2 trigger when CTRL bit 7 is enabled.
        if prev_th && !th_high && (self.ctrl[port] & 0x80) != 0 {
            self.ext_irq_pending = true;
        }

        if port == 0 {
            if self.is_ea_4way_active() {
                let sel = usize::from((self.data[1] >> 4) & 0x07);
                if sel < 4 {
                    self.pad_states[sel].on_th_update(th_high);
                }
            } else if self.is_team_player_active() {
                let tr_high = self.effective_tr(0);
                self.team_player.on_port_write(th_high, tr_high);
            } else {
                self.pad_states[0].on_th_update(th_high);
            }
        } else if port == 1 && !self.is_ea_4way_active() {
            self.pad_states[1].on_th_update(th_high);
        }
    }

    fn read_port_data(&self, port: usize) -> u8 {
        let dir = self.ctrl[port] & 0x7F;
        let out_bits = self.data[port] & dir;
        let th_high = self.effective_th(port);

        let in_bits = match port {
            0 => {
                if self.is_ea_4way_active() {
                    let sel = (self.data[1] >> 4) & 0x07;
                    if sel == 0x07 {
                        // EA 4-Way Play ID probe: returns 0x00 on bits 5..0 when TH=0, 0x3F when TH=1
                        let low6 = if th_high { 0x3F } else { 0x00 };
                        (if th_high { 0x40 } else { 0x00 }) | low6
                    } else if sel < 4 {
                        let p = usize::from(sel);
                        let low6 =
                            self.pad_states[p].read_6bits(self.players[p], self.pad_mode, th_high);
                        (if th_high { 0x40 } else { 0x00 }) | low6
                    } else {
                        0x7F
                    }
                } else if self.is_team_player_active() {
                    let tr_high = self.effective_tr(0);
                    let low5 =
                        self.team_player
                            .read_5bits(&self.players, self.pad_mode, th_high, tr_high);
                    (if th_high { 0x40 } else { 0x00 }) | (if tr_high { 0x20 } else { 0x00 }) | low5
                } else {
                    let low6 =
                        self.pad_states[0].read_6bits(self.players[0], self.pad_mode, th_high);
                    (if th_high { 0x40 } else { 0x00 }) | low6
                }
            }
            1 => {
                if self.is_ea_4way_active() {
                    0x7F
                } else {
                    let low6 =
                        self.pad_states[1].read_6bits(self.players[1], self.pad_mode, th_high);
                    (if th_high { 0x40 } else { 0x00 }) | low6
                }
            }
            _ => 0x7F, // Port 3 (EXT): unconnected pull-ups
        };

        (self.data[port] & 0x80) | out_bits | (in_bits & !dir & 0x7F)
    }

    pub fn save_state(&self) -> MdInputSaveState {
        MdInputSaveState {
            data: self.data,
            ctrl: self.ctrl,
            tx: self.tx,
            rx: self.rx,
            sctrl: self.sctrl,
            pad_mode: self.pad_mode,
            multitap_mode: self.multitap_mode,
            players: self.players,
            pad_states: self.pad_states,
            team_player: self.team_player,
            ext_irq_pending: self.ext_irq_pending,
        }
    }

    pub fn load_state(&mut self, st: &MdInputSaveState) {
        self.data = st.data;
        self.ctrl = st.ctrl;
        self.tx = st.tx;
        self.rx = st.rx;
        self.sctrl = st.sctrl;
        self.pad_mode = st.pad_mode;
        self.multitap_mode = st.multitap_mode;
        self.players = st.players;
        self.pad_states = st.pad_states;
        self.team_player = st.team_player;
        self.ext_irq_pending = st.ext_irq_pending;
    }
}
