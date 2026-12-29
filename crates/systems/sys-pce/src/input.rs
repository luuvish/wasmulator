// SPDX-License-Identifier: MIT
//! PC Engine Joypad I/O Controller (`$1000..=$13FF` in hardware bank `$FF`):
//! - 4P Multitap (5-port hardware ring, ports `0..=3` driven by canonical 128B `InputFrame`)
//! - 2-Button Standard Pad and 6-Button Avenue Pad 6 (`III`/`IV`/`V`/`VI` + `$00` ID signature)
//! - Deterministic Turbo I / II rapid-fire switches

use serde::{Deserialize, Serialize};
use wasmulator_core_api::{button_bits, InputFrame};

use crate::profile::{PcePadConfig, PcePadMode};

/// Serializable joypad / multitap state.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct JoypadSaveState {
    pub sel: bool,
    pub clr: bool,
    pub port_index: u8,
    pub six_btn_phase: bool,
    pub pad_buttons: [u32; 4],
    pub turbo_phase: u8,
    pub config: PcePadConfig,
}

/// Clean-room PCE Joypad & 4P Multitap I/O port controller (`$1000`).
#[derive(Clone, Debug)]
pub struct JoypadIo {
    /// Current `SEL` output line (`$1000` bit 0: `1` = D-pad, `0` = buttons).
    pub sel: bool,
    /// Current `CLR` output line (`$1000` bit 1: `1` = reset Multitap port counter to 0).
    pub clr: bool,
    /// Current Multitap port counter (`0..=4`; `0..=3` map to `InputFrame::pad_buttons[0..4]`).
    pub port_index: u8,
    /// 6-button Avenue Pad 6 alternating phase (`false` = standard buttons, `true` = III/IV/V/VI + `$0` ID).
    pub six_btn_phase: bool,
    /// Latched 4-player canonical button states from `InputFrame`.
    pub pad_buttons: [u32; 4],
    /// Frame counter phase for deterministic Turbo I / II pulsing.
    pub turbo_phase: u8,
    /// Active controller mode (`2-button` / `6-button`) and Turbo I / II flags.
    pub config: PcePadConfig,
}

impl Default for JoypadIo {
    fn default() -> Self {
        Self::new()
    }
}

impl JoypadIo {
    pub const fn new() -> Self {
        Self {
            sel: false,
            clr: false,
            port_index: 0,
            six_btn_phase: false,
            pad_buttons: [0; 4],
            turbo_phase: 0,
            config: PcePadConfig {
                mode: PcePadMode::TwoButton,
                turbo_i: false,
                turbo_ii: false,
            },
        }
    }

    pub fn reset(&mut self) {
        self.sel = false;
        self.clr = false;
        self.port_index = 0;
        self.six_btn_phase = false;
        self.turbo_phase = 0;
    }

    /// Updates latched 4-player buttons from the current 128B `InputFrame`.
    #[inline]
    pub fn latch_input(&mut self, input: &InputFrame, frame_number: u64) {
        self.pad_buttons = input.pad_buttons;
        // ~15 Hz deterministic turbo pulse (2 frames on, 2 frames off).
        self.turbo_phase = ((frame_number >> 1) & 1) as u8;
    }

    /// Handles a CPU write to `$1000` (bits 0 = `SEL`, 1 = `CLR`).
    #[inline]
    pub fn write(&mut self, val: u8) {
        let next_sel = (val & 0x01) != 0;
        let next_clr = (val & 0x02) != 0;

        // Rising edge of CLR resets Multitap port counter to 0 and toggles 6-button Avenue Pad 6 phase.
        if next_clr && !self.clr {
            self.port_index = 0;
            if self.config.mode == PcePadMode::SixButton {
                self.six_btn_phase = !self.six_btn_phase;
            } else {
                self.six_btn_phase = false;
            }
        } else if !next_clr && next_sel && !self.sel {
            // Rising edge of SEL while CLR == 0 steps the Multitap ring to the next player port.
            if self.port_index < 5 {
                self.port_index += 1;
            }
        }

        if next_clr {
            self.port_index = 0;
        }

        self.sel = next_sel;
        self.clr = next_clr;
    }

    /// Reads the active-low 4-bit controller nibble + upper region/CD presence bits (`$1000`).
    #[inline]
    pub fn read(&self, cdrom_attached: bool) -> u8 {
        // Upper bits: bit 7 = !cdrom_attached (0 = CD unit attached), bit 6 = 1 (Japan PCE), bits 5..4 = 1.
        let upper = if cdrom_attached { 0x70 } else { 0xF0 };

        if self.clr {
            // While CLR is asserted, data lines float high (0x0F).
            return upper | 0x0F;
        }

        let port = self.port_index as usize;
        if port >= 4 {
            // Port 4 (5th multitap slot): no controller pressed.
            return upper | 0x0F;
        }

        let raw = self.pad_buttons[port];
        let use_six = self.config.mode == PcePadMode::SixButton && self.six_btn_phase;

        let nibble = if self.sel {
            if use_six {
                // Avenue Pad 6 extended cycle: D-pad nibble reads 0x00 (all 4 bits low = 6-button ID!).
                0x00
            } else {
                // Standard D-pad nibble (active-low: bit 0=Up, 1=Right, 2=Down, 3=Left).
                let mut n = 0x0Fu8;
                if (raw & button_bits::UP) != 0 {
                    n &= !0x01;
                }
                if (raw & button_bits::RIGHT) != 0 {
                    n &= !0x02;
                }
                if (raw & button_bits::DOWN) != 0 {
                    n &= !0x04;
                }
                if (raw & button_bits::LEFT) != 0 {
                    n &= !0x08;
                }
                n
            }
        } else if use_six {
            // Avenue Pad 6 extended cycle buttons (active-low: bit 0=III, 1=IV, 2=V, 3=VI).
            let mut n = 0x0Fu8;
            if (raw & button_bits::X) != 0 {
                n &= !0x01;
            }
            if (raw & button_bits::Y) != 0 {
                n &= !0x02;
            }
            if (raw & button_bits::L) != 0 {
                n &= !0x04;
            }
            if (raw & button_bits::R) != 0 {
                n &= !0x08;
            }
            n
        } else {
            // Standard buttons (active-low: bit 0=I, 1=II, 2=Select, 3=Run).
            let mut n = 0x0Fu8;
            let press_i =
                (raw & button_bits::A) != 0 && (!self.config.turbo_i || self.turbo_phase == 0);
            let press_ii =
                (raw & button_bits::B) != 0 && (!self.config.turbo_ii || self.turbo_phase == 0);
            if press_i {
                n &= !0x01;
            }
            if press_ii {
                n &= !0x02;
            }
            if (raw & button_bits::SELECT) != 0 {
                n &= !0x04;
            }
            if (raw & button_bits::START) != 0 {
                n &= !0x08;
            }
            n
        };

        upper | (nibble & 0x0F)
    }

    /// Packs current player `port` (`0..4`) into the standard HuC/BIOS `$2228+port` joypad byte
    /// (`bit 0=I, 1=II, 2=Select, 3=Run, 4=Up, 5=Right, 6=Down, 7=Left`; active-high).
    #[inline]
    pub fn bios_joy_byte(&self, port: usize) -> u8 {
        if port >= 4 {
            return 0;
        }
        let raw = self.pad_buttons[port];
        let mut out = 0u8;
        if (raw & button_bits::A) != 0 && (!self.config.turbo_i || self.turbo_phase == 0) {
            out |= 0x01;
        }
        if (raw & button_bits::B) != 0 && (!self.config.turbo_ii || self.turbo_phase == 0) {
            out |= 0x02;
        }
        if (raw & button_bits::SELECT) != 0 {
            out |= 0x04;
        }
        if (raw & button_bits::START) != 0 {
            out |= 0x08;
        }
        if (raw & button_bits::UP) != 0 {
            out |= 0x10;
        }
        if (raw & button_bits::RIGHT) != 0 {
            out |= 0x20;
        }
        if (raw & button_bits::DOWN) != 0 {
            out |= 0x40;
        }
        if (raw & button_bits::LEFT) != 0 {
            out |= 0x80;
        }
        out
    }

    pub fn save_state(&self) -> JoypadSaveState {
        JoypadSaveState {
            sel: self.sel,
            clr: self.clr,
            port_index: self.port_index,
            six_btn_phase: self.six_btn_phase,
            pad_buttons: self.pad_buttons,
            turbo_phase: self.turbo_phase,
            config: self.config,
        }
    }

    pub fn load_state(&mut self, st: &JoypadSaveState) {
        self.sel = st.sel;
        self.clr = st.clr;
        self.port_index = st.port_index;
        self.six_btn_phase = st.six_btn_phase;
        self.pad_buttons = st.pad_buttons;
        self.turbo_phase = st.turbo_phase;
        self.config = st.config;
    }
}
