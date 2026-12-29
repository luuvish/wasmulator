// SPDX-License-Identifier: MIT
//! Clean-room PS1 SIO0 Controller & Memory Card Serial Bus (`0x1F80_1040..=0x1F80_104E`):
//! - Up to **4P Multitap** controller support (`Port 0..=3`)
//! - **Digital** (`0x41`) and **DualShock Analog + Config + Rumble** (`0x73`, `0x42`, `0x43`,
//!   `0x44`, `0x45`, `0x46`, `0x47`, `0x4C`, `0x4D`) driving 4P `[low, high]` `FrameStats::rumble`
//! - Dual `128 KiB` Memory Cards (`mc0`, `mc1`) with full `0x52` Read / `0x57` Write / `0x53` ID
//!   protocol, XOR sector checksum verification, persistent dirty flags, and clean-room blank card
//!   formatting matching `apps/web::createBlankPsxMemoryCard` byte-for-byte.

use serde::{Deserialize, Serialize};
use wasmulator_core_api::{button_bits, InputFrame};

use crate::profile::{PsxControllerMode, PSX_MEMORY_CARD_BYTES};

/// PS1 Interrupt bit for SIO0 (Controller / Memory Card ACK).
pub const IRQ_SIO0: u32 = 1 << 7;

/// Number of 128-byte sectors in one `128 KiB` PSX Memory Card (`1024`).
pub const MC_SECTOR_COUNT: usize = 1024;
/// Byte size of one Memory Card sector (`128` bytes).
pub const MC_SECTOR_BYTES: usize = 128;

/// Formats a clean-room blank `128 KiB` PSX Memory Card (`1024` frames × `128` bytes)
/// matching `apps/web/src/storage/opfs-store.ts::createBlankPsxMemoryCard` byte-for-byte.
pub fn create_blank_memory_card() -> Vec<u8> {
    let mut card = vec![0u8; PSX_MEMORY_CARD_BYTES];
    // Frame 0: "MC" header + XOR checksum
    card[0] = 0x4D;
    card[1] = 0x43;
    card[127] = 0x4D ^ 0x43;

    // Frames 1..=15: 15 free directory slot entries
    for slot in 1..=15 {
        let base = slot * 128;
        card[base] = 0xA0;
        card[base + 8] = 0xFF;
        card[base + 9] = 0xFF;
        let mut xor = 0u8;
        for b in &card[base..base + 127] {
            xor ^= *b;
        }
        card[base + 127] = xor;
    }

    // Frames 16..=35: Empty broken-sector list
    for idx in 16..=35 {
        let base = idx * 128;
        card[base] = 0xFF;
        card[base + 1] = 0xFF;
        card[base + 2] = 0xFF;
        card[base + 3] = 0xFF;
        card[base + 8] = 0xFF;
        card[base + 9] = 0xFF;
        let mut xor = 0u8;
        for b in &card[base..base + 127] {
            xor ^= *b;
        }
        card[base + 127] = xor;
    }

    card
}

/// Active device selected for the current SIO0 chip-select (`JOY_CTRL.bit1 = 1`) transaction.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
enum ActiveDevice {
    #[default]
    None,
    Controller {
        port: u8,
        cmd: u8,
        step: u16,
        multitap_mode: bool,
    },
    MemoryCard {
        slot: u8,
        cmd: u8,
        step: u16,
    },
}

/// Per-controller DualShock persistent configuration & rumble motor state.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ControllerState {
    pub analog_enabled: bool,
    pub analog_locked: bool,
    pub config_mode: bool,
    /// `0x4D` actuator byte map (`0x00` = small/high-freq motor, `0x01` = large/low-freq motor, `0xFF` = unused).
    pub rumble_map: [u8; 6],
    /// Current `[low_motor, high_motor]` intensity in `0..=255` matching `FrameStats::rumble`.
    pub rumble: [u8; 2],
}

impl Default for ControllerState {
    fn default() -> Self {
        Self::new(true)
    }
}

impl ControllerState {
    pub const fn new(analog_enabled: bool) -> Self {
        Self {
            analog_enabled,
            analog_locked: false,
            config_mode: false,
            rumble_map: [0x00, 0x01, 0xFF, 0xFF, 0xFF, 0xFF],
            rumble: [0, 0],
        }
    }
}

/// Single `128 KiB` Memory Card slot (`mc0` or `mc1`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct MemoryCardSlot {
    pub inserted: bool,
    /// Hardware flag bit 3 (`0x08` = untouched since insertion; cleared after first write).
    pub untouched_flag: bool,
    /// True if written since the last `flush_persistent_storage()`.
    pub dirty: bool,
    pub data: Vec<u8>,
}

impl MemoryCardSlot {
    pub fn new_formatted() -> Self {
        Self {
            inserted: true,
            untouched_flag: true,
            dirty: false,
            data: create_blank_memory_card(),
        }
    }

    pub fn load_bytes(&mut self, bytes: &[u8]) {
        self.data.resize(PSX_MEMORY_CARD_BYTES, 0);
        if bytes.len() >= PSX_MEMORY_CARD_BYTES {
            self.data.copy_from_slice(&bytes[..PSX_MEMORY_CARD_BYTES]);
        } else {
            self.data = create_blank_memory_card();
            let copy_len = bytes.len().min(PSX_MEMORY_CARD_BYTES);
            self.data[..copy_len].copy_from_slice(&bytes[..copy_len]);
        }
        self.inserted = true;
        self.untouched_flag = true;
        self.dirty = false;
    }

    #[inline]
    pub const fn status_flag(&self) -> u8 {
        if self.untouched_flag {
            0x08
        } else {
            0x00
        }
    }
}

/// Complete PS1 SIO0 Serial Bus (4P Multitap Controllers + Dual `128 KiB` Memory Cards).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PsxSio {
    pub mode_reg: u16,
    pub ctrl_reg: u16,
    pub baud_reg: u16,
    pub irq_pending: bool,
    pub ack_cycles: u32,
    rx_byte: u8,
    rx_ready: bool,
    active: ActiveDevice,
    /// Temporary Memory Card sector transfer staging state.
    mc_msb: u8,
    mc_lsb: u8,
    mc_checksum: u8,
    mc_write_buf: Vec<u8>,
    mc_write_status: u8,
    /// Temporary controller command parameter staging (for `0x43`/`0x44`/`0x4D`).
    pad_param: [u8; 6],
    /// Global default controller mode (`Digital` vs `DualShock`).
    pub controller_mode: PsxControllerMode,
    /// Per-player DualShock state (`0..4`).
    pub pads: [ControllerState; 4],
    /// Current latched 4P `InputFrame` snapshot (buttons + 4 analog axes per port).
    pub pad_buttons: [u32; 4],
    pub pad_axes: [[i16; 4]; 4],
    /// Dual `128 KiB` Memory Cards (`0 = mc0`, `1 = mc1`).
    pub memcards: [MemoryCardSlot; 2],
}

impl Default for PsxSio {
    fn default() -> Self {
        Self::new(PsxControllerMode::DualShock)
    }
}

impl PsxSio {
    pub fn new(mode: PsxControllerMode) -> Self {
        let analog = mode == PsxControllerMode::DualShock;
        Self {
            mode_reg: 0x000D,
            ctrl_reg: 0,
            baud_reg: 0x0088,
            irq_pending: false,
            ack_cycles: 0,
            rx_byte: 0xFF,
            rx_ready: false,
            active: ActiveDevice::None,
            mc_msb: 0,
            mc_lsb: 0,
            mc_checksum: 0,
            mc_write_buf: vec![0u8; MC_SECTOR_BYTES],
            mc_write_status: 0x47,
            pad_param: [0; 6],
            controller_mode: mode,
            pads: [
                ControllerState::new(analog),
                ControllerState::new(analog),
                ControllerState::new(analog),
                ControllerState::new(analog),
            ],
            pad_buttons: [0; 4],
            pad_axes: [[0; 4]; 4],
            memcards: [
                MemoryCardSlot::new_formatted(),
                MemoryCardSlot::new_formatted(),
            ],
        }
    }

    pub fn reset(&mut self) {
        let analog = self.controller_mode == PsxControllerMode::DualShock;
        self.mode_reg = 0x000D;
        self.ctrl_reg = 0;
        self.baud_reg = 0x0088;
        self.irq_pending = false;
        self.ack_cycles = 0;
        self.rx_byte = 0xFF;
        self.rx_ready = false;
        self.active = ActiveDevice::None;
        for pad in &mut self.pads {
            *pad = ControllerState::new(analog);
        }
    }

    /// Switches Digital (`0x41`) vs DualShock (`0x73` + Rumble) mode across all 4 ports.
    pub fn set_controller_mode(&mut self, mode: PsxControllerMode) {
        self.controller_mode = mode;
        let analog = mode == PsxControllerMode::DualShock;
        for pad in &mut self.pads {
            pad.analog_enabled = analog;
            if !analog {
                pad.rumble = [0, 0];
            }
        }
    }

    /// Updates live 4P input state from the frame's 128-byte [`InputFrame`].
    pub fn update_input(&mut self, input: &InputFrame) {
        self.pad_buttons = input.pad_buttons;
        for p in 0..4 {
            self.pad_axes[p] = [
                input.axis(p as u8, 0), // LX
                input.axis(p as u8, 1), // LY
                input.axis(p as u8, 2), // RX
                input.axis(p as u8, 3), // RY
            ];
        }
    }

    /// Returns current 4P `[low_motor, high_motor]` rumble intensities for `FrameStats::rumble`.
    #[inline]
    pub const fn rumble_state(&self) -> [[u8; 2]; 4] {
        [
            self.pads[0].rumble,
            self.pads[1].rumble,
            self.pads[2].rumble,
            self.pads[3].rumble,
        ]
    }

    /// Returns `true` if either `mc0` or `mc1` has unflushed writes.
    #[inline]
    pub fn any_memcard_dirty(&self) -> bool {
        self.memcards[0].dirty || self.memcards[1].dirty
    }

    /// Returns the packed PS1 16-bit active-low digital button state for `port` (`0..4`).
    #[inline]
    pub fn digital_buttons_u16(&self, port: usize) -> u16 {
        let b = self.pad_buttons.get(port).copied().unwrap_or(0);
        let mut lo = 0xFFu8;
        let mut hi = 0xFFu8;

        if (b & button_bits::SELECT) != 0 {
            lo &= !(1 << 0);
        }
        if (b & button_bits::L3) != 0 {
            lo &= !(1 << 1);
        }
        if (b & button_bits::R3) != 0 {
            lo &= !(1 << 2);
        }
        if (b & button_bits::START) != 0 {
            lo &= !(1 << 3);
        }
        if (b & button_bits::UP) != 0 {
            lo &= !(1 << 4);
        }
        if (b & button_bits::RIGHT) != 0 {
            lo &= !(1 << 5);
        }
        if (b & button_bits::DOWN) != 0 {
            lo &= !(1 << 6);
        }
        if (b & button_bits::LEFT) != 0 {
            lo &= !(1 << 7);
        }

        if (b & button_bits::L2) != 0 {
            hi &= !(1 << 0);
        }
        if (b & button_bits::R2) != 0 {
            hi &= !(1 << 1);
        }
        if (b & button_bits::L) != 0 {
            hi &= !(1 << 2);
        }
        if (b & button_bits::R) != 0 {
            hi &= !(1 << 3);
        }
        if (b & button_bits::Y) != 0 {
            // N (Triangle)
            hi &= !(1 << 4);
        }
        if (b & button_bits::A) != 0 {
            // E (Circle)
            hi &= !(1 << 5);
        }
        if (b & button_bits::B) != 0 {
            // S (Cross)
            hi &= !(1 << 6);
        }
        if (b & button_bits::X) != 0 {
            // W (Square)
            hi &= !(1 << 7);
        }

        u16::from(lo) | (u16::from(hi) << 8)
    }

    /// Returns DualShock `[rx, ry, lx, ly]` analog axis bytes (`0x00..=0xFF`, center `0x80`).
    #[inline]
    pub fn analog_axes_u8(&self, port: usize) -> [u8; 4] {
        let axes = self.pad_axes.get(port).copied().unwrap_or([0; 4]);
        [
            axis_i16_to_u8(axes[2]), // RX
            axis_i16_to_u8(axes[3]), // RY
            axis_i16_to_u8(axes[0]), // LX
            axis_i16_to_u8(axes[1]), // LY
        ]
    }

    /// Advances SIO0 ACK/IRQ timing by `cpu_cycles`; returns `IRQ_SIO0` if an IRQ fired.
    pub fn tick(&mut self, cpu_cycles: u32) -> u32 {
        if self.ack_cycles > 0 {
            if cpu_cycles >= self.ack_cycles {
                self.ack_cycles = 0;
                if (self.ctrl_reg & (1 << 12)) != 0 {
                    self.irq_pending = true;
                    return IRQ_SIO0;
                }
            } else {
                self.ack_cycles -= cpu_cycles;
            }
        }
        0
    }

    /// Reads a byte/halfword/word from SIO0 MMIO (`0x1F80_1040..=0x1F80_104E`).
    pub fn read_reg(&mut self, addr: u32) -> u32 {
        match addr & 0x0E {
            0x00 => {
                let b = if self.rx_ready {
                    self.rx_ready = false;
                    self.rx_byte
                } else {
                    0xFF
                };
                u32::from(b) | 0xFFFF_FF00
            }
            0x04 => self.read_stat(),
            0x08 => u32::from(self.mode_reg),
            0x0A => u32::from(self.ctrl_reg),
            0x0E => u32::from(self.baud_reg),
            _ => 0,
        }
    }

    /// Side-effect-free peek for debugger.
    pub fn peek_reg(&self, addr: u32) -> u32 {
        match addr & 0x0E {
            0x00 => u32::from(self.rx_byte),
            0x04 => self.read_stat(),
            0x08 => u32::from(self.mode_reg),
            0x0A => u32::from(self.ctrl_reg),
            0x0E => u32::from(self.baud_reg),
            _ => 0,
        }
    }

    #[inline]
    pub fn read_stat(&self) -> u32 {
        let mut s = 0x0000_0005u32; // TX Ready 1 (bit 0) + TX Ready 2 (bit 2)
        if self.rx_ready {
            s |= 1 << 1;
        }
        if self.ack_cycles > 0 {
            s |= 1 << 7;
        }
        if self.irq_pending {
            s |= 1 << 9;
        }
        s
    }

    /// Writes to SIO0 MMIO (`0x1F80_1040..=0x1F80_104E`); returns `IRQ_SIO0` if immediate IRQ fires.
    pub fn write_reg(&mut self, addr: u32, val: u32) -> u32 {
        match addr & 0x0E {
            0x00 => {
                let tx = (val & 0xFF) as u8;
                self.transfer_byte(tx)
            }
            0x08 => {
                self.mode_reg = (val & 0xFFFF) as u16;
                0
            }
            0x0A => {
                let v = (val & 0xFFFF) as u16;
                if (v & (1 << 4)) != 0 {
                    // ACK clears IRQ flag
                    self.irq_pending = false;
                }
                if (v & (1 << 6)) != 0 {
                    // Reset SIO0
                    self.ctrl_reg = 0;
                    self.mode_reg = 0;
                    self.irq_pending = false;
                    self.ack_cycles = 0;
                    self.rx_ready = false;
                    self.rx_byte = 0xFF;
                    self.active = ActiveDevice::None;
                    return 0;
                }
                // Bits 4 and 6 are write-only triggers.
                self.ctrl_reg = v & !0x0050;
                if (self.ctrl_reg & (1 << 1)) == 0 {
                    // Chip-select deasserted -> end active transfer cleanly
                    self.active = ActiveDevice::None;
                    self.ack_cycles = 0;
                }
                0
            }
            0x0E => {
                self.baud_reg = (val & 0xFFFF) as u16;
                0
            }
            _ => 0,
        }
    }

    fn transfer_byte(&mut self, tx: u8) -> u32 {
        if (self.ctrl_reg & (1 << 1)) == 0 {
            self.rx_byte = 0xFF;
            self.rx_ready = true;
            self.active = ActiveDevice::None;
            return 0;
        }

        let slot = ((self.ctrl_reg >> 13) & 1) as u8;
        let (rx, ack) = match self.active {
            ActiveDevice::None => match tx {
                0x01..=0x04 => {
                    // Direct port 1/2 (tx=0x01) or Multitap sub-port (tx=0x01..=0x04)
                    let port = if tx == 0x01 { slot } else { tx - 1 };
                    self.active = ActiveDevice::Controller {
                        port: port & 3,
                        cmd: 0,
                        step: 0,
                        multitap_mode: false,
                    };
                    (0xFF, true)
                }
                0x81 if self.memcards[slot as usize].inserted => {
                    self.active = ActiveDevice::MemoryCard {
                        slot,
                        cmd: 0,
                        step: 0,
                    };
                    (0xFF, true)
                }
                _ => (0xFF, false),
            },
            ActiveDevice::Controller {
                port,
                cmd,
                step,
                multitap_mode,
            } => self.step_controller(port, cmd, step, multitap_mode, tx),
            ActiveDevice::MemoryCard { slot, cmd, step } => self.step_memcard(slot, cmd, step, tx),
        };

        self.rx_byte = rx;
        self.rx_ready = true;
        if ack {
            // Schedule short deterministic ACK pulse (~120 cycles -> immediate IRQ7 when ACK_INT_EN set).
            self.ack_cycles = 120;
            if (self.ctrl_reg & (1 << 12)) != 0 {
                self.irq_pending = true;
                return IRQ_SIO0;
            }
        } else {
            self.ack_cycles = 0;
            self.active = ActiveDevice::None;
        }
        0
    }

    fn step_controller(
        &mut self,
        port: u8,
        cmd: u8,
        step: u16,
        multitap_mode: bool,
        tx: u8,
    ) -> (u8, bool) {
        let p = (port as usize) & 3;
        if step == 0 {
            // Command byte
            let new_cmd = tx;
            let id_byte = if self.pads[p].config_mode {
                0xF3
            } else if self.controller_mode == PsxControllerMode::DualShock
                && self.pads[p].analog_enabled
            {
                0x73
            } else {
                0x41
            };
            self.pad_param = [0; 6];
            let valid = matches!(
                new_cmd,
                0x42 | 0x43 | 0x44 | 0x45 | 0x46 | 0x47 | 0x4C | 0x4D
            );
            if !valid {
                self.active = ActiveDevice::None;
                return (0xFF, false);
            }
            self.active = ActiveDevice::Controller {
                port,
                cmd: new_cmd,
                step: 1,
                multitap_mode: false,
            };
            return (id_byte, true);
        }

        // Check for PS1 Multitap 4-port packet mode on step 1 when `cmd == 0x42` & `tx == 0x01` on slot 0.
        if step == 1 && cmd == 0x42 && tx == 0x01 && port == 0 {
            self.active = ActiveDevice::Controller {
                port,
                cmd,
                step: 2,
                multitap_mode: true,
            };
            return (0x5A, true);
        }

        if multitap_mode && cmd == 0x42 {
            return self.step_multitap_poll(step, tx);
        }

        if step == 1 {
            self.active = ActiveDevice::Controller {
                port,
                cmd,
                step: 2,
                multitap_mode: false,
            };
            return (0x5A, true);
        }

        let data_idx = (step - 2) as usize;
        let analog_active =
            self.controller_mode == PsxControllerMode::DualShock && self.pads[p].analog_enabled;
        let config_active = self.pads[p].config_mode;
        let total_data_bytes = if config_active || analog_active { 6 } else { 2 };

        let rx = match cmd {
            0x42 => {
                // Apply DualShock rumble motor command bytes cleanly for this port
                if self.controller_mode == PsxControllerMode::DualShock && data_idx < 6 {
                    let mapped = self.pads[p].rumble_map[data_idx];
                    if mapped == 0x00 {
                        // Small high-frequency motor (bit 0 active -> 255)
                        self.pads[p].rumble[1] = if (tx & 1) != 0 { 255 } else { 0 };
                    } else if mapped == 0x01 {
                        // Large low-frequency motor (variable 0..=255)
                        self.pads[p].rumble[0] = tx;
                    }
                }
                self.read_pad_poll_byte(p, data_idx)
            }
            0x43 => {
                // Enter (tx=1) / Exit (tx=0) DualShock config mode at data_idx == 0
                if data_idx == 0 {
                    self.pad_param[0] = tx;
                }
                let out = if config_active {
                    0x00
                } else {
                    self.read_pad_poll_byte(p, data_idx)
                };
                if data_idx + 1 == total_data_bytes
                    && self.controller_mode == PsxControllerMode::DualShock
                {
                    self.pads[p].config_mode = self.pad_param[0] != 0;
                }
                out
            }
            0x44 => {
                // Set analog mode & lock (config mode only)
                if data_idx < 6 {
                    self.pad_param[data_idx] = tx;
                }
                if data_idx + 1 == total_data_bytes && config_active {
                    self.pads[p].analog_enabled = self.pad_param[0] != 0;
                    self.pads[p].analog_locked = self.pad_param[1] == 0x03;
                }
                0x00
            }
            0x45 => {
                // Query DualShock model
                let reply = [
                    0x01,
                    0x02,
                    u8::from(self.pads[p].analog_enabled),
                    0x02,
                    0x01,
                    0x00,
                ];
                reply.get(data_idx).copied().unwrap_or(0x00)
            }
            0x46 | 0x47 | 0x4C => {
                if data_idx == 0 {
                    self.pad_param[0] = tx;
                }
                let reply = match (cmd, self.pad_param[0]) {
                    (0x46, 0) => [0x00, 0x00, 0x01, 0x02, 0x00, 0x0A],
                    (0x46, _) => [0x00, 0x00, 0x01, 0x01, 0x01, 0x14],
                    (0x47, _) => [0x00, 0x00, 0x02, 0x00, 0x01, 0x00],
                    (0x4C, 0) => [0x00, 0x00, 0x00, 0x04, 0x00, 0x00],
                    _ => [0x00, 0x00, 0x00, 0x07, 0x00, 0x00],
                };
                reply.get(data_idx).copied().unwrap_or(0x00)
            }
            0x4D => {
                // Map DualShock rumble actuator bytes (`0x00`=small/high, `0x01`=large/low, `0xFF`=off)
                let prev = self.pads[p]
                    .rumble_map
                    .get(data_idx)
                    .copied()
                    .unwrap_or(0xFF);
                if config_active && data_idx < 6 {
                    self.pads[p].rumble_map[data_idx] = tx;
                }
                prev
            }
            _ => 0xFF,
        };

        let more = data_idx + 1 < total_data_bytes;
        if more {
            self.active = ActiveDevice::Controller {
                port,
                cmd,
                step: step + 1,
                multitap_mode: false,
            };
        } else {
            self.active = ActiveDevice::None;
        }
        (rx, more)
    }

    /// 4-Port PS1 Multitap poll: streams 4 × 8-byte sub-packets (`[id, 0x5A, btn_lo, btn_hi, rx, ry, lx, ly]`).
    fn step_multitap_poll(&mut self, step: u16, tx: u8) -> (u8, bool) {
        let idx = (step - 2) as usize; // 0..32
        let sub_port = idx / 8;
        let sub_off = idx % 8;
        if sub_port >= 4 {
            self.active = ActiveDevice::None;
            return (0xFF, false);
        }
        let analog = self.controller_mode == PsxControllerMode::DualShock
            && self.pads[sub_port].analog_enabled;
        let rx = match sub_off {
            0 => {
                if analog {
                    0x73
                } else {
                    0x41
                }
            }
            1 => 0x5A,
            2..=7 => {
                let d = sub_off - 2;
                if self.controller_mode == PsxControllerMode::DualShock && d < 6 {
                    let mapped = self.pads[sub_port].rumble_map[d];
                    if mapped == 0x00 {
                        self.pads[sub_port].rumble[1] = if (tx & 1) != 0 { 255 } else { 0 };
                    } else if mapped == 0x01 {
                        self.pads[sub_port].rumble[0] = tx;
                    }
                }
                self.read_pad_poll_byte(sub_port, d)
            }
            _ => 0xFF,
        };
        let more = idx + 1 < 32;
        if more {
            self.active = ActiveDevice::Controller {
                port: 0,
                cmd: 0x42,
                step: step + 1,
                multitap_mode: true,
            };
        } else {
            self.active = ActiveDevice::None;
        }
        (rx, more)
    }

    fn read_pad_poll_byte(&self, port: usize, data_idx: usize) -> u8 {
        let btns = self.digital_buttons_u16(port);
        let axes = self.analog_axes_u8(port);
        match data_idx {
            0 => (btns & 0xFF) as u8,
            1 => (btns >> 8) as u8,
            2 => axes[0], // RX
            3 => axes[1], // RY
            4 => axes[2], // LX
            5 => axes[3], // LY
            _ => 0xFF,
        }
    }

    fn step_memcard(&mut self, slot: u8, cmd: u8, step: u16, tx: u8) -> (u8, bool) {
        let s = (slot as usize) & 1;
        if !self.memcards[s].inserted {
            self.active = ActiveDevice::None;
            return (0xFF, false);
        }
        if step == 0 {
            let flag = self.memcards[s].status_flag();
            if !matches!(tx, 0x52 | 0x57 | 0x53) {
                self.active = ActiveDevice::None;
                return (flag, false);
            }
            self.mc_msb = 0;
            self.mc_lsb = 0;
            self.mc_checksum = 0;
            self.mc_write_status = 0x47;
            self.active = ActiveDevice::MemoryCard {
                slot,
                cmd: tx,
                step: 1,
            };
            return (flag, true);
        }

        let (rx, more) = match cmd {
            0x53 => {
                // Get Memory Card ID
                match step {
                    1 => (0x5A, true),
                    2 => (0x5D, true),
                    3 => (0x5C, true),
                    4 => (0x5D, true),
                    5 => (0x04, true),
                    6 => (0x00, true),
                    7 => (0x00, true),
                    8 => (0x80, false),
                    _ => (0xFF, false),
                }
            }
            0x52 => {
                // Read 128-byte sector
                match step {
                    1 => (0x5A, true),
                    2 => (0x5D, true),
                    3 => {
                        self.mc_msb = tx;
                        (0x00, true)
                    }
                    4 => {
                        self.mc_lsb = tx;
                        (self.mc_msb, true)
                    }
                    5 => (0x5C, true),
                    6 => (0x5D, true),
                    7 => {
                        let sector = (usize::from(self.mc_msb) << 8) | usize::from(self.mc_lsb);
                        if sector >= MC_SECTOR_COUNT {
                            (0xFF, false)
                        } else {
                            self.mc_checksum = self.mc_msb ^ self.mc_lsb;
                            (self.mc_msb, true)
                        }
                    }
                    8 => (self.mc_lsb, true),
                    9..=136 => {
                        let byte_idx = (step - 9) as usize;
                        let sector = (usize::from(self.mc_msb) << 8) | usize::from(self.mc_lsb);
                        let off = sector * MC_SECTOR_BYTES + byte_idx;
                        let b = self.memcards[s].data.get(off).copied().unwrap_or(0);
                        self.mc_checksum ^= b;
                        (b, true)
                    }
                    137 => (self.mc_checksum, true),
                    138 => (0x47, false), // 'G' = Good
                    _ => (0xFF, false),
                }
            }
            0x57 => {
                // Write 128-byte sector
                match step {
                    1 => (0x5A, true),
                    2 => (0x5D, true),
                    3 => {
                        self.mc_msb = tx;
                        self.mc_checksum = tx;
                        (0x00, true)
                    }
                    4 => {
                        self.mc_lsb = tx;
                        self.mc_checksum ^= tx;
                        (self.mc_msb, true)
                    }
                    5..=132 => {
                        let byte_idx = (step - 5) as usize;
                        if byte_idx < self.mc_write_buf.len() {
                            self.mc_write_buf[byte_idx] = tx;
                        }
                        self.mc_checksum ^= tx;
                        let prev = if byte_idx == 0 {
                            self.mc_lsb
                        } else {
                            self.mc_write_buf[byte_idx - 1]
                        };
                        (prev, true)
                    }
                    133 => {
                        let sector = (usize::from(self.mc_msb) << 8) | usize::from(self.mc_lsb);
                        if sector >= MC_SECTOR_COUNT {
                            self.mc_write_status = 0xFF; // Bad sector
                        } else if tx != self.mc_checksum {
                            self.mc_write_status = 0x4E; // 'N' = Bad checksum
                        } else {
                            let off = sector * MC_SECTOR_BYTES;
                            if off + MC_SECTOR_BYTES <= self.memcards[s].data.len() {
                                self.memcards[s].data[off..off + MC_SECTOR_BYTES]
                                    .copy_from_slice(&self.mc_write_buf[..MC_SECTOR_BYTES]);
                                self.memcards[s].untouched_flag = false;
                                self.memcards[s].dirty = true;
                                self.mc_write_status = 0x47; // 'G' = Good
                            } else {
                                self.mc_write_status = 0xFF;
                            }
                        }
                        (self.mc_write_buf[MC_SECTOR_BYTES - 1], true)
                    }
                    134 => (0x5C, true),
                    135 => (0x5D, true),
                    136 => (self.mc_write_status, false),
                    _ => (0xFF, false),
                }
            }
            _ => (0xFF, false),
        };

        if more {
            self.active = ActiveDevice::MemoryCard {
                slot,
                cmd,
                step: step + 1,
            };
        } else {
            self.active = ActiveDevice::None;
        }
        (rx, more)
    }
}

#[inline]
const fn axis_i16_to_u8(val: i16) -> u8 {
    let shifted = (val as i32 + 32768) >> 8;
    if shifted < 0 {
        0
    } else if shifted > 255 {
        255
    } else {
        shifted as u8
    }
}
