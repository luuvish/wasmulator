// SPDX-License-Identifier: MIT
//! Clean-room Sega Dreamcast Maple Bus DMA Controller (`0x005F_6C00..=0x005F_6CFF`):
//! - Full Maple DMA frame processor (`GET_INFO`, `RESET`, `SHUTDOWN`, `GET_COND`, `GET_MEM_INFO`,
//!   `BLOCK_READ`, `BLOCK_WRITE`, `GET_LAST_ERROR`, `SET_COND`).
//! - **4P Dreamcast Controllers**: `D-Pad`, `A/B/X/Y/Start`, Analog Stick (`LX/LY`), and
//!   **Analog `L`/`R` Triggers (`LT/RT` from 128B `InputFrame` axes 4 & 5)** with digital `L`/`R`
//!   fallback.
//! - **4P Jump Pack / Puru Puru Rumble**: Decodes `MAPLE_FUNC_PURUPURU` `SET_COND` vibration
//!   commands into `FrameStats.rumble` (`[[low, high]; 4]`).
//! - **4× `128 KiB` Visual Memory Units (VMUs)** (`VMU_A1..VMU_D1`) with live `48 × 32` LCD.

use serde::{Deserialize, Serialize};
use wasmulator_core_api::{button_bits, InputFrame};

use crate::profile::DcMapleSlotKind;
use crate::vmu::{VmuUnit, VMU_BLOCK_SIZE, VMU_LCD_BYTES};

/// Maple DMA MMIO register offsets (relative to `0x005F_6C00`).
pub mod reg {
    pub const SB_MDSTAR: u32 = 0x04;
    pub const SB_MDTSEL: u32 = 0x10;
    pub const SB_MDEN: u32 = 0x14;
    pub const SB_MDST: u32 = 0x18;
    pub const SB_MSYS: u32 = 0x80;
    pub const SB_MST: u32 = 0x84;
    pub const SB_MSHTCL: u32 = 0x88;
    pub const SB_MDAPRO: u32 = 0x8C;
    pub const SB_MMSEL: u32 = 0xE8;
}

/// Maple Bus Command & Response codes.
pub mod cmd {
    pub const GET_INFO: u8 = 0x01;
    pub const EXT_INFO: u8 = 0x02;
    pub const RESET: u8 = 0x03;
    pub const SHUTDOWN: u8 = 0x04;
    pub const RESPONSE_DEVINFO: u8 = 0x05;
    pub const RESPONSE_EXTINFO: u8 = 0x06;
    pub const RESPONSE_OK: u8 = 0x07;
    pub const RESPONSE_DATATRF: u8 = 0x08;
    pub const GET_COND: u8 = 0x09;
    pub const GET_MEM_INFO: u8 = 0x0A;
    pub const BLOCK_READ: u8 = 0x0B;
    pub const BLOCK_WRITE: u8 = 0x0C;
    pub const GET_LAST_ERROR: u8 = 0x0D;
    pub const SET_COND: u8 = 0x0E;
    pub const RESPONSE_NONE: u8 = 0xFF;
}

/// Dreamcast Maple device function bitmasks in SH-4 little-endian `u32` representation
/// (matching KallistiOS `MAPLE_FUNC_*` wire order).
pub mod func {
    pub const CONTROLLER: u32 = 0x0100_0000;
    pub const MEMCARD: u32 = 0x0200_0000;
    pub const LCD: u32 = 0x0400_0000;
    pub const CLOCK: u32 = 0x0800_0000;
    pub const PURUPURU: u32 = 0x0001_0000;
}

/// Active-low Dreamcast controller button bit assignments inside Maple `GET_COND` word 1.
pub mod dc_btn {
    pub const C: u16 = 1 << 0;
    pub const B: u16 = 1 << 1;
    pub const A: u16 = 1 << 2;
    pub const START: u16 = 1 << 3;
    pub const DPAD_UP: u16 = 1 << 4;
    pub const DPAD_DOWN: u16 = 1 << 5;
    pub const DPAD_LEFT: u16 = 1 << 6;
    pub const DPAD_RIGHT: u16 = 1 << 7;
    pub const Z: u16 = 1 << 8;
    pub const Y: u16 = 1 << 9;
    pub const X: u16 = 1 << 10;
    pub const D: u16 = 1 << 11;
}

/// Snapshot of one Dreamcast controller port translated from `InputFrame`.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct DcPadState {
    /// Active-low 16-bit button mask (`0` = pressed, `1` = released).
    pub buttons: u16,
    /// Analog Left Trigger (`0..=255`).
    pub ltrig: u8,
    /// Analog Right Trigger (`0..=255`).
    pub rtrig: u8,
    /// Main Analog Stick X (`0..=255`, `0x80` = center).
    pub joyx: u8,
    /// Main Analog Stick Y (`0..=255`, `0x80` = center).
    pub joyy: u8,
}

impl Default for DcPadState {
    fn default() -> Self {
        Self {
            buttons: 0xFFFF,
            ltrig: 0,
            rtrig: 0,
            joyx: 0x80,
            joyy: 0x80,
        }
    }
}

/// Converts a signed 16-bit stick axis (`-32768..=32767`, `0` = center) to Dreamcast `0..=255`
/// (`0x80` = center).
#[inline]
pub fn map_stick_axis(axis: i16) -> u8 {
    (((i32::from(axis) + 32_768) >> 8).clamp(0, 255)) as u8
}

/// Converts a signed 16-bit trigger axis (`0..=32767`) plus optional digital fallback button into
/// Dreamcast `0..=255` analog trigger intensity.
#[inline]
pub fn map_trigger_axis(axis: i16, digital_pressed: bool) -> u8 {
    let analog = if axis <= 0 {
        0u8
    } else {
        (((u32::from(axis as u16) * 255) + 16_383) / 32_767).min(255) as u8
    };
    if digital_pressed {
        255
    } else {
        analog
    }
}

/// Converts one port from canonical 128-byte [`InputFrame`] into [`DcPadState`].
pub fn pad_state_from_input(input: &InputFrame, port: usize) -> DcPadState {
    let p = port.min(3);
    let b = input.pad_buttons[p];
    let mut buttons = 0xFFFFu16;
    if (b & button_bits::B) != 0 {
        buttons &= !dc_btn::B;
    }
    if (b & button_bits::A) != 0 {
        buttons &= !dc_btn::A;
    }
    if (b & button_bits::START) != 0 {
        buttons &= !dc_btn::START;
    }
    if (b & button_bits::UP) != 0 {
        buttons &= !dc_btn::DPAD_UP;
    }
    if (b & button_bits::DOWN) != 0 {
        buttons &= !dc_btn::DPAD_DOWN;
    }
    if (b & button_bits::LEFT) != 0 {
        buttons &= !dc_btn::DPAD_LEFT;
    }
    if (b & button_bits::RIGHT) != 0 {
        buttons &= !dc_btn::DPAD_RIGHT;
    }
    if (b & button_bits::Y) != 0 {
        buttons &= !dc_btn::Y;
    }
    if (b & button_bits::X) != 0 {
        buttons &= !dc_btn::X;
    }

    let axes = input.pad_axes[p];
    let joyx = map_stick_axis(axes[0]);
    let joyy = map_stick_axis(axes[1]);
    let ltrig = map_trigger_axis(axes[4], (b & button_bits::L) != 0);
    let rtrig = map_trigger_axis(axes[5], (b & button_bits::R) != 0);

    DcPadState {
        buttons,
        ltrig,
        rtrig,
        joyx,
        joyy,
    }
}

/// Per-port Puru Puru / Jump Pack haptic motor state.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct PuruPuruState {
    /// Current `[low_motor, high_motor]` intensity (`0..=255`).
    pub motor: [u8; 2],
    /// Remaining active frames before automatic rumble decay (`0` = idle).
    pub frames_remaining: u16,
    /// Last raw 32-bit vibration command word received via `SET_COND`.
    pub last_cmd: u32,
}

/// Complete Dreamcast Maple Bus DMA controller, 4P pads, 4P Jump Packs, and 4× `128 KiB` VMUs.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct MapleBus {
    pub mdstar: u32,
    pub mdtsel: u32,
    pub mden: u32,
    pub mdst: u32,
    pub msys: u32,
    pub mshtcl: u32,
    pub mdapro: u32,
    pub mmsel: u32,
    pub port_slots: [DcMapleSlotKind; 4],
    pub pads: [DcPadState; 4],
    pub rumble: [PuruPuruState; 4],
    pub vmus: [VmuUnit; 4],
    pub dma_transfers: u64,
}

impl Default for MapleBus {
    fn default() -> Self {
        Self::new()
    }
}

impl MapleBus {
    pub fn new() -> Self {
        Self {
            mdstar: 0,
            mdtsel: 0,
            mden: 0,
            mdst: 0,
            msys: 0xC350_0000,
            mshtcl: 0,
            mdapro: 0,
            mmsel: 0,
            port_slots: [DcMapleSlotKind::VmuRumble; 4],
            pads: [DcPadState::default(); 4],
            rumble: [PuruPuruState::default(); 4],
            vmus: [
                VmuUnit::new(),
                VmuUnit::new(),
                VmuUnit::new(),
                VmuUnit::new(),
            ],
            dma_transfers: 0,
        }
    }

    /// Resets Maple DMA registers, rumble motors, and volatile VMU LCDs while preserving
    /// formatted/mounted VMU flash contents and configured port accessories.
    pub fn reset(&mut self) {
        self.mdstar = 0;
        self.mdtsel = 0;
        self.mden = 0;
        self.mdst = 0;
        self.msys = 0xC350_0000;
        self.mshtcl = 0;
        self.mdapro = 0;
        self.mmsel = 0;
        self.pads = [DcPadState::default(); 4];
        self.rumble = [PuruPuruState::default(); 4];
        for vmu in &mut self.vmus {
            vmu.reset_lcd();
        }
        self.dma_transfers = 0;
    }

    pub fn post_load_restore(&mut self) {
        for vmu in &mut self.vmus {
            vmu.post_load_restore();
        }
    }

    /// Updates all 4 Dreamcast controllers from the canonical 128-byte [`InputFrame`] and decays
    /// active Jump Pack rumble timers by one frame.
    pub fn update_input(&mut self, input: &InputFrame) {
        for port in 0..4 {
            self.pads[port] = pad_state_from_input(input, port);
            let r = &mut self.rumble[port];
            if r.frames_remaining > 0 {
                r.frames_remaining -= 1;
                if r.frames_remaining == 0 {
                    r.motor = [0, 0];
                }
            }
        }
    }

    /// Returns 4-player `[low_motor, high_motor]` rumble intensities for `FrameStats.rumble`.
    #[inline]
    pub fn rumble_state(&self) -> [[u8; 2]; 4] {
        [
            self.rumble[0].motor,
            self.rumble[1].motor,
            self.rumble[2].motor,
            self.rumble[3].motor,
        ]
    }

    /// Returns `true` if any of the 4 VMU flash banks has unsaved writes.
    #[inline]
    pub fn any_vmu_dirty(&self) -> bool {
        self.vmus.iter().any(|v| v.dirty)
    }

    /// Reads a 32-bit Maple MMIO register (`offset` relative to `0x005F_6C00`).
    pub fn mmio_read_u32(&self, offset: u32) -> u32 {
        match offset & 0xFF {
            reg::SB_MDSTAR => self.mdstar,
            reg::SB_MDTSEL => self.mdtsel,
            reg::SB_MDEN => self.mden,
            reg::SB_MDST => self.mdst,
            reg::SB_MSYS => self.msys,
            reg::SB_MST => 0,
            reg::SB_MSHTCL => self.mshtcl,
            reg::SB_MDAPRO => self.mdapro,
            reg::SB_MMSEL => self.mmsel,
            _ => 0,
        }
    }

    /// Writes a 32-bit Maple MMIO register. Returns `true` when `SB_MDST` triggers a DMA chain.
    pub fn mmio_write_u32(&mut self, offset: u32, val: u32) -> bool {
        match offset & 0xFF {
            reg::SB_MDSTAR => {
                self.mdstar = val & 0x1FFF_FFE0;
                false
            }
            reg::SB_MDTSEL => {
                self.mdtsel = val & 1;
                false
            }
            reg::SB_MDEN => {
                self.mden = val & 1;
                false
            }
            reg::SB_MDST => {
                if (val & 1) != 0 && (self.mden & 1) != 0 {
                    self.mdst = 1;
                    true
                } else {
                    self.mdst = 0;
                    false
                }
            }
            reg::SB_MSYS => {
                self.msys = val;
                false
            }
            reg::SB_MSHTCL => {
                self.mshtcl = val & 1;
                false
            }
            reg::SB_MDAPRO => {
                self.mdapro = val;
                false
            }
            reg::SB_MMSEL => {
                self.mmsel = val & 1;
                false
            }
            _ => false,
        }
    }

    /// Executes the pending Maple DMA descriptor chain against SH-4 Main RAM (`16 MiB`).
    ///
    /// Calls `mark_ram_dirty(offset, len)` for every response written into Main RAM so dirty-page
    /// tracking and SH-4 SMC caches stay coherent. Returns `true` when DMA completed.
    pub fn execute_dma<F>(&mut self, main_ram: &mut [u8], mut mark_ram_dirty: F) -> bool
    where
        F: FnMut(usize, usize),
    {
        if (self.mden & 1) == 0 || (self.mdst & 1) == 0 {
            return false;
        }
        let ram_len = main_ram.len();
        if ram_len < 64 {
            self.mdst = 0;
            return false;
        }
        let ram_mask = ram_len - 1;
        let read_u32 = |ram: &[u8], off: usize| -> u32 {
            let a = off & ram_mask;
            u32::from_le_bytes([
                ram[a],
                ram[(a + 1) & ram_mask],
                ram[(a + 2) & ram_mask],
                ram[(a + 3) & ram_mask],
            ])
        };

        let mut cursor = (self.mdstar as usize) & ram_mask;
        // Safety cap prevents malformed circular guest descriptors from hanging.
        for _ in 0..64 {
            let desc0 = read_u32(main_ram, cursor);
            let recv_addr = read_u32(main_ram, cursor.wrapping_add(4));
            let is_last = (desc0 & 0x8000_0000) != 0;
            let transfer_pattern = (desc0 >> 8) & 7;
            let port_from_desc = ((desc0 >> 16) & 3) as usize;
            let len_words = (desc0 & 0xFF) as usize; // payload words beyond command word 0

            // Only normal command transfers (pattern 0) carry Maple command frames.
            if transfer_pattern == 0 {
                let cmd_word = read_u32(main_ram, cursor.wrapping_add(8));
                let command = (cmd_word & 0xFF) as u8;
                let dest_addr = ((cmd_word >> 8) & 0xFF) as u8;
                let src_addr = ((cmd_word >> 16) & 0xFF) as u8;
                let data_words = ((cmd_word >> 24) & 0xFF) as usize;

                let payload_words = data_words.min(len_words).min(256);
                let mut payload = [0u32; 256];
                for (i, slot) in payload.iter_mut().take(payload_words).enumerate() {
                    *slot = read_u32(main_ram, cursor.wrapping_add(12 + i * 4));
                }

                let mut resp = [0u32; 260];
                let resp_words = self.process_command(
                    port_from_desc,
                    command,
                    dest_addr,
                    src_addr,
                    &payload[..payload_words],
                    &mut resp,
                );

                let dst = (recv_addr as usize) & ram_mask;
                for (i, &w) in resp.iter().take(resp_words).enumerate() {
                    let b = w.to_le_bytes();
                    let a = dst.wrapping_add(i * 4) & ram_mask;
                    main_ram[a] = b[0];
                    main_ram[(a + 1) & ram_mask] = b[1];
                    main_ram[(a + 2) & ram_mask] = b[2];
                    main_ram[(a + 3) & ram_mask] = b[3];
                }
                if resp_words > 0 {
                    mark_ram_dirty(dst, resp_words * 4);
                }

                // Advance past header (8 B) + cmd word (4 B) + len_words (len_words * 4 B).
                cursor = cursor.wrapping_add(12 + len_words * 4);
            } else {
                // Non-command pattern (e.g. NOP / Lightgun / Reset): advance 8 B header.
                cursor = cursor.wrapping_add(8);
            }

            if is_last {
                break;
            }
        }

        self.mdst = 0;
        self.dma_transfers = self.dma_transfers.wrapping_add(1);
        true
    }

    fn process_command(
        &mut self,
        desc_port: usize,
        command: u8,
        dest_addr: u8,
        src_addr: u8,
        payload: &[u32],
        resp: &mut [u32],
    ) -> usize {
        let port = (((dest_addr >> 6) & 3) as usize).min(3);
        let _ = desc_port;
        let slot_cfg = self.port_slots[port];

        let is_controller = (dest_addr & 0x20) != 0;
        let is_sub1_vmu = !is_controller && (dest_addr & 0x01) != 0;
        let is_sub2_rumble = !is_controller && (dest_addr & 0x02) != 0;

        // Build reply header source address advertising attached sub-devices on main controller.
        let reply_src = if is_controller {
            let mut s = ((port as u8) << 6) | 0x20;
            if slot_cfg.has_vmu() {
                s |= 0x01;
            }
            if slot_cfg.has_rumble() {
                s |= 0x02;
            }
            s
        } else {
            dest_addr
        };
        let reply_dst = src_addr;

        // Absent sub-devices respond with `RESPONSE_NONE` (`0xFFFF_FFFF`).
        if (is_sub1_vmu && !slot_cfg.has_vmu())
            || (is_sub2_rumble && !slot_cfg.has_rumble())
            || (!is_controller && !is_sub1_vmu && !is_sub2_rumble)
        {
            resp[0] = 0xFFFF_FFFF;
            return 1;
        }

        match command {
            cmd::GET_INFO | cmd::EXT_INFO => {
                let code = if command == cmd::EXT_INFO {
                    cmd::RESPONSE_EXTINFO
                } else {
                    cmd::RESPONSE_DEVINFO
                };
                if is_controller {
                    write_devinfo(
                        resp,
                        code,
                        reply_dst,
                        reply_src,
                        func::CONTROLLER,
                        [0xFE06_0F00, 0, 0],
                        "Dreamcast Controller",
                    )
                } else if is_sub1_vmu {
                    // Maple `function_data[0..3]` is ordered MSB-to-LSB of wire function bits:
                    // bit 3 = CLOCK (`0x403F_7E7E`), bit 2 = LCD (`0x0000_0000`),
                    // bit 1 = MEMCARD (`0x000F_4100`).
                    write_devinfo(
                        resp,
                        code,
                        reply_dst,
                        reply_src,
                        func::MEMCARD | func::LCD | func::CLOCK,
                        [0x403F_7E7E, 0x0000_0000, 0x000F_4100],
                        "Visual Memory",
                    )
                } else {
                    write_devinfo(
                        resp,
                        code,
                        reply_dst,
                        reply_src,
                        func::PURUPURU,
                        [0x0001_0100, 0, 0],
                        "Puru Puru Pack",
                    )
                }
            }
            cmd::RESET | cmd::SHUTDOWN | cmd::GET_LAST_ERROR => {
                resp[0] = pack_header(cmd::RESPONSE_OK, reply_dst, reply_src, 0);
                1
            }
            cmd::GET_COND => {
                let req_func = payload.first().copied().unwrap_or(0);
                if is_controller && (req_func == 0 || (req_func & func::CONTROLLER) != 0) {
                    let pad = self.pads[port];
                    resp[0] = pack_header(cmd::RESPONSE_DATATRF, reply_dst, reply_src, 3);
                    resp[1] = func::CONTROLLER;
                    resp[2] = u32::from(pad.buttons)
                        | (u32::from(pad.rtrig) << 16)
                        | (u32::from(pad.ltrig) << 24);
                    resp[3] = u32::from(pad.joyx)
                        | (u32::from(pad.joyy) << 8)
                        | (0x80u32 << 16)
                        | (0x80u32 << 24);
                    4
                } else if is_sub1_vmu && (req_func & func::CLOCK) != 0 {
                    // VMU CLOCK button/condition read (active-low buttons, none pressed = 0xFF).
                    resp[0] = pack_header(cmd::RESPONSE_DATATRF, reply_dst, reply_src, 2);
                    resp[1] = func::CLOCK;
                    resp[2] = 0xFFFF_FFFF;
                    3
                } else {
                    resp[0] = 0xFFFF_FFFF;
                    1
                }
            }
            cmd::SET_COND => {
                let req_func = payload.first().copied().unwrap_or(0);
                if is_sub2_rumble && (req_func & func::PURUPURU) != 0 {
                    let effect = payload.get(1).copied().unwrap_or(0);
                    self.apply_purupuru_cmd(port, effect);
                    resp[0] = pack_header(cmd::RESPONSE_OK, reply_dst, reply_src, 0);
                    1
                } else if is_sub1_vmu && (req_func & func::CLOCK) != 0 {
                    // VMU buzzer / tone (`vmu_beep_raw`): acknowledge cleanly.
                    resp[0] = pack_header(cmd::RESPONSE_OK, reply_dst, reply_src, 0);
                    1
                } else {
                    resp[0] = pack_header(cmd::RESPONSE_OK, reply_dst, reply_src, 0);
                    1
                }
            }
            cmd::GET_MEM_INFO => {
                let req_func = payload.first().copied().unwrap_or(0);
                if is_sub1_vmu && (req_func & func::MEMCARD) != 0 {
                    // Standard 128 KiB VMU memory info (6 data words = 24 bytes):
                    // [func, maxblk(255) | minblk(0)<<16, root(255) | fat(254)<<16,
                    //  fatsize(1) | dir(253)<<16, dirsize(13) | icon(0)<<16,
                    //  data(200) | res(0)<<16]
                    resp[0] = pack_header(cmd::RESPONSE_DATATRF, reply_dst, reply_src, 7);
                    resp[1] = func::MEMCARD;
                    resp[2] = 255u32; // max_block = 255, min_block = 0
                    resp[3] = 255u32 | (254u32 << 16); // root = 255, fat = 254
                    resp[4] = 1u32 | (253u32 << 16); // fat_size = 1, dir = 253
                    resp[5] = 13u32; // dir_size = 13, icon = 0
                    resp[6] = 200u32; // user_blocks = 200
                    resp[7] = 0x0001_0000; // block size / read-write flags
                    8
                } else if is_sub1_vmu && (req_func & func::LCD) != 0 {
                    // 48 × 32 LCD info (192 bytes)
                    resp[0] = pack_header(cmd::RESPONSE_DATATRF, reply_dst, reply_src, 2);
                    resp[1] = func::LCD;
                    resp[2] = (47u32) | (31u32 << 8) | (1u32 << 16);
                    3
                } else if is_sub1_vmu && (req_func & func::CLOCK) != 0 {
                    resp[0] = pack_header(cmd::RESPONSE_DATATRF, reply_dst, reply_src, 2);
                    resp[1] = func::CLOCK;
                    resp[2] = 0;
                    3
                } else {
                    resp[0] = 0xFFFF_FFFF;
                    1
                }
            }
            cmd::BLOCK_READ => {
                let req_func = payload.first().copied().unwrap_or(0);
                let addr_word = payload.get(1).copied().unwrap_or(0);
                let block_no = ((addr_word >> 16) & 0xFFFF) as u16;
                // Maple block numbers are sent big-endian in bits 31..16 (byte 2 = hi, byte 3 = lo).
                let block_idx = block_no.swap_bytes();
                if is_sub1_vmu && (req_func & func::MEMCARD) != 0 {
                    let mut buf = [0u8; VMU_BLOCK_SIZE];
                    self.vmus[port].read_block(block_idx, &mut buf);
                    resp[0] = pack_header(cmd::RESPONSE_DATATRF, reply_dst, reply_src, 130);
                    resp[1] = func::MEMCARD;
                    resp[2] = addr_word;
                    for i in 0..128 {
                        let o = i * 4;
                        resp[3 + i] =
                            u32::from_le_bytes([buf[o], buf[o + 1], buf[o + 2], buf[o + 3]]);
                    }
                    131
                } else if is_sub1_vmu && (req_func & func::LCD) != 0 {
                    resp[0] = pack_header(cmd::RESPONSE_DATATRF, reply_dst, reply_src, 50);
                    resp[1] = func::LCD;
                    resp[2] = addr_word;
                    for i in 0..(VMU_LCD_BYTES / 4) {
                        let o = i * 4;
                        resp[3 + i] = u32::from_le_bytes([
                            self.vmus[port].lcd[o],
                            self.vmus[port].lcd[o + 1],
                            self.vmus[port].lcd[o + 2],
                            self.vmus[port].lcd[o + 3],
                        ]);
                    }
                    51
                } else if is_sub1_vmu && (req_func & func::CLOCK) != 0 {
                    // VMU clock date/time block read (`vmu_get_datetime`): 2000-01-01 12:00:00 Sat.
                    // Wire format: `[func::CLOCK, year_le16 | month<<16 | day<<24, hour | min<<8 | sec<<16 | dow<<24]`.
                    resp[0] = pack_header(cmd::RESPONSE_DATATRF, reply_dst, reply_src, 3);
                    resp[1] = func::CLOCK;
                    resp[2] = u32::from_le_bytes([0xD0, 0x07, 0x01, 0x01]);
                    resp[3] = u32::from_le_bytes([12, 0, 0, 5]);
                    4
                } else {
                    resp[0] = 0xFFFF_FFFF;
                    1
                }
            }
            cmd::BLOCK_WRITE => {
                let req_func = payload.first().copied().unwrap_or(0);
                let addr_word = payload.get(1).copied().unwrap_or(0);
                let phase = ((addr_word >> 8) & 0xFF) as u8;
                let block_idx = (((addr_word >> 16) & 0xFFFF) as u16).swap_bytes();
                let data_words = payload.get(2..).unwrap_or(&[]);

                if is_sub1_vmu && (req_func & func::MEMCARD) != 0 {
                    let mut raw = [0u8; VMU_BLOCK_SIZE];
                    let count = data_words.len().min(VMU_BLOCK_SIZE / 4);
                    for (i, &w) in data_words.iter().take(count).enumerate() {
                        raw[i * 4..i * 4 + 4].copy_from_slice(&w.to_le_bytes());
                    }
                    self.vmus[port].write_block_phase(block_idx, phase, &raw[..count * 4]);
                    resp[0] = pack_header(cmd::RESPONSE_OK, reply_dst, reply_src, 0);
                    1
                } else if is_sub1_vmu && (req_func & func::LCD) != 0 {
                    let mut bmp = [0u8; VMU_LCD_BYTES];
                    let count = data_words.len().min(VMU_LCD_BYTES / 4);
                    for (i, &w) in data_words.iter().take(count).enumerate() {
                        bmp[i * 4..i * 4 + 4].copy_from_slice(&w.to_le_bytes());
                    }
                    self.vmus[port].write_lcd_bitmap(&bmp[..count * 4]);
                    resp[0] = pack_header(cmd::RESPONSE_OK, reply_dst, reply_src, 0);
                    1
                } else if is_sub1_vmu && (req_func & func::CLOCK) != 0 {
                    // VMU clock date/time write (`vmu_set_datetime`): acknowledge cleanly.
                    resp[0] = pack_header(cmd::RESPONSE_OK, reply_dst, reply_src, 0);
                    1
                } else {
                    resp[0] = 0xFFFF_FFFF;
                    1
                }
            }
            _ => {
                resp[0] = 0xFFFF_FFFF;
                1
            }
        }
    }

    fn apply_purupuru_cmd(&mut self, port: usize, effect: u32) {
        let r = &mut self.rumble[port];
        r.last_cmd = effect;
        // Dreamcast Puru Puru Pack 32-bit effect word (KOS `purupuru_effect_t`):
        // - byte 0 (`ctrl`): bit 0 = continuous, bits 6..4 = motor power (`0..=7`)
        // - byte 1 (`pow`): bits 6..4 = intensity (`0..=7`), bits 2..0 = divergence/pulse
        // - byte 2 (`freq`): vibration frequency (`0..=255`)
        // - byte 3 (`inc`): duration / decay cycles (`0..=255`)
        let ctrl = (effect & 0xFF) as u8;
        let pow = ((effect >> 8) & 0xFF) as u8;
        let freq = ((effect >> 16) & 0xFF) as u8;
        let inc = ((effect >> 24) & 0xFF) as u8;

        let mag_a = (pow >> 4) & 0x07;
        let mag_b = (ctrl >> 4) & 0x07;
        let mag = mag_a.max(mag_b);
        if mag == 0 && (ctrl & 0x01) == 0 {
            r.motor = [0, 0];
            r.frames_remaining = 0;
            return;
        }
        let intensity = if mag == 0 {
            128u8
        } else {
            ((u16::from(mag) * 255) / 7).min(255) as u8
        };
        let high_motor = if freq >= 0x20 {
            intensity
        } else {
            intensity / 2
        };
        let low_motor = if freq < 0x38 {
            intensity
        } else {
            intensity / 2
        };
        r.motor = [low_motor, high_motor];
        let continuous = (ctrl & 0x01) != 0;
        r.frames_remaining = if continuous {
            120
        } else {
            u16::from(inc).clamp(6, 180)
        };
    }
}

#[inline]
const fn pack_header(cmd_code: u8, dest: u8, src: u8, words: u8) -> u32 {
    (cmd_code as u32) | ((dest as u32) << 8) | ((src as u32) << 16) | ((words as u32) << 24)
}

fn write_devinfo(
    resp: &mut [u32],
    code: u8,
    dest: u8,
    src: u8,
    func_mask: u32,
    func_data: [u32; 3],
    name: &str,
) -> usize {
    // 28 data words (112 bytes):
    // word 1: func_mask, words 2..=4: func_data[0..3],
    // word 5: area_code (0xFF) | direction (0) | first 2 chars of name,
    // 30-byte space-padded product name + 60-byte clean-room license + power u16s.
    resp[0] = pack_header(code, dest, src, 28);
    let mut bytes = [0u8; 112];
    bytes[0..4].copy_from_slice(&func_mask.to_le_bytes());
    bytes[4..8].copy_from_slice(&func_data[0].to_le_bytes());
    bytes[8..12].copy_from_slice(&func_data[1].to_le_bytes());
    bytes[12..16].copy_from_slice(&func_data[2].to_le_bytes());
    bytes[16] = 0xFF; // area code (worldwide)
    bytes[17] = 0x00; // connector direction
    bytes[18..48].fill(b' ');
    let nb = name.as_bytes();
    let nlen = nb.len().min(30);
    bytes[18..18 + nlen].copy_from_slice(&nb[..nlen]);
    let license = b"Clean-Room Maple Device (wasmulator)";
    bytes[48..108].fill(b' ');
    let llen = license.len().min(60);
    bytes[48..48 + llen].copy_from_slice(&license[..llen]);
    bytes[108..110].copy_from_slice(&0x01AEu16.to_le_bytes()); // standby power
    bytes[110..112].copy_from_slice(&0x01F4u16.to_le_bytes()); // max power

    for i in 0..28 {
        let o = i * 4;
        resp[1 + i] = u32::from_le_bytes([bytes[o], bytes[o + 1], bytes[o + 2], bytes[o + 3]]);
    }
    29
}
