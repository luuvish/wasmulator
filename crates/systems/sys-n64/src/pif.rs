// SPDX-License-Identifier: MIT
//! Nintendo 64 Serial Interface (`SI`, `0x0480_0000..=0x0480_001C`), Clean-Room HLE PIF
//! (`0x1FC0_0000..=0x1FC0_07FF`, ZERO proprietary PIF ROM or CIC security keys!), 64-byte PIF
//! RAM Joybus controller protocol (4P buttons + octagonal-clamped analog sticks + 4× 32 KiB
//! Controller Paks + 4P Rumble Pak haptic motors), and Cartridge `4 Kbit` / `16 Kbit` EEPROM.

use serde::{Deserialize, Serialize};
use wasmulator_core_api::{button_bits, InputFrame, ResetKind};
use wasmulator_cpu_mips_vr4300i::{cop0, reg, sext32, Vr4300State};

use crate::cart::{CartridgeRom, CicVariant};
use crate::profile::{
    N64PakKind, N64SaveType, N64_EEPROM_16K_BYTES, N64_EEPROM_4K_BYTES, N64_MEMPAK_SIZE_BYTES,
};

/// Size of PIF RAM (`0x1FC0_07C0..=0x1FC0_07FF`).
pub const PIF_RAM_BYTES: usize = 64;
/// Size of clean-room PIF ROM stub (`0x1FC0_0000..=0x1FC0_07BF`).
pub const PIF_ROM_BYTES: usize = 0x07C0;

/// `SI_STATUS` read bit masks (`0x0480_0018`).
pub mod si_status {
    pub const DMA_BUSY: u32 = 1 << 0;
    pub const IO_BUSY: u32 = 1 << 1;
    pub const INTR: u32 = 1 << 12;
}

/// Hardware N64 Joybus 16-bit button bitmask layout (`[hi, lo]` big-endian).
pub mod n64_btn {
    pub const A: u16 = 1 << 15;
    pub const B: u16 = 1 << 14;
    pub const Z: u16 = 1 << 13;
    pub const START: u16 = 1 << 12;
    pub const D_UP: u16 = 1 << 11;
    pub const D_DOWN: u16 = 1 << 10;
    pub const D_LEFT: u16 = 1 << 9;
    pub const D_RIGHT: u16 = 1 << 8;
    pub const L: u16 = 1 << 5;
    pub const R: u16 = 1 << 4;
    pub const C_UP: u16 = 1 << 3;
    pub const C_DOWN: u16 = 1 << 2;
    pub const C_LEFT: u16 = 1 << 1;
    pub const C_RIGHT: u16 = 1 << 0;
}

/// Clamps signed 16-bit `InputFrame` `(LX, LY)` coordinates (where `LY < 0` is Up per standard
/// gamepad / Web Gamepad API convention) to N64 hardware octagonal-gate signed 8-bit coordinates
/// (`|x| <= 85`, `|y| <= 85`, `|x| + |y| <= 120`, with N64 Y **Up-positive**).
#[inline]
pub fn clamp_n64_octagonal_stick(axis_x: i16, axis_y: i16) -> (i8, i8) {
    // Normalize into [-1.0, 1.0], inverting Y so InputFrame Up (-32768) -> N64 +85.
    let nx = (f64::from(axis_x) / 32767.0).clamp(-1.0, 1.0);
    let ny = (-f64::from(axis_y) / 32767.0).clamp(-1.0, 1.0);

    let abs_x = nx.abs();
    let abs_y = ny.abs();
    let diag = (abs_x + abs_y) / core::f64::consts::SQRT_2;
    let oct_norm = abs_x.max(abs_y).max(diag);
    let (cx, cy) = if oct_norm > 1.0 {
        (nx / oct_norm, ny / oct_norm)
    } else {
        (nx, ny)
    };

    const MAX_N64_AXIS: f64 = 85.0;
    let sx = (cx * MAX_N64_AXIS).round().clamp(-85.0, 85.0) as i8;
    let sy = (cy * MAX_N64_AXIS).round().clamp(-85.0, 85.0) as i8;
    (sx, sy)
}

/// Computes the standard N64 Joybus 8-bit data CRC (polynomial `0x85`) over a 32-byte accessory
/// block.
pub fn joybus_data_crc(data: &[u8; 32]) -> u8 {
    let mut crc = 0u8;
    for &byte in data {
        for bit in (0..8).rev() {
            let carry = (crc & 0x80) != 0;
            crc <<= 1;
            if ((byte >> bit) & 1) != 0 {
                crc |= 1;
            }
            if carry {
                crc ^= 0x85;
            }
        }
    }
    for _ in 0..8 {
        let carry = (crc & 0x80) != 0;
        crc <<= 1;
        if carry {
            crc ^= 0x85;
        }
    }
    crc
}

/// Per-port N64 controller input & accessory state.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct N64ControllerPort {
    pub connected: bool,
    pub buttons: u16,
    pub stick_x: i8,
    pub stick_y: i8,
    pub pak: N64PakKind,
    /// `true` when the Rumble Pak motor (`0xC000`) is currently active.
    pub rumble_on: bool,
}

impl N64ControllerPort {
    pub fn update_from_input(&mut self, input: &InputFrame, port: u8) {
        let mask = input.pad_buttons.get(port as usize).copied().unwrap_or(0);
        let mut b = 0u16;
        if (mask & button_bits::A) != 0 {
            b |= n64_btn::A;
        }
        if (mask & button_bits::B) != 0 {
            b |= n64_btn::B;
        }
        if (mask & button_bits::Z) != 0 {
            b |= n64_btn::Z;
        }
        if (mask & button_bits::START) != 0 {
            b |= n64_btn::START;
        }
        if (mask & button_bits::UP) != 0 {
            b |= n64_btn::D_UP;
        }
        if (mask & button_bits::DOWN) != 0 {
            b |= n64_btn::D_DOWN;
        }
        if (mask & button_bits::LEFT) != 0 {
            b |= n64_btn::D_LEFT;
        }
        if (mask & button_bits::RIGHT) != 0 {
            b |= n64_btn::D_RIGHT;
        }
        if (mask & button_bits::L) != 0 {
            b |= n64_btn::L;
        }
        if (mask & button_bits::R) != 0 {
            b |= n64_btn::R;
        }
        if (mask & button_bits::C_UP) != 0 {
            b |= n64_btn::C_UP;
        }
        if (mask & button_bits::C_DOWN) != 0 {
            b |= n64_btn::C_DOWN;
        }
        if (mask & button_bits::C_LEFT) != 0 {
            b |= n64_btn::C_LEFT;
        }
        if (mask & button_bits::C_RIGHT) != 0 {
            b |= n64_btn::C_RIGHT;
        }
        self.buttons = b;

        let (sx, sy) = clamp_n64_octagonal_stick(input.axis(port, 0), input.axis(port, 1));
        self.stick_x = sx;
        self.stick_y = sy;
    }
}

/// Complete Serial Interface (`SI`) + Clean-Room HLE PIF + 4P Joybus + EEPROM + 4× Controller Paks.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PifController {
    pub si_dram_addr: u32,
    pub si_irq_pending: bool,
    pub pif_ram: Vec<u8>,
    pub controllers: [N64ControllerPort; 4],
    /// 4 × `32 KiB` Controller Pak (mempak) RAM buffers.
    pub mempaks: [Vec<u8>; 4],
    pub mempak_dirty: [bool; 4],
    /// Cartridge EEPROM (`512` B for 4 Kbit, `2048` B for 16 Kbit).
    pub eeprom: Vec<u8>,
    pub eeprom_size: usize,
    pub eeprom_enabled: bool,
    pub eeprom_dirty: bool,
}

impl Default for PifController {
    fn default() -> Self {
        Self::new([N64PakKind::Mempak; 4], N64SaveType::Eeprom16k)
    }
}

impl PifController {
    pub fn new(paks: [N64PakKind; 4], save_type: N64SaveType) -> Self {
        let mut controllers = [N64ControllerPort::default(); 4];
        for (i, c) in controllers.iter_mut().enumerate() {
            c.connected = true;
            c.pak = paks[i];
        }
        let (eeprom_enabled, eeprom_size) = match save_type {
            N64SaveType::Eeprom4k => (true, N64_EEPROM_4K_BYTES),
            N64SaveType::Eeprom16k => (true, N64_EEPROM_16K_BYTES),
            _ => (false, N64_EEPROM_16K_BYTES),
        };
        Self {
            si_dram_addr: 0,
            si_irq_pending: false,
            pif_ram: vec![0u8; PIF_RAM_BYTES],
            controllers,
            mempaks: [
                vec![0u8; N64_MEMPAK_SIZE_BYTES],
                vec![0u8; N64_MEMPAK_SIZE_BYTES],
                vec![0u8; N64_MEMPAK_SIZE_BYTES],
                vec![0u8; N64_MEMPAK_SIZE_BYTES],
            ],
            mempak_dirty: [false; 4],
            eeprom: vec![0xFFu8; N64_EEPROM_16K_BYTES],
            eeprom_size,
            eeprom_enabled,
            eeprom_dirty: false,
        }
    }

    pub fn reset(&mut self) {
        self.si_dram_addr = 0;
        self.si_irq_pending = false;
        self.pif_ram.fill(0);
        for c in &mut self.controllers {
            c.rumble_on = false;
        }
    }

    /// Configures EEPROM hardware mode from detected cartridge save type.
    pub fn configure_eeprom(&mut self, save_type: N64SaveType) {
        match save_type {
            N64SaveType::Eeprom4k => {
                self.eeprom_enabled = true;
                self.eeprom_size = N64_EEPROM_4K_BYTES;
            }
            N64SaveType::Eeprom16k => {
                self.eeprom_enabled = true;
                self.eeprom_size = N64_EEPROM_16K_BYTES;
            }
            N64SaveType::None | N64SaveType::Sram32k | N64SaveType::FlashRam128k => {
                self.eeprom_enabled = false;
            }
        }
    }

    /// Loads persisted EEPROM bytes (auto-selecting 4 Kbit vs 16 Kbit from length).
    pub fn load_eeprom_bytes(&mut self, bytes: &[u8]) {
        self.eeprom.resize(N64_EEPROM_16K_BYTES, 0xFF);
        if bytes.len() <= N64_EEPROM_4K_BYTES {
            self.eeprom_size = N64_EEPROM_4K_BYTES;
        } else {
            self.eeprom_size = N64_EEPROM_16K_BYTES;
        }
        let n = bytes.len().min(N64_EEPROM_16K_BYTES);
        self.eeprom[..n].copy_from_slice(&bytes[..n]);
        if n < N64_EEPROM_16K_BYTES {
            self.eeprom[n..].fill(0xFF);
        }
        self.eeprom_enabled = true;
        self.eeprom_dirty = false;
    }

    /// Loads persisted 32 KiB Controller Pak bytes for `port` (`0..4`).
    pub fn load_mempak_bytes(&mut self, port: usize, bytes: &[u8]) {
        if port >= 4 {
            return;
        }
        self.mempaks[port].resize(N64_MEMPAK_SIZE_BYTES, 0);
        let n = bytes.len().min(N64_MEMPAK_SIZE_BYTES);
        self.mempaks[port][..n].copy_from_slice(&bytes[..n]);
        if n < N64_MEMPAK_SIZE_BYTES {
            self.mempaks[port][n..].fill(0);
        }
        self.mempak_dirty[port] = false;
    }

    /// Updates accessory pak type on `port` (`0..4`).
    pub fn set_controller_pak(&mut self, port: usize, pak: N64PakKind) {
        if port < 4 {
            self.controllers[port].pak = pak;
            if pak != N64PakKind::Rumble {
                self.controllers[port].rumble_on = false;
            }
        }
    }

    /// Updates all 4 controller ports from the current frame's 128-byte [`InputFrame`].
    pub fn update_input(&mut self, input: &InputFrame) {
        for port in 0..4u8 {
            self.controllers[port as usize].update_from_input(input, port);
        }
    }

    /// Returns 4P haptic rumble telemetry for [`wasmulator_core_api::FrameStats::rumble`].
    #[inline]
    pub fn rumble_state(&self) -> [[u8; 2]; 4] {
        let mut out = [[0u8; 2]; 4];
        for (i, c) in self.controllers.iter().enumerate() {
            if c.pak == N64PakKind::Rumble && c.rumble_on {
                out[i] = [255, 224];
            }
        }
        out
    }

    #[inline]
    pub fn any_mempak_dirty(&self) -> bool {
        self.mempak_dirty.iter().any(|&d| d)
    }

    /// Reads a byte from PIF ROM (`0x000..0x7BF`) or PIF RAM (`0x7C0..0x7FF`).
    #[inline]
    pub fn read_pif_u8(&self, offset: u32) -> u8 {
        let off = (offset & 0x7FF) as usize;
        if off >= PIF_ROM_BYTES {
            self.pif_ram.get(off - PIF_ROM_BYTES).copied().unwrap_or(0)
        } else {
            // Clean-room HLE PIF ROM stub (zero proprietary PIF ROM bytes!)
            0
        }
    }

    /// Writes a byte to PIF RAM (`0x7C0..0x7FF`), executing Joybus when byte `0x7FF` is written.
    #[inline]
    pub fn write_pif_u8(&mut self, offset: u32, val: u8) {
        let off = (offset & 0x7FF) as usize;
        if off >= PIF_ROM_BYTES {
            let idx = off - PIF_ROM_BYTES;
            if idx < self.pif_ram.len() {
                self.pif_ram[idx] = val;
                if idx == PIF_RAM_BYTES - 1 {
                    self.process_pif_control();
                }
            }
        }
    }

    /// Reads one 32-bit SI MMIO register (`0x0480_0000..=0x0480_001C`).
    pub fn mmio_read(&self, phys_addr: u32) -> u32 {
        match phys_addr & 0x1C {
            0x00 => self.si_dram_addr,
            0x18 if self.si_irq_pending => si_status::INTR,
            _ => 0,
        }
    }

    /// Processes PIF control flags in `pif_ram[63]` and executes Joybus packets.
    pub fn process_pif_control(&mut self) {
        if self.pif_ram.len() < PIF_RAM_BYTES {
            return;
        }
        let ctrl = self.pif_ram[63];

        // Bit 6: clear PIF RAM
        if (ctrl & 0x40) != 0 {
            self.pif_ram.fill(0);
            return;
        }

        // Bit 5: checksum challenge ack (clean-room HLE completion -> clear bit 5, set bit 7)
        if (ctrl & 0x20) != 0 {
            self.pif_ram[63] = (ctrl & !0x20) | 0x80;
        }

        // Bit 0: Joybus command block execute
        if (ctrl & 0x01) != 0 {
            self.execute_joybus();
            self.pif_ram[63] &= !0x01;
        }
    }

    /// Executes Joybus channels encoded in `pif_ram[0..63]` (4 controllers + channel 4 EEPROM).
    pub fn execute_joybus(&mut self) {
        let mut i = 0usize;
        let mut channel = 0usize;

        while i < PIF_RAM_BYTES - 1 {
            let t = self.pif_ram[i];
            match t {
                0xFE => break, // End of Joybus block
                0xFF => {
                    // Padding / NOP
                    i += 1;
                    continue;
                }
                0x00 => {
                    // Skip channel
                    channel += 1;
                    i += 1;
                    continue;
                }
                0xFD => {
                    // Channel reset
                    channel += 1;
                    i += 1;
                    continue;
                }
                _ => {}
            }

            if i + 1 >= PIF_RAM_BYTES - 1 {
                break;
            }
            let r_raw = self.pif_ram[i + 1];
            if r_raw == 0xFE {
                break;
            }
            let tx_len = (t & 0x3F) as usize;
            let rx_len = (r_raw & 0x3F) as usize;
            let cmd_start = i + 2;
            let rx_start = cmd_start + tx_len;
            let next_i = rx_start + rx_len;
            if next_i > PIF_RAM_BYTES - 1 {
                break;
            }

            let ok = if channel < 4 {
                self.dispatch_controller_channel(channel, cmd_start, tx_len, rx_start, rx_len)
            } else if channel == 4 {
                self.dispatch_eeprom_channel(cmd_start, tx_len, rx_start, rx_len)
            } else {
                false
            };

            if !ok {
                // Standard Joybus "no response / device absent" flag in RX length byte (bit 7 = 0x80)
                self.pif_ram[i + 1] = r_raw | 0x80;
            } else {
                self.pif_ram[i + 1] = r_raw & 0x3F;
            }

            channel += 1;
            i = next_i;
        }
    }

    fn dispatch_controller_channel(
        &mut self,
        port: usize,
        cmd_start: usize,
        tx_len: usize,
        rx_start: usize,
        rx_len: usize,
    ) -> bool {
        if port >= 4 || !self.controllers[port].connected || tx_len == 0 {
            return false;
        }
        let cmd = self.pif_ram[cmd_start];
        match cmd {
            // 0x00 Info / 0xFF Reset -> [0x05, 0x00, pak_status]
            0x00 | 0xFF => {
                if rx_len >= 3 {
                    self.pif_ram[rx_start] = 0x05;
                    self.pif_ram[rx_start + 1] = 0x00;
                    self.pif_ram[rx_start + 2] = match self.controllers[port].pak {
                        N64PakKind::None => 0x02,
                        N64PakKind::Mempak | N64PakKind::Rumble => 0x01,
                    };
                }
                true
            }
            // 0x01 Read Controller State -> [btn_hi, btn_lo, stick_x, stick_y]
            0x01 => {
                if rx_len >= 4 {
                    let c = self.controllers[port];
                    let btn = c.buttons.to_be_bytes();
                    self.pif_ram[rx_start] = btn[0];
                    self.pif_ram[rx_start + 1] = btn[1];
                    self.pif_ram[rx_start + 2] = c.stick_x as u8;
                    self.pif_ram[rx_start + 3] = c.stick_y as u8;
                }
                true
            }
            // 0x02 Read Accessory Bus (32 bytes + 1 byte CRC)
            0x02 => {
                if tx_len < 3 || rx_len < 33 {
                    return false;
                }
                let raw_addr =
                    u16::from_be_bytes([self.pif_ram[cmd_start + 1], self.pif_ram[cmd_start + 2]]);
                let addr = (raw_addr & 0xFFE0) as usize;
                let mut block = [0u8; 32];
                let pak = self.controllers[port].pak;
                match pak {
                    N64PakKind::None => {}
                    N64PakKind::Mempak => {
                        if addr < N64_MEMPAK_SIZE_BYTES {
                            let end = (addr + 32).min(self.mempaks[port].len());
                            let n = end.saturating_sub(addr);
                            block[..n].copy_from_slice(&self.mempaks[port][addr..end]);
                        }
                    }
                    N64PakKind::Rumble => {
                        if (0x8000..0x9000).contains(&addr) {
                            block.fill(0x80);
                        } else if (0xC000..0xD000).contains(&addr) {
                            block.fill(u8::from(self.controllers[port].rumble_on));
                        }
                    }
                }
                self.pif_ram[rx_start..rx_start + 32].copy_from_slice(&block);
                let crc = joybus_data_crc(&block);
                self.pif_ram[rx_start + 32] = if pak == N64PakKind::None { crc ^ 0xFF } else { crc };
                true
            }
            // 0x03 Write Accessory Bus (32 bytes -> 1 byte CRC)
            0x03 => {
                if tx_len < 35 || rx_len < 1 {
                    return false;
                }
                let raw_addr =
                    u16::from_be_bytes([self.pif_ram[cmd_start + 1], self.pif_ram[cmd_start + 2]]);
                let addr = (raw_addr & 0xFFE0) as usize;
                let mut block = [0u8; 32];
                block.copy_from_slice(&self.pif_ram[cmd_start + 3..cmd_start + 35]);

                let pak = self.controllers[port].pak;
                match pak {
                    N64PakKind::None => {}
                    N64PakKind::Mempak => {
                        if addr < N64_MEMPAK_SIZE_BYTES {
                            let end = (addr + 32).min(self.mempaks[port].len());
                            let n = end.saturating_sub(addr);
                            self.mempaks[port][addr..end].copy_from_slice(&block[..n]);
                            self.mempak_dirty[port] = true;
                        }
                    }
                    N64PakKind::Rumble => {
                        if (0xC000..0xD000).contains(&addr) {
                            self.controllers[port].rumble_on = (block[0] & 1) != 0;
                        }
                    }
                }
                let crc = joybus_data_crc(&block);
                self.pif_ram[rx_start] = if pak == N64PakKind::None { crc ^ 0xFF } else { crc };
                true
            }
            _ => false,
        }
    }

    fn dispatch_eeprom_channel(
        &mut self,
        cmd_start: usize,
        tx_len: usize,
        rx_start: usize,
        rx_len: usize,
    ) -> bool {
        if !self.eeprom_enabled || tx_len == 0 {
            return false;
        }
        let cmd = self.pif_ram[cmd_start];
        match cmd {
            // 0x00 Info / 0xFF Reset -> 4Kbit = [00, 80, 00], 16Kbit = [00, C0, 00]
            0x00 | 0xFF => {
                if rx_len >= 3 {
                    self.pif_ram[rx_start] = 0x00;
                    self.pif_ram[rx_start + 1] = if self.eeprom_size > N64_EEPROM_4K_BYTES {
                        0xC0
                    } else {
                        0x80
                    };
                    self.pif_ram[rx_start + 2] = 0x00;
                }
                true
            }
            // 0x04 Read 8-byte EEPROM block
            0x04 => {
                if tx_len < 2 || rx_len < 8 {
                    return false;
                }
                let block_idx = usize::from(self.pif_ram[cmd_start + 1]);
                let byte_off = block_idx * 8;
                for b in 0..8 {
                    self.pif_ram[rx_start + b] = if byte_off + b < self.eeprom_size {
                        self.eeprom.get(byte_off + b).copied().unwrap_or(0xFF)
                    } else {
                        0xFF
                    };
                }
                true
            }
            // 0x05 Write 8-byte EEPROM block
            0x05 => {
                if tx_len < 10 {
                    return false;
                }
                let block_idx = usize::from(self.pif_ram[cmd_start + 1]);
                let byte_off = block_idx * 8;
                if byte_off + 8 <= self.eeprom_size && byte_off + 8 <= self.eeprom.len() {
                    self.eeprom[byte_off..byte_off + 8]
                        .copy_from_slice(&self.pif_ram[cmd_start + 2..cmd_start + 10]);
                    self.eeprom_dirty = true;
                }
                if rx_len >= 1 {
                    self.pif_ram[rx_start] = 0x00;
                }
                true
            }
            _ => false,
        }
    }
}

/// Executes Clean-Room HLE PIF Boot (zero proprietary PIF ROM or CIC keys):
/// - Copies cartridge header + IPL3 (`0x0000..0x1000`) into SP DMEM `0x0000..0x0FFF`.
/// - Loads initial cartridge code payload (`0x1000..min(rom_len, 0x10_1000)`) into RDRAM at the
///   effective boot address (`boot_pc - cic.pc_adjustment()`).
/// - Initializes public N64 OS low-memory boot variables (`osTvType`, `osRomType`, `osRomBase`,
///   `osResetType`, `osCicId`, `osVersion`, `osMemSize` at `0x318` & `0x3F0` for CIC-6105).
/// - Sets canonical post-IPL3 VR4300i GPRs, COP0 registers, and `PC`.
pub fn apply_hle_pif_boot(
    cpu: &mut Vr4300State,
    rdram: &mut [u8],
    sp_dmem: &mut [u8; 4096],
    cart: &CartridgeRom,
    is_pal: bool,
    reset_kind: ResetKind,
) {
    cpu.reset();

    // 1. Copy cartridge 4 KiB header + IPL3 into SP DMEM.
    if cart.is_loaded() {
        let copy_len = (cart.rom_len as usize).min(4096);
        sp_dmem.fill(0);
        cart.read_bytes_be(0, &mut sp_dmem[..copy_len]);
    }

    // 2. Determine CIC boot seed, TV type, and reset type.
    let cic = cart.cic;
    let tv_type: u32 = if is_pal { 0 } else { 1 };
    let reset_type: u32 = match reset_kind {
        ResetKind::Hard => 0,
        ResetKind::Soft => 1,
    };

    // 3. Initialize canonical VR4300i COP0 registers (Kernel mode, CU0|CU1|FR, BEV=0).
    cpu.cop0.write32(cop0::reg::STATUS, 0x3400_0000);
    cpu.cop0.write32(cop0::reg::CONFIG, 0x0006_E463);
    cpu.cop0.write32(cop0::reg::COUNT, 0x0000_5000);
    cpu.cop0.write32(cop0::reg::COMPARE, 0);

    // 4. Initialize canonical PIF IPL2 -> IPL3 GPR handoff registers.
    cpu.gpr = [0u64; 32];
    cpu.gpr[reg::T3] = 0xFFFF_FFFF_A400_0040;
    cpu.gpr[reg::S3] = 0; // ROM type = cartridge
    cpu.gpr[reg::S4] = u64::from(tv_type); // TV type (0 = PAL, 1 = NTSC, 2 = MPAL)
    cpu.gpr[reg::S5] = u64::from(reset_type); // Reset type (0 = cold, 1 = NMI)
    cpu.gpr[reg::S6] = u64::from(cic.boot_seed()); // CIC boot seed (0x3F for 6102)
    cpu.gpr[reg::S7] = 0; // Version
    cpu.gpr[reg::SP] = 0xFFFF_FFFF_A400_1FF0;
    cpu.gpr[reg::RA] = 0xFFFF_FFFF_A400_1550;

    // 5. Custom IPL3 / 4 KiB intro path: execute IPL3 directly from SP DMEM `0xFFFF_FFFF_A400_0040`.
    if cart.is_loaded() && cart.should_run_ipl3() {
        cpu.pc = 0xFFFF_FFFF_A400_0040;
        cpu.in_delay_slot = false;
        cpu.delay_slot_pc = 0;
        return;
    }

    // 6. Standard fast HLE post-IPL3 boot: copy initial cartridge payload (`0x1000..`) into RDRAM.
    let effective_pc = cic.effective_boot_pc(cart.header.boot_pc);
    let load_phys = (effective_pc & 0x007F_FFFF) as usize;
    if cart.is_loaded() && cart.rom_len > 0x1000 && load_phys < rdram.len() {
        let max_rom_copy = (cart.rom_len - 0x1000).min(0x0010_0000) as usize;
        let copy_len = max_rom_copy.min(rdram.len() - load_phys);
        cart.read_bytes_be(0x1000, &mut rdram[load_phys..load_phys + copy_len]);
    }

    // 7. Write canonical N64 OS low-memory boot variables (big-endian).
    let mem_size = rdram.len() as u32;
    let write_be = |buf: &mut [u8], off: usize, val: u32| {
        if off + 4 <= buf.len() {
            buf[off..off + 4].copy_from_slice(&val.to_be_bytes());
        }
    };
    write_be(rdram, 0x0300, tv_type); // osTvType (0 = PAL, 1 = NTSC)
    write_be(rdram, 0x0304, 0); // osRomType (0 = Cartridge)
    write_be(rdram, 0x0308, 0xB000_0000); // osRomBase
    write_be(rdram, 0x030C, reset_type); // osResetType (0 = cold, 1 = NMI)
    write_be(rdram, 0x0310, u32::from(cic.boot_seed())); // osCicId
    write_be(rdram, 0x0314, 0x0000_0001); // osVersion
    write_be(rdram, 0x0318, mem_size); // osMemSize (4 MiB or 8 MiB)
    if cic == CicVariant::Cic6105 {
        write_be(rdram, 0x03F0, mem_size); // CIC-6105 alternate osMemSize location
    }

    // 8. CIC-specific canonical register seeds left by retail IPL3.
    match cic {
        CicVariant::Cic6101 | CicVariant::Cic6102 => {
            cpu.gpr[reg::T4] = 0xFFFF_FFFF_D173_1BE9;
            cpu.gpr[reg::T5] = 0xFFFF_FFFF_D173_1BE9;
            cpu.gpr[reg::T6] = 0x0000_0000_1DE7_1363;
            cpu.gpr[reg::T7] = 0x0000_0000_2BE5_15DF;
            cpu.gpr[reg::A0] = 0x0000_0000_0000_0001;
            cpu.gpr[reg::A1] = 0xFFFF_FFFF_8000_0300;
            cpu.gpr[reg::A2] = 0x0000_0000_0000_0000;
            cpu.gpr[reg::A3] = 0xFFFF_FFFF_A400_1554;
        }
        CicVariant::Cic6103 => {
            cpu.gpr[reg::T4] = 0xFFFF_FFFF_F58B_0FBF;
            cpu.gpr[reg::T5] = 0xFFFF_FFFF_F58B_0FBF;
            cpu.gpr[reg::T6] = 0x0000_0000_1DE7_1363;
            cpu.gpr[reg::T7] = 0x0000_0000_2BE5_15DF;
            cpu.gpr[reg::A0] = 0x0000_0000_0000_0001;
            cpu.gpr[reg::A1] = 0xFFFF_FFFF_8000_0300;
        }
        CicVariant::Cic6105 => {
            cpu.gpr[reg::T4] = 0x0000_0000_9651_F81E;
            cpu.gpr[reg::T5] = 0x0000_0000_2D42_AAC5;
            cpu.gpr[reg::T6] = 0x0000_0000_5658_4D60;
            cpu.gpr[reg::T7] = 0x0000_0000_2BE5_15DF;
            cpu.gpr[reg::A0] = 0x0000_0000_0000_0001;
            cpu.gpr[reg::A1] = 0xFFFF_FFFF_8000_0300;
        }
        CicVariant::Cic6106 => {
            cpu.gpr[reg::T4] = 0x0000_0000_0000_0000;
            cpu.gpr[reg::T5] = 0x0000_0000_0000_0000;
            cpu.gpr[reg::T6] = 0x0000_0000_1DE7_1363;
            cpu.gpr[reg::T7] = 0x0000_0000_2BE5_15DF;
            cpu.gpr[reg::A0] = 0x0000_0000_0000_0001;
            cpu.gpr[reg::A1] = 0xFFFF_FFFF_8000_0300;
        }
    }

    cpu.pc = sext32(effective_pc);
    cpu.in_delay_slot = false;
    cpu.delay_slot_pc = 0;
}
