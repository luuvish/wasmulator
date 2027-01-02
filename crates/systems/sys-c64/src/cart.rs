// SPDX-License-Identifier: MIT
//! Commodore 64 `.crt` cartridge loader & expansion-port mappers:
//! - Type `0`: Standard 8 KiB / 16 KiB / Ultimax (`EXROM`/`GAME`)
//! - Type `1`: Action Replay (32 KiB 4×8K banks + 8 KiB Cart RAM, `$DE00`)
//! - Type `5`: Ocean Type 1 (up to 512 KiB 64×8K banks, `$DE00`)
//! - Type `19`: Magic Desk (up to 512 KiB 64×8K banks + disable, `$DE00`)
//! - Type `32`: **EasyFlash** (up to 1 MiB = 64×16K banks: 512 KiB ROML + 512 KiB ROMH +
//!   256 B `$DF00` RAM + full **AM29F040** flash Byte-Program / Sector-Erase / Chip-Erase /
//!   Autoselect state machines + writable `.crt` persistence export & `BlockStorage` flush).

use serde::{Deserialize, Serialize};
use wasmulator_core_api::{BlockStorage, CoreError};

/// Official 16-byte CCS64 `.crt` header magic.
pub const CRT_MAGIC: &[u8; 16] = b"C64 CARTRIDGE   ";
/// Official 4-byte `.crt` CHIP packet magic.
pub const CHIP_MAGIC: &[u8; 4] = b"CHIP";

/// Standard `.crt` hardware type IDs.
pub mod hw_type {
    pub const STANDARD: u16 = 0;
    pub const ACTION_REPLAY: u16 = 1;
    pub const OCEAN: u16 = 5;
    pub const MAGIC_DESK: u16 = 19;
    pub const EASYFLASH: u16 = 32;
}

/// Number of 8 KiB banks in an EasyFlash AM29F040 flash chip (`64 × 8 KiB = 512 KiB`).
pub const EASYFLASH_BANKS: usize = 64;
/// Size of one 8 KiB cartridge bank (`8192` bytes).
pub const CART_BANK_BYTES: usize = 8192;
/// Number of 8 KiB banks per 64 KiB AM29F040 erase sector.
pub const AM29F040_BANKS_PER_SECTOR: usize = 8;

/// AM29F040 flash command state machine state.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum FlashState {
    #[default]
    ReadArray,
    Unlock1,
    Unlock2,
    Program,
    EraseSetup,
    EraseUnlock1,
    EraseUnlock2,
    Autoselect,
}

/// Serializable state of one 512 KiB AM29F040 flash chip (ROML or ROMH).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Am29f040Chip {
    pub state: FlashState,
    /// Present banks bitmask (`bit b == 1` when bank `b` has non-0xFF or originally loaded data).
    pub bank_present_mask: u64,
    /// 64 × 8 KiB = 512 KiB flash storage.
    pub data: Vec<u8>,
}

impl Am29f040Chip {
    pub fn new_erased() -> Self {
        Self {
            state: FlashState::ReadArray,
            bank_present_mask: 0,
            data: vec![0xFFu8; EASYFLASH_BANKS * CART_BANK_BYTES],
        }
    }

    #[inline]
    pub fn read(&self, bank: u8, offset: u16) -> u8 {
        let off = usize::from(offset & 0x1FFF);
        match self.state {
            FlashState::Autoselect => match off & 0x03 {
                0x00 => 0x01, // AMD manufacturer ID
                0x01 => 0xA4, // AM29F040 device ID
                0x02 => 0x00, // Sector unprotected
                _ => 0xFF,
            },
            _ => {
                let idx = (usize::from(bank & 0x3F) * CART_BANK_BYTES) + off;
                self.data.get(idx).copied().unwrap_or(0xFF)
            }
        }
    }

    /// Processes a flash write command; returns a 64-bit bitmask of mutated 8 KiB banks
    /// (`0` if unchanged, `1 << b` on Byte Program, mutated banks in `0xFF << sector_start` on
    /// Sector Erase, and mutated banks across `0..64` on Chip Erase).
    pub fn write(&mut self, bank: u8, offset: u16, val: u8) -> u64 {
        let b = usize::from(bank & 0x3F);
        let off = usize::from(offset & 0x1FFF);
        let cmd_addr = off & 0x07FF;

        match self.state {
            FlashState::ReadArray => {
                if cmd_addr == 0x555 && val == 0xAA {
                    self.state = FlashState::Unlock1;
                }
                0
            }
            FlashState::Unlock1 => {
                if cmd_addr == 0x2AA && val == 0x55 {
                    self.state = FlashState::Unlock2;
                } else {
                    self.state = FlashState::ReadArray;
                }
                0
            }
            FlashState::Unlock2 => {
                if cmd_addr == 0x555 {
                    match val {
                        0xA0 => self.state = FlashState::Program,
                        0x80 => self.state = FlashState::EraseSetup,
                        0x90 => self.state = FlashState::Autoselect,
                        0xF0 => self.state = FlashState::ReadArray,
                        _ => self.state = FlashState::ReadArray,
                    }
                } else {
                    self.state = FlashState::ReadArray;
                }
                0
            }
            FlashState::Program => {
                let idx = b * CART_BANK_BYTES + off;
                let dirty_mask = if let Some(cell) = self.data.get_mut(idx) {
                    let next = *cell & val; // Flash programming can only clear 1 -> 0
                    let diff = next != *cell;
                    *cell = next;
                    self.bank_present_mask |= 1u64 << b;
                    if diff {
                        1u64 << b
                    } else {
                        0
                    }
                } else {
                    0
                };
                self.state = FlashState::ReadArray;
                dirty_mask
            }
            FlashState::EraseSetup => {
                if cmd_addr == 0x555 && val == 0xAA {
                    self.state = FlashState::EraseUnlock1;
                } else {
                    self.state = FlashState::ReadArray;
                }
                0
            }
            FlashState::EraseUnlock1 => {
                if cmd_addr == 0x2AA && val == 0x55 {
                    self.state = FlashState::EraseUnlock2;
                } else {
                    self.state = FlashState::ReadArray;
                }
                0
            }
            FlashState::EraseUnlock2 => {
                let mut dirty_mask = 0u64;
                if cmd_addr == 0x555 && val == 0x10 {
                    // Chip erase: fill all 64 banks (512 KiB) with 0xFF and mark every mutated bank dirty
                    for bk in 0..EASYFLASH_BANKS {
                        let start = bk * CART_BANK_BYTES;
                        let end = start + CART_BANK_BYTES;
                        if self.data[start..end].iter().any(|&x| x != 0xFF) {
                            self.data[start..end].fill(0xFF);
                            dirty_mask |= 1u64 << bk;
                        }
                    }
                } else if val == 0x30 {
                    // Sector erase: 64 KiB = 8 aligned banks
                    let sector_bank_start =
                        (b / AM29F040_BANKS_PER_SECTOR) * AM29F040_BANKS_PER_SECTOR;
                    for bk in sector_bank_start..sector_bank_start + AM29F040_BANKS_PER_SECTOR {
                        let start = bk * CART_BANK_BYTES;
                        let end = start + CART_BANK_BYTES;
                        if self.data[start..end].iter().any(|&x| x != 0xFF) {
                            self.data[start..end].fill(0xFF);
                            dirty_mask |= 1u64 << bk;
                        }
                    }
                }
                self.state = FlashState::ReadArray;
                dirty_mask
            }
            FlashState::Autoselect => {
                if val == 0xF0 {
                    self.state = FlashState::ReadArray;
                }
                0
            }
        }
    }
}

/// Serializable snapshot of active cartridge runtime state (registers, RAM, EasyFlash deltas).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CartridgeState {
    pub mounted: bool,
    pub hw_type: u16,
    pub exrom: bool,
    pub game: bool,
    pub initial_exrom: bool,
    pub initial_game: bool,
    pub bank: u8,
    pub control_reg: u8,
    pub disabled: bool,
    pub ram: Vec<u8>,
    pub ef_roml_state: FlashState,
    pub ef_romh_state: FlashState,
    /// Modified EasyFlash banks `(is_romh, bank_idx, 8192B)` persisted in SaveState.
    pub ef_dirty_banks: Vec<(bool, u8, Vec<u8>)>,
    pub dirty: bool,
}

/// Active Commodore 64 expansion-port cartridge.
pub struct C64Cartridge {
    pub mounted: bool,
    pub name: String,
    pub hw_type: u16,
    /// Current `EXROM` pin (`true` = high/inactive, `false` = pulled low/active).
    pub exrom: bool,
    /// Current `GAME` pin (`true` = high/inactive, `false` = pulled low/active).
    pub game: bool,
    pub initial_exrom: bool,
    pub initial_game: bool,
    pub bank: u8,
    pub control_reg: u8,
    pub disabled: bool,
    /// ROML banks (`$8000..$9FFF`, 8 KiB each) for non-EasyFlash carts.
    pub roml_banks: Vec<[u8; CART_BANK_BYTES]>,
    /// ROMH banks (`$A000..$BFFF` or `$E000..$FFFF`, 8 KiB each) for non-EasyFlash carts.
    pub romh_banks: Vec<[u8; CART_BANK_BYTES]>,
    /// Cartridge RAM (8 KiB for Action Replay, 256 bytes `$DF00..$DFFF` for EasyFlash).
    pub ram: Vec<u8>,
    /// EasyFlash ROML & ROMH AM29F040 chips (allocated only when `hw_type == EASYFLASH`).
    pub ef_roml: Option<Am29f040Chip>,
    pub ef_romh: Option<Am29f040Chip>,
    /// Pristine mounted EasyFlash flash snapshots so SaveState/Rewind reverts mutated banks cleanly.
    ef_orig_roml: Option<Vec<u8>>,
    ef_orig_romh: Option<Vec<u8>>,
    ef_orig_present_l: u64,
    ef_orig_present_h: u64,
    /// Tracks which EasyFlash banks were mutated since mount (for compact SaveStates).
    pub ef_dirty_mask_l: u64,
    pub ef_dirty_mask_h: u64,
    /// True when EasyFlash flash has been written/erased since last flush.
    pub dirty: bool,
    /// Backing writable storage for EasyFlash slot 4 persistence (`flush_persistent_storage`).
    backing_storage: Option<Box<dyn BlockStorage>>,
}

impl Default for C64Cartridge {
    fn default() -> Self {
        Self::empty()
    }
}

impl C64Cartridge {
    pub fn empty() -> Self {
        Self {
            mounted: false,
            name: String::new(),
            hw_type: 0,
            exrom: true,
            game: true,
            initial_exrom: true,
            initial_game: true,
            bank: 0,
            control_reg: 0,
            disabled: false,
            roml_banks: Vec::new(),
            romh_banks: Vec::new(),
            ram: Vec::new(),
            ef_roml: None,
            ef_romh: None,
            ef_orig_roml: None,
            ef_orig_romh: None,
            ef_orig_present_l: 0,
            ef_orig_present_h: 0,
            ef_dirty_mask_l: 0,
            ef_dirty_mask_h: 0,
            dirty: false,
            backing_storage: None,
        }
    }

    pub fn eject(&mut self) {
        *self = Self::empty();
    }

    pub fn reset(&mut self) {
        if !self.mounted {
            self.exrom = true;
            self.game = true;
            return;
        }
        self.bank = 0;
        self.control_reg = 0;
        self.disabled = false;
        match self.hw_type {
            hw_type::EASYFLASH => {
                // EasyFlash always resets into Ultimax boot mode (`EXROM=1, GAME=0, bank=0`)
                self.exrom = true;
                self.game = false;
                if let Some(chip) = &mut self.ef_roml {
                    chip.state = FlashState::ReadArray;
                }
                if let Some(chip) = &mut self.ef_romh {
                    chip.state = FlashState::ReadArray;
                }
                self.ram.fill(0);
            }
            hw_type::ACTION_REPLAY => {
                self.exrom = false;
                self.game = true;
            }
            hw_type::OCEAN => {
                // Ocean Type 1 preserves hardwired .crt EXROM/GAME (8K GAME=1 vs 16K GAME=0)
                self.exrom = self.initial_exrom;
                self.game = self.initial_game;
            }
            hw_type::MAGIC_DESK => {
                self.exrom = false;
                self.game = true;
            }
            _ => {
                self.exrom = self.initial_exrom;
                self.game = self.initial_game;
            }
        }
    }

    /// Loads a `.crt` image (or EasyFlash raw `.ef`/`.sav` overlay), optionally attaching
    /// writable `backing` storage for persistence.
    pub fn load_crt(
        &mut self,
        bytes: &[u8],
        backing: Option<Box<dyn BlockStorage>>,
    ) -> Result<(), CoreError> {
        if bytes.len() < 64 || &bytes[0..16] != CRT_MAGIC {
            return Err(CoreError::InvalidMedia(String::from(
                "invalid C64 .crt header (missing 'C64 CARTRIDGE   ' magic)",
            )));
        }

        let header_len = u32::from_be_bytes([bytes[16], bytes[17], bytes[18], bytes[19]]) as usize;
        let header_len = header_len.max(64);
        if header_len > bytes.len() {
            return Err(CoreError::InvalidMedia(String::from(
                "truncated .crt header",
            )));
        }

        let hw = u16::from_be_bytes([bytes[22], bytes[23]]);
        match hw {
            hw_type::STANDARD
            | hw_type::ACTION_REPLAY
            | hw_type::OCEAN
            | hw_type::MAGIC_DESK
            | hw_type::EASYFLASH => {}
            _ => {
                return Err(CoreError::InvalidMedia(format!(
                    "unsupported C64 .crt hardware type {hw}"
                )));
            }
        }
        let exrom = bytes[24] != 0;
        let game = bytes[25] != 0;
        let raw_name = &bytes[32..64];
        let name_end = raw_name.iter().position(|&b| b == 0).unwrap_or(32);
        let name = String::from_utf8_lossy(&raw_name[..name_end])
            .trim()
            .to_string();

        let mut cart = Self::empty();
        cart.mounted = true;
        cart.name = name;
        cart.hw_type = hw;
        cart.initial_exrom = exrom;
        cart.initial_game = game;
        cart.backing_storage = backing;

        if hw == hw_type::EASYFLASH {
            cart.ef_roml = Some(Am29f040Chip::new_erased());
            cart.ef_romh = Some(Am29f040Chip::new_erased());
            cart.ram = vec![0u8; 256];
        } else if hw == hw_type::ACTION_REPLAY {
            cart.ram = vec![0u8; 8192];
        }

        let mut pos = header_len;
        let mut chip_count = 0usize;
        while pos + 16 <= bytes.len() {
            if &bytes[pos..pos + 4] != CHIP_MAGIC {
                break;
            }
            let pkt_len = u32::from_be_bytes([
                bytes[pos + 4],
                bytes[pos + 5],
                bytes[pos + 6],
                bytes[pos + 7],
            ]) as usize;
            if pkt_len < 16 || pos + pkt_len > bytes.len() {
                return Err(CoreError::InvalidMedia(String::from(
                    "truncated CHIP packet in .crt cartridge",
                )));
            }
            let bank = u16::from_be_bytes([bytes[pos + 10], bytes[pos + 11]]) as usize;
            let load_addr = u16::from_be_bytes([bytes[pos + 12], bytes[pos + 13]]);
            let rom_size = u16::from_be_bytes([bytes[pos + 14], bytes[pos + 15]]) as usize;
            let payload_len = rom_size.min(pkt_len - 16);
            let payload = &bytes[pos + 16..pos + 16 + payload_len];
            chip_count += 1;

            if hw == hw_type::EASYFLASH {
                let b = bank & 0x3F;
                let base = b * CART_BANK_BYTES;
                let start = usize::from(load_addr & 0x1FFF);
                if (0x8000..=0x9FFF).contains(&load_addr) {
                    if let Some(chip) = &mut cart.ef_roml {
                        let copy_len = payload.len().min(CART_BANK_BYTES - start);
                        chip.data[base + start..base + start + copy_len]
                            .copy_from_slice(&payload[..copy_len]);
                        chip.bank_present_mask |= 1u64 << b;
                    }
                } else {
                    // `$A000..$BFFF` or `$E000..$FFFF` -> ROMH chip
                    if let Some(chip) = &mut cart.ef_romh {
                        let copy_len = payload.len().min(CART_BANK_BYTES - start);
                        chip.data[base + start..base + start + copy_len]
                            .copy_from_slice(&payload[..copy_len]);
                        chip.bank_present_mask |= 1u64 << b;
                    }
                }
            } else {
                // Standard / Ocean / Magic Desk / Action Replay
                if (0x8000..=0x9FFF).contains(&load_addr) {
                    if load_addr == 0x8000 && payload.len() > CART_BANK_BYTES {
                        // 16 KiB single CHIP packet spanning $8000..$BFFF
                        if cart.roml_banks.len() <= bank {
                            cart.roml_banks.resize(bank + 1, [0xFF; CART_BANK_BYTES]);
                        }
                        if cart.romh_banks.len() <= bank {
                            cart.romh_banks.resize(bank + 1, [0xFF; CART_BANK_BYTES]);
                        }
                        cart.roml_banks[bank].copy_from_slice(&payload[..CART_BANK_BYTES]);
                        let hi_len = (payload.len() - CART_BANK_BYTES).min(CART_BANK_BYTES);
                        cart.romh_banks[bank][..hi_len]
                            .copy_from_slice(&payload[CART_BANK_BYTES..CART_BANK_BYTES + hi_len]);
                    } else {
                        if cart.roml_banks.len() <= bank {
                            cart.roml_banks.resize(bank + 1, [0xFF; CART_BANK_BYTES]);
                        }
                        let start = usize::from(load_addr & 0x1FFF);
                        let copy_len = payload.len().min(CART_BANK_BYTES - start);
                        cart.roml_banks[bank][start..start + copy_len]
                            .copy_from_slice(&payload[..copy_len]);
                    }
                } else {
                    // `$A000..$BFFF` or `$E000..$FFFF` -> ROMH (respect `load_addr & 0x1FFF` for 4K `$F000` Ultimax)
                    if cart.romh_banks.len() <= bank {
                        cart.romh_banks.resize(bank + 1, [0xFF; CART_BANK_BYTES]);
                    }
                    let start = usize::from(load_addr & 0x1FFF);
                    let copy_len = payload.len().min(CART_BANK_BYTES - start);
                    cart.romh_banks[bank][start..start + copy_len]
                        .copy_from_slice(&payload[..copy_len]);
                    // Real 4 KiB Ultimax ROMs at `$F000` leave A12 unconnected, mirroring `$F000..$FFFF` at `$E000..$EFFF`
                    if load_addr == 0xF000
                        && copy_len == 0x1000
                        && cart.romh_banks[bank][..0x1000].iter().all(|&b| b == 0xFF)
                    {
                        cart.romh_banks[bank][..0x1000].copy_from_slice(&payload[..0x1000]);
                    }
                }
            }

            pos += pkt_len;
        }

        if chip_count == 0 {
            return Err(CoreError::InvalidMedia(String::from(
                ".crt file contains zero CHIP banks",
            )));
        }

        if hw == hw_type::EASYFLASH {
            if let Some(chip) = &cart.ef_roml {
                cart.ef_orig_roml = Some(chip.data.clone());
                cart.ef_orig_present_l = chip.bank_present_mask;
            }
            if let Some(chip) = &cart.ef_romh {
                cart.ef_orig_romh = Some(chip.data.clone());
                cart.ef_orig_present_h = chip.bank_present_mask;
            }
        }

        cart.reset();
        *self = cart;
        Ok(())
    }

    /// True if an EasyFlash cartridge is mounted.
    #[inline]
    pub const fn is_easyflash(&self) -> bool {
        self.mounted && self.hw_type == hw_type::EASYFLASH
    }

    /// True if Action Replay Cartridge RAM is currently mapped for CPU writes at `$8000..=$9FFF`.
    #[inline]
    pub const fn is_action_replay_ram_writable(&self) -> bool {
        self.mounted
            && !self.disabled
            && self.hw_type == hw_type::ACTION_REPLAY
            && (self.control_reg & 0x20) != 0
    }

    /// Read from `ROML` (`$8000..=$9FFF`, `offset = addr & 0x1FFF`).
    #[inline]
    pub fn read_roml(&self, offset: u16) -> u8 {
        if !self.mounted || self.disabled {
            return 0xFF;
        }
        let off = usize::from(offset & 0x1FFF);
        match self.hw_type {
            hw_type::EASYFLASH => self
                .ef_roml
                .as_ref()
                .map_or(0xFF, |c| c.read(self.bank, offset)),
            hw_type::ACTION_REPLAY if (self.control_reg & 0x20) != 0 => {
                self.ram.get(off).copied().unwrap_or(0xFF)
            }
            _ => {
                if self.roml_banks.is_empty() {
                    0xFF
                } else {
                    let b = usize::from(self.bank) % self.roml_banks.len();
                    self.roml_banks[b][off]
                }
            }
        }
    }

    /// Read from `ROMH` (`$A000..=$BFFF` or `$E000..=$FFFF`, `offset = addr & 0x1FFF`).
    #[inline]
    pub fn read_romh(&self, offset: u16) -> u8 {
        if !self.mounted || self.disabled {
            return 0xFF;
        }
        let off = usize::from(offset & 0x1FFF);
        match self.hw_type {
            hw_type::EASYFLASH => self
                .ef_romh
                .as_ref()
                .map_or(0xFF, |c| c.read(self.bank, offset)),
            hw_type::OCEAN => {
                // Ocean 16K mode (e.g. 256K: banks 0..15 in ROML, banks 16..31 in ROMH) maps
                // upper half banks into `$A000..=$BFFF`; 128K single-ROM mirrors ROML into ROMH.
                if !self.romh_banks.is_empty() {
                    let half = self.roml_banks.len();
                    let b = if half > 0 && self.romh_banks.len() == half * 2 {
                        half + (usize::from(self.bank) % half)
                    } else {
                        usize::from(self.bank) % self.romh_banks.len()
                    };
                    self.romh_banks[b][off]
                } else if !self.roml_banks.is_empty() {
                    let b = usize::from(self.bank) % self.roml_banks.len();
                    self.roml_banks[b][off]
                } else {
                    0xFF
                }
            }
            _ => {
                if !self.romh_banks.is_empty() {
                    let b = usize::from(self.bank) % self.romh_banks.len();
                    self.romh_banks[b][off]
                } else if !self.roml_banks.is_empty() {
                    let b = usize::from(self.bank) % self.roml_banks.len();
                    self.roml_banks[b][off]
                } else {
                    0xFF
                }
            }
        }
    }

    /// Write to `ROML` (`$8000..=$9FFF`) — handles EasyFlash AM29F040 flash programming & AR RAM.
    pub fn write_roml(&mut self, offset: u16, val: u8) {
        if !self.mounted || self.disabled {
            return;
        }
        match self.hw_type {
            hw_type::EASYFLASH => {
                if let Some(chip) = &mut self.ef_roml {
                    let dirty_mask = chip.write(self.bank, offset, val);
                    if dirty_mask != 0 {
                        self.ef_dirty_mask_l |= dirty_mask;
                        self.dirty = true;
                    }
                }
            }
            hw_type::ACTION_REPLAY if (self.control_reg & 0x20) != 0 => {
                let off = usize::from(offset & 0x1FFF);
                if let Some(slot) = self.ram.get_mut(off) {
                    *slot = val;
                }
            }
            _ => {}
        }
    }

    /// Write to `ROMH` (`$A000..=$BFFF` or `$E000..=$FFFF`) — handles EasyFlash AM29F040 flash.
    pub fn write_romh(&mut self, offset: u16, val: u8) {
        if !self.mounted || self.disabled {
            return;
        }
        if self.hw_type == hw_type::EASYFLASH {
            if let Some(chip) = &mut self.ef_romh {
                let dirty_mask = chip.write(self.bank, offset, val);
                if dirty_mask != 0 {
                    self.ef_dirty_mask_h |= dirty_mask;
                    self.dirty = true;
                }
            }
        }
    }

    /// Read from Expansion Port `I/O1` (`$DE00..=$DEFF`); returns `None` when unmapped or
    /// write-only (EasyFlash & Action Replay V5/V6 `IO1` are write-only -> VIC-II open bus).
    #[inline]
    pub fn read_io1(&self, _offset: u8) -> Option<u8> {
        // None of Standard/Action Replay/Ocean/Magic Desk/EasyFlash drive the data bus on IO1 read.
        None
    }

    /// Write to Expansion Port `I/O1` (`$DE00..=$DEFF`).
    pub fn write_io1(&mut self, offset: u8, val: u8) {
        if !self.mounted || self.disabled {
            return;
        }
        match self.hw_type {
            hw_type::EASYFLASH => {
                if (offset & 0x02) == 0 {
                    // `$DE00`: Bank select (`0..=63`)
                    self.bank = val & 0x3F;
                } else {
                    // `$DE02`: Mode control (`bit 0 = G`, `bit 1 = X`, `bit 2 = M`, `bit 7 = LED`)
                    self.control_reg = val;
                    let g = (val & 0x01) != 0;
                    let x = (val & 0x02) != 0;
                    let m = (val & 0x04) != 0;
                    // Active-low expansion pins: X=1 pulls EXROM low (`false`), M=0 forces GAME low (`false`)
                    self.exrom = !x;
                    self.game = if m { !g } else { false };
                }
            }
            hw_type::OCEAN => {
                // Ocean Type 1 software writes `$80 | bank`; EXROM and GAME remain hardwired!
                self.bank = val & 0x3F;
            }
            hw_type::MAGIC_DESK => {
                self.bank = val & 0x3F;
                if (val & 0x80) != 0 {
                    self.exrom = true;
                    self.game = true;
                } else {
                    self.exrom = false;
                    self.game = true;
                }
            }
            hw_type::ACTION_REPLAY => {
                self.control_reg = val;
                self.game = (val & 0x01) == 0;
                self.exrom = (val & 0x02) != 0;
                self.bank = (val >> 3) & 0x03;
                if (val & 0x04) != 0 {
                    self.disabled = true;
                    self.exrom = true;
                    self.game = true;
                }
            }
            _ => {}
        }
    }

    /// Read from Expansion Port `I/O2` (`$DF00..=$DFFF`); returns `None` when unmapped (open bus).
    #[inline]
    pub fn read_io2(&self, offset: u8) -> Option<u8> {
        if !self.mounted || self.disabled {
            return None;
        }
        match self.hw_type {
            hw_type::EASYFLASH => Some(self.ram.get(usize::from(offset)).copied().unwrap_or(0xFF)),
            hw_type::ACTION_REPLAY => {
                if (self.control_reg & 0x20) != 0 {
                    Some(
                        self.ram
                            .get(0x1F00 | usize::from(offset))
                            .copied()
                            .unwrap_or(0xFF),
                    )
                } else {
                    Some(self.read_roml(0x1F00 | u16::from(offset)))
                }
            }
            _ => None,
        }
    }

    /// Write to Expansion Port `I/O2` (`$DF00..=$DFFF`).
    pub fn write_io2(&mut self, offset: u8, val: u8) {
        if !self.mounted || self.disabled {
            return;
        }
        match self.hw_type {
            hw_type::EASYFLASH => {
                if let Some(slot) = self.ram.get_mut(usize::from(offset)) {
                    *slot = val;
                }
            }
            hw_type::ACTION_REPLAY if (self.control_reg & 0x20) != 0 => {
                if let Some(slot) = self.ram.get_mut(0x1F00 | usize::from(offset)) {
                    *slot = val;
                }
            }
            _ => {}
        }
    }

    /// Serializes the currently mounted EasyFlash cartridge (including all flashed banks) back
    /// into a canonical CCS64 EasyFlash `.crt` (`hwType = 32`) byte image for OPFS persistence.
    pub fn export_easyflash_crt(&self) -> Vec<u8> {
        if !self.is_easyflash() {
            return Vec::new();
        }
        let Some(roml) = &self.ef_roml else {
            return Vec::new();
        };
        let Some(romh) = &self.ef_romh else {
            return Vec::new();
        };

        let mut out = Vec::with_capacity(64 + 16 * (CART_BANK_BYTES + 16));
        out.extend_from_slice(CRT_MAGIC);
        out.extend_from_slice(&64u32.to_be_bytes()); // Header len
        out.extend_from_slice(&0x0100u16.to_be_bytes()); // Version 1.0
        out.extend_from_slice(&hw_type::EASYFLASH.to_be_bytes());
        out.push(1); // EXROM = 1 (Ultimax boot)
        out.push(0); // GAME = 0
        out.extend_from_slice(&[0u8; 6]); // Reserved
        let mut name_buf = [0u8; 32];
        let name_bytes = self.name.as_bytes();
        let nlen = name_bytes.len().min(32);
        name_buf[..nlen].copy_from_slice(&name_bytes[..nlen]);
        out.extend_from_slice(&name_buf);

        for bank in 0..EASYFLASH_BANKS {
            let base = bank * CART_BANK_BYTES;
            let bit = 1u64 << bank;
            let l_slice = &roml.data[base..base + CART_BANK_BYTES];
            if (roml.bank_present_mask & bit) != 0 || l_slice.iter().any(|&x| x != 0xFF) {
                append_chip_packet(&mut out, bank as u16, 0x8000, l_slice);
            }
            let h_slice = &romh.data[base..base + CART_BANK_BYTES];
            if (romh.bank_present_mask & bit) != 0 || h_slice.iter().any(|&x| x != 0xFF) {
                append_chip_packet(&mut out, bank as u16, 0xA000, h_slice);
            }
        }

        out
    }

    /// Flushes dirty EasyFlash flash modifications back to attached writable `BlockStorage`.
    pub fn flush_persistent_storage(&mut self) -> Result<(), CoreError> {
        if !self.dirty || !self.is_easyflash() {
            return Ok(());
        }
        let crt_bytes = self.export_easyflash_crt();
        if let Some(storage) = self.backing_storage.as_mut() {
            if storage.is_writable() {
                let _ = storage.truncate(crt_bytes.len() as u64);
                let len = storage.len() as usize;
                let write_len = crt_bytes.len().min(len);
                if write_len > 0 {
                    storage.write_at(0, &crt_bytes[..write_len])?;
                }
                storage.flush()?;
            }
        }
        self.dirty = false;
        Ok(())
    }

    pub fn save_state(&self) -> CartridgeState {
        let mut ef_dirty_banks = Vec::new();
        if let Some(roml) = &self.ef_roml {
            for b in 0..EASYFLASH_BANKS {
                if (self.ef_dirty_mask_l & (1u64 << b)) != 0 {
                    let base = b * CART_BANK_BYTES;
                    ef_dirty_banks.push((
                        false,
                        b as u8,
                        roml.data[base..base + CART_BANK_BYTES].to_vec(),
                    ));
                }
            }
        }
        if let Some(romh) = &self.ef_romh {
            for b in 0..EASYFLASH_BANKS {
                if (self.ef_dirty_mask_h & (1u64 << b)) != 0 {
                    let base = b * CART_BANK_BYTES;
                    ef_dirty_banks.push((
                        true,
                        b as u8,
                        romh.data[base..base + CART_BANK_BYTES].to_vec(),
                    ));
                }
            }
        }

        CartridgeState {
            mounted: self.mounted,
            hw_type: self.hw_type,
            exrom: self.exrom,
            game: self.game,
            initial_exrom: self.initial_exrom,
            initial_game: self.initial_game,
            bank: self.bank,
            control_reg: self.control_reg,
            disabled: self.disabled,
            ram: self.ram.clone(),
            ef_roml_state: self
                .ef_roml
                .as_ref()
                .map_or(FlashState::ReadArray, |c| c.state),
            ef_romh_state: self
                .ef_romh
                .as_ref()
                .map_or(FlashState::ReadArray, |c| c.state),
            ef_dirty_banks,
            dirty: self.dirty,
        }
    }

    pub fn load_state(&mut self, s: &CartridgeState) {
        self.exrom = s.exrom;
        self.game = s.game;
        self.bank = s.bank;
        self.control_reg = s.control_reg;
        self.disabled = s.disabled;
        if !s.ram.is_empty() {
            self.ram = s.ram.clone();
        }
        if let Some(roml) = &mut self.ef_roml {
            // Revert any banks mutated after this snapshot back to pristine original mount bytes
            if let Some(orig) = &self.ef_orig_roml {
                let mut m = self.ef_dirty_mask_l;
                while m != 0 {
                    let b = m.trailing_zeros() as usize;
                    m &= m - 1;
                    let base = b * CART_BANK_BYTES;
                    roml.data[base..base + CART_BANK_BYTES]
                        .copy_from_slice(&orig[base..base + CART_BANK_BYTES]);
                }
            }
            roml.bank_present_mask = self.ef_orig_present_l;
            roml.state = s.ef_roml_state;
        }
        if let Some(romh) = &mut self.ef_romh {
            if let Some(orig) = &self.ef_orig_romh {
                let mut m = self.ef_dirty_mask_h;
                while m != 0 {
                    let b = m.trailing_zeros() as usize;
                    m &= m - 1;
                    let base = b * CART_BANK_BYTES;
                    romh.data[base..base + CART_BANK_BYTES]
                        .copy_from_slice(&orig[base..base + CART_BANK_BYTES]);
                }
            }
            romh.bank_present_mask = self.ef_orig_present_h;
            romh.state = s.ef_romh_state;
        }
        self.ef_dirty_mask_l = 0;
        self.ef_dirty_mask_h = 0;
        for (is_romh, b, data) in &s.ef_dirty_banks {
            let bank = usize::from(*b & 0x3F);
            let base = bank * CART_BANK_BYTES;
            let copy_len = data.len().min(CART_BANK_BYTES);
            if *is_romh {
                if let Some(romh) = &mut self.ef_romh {
                    romh.data[base..base + copy_len].copy_from_slice(&data[..copy_len]);
                    romh.bank_present_mask |= 1u64 << bank;
                    self.ef_dirty_mask_h |= 1u64 << bank;
                }
            } else if let Some(roml) = &mut self.ef_roml {
                roml.data[base..base + copy_len].copy_from_slice(&data[..copy_len]);
                roml.bank_present_mask |= 1u64 << bank;
                self.ef_dirty_mask_l |= 1u64 << bank;
            }
        }
        self.dirty = s.dirty;
    }
}

/// Appends one canonical CCS64 `CHIP` packet to `out`.
pub fn append_chip_packet(out: &mut Vec<u8>, bank: u16, load_addr: u16, rom_bytes: &[u8]) {
    let pkt_len = (16 + rom_bytes.len()) as u32;
    out.extend_from_slice(CHIP_MAGIC);
    out.extend_from_slice(&pkt_len.to_be_bytes());
    out.extend_from_slice(&0u16.to_be_bytes()); // Chip type: ROM
    out.extend_from_slice(&bank.to_be_bytes());
    out.extend_from_slice(&load_addr.to_be_bytes());
    out.extend_from_slice(&(rom_bytes.len() as u16).to_be_bytes());
    out.extend_from_slice(rom_bytes);
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_easyflash_crt(name: &str, bank0_romh: &[u8; CART_BANK_BYTES]) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(CRT_MAGIC);
        out.extend_from_slice(&64u32.to_be_bytes());
        out.extend_from_slice(&0x0100u16.to_be_bytes());
        out.extend_from_slice(&hw_type::EASYFLASH.to_be_bytes());
        out.push(1);
        out.push(0);
        out.extend_from_slice(&[0u8; 6]);
        let mut nm = [0u8; 32];
        let nb = name.as_bytes();
        nm[..nb.len().min(32)].copy_from_slice(&nb[..nb.len().min(32)]);
        out.extend_from_slice(&nm);
        append_chip_packet(&mut out, 0, 0xA000, bank0_romh);
        out
    }

    #[test]
    fn easyflash_banking_and_am29f040_program_erase_export() {
        let mut romh0 = [0xFFu8; CART_BANK_BYTES];
        romh0[0] = 0xEA; // NOP
        let crt = make_easyflash_crt("EF-TEST", &romh0);

        let mut cart = C64Cartridge::empty();
        cart.load_crt(&crt, None).unwrap();
        assert!(cart.is_easyflash());
        // Boot Ultimax: EXROM=1, GAME=0
        assert!(cart.exrom);
        assert!(!cart.game);
        assert_eq!(cart.read_romh(0), 0xEA);

        // Switch to Bank 2, 16K mode (`$DE02 = 0x87`)
        cart.write_io1(0x00, 2);
        cart.write_io1(0x02, 0x87);
        assert!(!cart.exrom);
        assert!(!cart.game);
        assert_eq!(cart.read_roml(0x0010), 0xFF);

        // AM29F040 Byte Program into Bank 2 ROML offset $0010 = 0x42
        cart.write_roml(0x0555, 0xAA);
        cart.write_roml(0x02AA, 0x55);
        cart.write_roml(0x0555, 0xA0);
        cart.write_roml(0x0010, 0x42);
        assert_eq!(cart.read_roml(0x0010), 0x42);
        assert!(cart.dirty);

        // Export .crt and reload into a fresh cartridge -> programmed byte persists!
        let exported = cart.export_easyflash_crt();
        let mut reloaded = C64Cartridge::empty();
        reloaded.load_crt(&exported, None).unwrap();
        reloaded.write_io1(0x00, 2);
        assert_eq!(reloaded.read_roml(0x0010), 0x42);

        // AM29F040 Sector Erase on Bank 2 restores $0010 to 0xFF
        reloaded.write_roml(0x0555, 0xAA);
        reloaded.write_roml(0x02AA, 0x55);
        reloaded.write_roml(0x0555, 0x80);
        reloaded.write_roml(0x0555, 0xAA);
        reloaded.write_roml(0x02AA, 0x55);
        reloaded.write_roml(0x0000, 0x30);
        assert_eq!(reloaded.read_roml(0x0010), 0xFF);
    }

    #[test]
    fn c64_13_14_15_23_cart_open_bus_erase_rewind_4k_ultimax_ocean_and_hw_validation() {
        // C64-23: Unsupported .crt hw_type (e.g. Final Cartridge III = 3, Epyx = 10) must return InvalidMedia
        let mut bad_crt = vec![0u8; 64];
        bad_crt[0..16].copy_from_slice(CRT_MAGIC);
        bad_crt[16..20].copy_from_slice(&64u32.to_be_bytes());
        bad_crt[22..24].copy_from_slice(&3u16.to_be_bytes()); // FC3 unsupported
        append_chip_packet(&mut bad_crt, 0, 0x8000, &[0xEA; CART_BANK_BYTES]);
        let mut bad_cart = C64Cartridge::empty();
        assert!(matches!(
            bad_cart.load_crt(&bad_crt, None),
            Err(CoreError::InvalidMedia(_))
        ));

        // C64-15a: 4 KiB Ultimax .crt loaded at $F000 places vectors at ROMH offset $1FFC/$1FFD
        let mut ult4k = vec![0u8; 64];
        ult4k[0..16].copy_from_slice(CRT_MAGIC);
        ult4k[16..20].copy_from_slice(&64u32.to_be_bytes());
        ult4k[22..24].copy_from_slice(&hw_type::STANDARD.to_be_bytes());
        ult4k[24] = 1; // EXROM=1
        ult4k[25] = 0; // GAME=0 (Ultimax)
        let mut rom4k = [0xEAu8; 4096];
        rom4k[0x0FFC] = 0x34;
        rom4k[0x0FFD] = 0xF1;
        append_chip_packet(&mut ult4k, 0, 0xF000, &rom4k);
        let mut c4k = C64Cartridge::empty();
        c4k.load_crt(&ult4k, None).unwrap();
        assert_eq!(c4k.read_romh(0x1FFC), 0x34);
        assert_eq!(c4k.read_romh(0x1FFD), 0xF1);
        // Mirror at $E000..$EFFF also valid
        assert_eq!(c4k.read_romh(0x0FFC), 0x34);

        // C64-15b: Ocean Type 1 256K 16K mode (EXROM=0, GAME=0, banks 0..15 ROML, 16..31 ROMH)
        let mut ocean256 = vec![0u8; 64];
        ocean256[0..16].copy_from_slice(CRT_MAGIC);
        ocean256[16..20].copy_from_slice(&64u32.to_be_bytes());
        ocean256[22..24].copy_from_slice(&hw_type::OCEAN.to_be_bytes());
        ocean256[24] = 0; // EXROM=0
        ocean256[25] = 0; // GAME=0 (16K)
        for b in 0u16..16 {
            append_chip_packet(&mut ocean256, b, 0x8000, &[b as u8; CART_BANK_BYTES]);
        }
        for b in 16u16..32 {
            append_chip_packet(&mut ocean256, b, 0xA000, &[b as u8; CART_BANK_BYTES]);
        }
        let mut cocean = C64Cartridge::empty();
        cocean.load_crt(&ocean256, None).unwrap();
        assert!(!cocean.exrom && !cocean.game, "16K Ocean must keep GAME=0");
        // Real Ocean software writes `$80 | bank`; GAME must remain 0 and ROMH must read banks 16..31
        cocean.write_io1(0, 0x80 | 3);
        assert!(!cocean.game, "writing $80|bank must NOT unmap Ocean ROMH");
        assert_eq!(cocean.read_roml(0), 3);
        assert_eq!(cocean.read_romh(0), 19);
        cocean.write_io1(0, 0x80 | 20);
        assert_eq!(cocean.read_romh(0), 20);

        // C64-13: EasyFlash IO1 is write-only (returns None for VIC open bus), IO2 is readable RAM
        let mut ef_rom0 = [0xAAu8; CART_BANK_BYTES];
        ef_rom0[0] = 0x11;
        let mut ef_crt = make_easyflash_crt("EF-ERASE", &ef_rom0);
        append_chip_packet(&mut ef_crt, 0, 0x8000, &[0x55; CART_BANK_BYTES]);
        append_chip_packet(&mut ef_crt, 1, 0x8000, &[0x66; CART_BANK_BYTES]);
        append_chip_packet(&mut ef_crt, 5, 0x8000, &[0x77; CART_BANK_BYTES]);
        append_chip_packet(&mut ef_crt, 9, 0x8000, &[0x88; CART_BANK_BYTES]);
        let mut ef = C64Cartridge::empty();
        ef.load_crt(&ef_crt, None).unwrap();
        assert_eq!(
            ef.read_io1(0),
            None,
            "EasyFlash $DE00 must be open bus on read"
        );
        assert_eq!(
            ef.read_io1(2),
            None,
            "EasyFlash $DE02 must be open bus on read"
        );
        ef.write_io2(0x10, 0x5C);
        assert_eq!(ef.read_io2(0x10), Some(0x5C));

        // C64-14: Snapshot before erase -> Sector Erase on Sector 0 (banks 0..7) marks ALL erased banks dirty
        let pre_erase_state = ef.save_state();
        ef.write_io1(0, 0);
        ef.write_roml(0x0555, 0xAA);
        ef.write_roml(0x02AA, 0x55);
        ef.write_roml(0x0555, 0x80);
        ef.write_roml(0x0555, 0xAA);
        ef.write_roml(0x02AA, 0x55);
        ef.write_roml(0x0000, 0x30);
        assert_eq!(
            ef.ef_dirty_mask_l & ((1 << 0) | (1 << 1) | (1 << 5)),
            (1 << 0) | (1 << 1) | (1 << 5)
        );
        assert_eq!(
            ef.ef_dirty_mask_l & (1 << 9),
            0,
            "sector 1 bank 9 untouched"
        );

        let post_erase_state = ef.save_state();
        // Rewind to pre-erase snapshot: banks 0, 1, 5 MUST revert to original mounted bytes!
        ef.load_state(&pre_erase_state);
        ef.write_io1(0, 0);
        assert_eq!(ef.read_roml(0), 0x55);
        ef.write_io1(0, 1);
        assert_eq!(ef.read_roml(0), 0x66);
        ef.write_io1(0, 5);
        assert_eq!(ef.read_roml(0), 0x77);
        assert!(!ef.dirty);

        // Reload post-erase snapshot: ALL 3 erased banks in sector 0 must be 0xFF!
        ef.load_state(&post_erase_state);
        for bk in [0u8, 1, 5] {
            ef.write_io1(0, bk);
            assert_eq!(
                ef.read_roml(0),
                0xFF,
                "bank {bk} must stay erased after SaveState load"
            );
        }
        ef.write_io1(0, 9);
        assert_eq!(ef.read_roml(0), 0x88);
    }
}
