// SPDX-License-Identifier: MIT
//! Clean-room Atari Lynx cartridge loader (`.lnx` 64-byte header, `.o` / BLL homebrew executables,
//! `.lyx` raw ROM images), cartridge address shifter & ripple counter (`SYSCTL1` / `IODAT` /
//! `RCART0` / `RCART1` / `AUDIN` banking), CoW ROM cheat patches, `93Cxx` serial EEPROM
//! persistence (`Slot 1`), and Clean-Room HLE Boot loader (zero proprietary ROMs or keys).

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};
use wasmulator_core_api::{BlockStorage, CheatEntry, CheatKind, CoreError};
use wasmulator_runtime::sha256;

use crate::eeprom::{LynxEeprom, LynxEepromState, LynxEepromType};
use crate::profile::{LynxEffectiveOrientation, LYNX_BOOT_ROM_BYTES, LYNX_RAM_BYTES};

/// Magic header for `.lnx` cartridge containers (`"LYNX"`).
pub const LNX_MAGIC: [u8; 4] = *b"LYNX";
/// Exact byte size of a `.lnx` header (`64` bytes).
pub const LNX_HEADER_BYTES: usize = 64;
/// Magic signature for BLL `.o` homebrew executables (`0x80, 0x08` + `"BS93"` at bytes `6..10`).
pub const BLL_MAGIC_PREFIX: [u8; 2] = [0x80, 0x08];
pub const BLL_SIGNATURE: [u8; 4] = *b"BS93";
/// Clean-room unencrypted HLE payload header inside synthetic `.lnx` Bank 0 (`"WMLX"`).
pub const WMLX_HLE_MAGIC: [u8; 4] = *b"WMLX";

/// Container kind parsed by [`LynxCartridge`].
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum LynxMediaFormat {
    /// `.lnx` with 64-byte header.
    #[default]
    Lnx,
    /// `.o` / BLL direct-RAM homebrew executable.
    BllExecutable,
    /// Raw `.lyx` headerless ROM dump.
    LyxRaw,
}

/// Parsed `.lnx` / `.o` / `.lyx` metadata.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct LynxCartHeader {
    pub format: LynxMediaFormat,
    pub page_size_bank0: u16,
    pub page_size_bank1: u16,
    pub version: u16,
    pub name: String,
    pub manufacturer: String,
    pub rotation: LynxEffectiveOrientation,
    pub audin_used: bool,
    pub eeprom_type: LynxEepromType,
    pub eeprom_8bit: bool,
    /// For `.o` / BLL executables, the target 16-bit RAM load & entry address.
    pub bll_load_addr: u16,
}

/// Active CoW ROM compare-and-replace cheat patch (`CheatKind::RomCompareReplace`).
#[derive(Copy, Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct LynxRomCheat {
    pub addr: u32,
    pub value: u8,
    pub compare: Option<u8>,
}

/// Guest-only SaveState snapshot of [`LynxCartridge`] (zero ROM bytes!).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct LynxCartState {
    pub shifter: u8,
    pub counter: u16,
    pub last_strobe: bool,
    pub cart_addr_data: bool,
    pub audin_bank_bit: bool,
    pub eeprom: LynxEepromState,
    /// Sparse guest-only write overlay for writable Cartridge Bank 1 (`RCART1`) mutations.
    pub bank1_overlay: Vec<(u32, u8)>,
}

/// Result of Clean-Room HLE Boot loading a cartridge/executable into 64 KiB RAM.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct HleBootResult {
    pub entry_pc: u16,
    pub load_addr: u16,
    pub loaded_bytes: usize,
}

/// Builds a clean-room 512-byte HLE Boot ROM stub mapped at `$FE00..=$FFFF` when no optional
/// local BYO `"lynx-boot"` ROM is mounted and `MAPCTL` leaves ROM enabled.
///
/// Contains zero proprietary code or cryptographic keys: provides a minimal `RTI` handler at
/// `$FE00` and deterministic NMI/RESET/IRQ vectors pointing to `$FE00`.
pub fn build_clean_room_hle_boot_rom() -> [u8; LYNX_BOOT_ROM_BYTES] {
    let mut rom = [0xEAu8; LYNX_BOOT_ROM_BYTES]; // NOP fill
    rom[0x000] = 0x40; // $FE00: RTI
    rom[0x001] = 0x80; // $FE01: BRA $FE01 (safe idle loop)
    rom[0x002] = 0xFE;
    // NMI ($FFFA), RESET ($FFFC), IRQ ($FFFE) -> $FE00
    rom[0x1FA] = 0x00;
    rom[0x1FB] = 0xFE;
    rom[0x1FC] = 0x00;
    rom[0x1FD] = 0xFE;
    rom[0x1FE] = 0x00;
    rom[0x1FF] = 0xFE;
    rom
}

fn parse_ascii_trimmed(slice: &[u8]) -> String {
    let end = slice.iter().position(|&b| b == 0).unwrap_or(slice.len());
    let mut s = String::new();
    for &b in &slice[..end] {
        if (0x20..=0x7E).contains(&b) {
            s.push(b as char);
        }
    }
    s.trim().to_string()
}

fn compute_page_mask(page_size: u16) -> u16 {
    if page_size == 0 {
        return 0;
    }
    if page_size.is_power_of_two() {
        page_size - 1
    } else {
        page_size.next_power_of_two().saturating_sub(1)
    }
}

/// Complete Atari Lynx Cartridge image + address shifter + `93Cxx` serial EEPROM + Slot 1 storage.
pub struct LynxCartridge {
    pub header: LynxCartHeader,
    pub raw_bytes: Vec<u8>,
    pub bank0: Vec<u8>,
    pub bank1: Vec<u8>,
    pub fingerprint: [u8; 32],
    /// 8-bit block address shift register (`A12..A19`), clocked on `SYSCTL1` bit 0 rising edge.
    pub shifter: u8,
    /// 11-bit intra-block ripple counter (`A0..A10`), incremented on `RCART0`/`RCART1` access
    /// and reset to `0` while `SYSCTL1` bit 0 is high.
    pub counter: u16,
    /// Previous `SYSCTL1` bit 0 (`CartAddrStrobe`) logic level for edge detection.
    pub last_strobe: bool,
    /// Latched `IODAT` bit 1 (`CartAddrData`) shifted into `shifter` bit 0.
    pub cart_addr_data: bool,
    /// Latched `IODAT` bit 4 (`AUDIN`) used for high-bank switching when `header.audin_used`.
    pub audin_bank_bit: bool,
    /// Optional cartridge serial EEPROM (`93C46`..`93C86`).
    pub eeprom: LynxEeprom,
    /// Optional host-mounted writable storage backing Slot 1 (`EEPROM`).
    pub eeprom_storage: Option<Box<dyn BlockStorage>>,
    /// Sparse write overlay for writable Bank 1 (`RCART1`) mutations so ROM bytes remain immutable
    /// and SaveState/Rewind stay 100% deterministic without serializing Bank 1 ROM bytes.
    pub bank1_overlay: BTreeMap<u32, u8>,
    /// Active CoW ROM cheat patches (read-only overlay; never mutates `bank0`/`bank1`).
    rom_cheats: Vec<LynxRomCheat>,
}

impl Default for LynxCartridge {
    fn default() -> Self {
        Self::empty()
    }
}

impl LynxCartridge {
    /// Creates an empty placeholder cartridge.
    pub fn empty() -> Self {
        Self {
            header: LynxCartHeader::default(),
            raw_bytes: Vec::new(),
            bank0: Vec::new(),
            bank1: Vec::new(),
            fingerprint: [0u8; 32],
            shifter: 0,
            counter: 0,
            last_strobe: false,
            cart_addr_data: false,
            audin_bank_bit: false,
            eeprom: LynxEeprom::default(),
            eeprom_storage: None,
            bank1_overlay: BTreeMap::new(),
            rom_cheats: Vec::new(),
        }
    }

    /// Parses an Atari Lynx `.lnx`, `.o` (BLL), or `.lyx` image from raw bytes.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, CoreError> {
        if bytes.is_empty() {
            return Err(CoreError::InvalidMedia(String::from(
                "Atari Lynx media image is empty",
            )));
        }

        let fingerprint = sha256(bytes);

        // 1. Standard 64-byte `.lnx` container (`"LYNX"`).
        if bytes.len() >= LNX_HEADER_BYTES && bytes[0..4] == LNX_MAGIC {
            let page_size_bank0 = u16::from_le_bytes([bytes[4], bytes[5]]);
            let page_size_bank1 = u16::from_le_bytes([bytes[6], bytes[7]]);
            let version = u16::from_le_bytes([bytes[8], bytes[9]]);
            let name = parse_ascii_trimmed(&bytes[10..42]);
            let manufacturer = parse_ascii_trimmed(&bytes[42..58]);
            let rotation = LynxEffectiveOrientation::from_lnx_byte(bytes[58]);
            let audin_used = (bytes[59] & 0x01) != 0;
            let (eeprom_type, eeprom_8bit) = LynxEepromType::from_lnx_byte(bytes[60]);

            let payload = &bytes[LNX_HEADER_BYTES..];
            let effective_p0 = if page_size_bank0 == 0 && !payload.is_empty() {
                payload.len().div_ceil(256).clamp(256, 2048) as u16
            } else {
                page_size_bank0
            };

            let bank0_blocks = if audin_used { 512usize } else { 256usize };
            let bank0_expected = usize::from(effective_p0).saturating_mul(bank0_blocks);
            let (bank0, bank1) = if page_size_bank1 > 0 && payload.len() > bank0_expected {
                (
                    payload[..bank0_expected].to_vec(),
                    payload[bank0_expected..].to_vec(),
                )
            } else if page_size_bank1 > 0 {
                // If bank0 was non-AUDIN 256 blocks followed by bank1:
                let b0_256 = usize::from(effective_p0).saturating_mul(256);
                if payload.len() > b0_256 {
                    (payload[..b0_256].to_vec(), payload[b0_256..].to_vec())
                } else {
                    (payload.to_vec(), Vec::new())
                }
            } else {
                (payload.to_vec(), Vec::new())
            };

            let header = LynxCartHeader {
                format: LynxMediaFormat::Lnx,
                page_size_bank0: effective_p0,
                page_size_bank1,
                version,
                name,
                manufacturer,
                rotation,
                audin_used,
                eeprom_type,
                eeprom_8bit,
                bll_load_addr: 0,
            };

            return Ok(Self {
                header,
                raw_bytes: bytes.to_vec(),
                bank0,
                bank1,
                fingerprint,
                shifter: 0,
                counter: 0,
                last_strobe: false,
                cart_addr_data: false,
                audin_bank_bit: false,
                eeprom: LynxEeprom::new(eeprom_type, eeprom_8bit),
                eeprom_storage: None,
                bank1_overlay: BTreeMap::new(),
                rom_cheats: Vec::new(),
            });
        }

        // 2. BLL `.o` homebrew executable (`0x80 0x08` + BE load_addr + BE len + `"BS93"`).
        if bytes.len() >= 10 && bytes[6..10] == BLL_SIGNATURE {
            if bytes[0] == 0x80 && bytes[1] == 0x09 {
                return Err(CoreError::InvalidMedia(String::from(
                    "compressed Atari Lynx BLL (0x80 0x09) executables are not supported",
                )));
            }
            if bytes[0..2] == BLL_MAGIC_PREFIX {
                let load_addr = u16::from_be_bytes([bytes[2], bytes[3]]);
                let total_len = u16::from_be_bytes([bytes[4], bytes[5]]);
                let payload_len = usize::from(total_len.saturating_sub(10))
                    .min(bytes.len().saturating_sub(10));
                let header = LynxCartHeader {
                    format: LynxMediaFormat::BllExecutable,
                    page_size_bank0: 0,
                    page_size_bank1: 0,
                    version: 1,
                    name: String::from("Lynx BLL Homebrew"),
                    manufacturer: String::from("Homebrew"),
                    rotation: LynxEffectiveOrientation::Normal,
                    audin_used: false,
                    eeprom_type: LynxEepromType::None,
                    eeprom_8bit: false,
                    bll_load_addr: load_addr,
                };
                return Ok(Self {
                    header,
                    raw_bytes: bytes.to_vec(),
                    bank0: bytes[10..10 + payload_len].to_vec(),
                    bank1: Vec::new(),
                    fingerprint,
                    shifter: 0,
                    counter: 0,
                    last_strobe: false,
                    cart_addr_data: false,
                    audin_bank_bit: false,
                    eeprom: LynxEeprom::default(),
                    eeprom_storage: None,
                    bank1_overlay: BTreeMap::new(),
                    rom_cheats: Vec::new(),
                });
            }
        }

        // 3. Raw `.lyx` ROM dump (headerless power-of-2 or arbitrary bank0 ROM).
        let page_size_bank0 = match bytes.len() {
            0..=65_536 => 256,
            65_537..=131_072 => 512,
            131_073..=262_144 => 1024,
            _ => 2048,
        };
        let audin_used = bytes.len() > usize::from(page_size_bank0) * 256;
        let header = LynxCartHeader {
            format: LynxMediaFormat::LyxRaw,
            page_size_bank0,
            page_size_bank1: 0,
            version: 1,
            name: String::from("Lynx Raw ROM"),
            manufacturer: String::new(),
            rotation: LynxEffectiveOrientation::Normal,
            audin_used,
            eeprom_type: LynxEepromType::None,
            eeprom_8bit: false,
            bll_load_addr: 0,
        };
        Ok(Self {
            header,
            raw_bytes: bytes.to_vec(),
            bank0: bytes.to_vec(),
            bank1: Vec::new(),
            fingerprint,
            shifter: 0,
            counter: 0,
            last_strobe: false,
            cart_addr_data: false,
            audin_bank_bit: false,
            eeprom: LynxEeprom::default(),
            eeprom_storage: None,
            bank1_overlay: BTreeMap::new(),
            rom_cheats: Vec::new(),
        })
    }

    /// Resets transient cartridge address shifter / counter and EEPROM interface state
    /// (preserving EEPROM memory contents and attached storage).
    pub fn reset_interface(&mut self) {
        self.shifter = 0;
        self.counter = 0;
        self.last_strobe = false;
        self.cart_addr_data = false;
        self.audin_bank_bit = false;
        self.eeprom.reset_interface();
    }

    /// Updates the cartridge address data bit (`IODAT` bit 1) and optional `AUDIN` bank bit
    /// (`IODAT` bit 4 when `IODIR` bit 4 = output), plus drives EEPROM `DI`.
    ///
    /// When `IODIR` configures bit 1 or bit 4 as input (`0`), the undriven Lynx GPIO pin floats
    /// high (`true` pull-up) rather than retaining stale previous output levels.
    pub fn update_gpio(&mut self, iodir: u8, iodat: u8) {
        self.cart_addr_data = if (iodir & 0x02) != 0 {
            (iodat & 0x02) != 0
        } else {
            true
        };
        let audin = if (iodir & 0x10) != 0 {
            (iodat & 0x10) != 0
        } else {
            true
        };
        self.audin_bank_bit = audin;
        self.eeprom.set_data_in(audin);
    }

    /// Clocks the cartridge address shifter on `SYSCTL1` (`$FD87`) bit 0 (`CartAddrStrobe`).
    ///
    /// - Rising edge (`0 -> 1`): shifts `cart_addr_data` into `shifter` bit 0 and resets `counter`.
    /// - While strobe is `1`: `counter` is held at `0`.
    pub fn write_addr_strobe(&mut self, strobe: bool) {
        if strobe && !self.last_strobe {
            self.shifter = (self.shifter << 1) | u8::from(self.cart_addr_data);
            self.counter = 0;
            self.eeprom.process_counter(self.counter);
        } else if strobe {
            self.counter = 0;
            self.eeprom.process_counter(self.counter);
        }
        self.last_strobe = strobe;
    }

    /// Computes linear byte offset into Bank 0 for the current `(shifter, counter, audin_bank_bit)`.
    #[inline]
    fn current_bank0_offset(&self) -> usize {
        let page = usize::from(self.header.page_size_bank0.max(256));
        let mask = usize::from(compute_page_mask(page as u16));
        let use_audin_hi =
            self.header.audin_used && self.audin_bank_bit && self.bank0.len() > page * 256;
        let block = usize::from(self.shifter) | if use_audin_hi { 256 } else { 0 };
        block * page + (usize::from(self.counter) & mask)
    }

    /// Computes linear byte offset into Bank 1 for the current `(shifter, counter, audin_bank_bit)`.
    #[inline]
    fn current_bank1_offset(&self) -> usize {
        let page = usize::from(self.header.page_size_bank1.max(256));
        let mask = usize::from(compute_page_mask(page as u16));
        let use_audin_hi =
            self.header.audin_used && self.audin_bank_bit && self.bank1.len() > page * 256;
        let block = usize::from(self.shifter) | if use_audin_hi { 256 } else { 0 };
        block * page + (usize::from(self.counter) & mask)
    }

    #[inline]
    fn apply_rom_cheats(&self, linear_addr: usize, mut val: u8) -> u8 {
        if self.rom_cheats.is_empty() {
            return val;
        }
        let addr_u32 = linear_addr as u32;
        for patch in &self.rom_cheats {
            if patch.addr == addr_u32 {
                if let Some(cmp) = patch.compare {
                    if val == cmp {
                        val = patch.value;
                    }
                } else {
                    val = patch.value;
                }
            }
        }
        val
    }

    /// Side-effect-free peek of current Bank 0 byte (`$FCB2`).
    pub fn peek_bank0(&self) -> u8 {
        if self.bank0.is_empty() {
            return 0xFF;
        }
        let off = self.current_bank0_offset();
        let raw = self.bank0.get(off).copied().unwrap_or(0xFF);
        self.apply_rom_cheats(off, raw)
    }

    /// Side-effect-free peek of current Bank 1 byte (`$FCB3`).
    pub fn peek_bank1(&self) -> u8 {
        if self.bank1.is_empty() {
            return 0xFF;
        }
        let off = self.current_bank1_offset();
        let raw = if !self.bank1_overlay.is_empty() {
            self.bank1_overlay
                .get(&(off as u32))
                .copied()
                .unwrap_or_else(|| self.bank1.get(off).copied().unwrap_or(0xFF))
        } else {
            self.bank1.get(off).copied().unwrap_or(0xFF)
        };
        let linear = self.bank0.len().saturating_add(off);
        self.apply_rom_cheats(linear, raw)
    }

    #[inline]
    fn advance_counter(&mut self) {
        if !self.last_strobe {
            self.counter = (self.counter.wrapping_add(1)) & 0x07FF;
            self.eeprom.process_counter(self.counter);
        }
    }

    /// Reads Suzy `RCART0` (`$FCB2`), returning the current Bank 0 byte and clocking `counter`.
    pub fn read_bank0(&mut self) -> u8 {
        let val = self.peek_bank0();
        self.advance_counter();
        val
    }

    /// Reads Suzy `RCART1` (`$FCB3`), returning the current Bank 1 byte and clocking `counter`.
    pub fn read_bank1(&mut self) -> u8 {
        let val = self.peek_bank1();
        self.advance_counter();
        val
    }

    /// Writes Suzy `RCART0` (`$FCB2`): clocks counter (ROM bank 0 is read-only).
    pub fn write_bank0(&mut self, _val: u8) {
        self.advance_counter();
    }

    /// Writes Suzy `RCART1` (`$FCB3`): records writable Bank 1 mutations in `bank1_overlay`
    /// (preserving immutable ROM bytes for deterministic SaveState/Rewind) and clocks counter.
    pub fn write_bank1(&mut self, val: u8) {
        if !self.bank1.is_empty() {
            let off = self.current_bank1_offset();
            if let Some(&orig) = self.bank1.get(off) {
                if orig == val {
                    self.bank1_overlay.remove(&(off as u32));
                } else {
                    self.bank1_overlay.insert(off as u32, val);
                }
            }
        }
        self.advance_counter();
    }

    /// Synchronizes active CoW ROM compare-and-replace cheat entries.
    pub fn sync_rom_cheats(&mut self, entries: &[CheatEntry]) {
        self.rom_cheats.clear();
        for entry in entries {
            if !entry.enabled {
                continue;
            }
            if let CheatKind::RomCompareReplace {
                addr,
                value,
                compare,
            } = entry.kind
            {
                self.rom_cheats.push(LynxRomCheat {
                    addr,
                    value,
                    compare,
                });
            }
        }
    }

    /// Clean-Room HLE Boot loader: loads `.o` / `.lnx` / `.lyx` executable payload directly into
    /// 64 KiB Main RAM with zero proprietary Boot ROM bytes or cryptographic decryption keys.
    pub fn hle_boot_into_ram(&self, ram: &mut [u8; LYNX_RAM_BYTES]) -> HleBootResult {
        // Case 1: Standalone `.o` / BLL executable.
        if self.header.format == LynxMediaFormat::BllExecutable {
            let load_addr = self.header.bll_load_addr;
            let n = copy_into_ram_wrapped(ram, load_addr, &self.bank0);
            return HleBootResult {
                entry_pc: load_addr,
                load_addr,
                loaded_bytes: n,
            };
        }

        // Case 2: Clean-room `"WMLX"` HLE payload header at start of Bank 0 (used by synthetic
        // `.lnx` smoke & unit test cartridges).
        if self.bank0.len() >= 10 && self.bank0[0..4] == WMLX_HLE_MAGIC {
            let load_addr = u16::from_le_bytes([self.bank0[4], self.bank0[5]]);
            let entry_pc = u16::from_le_bytes([self.bank0[6], self.bank0[7]]);
            let payload_len = usize::from(u16::from_le_bytes([self.bank0[8], self.bank0[9]]));
            let avail = self.bank0.len().saturating_sub(10).min(payload_len);
            let n = copy_into_ram_wrapped(ram, load_addr, &self.bank0[10..10 + avail]);
            return HleBootResult {
                entry_pc,
                load_addr,
                loaded_bytes: n,
            };
        }

        // Case 3: Unencrypted BLL `.o` payload embedded at Bank 0 offset 0.
        if self.bank0.len() >= 10
            && self.bank0[0..2] == BLL_MAGIC_PREFIX
            && self.bank0[6..10] == BLL_SIGNATURE
        {
            let load_addr = u16::from_be_bytes([self.bank0[2], self.bank0[3]]);
            let total_len = u16::from_be_bytes([self.bank0[4], self.bank0[5]]);
            let payload_len = usize::from(total_len.saturating_sub(10))
                .min(self.bank0.len().saturating_sub(10));
            let n = copy_into_ram_wrapped(ram, load_addr, &self.bank0[10..10 + payload_len]);
            return HleBootResult {
                entry_pc: load_addr,
                load_addr,
                loaded_bytes: n,
            };
        }

        // Case 4: Standard unencrypted Lynx 8-byte file directory entry (e.g. `cc65` Zlib `lynx`
        // target at offsets `0x0034` / `0x019A` / `0x0200`: `[block: u8, off: u16 LE, flag: 0x88,
        // dest: u16 LE, len: u16 LE]`).
        let page = usize::from(self.header.page_size_bank0.max(256));
        for &dir_off in &[0x0034usize, 0x019A, 0x0200] {
            if dir_off + 8 <= self.bank0.len() {
                let block = usize::from(self.bank0[dir_off]);
                let off_in_block =
                    usize::from(u16::from_le_bytes([self.bank0[dir_off + 1], self.bank0[dir_off + 2]]));
                let exec_flag = self.bank0[dir_off + 3];
                let dest_addr =
                    u16::from_le_bytes([self.bank0[dir_off + 4], self.bank0[dir_off + 5]]);
                let file_len =
                    usize::from(u16::from_le_bytes([self.bank0[dir_off + 6], self.bank0[dir_off + 7]]));
                let src_start = block.saturating_mul(page).saturating_add(off_in_block);
                if exec_flag == 0x88
                    && dest_addr >= 0x0200
                    && file_len > 0
                    && src_start.saturating_add(file_len) <= self.bank0.len()
                {
                    let n = copy_into_ram_wrapped(
                        ram,
                        dest_addr,
                        &self.bank0[src_start..src_start + file_len],
                    );
                    return HleBootResult {
                        entry_pc: dest_addr,
                        load_addr: dest_addr,
                        loaded_bytes: n,
                    };
                }
            }
        }

        // Fallback: load initial Bank 0 slice at `$0200` for deterministic safe execution.
        let max_load = self.bank0.len().min(0xFA00);
        let n = copy_into_ram_wrapped(ram, 0x0200, &self.bank0[..max_load]);
        HleBootResult {
            entry_pc: 0x0200,
            load_addr: 0x0200,
            loaded_bytes: n,
        }
    }

    /// Mounts writable persistent storage for Slot 1 (`EEPROM`) and loads existing contents.
    pub fn mount_eeprom_storage(&mut self, mut storage: Box<dyn BlockStorage>) -> Result<(), CoreError> {
        let existing = storage.read_all()?;
        if !existing.is_empty() {
            if !self.eeprom.is_present() {
                // Infer EEPROM chip from mounted save file size if cart header omitted it.
                let chip = match existing.len() {
                    1..=128 => LynxEepromType::E93C46,
                    129..=256 => LynxEepromType::E93C56,
                    257..=512 => LynxEepromType::E93C66,
                    513..=1024 => LynxEepromType::E93C76,
                    _ => LynxEepromType::E93C86,
                };
                self.eeprom = LynxEeprom::new(chip, false);
            }
            self.eeprom.load_raw_bytes(&existing);
        }
        self.eeprom_storage = Some(storage);
        Ok(())
    }

    /// Flushes dirty `93Cxx` EEPROM bytes back to Slot 1 storage (writing the complete EEPROM
    /// image unconditionally so growable host saves never truncate `93C66`/`93C86`), and clears
    /// the dirty flag unconditionally so WASM without host `BlockStorage` never loops.
    pub fn flush_eeprom_storage(&mut self) -> Result<(), CoreError> {
        if !self.eeprom.dirty {
            return Ok(());
        }
        if !self.eeprom.data.is_empty() {
            if let Some(storage) = self.eeprom_storage.as_mut() {
                if storage.is_writable() {
                    storage.write_at(0, &self.eeprom.data[..])?;
                    storage.flush()?;
                }
            }
        }
        self.eeprom.dirty = false;
        Ok(())
    }

    /// Exports raw persistent EEPROM bytes for Slot 1.
    pub fn export_eeprom_bytes(&self) -> Vec<u8> {
        self.eeprom.data.clone()
    }

    /// Loads raw persistent EEPROM bytes directly (without replacing Slot 1 storage handle).
    pub fn load_eeprom_bytes(&mut self, bytes: &[u8]) {
        self.eeprom.load_raw_bytes(bytes);
    }

    #[inline]
    pub fn is_persistent_dirty(&self) -> bool {
        self.eeprom.dirty
    }

    pub fn save_state(&self) -> LynxCartState {
        LynxCartState {
            shifter: self.shifter,
            counter: self.counter,
            last_strobe: self.last_strobe,
            cart_addr_data: self.cart_addr_data,
            audin_bank_bit: self.audin_bank_bit,
            eeprom: self.eeprom.save_state(),
            bank1_overlay: self.bank1_overlay.iter().map(|(&k, &v)| (k, v)).collect(),
        }
    }

    pub fn load_state(&mut self, st: &LynxCartState) {
        self.shifter = st.shifter;
        self.counter = st.counter;
        self.last_strobe = st.last_strobe;
        self.cart_addr_data = st.cart_addr_data;
        self.audin_bank_bit = st.audin_bank_bit;
        self.eeprom.load_state(&st.eeprom);
        self.bank1_overlay.clear();
        for &(k, v) in &st.bank1_overlay {
            self.bank1_overlay.insert(k, v);
        }
    }
}

fn copy_into_ram_wrapped(ram: &mut [u8; LYNX_RAM_BYTES], start: u16, src: &[u8]) -> usize {
    let max_n = src.len().min(LYNX_RAM_BYTES);
    for (i, &b) in src.iter().take(max_n).enumerate() {
        let addr = usize::from(start.wrapping_add(i as u16));
        ram[addr] = b;
    }
    max_n
}

/// Helper building a clean-room `.lnx` 64-byte header + Bank 0 + optional Bank 1 image.
#[allow(clippy::too_many_arguments)]
pub fn build_lnx_image(
    name: &str,
    manufacturer: &str,
    page_size_bank0: u16,
    page_size_bank1: u16,
    rotation: LynxEffectiveOrientation,
    audin_used: bool,
    eeprom_type: LynxEepromType,
    eeprom_8bit: bool,
    bank0_payload: &[u8],
    bank1_payload: &[u8],
) -> Vec<u8> {
    let mut header = [0u8; LNX_HEADER_BYTES];
    header[0..4].copy_from_slice(&LNX_MAGIC);
    header[4..6].copy_from_slice(&page_size_bank0.to_le_bytes());
    header[6..8].copy_from_slice(&page_size_bank1.to_le_bytes());
    header[8..10].copy_from_slice(&1u16.to_le_bytes());

    let name_bytes = name.as_bytes();
    let nlen = name_bytes.len().min(31);
    header[10..10 + nlen].copy_from_slice(&name_bytes[..nlen]);

    let mfr_bytes = manufacturer.as_bytes();
    let mlen = mfr_bytes.len().min(15);
    header[42..42 + mlen].copy_from_slice(&mfr_bytes[..mlen]);

    header[58] = rotation as u8;
    header[59] = u8::from(audin_used);
    header[60] = (eeprom_type as u8) | if eeprom_8bit { 0x40 } else { 0x00 };

    let b0_blocks = if audin_used { 512usize } else { 256usize };
    let b0_size = usize::from(page_size_bank0).saturating_mul(b0_blocks);
    let b1_size = if page_size_bank1 > 0 {
        usize::from(page_size_bank1).saturating_mul(256)
    } else {
        0
    };

    let mut out = Vec::with_capacity(LNX_HEADER_BYTES + b0_size + b1_size);
    out.extend_from_slice(&header);

    let b0_copy = bank0_payload.len().min(b0_size);
    out.extend_from_slice(&bank0_payload[..b0_copy]);
    if b0_copy < b0_size {
        out.resize(LNX_HEADER_BYTES + b0_size, 0xFF);
    }

    if b1_size > 0 {
        let b1_copy = bank1_payload.len().min(b1_size);
        out.extend_from_slice(&bank1_payload[..b1_copy]);
        if b1_copy < b1_size {
            out.resize(LNX_HEADER_BYTES + b0_size + b1_size, 0xFF);
        }
    }
    out
}

/// Helper building a clean-room BLL `.o` homebrew executable image.
pub fn build_bll_executable(load_addr: u16, payload: &[u8]) -> Vec<u8> {
    let total_len = (10 + payload.len()) as u16;
    let mut out = Vec::with_capacity(10 + payload.len());
    out.extend_from_slice(&BLL_MAGIC_PREFIX);
    out.extend_from_slice(&load_addr.to_be_bytes());
    out.extend_from_slice(&total_len.to_be_bytes());
    out.extend_from_slice(&BLL_SIGNATURE);
    out.extend_from_slice(payload);
    out
}
