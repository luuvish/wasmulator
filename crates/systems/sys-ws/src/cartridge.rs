// SPDX-License-Identifier: MIT
//! Bandai WonderSwan / WonderSwan Color Cartridge loader, header parser, **Bandai 2001**
//! (`$C0..$C3`) & **Bandai 2003** (`$CE/$CF/$D0..$D5`, up to `64 MiB` ROM) mappers, banked
//! Cart SRAM, External Serial EEPROM (`$C4..$C8`), Seiko S-3511A RTC (`$CA/$CB`), Copy-on-Write
//! ROM cheat overlay, and growable Slot 1 persistent save storage.

use alloc::boxed::Box;
use alloc::format;
use alloc::vec;
use alloc::vec::Vec;
use serde::{Deserialize, Serialize};
use wasmulator_core_api::{BlockStorage, CheatEntry, CheatKind, CoreError, StorageError};
use wasmulator_runtime::sha256;

use crate::eeprom::{
    SeikoS3511aRtc, WsEepromController, WsEepromSaveState, WsRtcSaveState, WS_RTC_TAIL_BYTES,
    WS_RTC_TAIL_MAGIC,
};

/// Maximum supported Bandai 2003 cartridge ROM size (`64 MiB`).
pub const WS_MAX_ROM_BYTES: usize = 64 * 1024 * 1024;
/// Minimum valid WonderSwan cartridge byte length (`16` bytes for footer).
pub const WS_MIN_ROM_BYTES: usize = 16;

/// Parsed 16-byte Bandai WonderSwan cartridge footer (`len - 16 .. len`).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct WsCartHeader {
    pub publisher_id: u8,
    pub color_supported: bool,
    pub game_id: u8,
    pub revision: u8,
    pub rom_size_code: u8,
    pub save_type: u8,
    pub sram_bytes: usize,
    pub eeprom_bytes: usize,
    pub is_vertical: bool,
    pub is_16bit_bus: bool,
    pub is_1cycle_rom: bool,
    pub has_rtc: bool,
    pub header_checksum: u16,
    pub computed_checksum: u16,
}

impl WsCartHeader {
    /// Parses the 16-byte WonderSwan footer at the tail of `rom`.
    pub fn parse(rom: &[u8]) -> Self {
        if rom.len() < WS_MIN_ROM_BYTES {
            return Self::default();
        }
        let footer = &rom[rom.len() - 10..];
        let publisher_id = footer[0];
        let color_supported = (footer[1] & 0x01) != 0;
        let game_id = footer[2];
        let revision = footer[3];
        let rom_size_code = footer[4];
        let save_type = footer[5];
        let flags = footer[6];
        let rtc_flag = footer[7];
        let header_checksum = u16::from_le_bytes([footer[8], footer[9]]);

        let mut sum: u16 = 0;
        for &b in &rom[..rom.len() - 2] {
            sum = sum.wrapping_add(u16::from(b));
        }

        let (sram_bytes, eeprom_bytes) = match save_type {
            0x01 => (8 * 1024, 0),
            0x02 => (32 * 1024, 0),
            0x03 => (128 * 1024, 0),
            0x04 => (256 * 1024, 0),
            0x05 => (512 * 1024, 0),
            0x10 => (0, 128),
            0x20 => (0, 2048),
            0x50 => (0, 1024),
            _ => (0, 0),
        };

        Self {
            publisher_id,
            color_supported,
            game_id,
            revision,
            rom_size_code,
            save_type,
            sram_bytes,
            eeprom_bytes,
            is_vertical: (flags & 0x01) != 0,
            is_16bit_bus: (flags & 0x04) != 0,
            is_1cycle_rom: (flags & 0x08) != 0,
            has_rtc: (rtc_flag & 0x01) != 0,
            header_checksum,
            computed_checksum: sum,
        }
    }

    /// Returns hardware bus width / speed bits for SoC `$A0` (`bits 3..2`: bit 2 = 16-bit ROM bus, bit 3 = 1-cycle ROM).
    #[inline]
    pub const fn hw_bus_flags(self) -> u8 {
        (if self.is_16bit_bus { 0x04 } else { 0x00 })
            | (if self.is_1cycle_rom { 0x08 } else { 0x00 })
    }
}

/// Active Bandai cartridge mapper silicon family.
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum WsMapperKind {
    #[default]
    Bandai2001 = 0,
    Bandai2003 = 1,
}

/// Compact guest-only SaveState snapshot of [`WsCartridge`] (**ZERO ROM bytes!**).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct WsCartSaveState {
    pub mapper: WsMapperKind,
    pub rom_bank_linear: u8,
    pub sram_bank: u16,
    pub rom_bank0: u16,
    pub rom_bank1: u16,
    pub flash_ctrl: u8,
    pub sram: Vec<u8>,
    pub sram_dirty: bool,
    pub eeprom: Option<WsEepromSaveState>,
    pub rtc: WsRtcSaveState,
}

/// Bandai WonderSwan / Color Cartridge with Bandai 2001 & 2003 mappers, banked SRAM, External
/// `93LCx6` EEPROM, Seiko S-3511A RTC, CoW ROM cheat patches, and Slot 1 persistent storage.
pub struct WsCartridge {
    /// Original raw ROM bytes (for `export_media` & deterministic SHA-256 fingerprint).
    pub raw_rom: Vec<u8>,
    /// Power-of-two masked ROM image (front-aligned to high end when original length isn't a power of 2).
    rom_pow2: Vec<u8>,
    rom_mask: usize,
    rom_front_pad: usize,
    /// Active Copy-on-Write ROM cheat patches (`(rom_pow2_offset, patched_byte)`).
    rom_patches: Vec<(usize, u8)>,
    pub fingerprint: [u8; 32],
    pub header: WsCartHeader,
    pub mapper: WsMapperKind,

    // Bandai 2001 ($C0..$C3) & Bandai 2003 ($CE/$CF/$D0..$D5) bank registers
    pub rom_bank_linear: u8,
    pub sram_bank: u16,
    pub rom_bank0: u16,
    pub rom_bank1: u16,
    pub flash_ctrl: u8,

    // Persistent cartridge devices
    pub sram: Vec<u8>,
    pub sram_dirty: bool,
    pub eeprom: Option<WsEepromController>,
    pub rtc: SeikoS3511aRtc,
    pub storage: Option<Box<dyn BlockStorage>>,
}

impl WsCartridge {
    /// Constructs a [`WsCartridge`] from raw `.ws`/`.wsc` bytes.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, CoreError> {
        if bytes.len() < WS_MIN_ROM_BYTES {
            return Err(CoreError::InvalidMedia(format!(
                "WonderSwan ROM too small ({} B, minimum {WS_MIN_ROM_BYTES} B)",
                bytes.len()
            )));
        }
        if bytes.len() > WS_MAX_ROM_BYTES {
            return Err(CoreError::InvalidMedia(format!(
                "WonderSwan ROM exceeds 64 MiB Bandai 2003 limit ({} B)",
                bytes.len()
            )));
        }

        let header = WsCartHeader::parse(bytes);
        let fingerprint = sha256(bytes);
        let raw_rom = bytes.to_vec();

        // Align ROM tail to end of a power-of-two window so `$FFFF0` with `bank_linear=0xFF`
        // ALWAYS lands on `rom.len() - 16` (cartridge reset vector).
        let pow2_len = bytes.len().next_power_of_two().max(64 * 1024);
        let rom_front_pad = pow2_len - bytes.len();
        let mut rom_pow2 = vec![0xFFu8; pow2_len];
        rom_pow2[rom_front_pad..].copy_from_slice(bytes);
        let rom_mask = pow2_len - 1;

        // Auto-select Bandai 2003 for >16 MiB ROMs or large SRAM, while always accepting 2003
        // extended registers `$CF`/`$D0..$D5` seamlessly when accessed by guest software.
        let mapper = if bytes.len() > 16 * 1024 * 1024 || header.sram_bytes > 64 * 1024 {
            WsMapperKind::Bandai2003
        } else {
            WsMapperKind::Bandai2001
        };

        let sram = if header.sram_bytes > 0 {
            vec![0u8; header.sram_bytes]
        } else {
            Vec::new()
        };
        let eeprom = if header.eeprom_bytes > 0 {
            Some(WsEepromController::new(header.eeprom_bytes, false))
        } else {
            None
        };
        let rtc = SeikoS3511aRtc::new(header.has_rtc);

        let (rom_bank_linear, bank16_init) = match mapper {
            WsMapperKind::Bandai2001 => (0x0F, 0x00FF),
            WsMapperKind::Bandai2003 => (0x3F, 0x03FF),
        };

        Ok(Self {
            raw_rom,
            rom_pow2,
            rom_mask,
            rom_front_pad,
            rom_patches: Vec::new(),
            fingerprint,
            header,
            mapper,
            rom_bank_linear,
            sram_bank: bank16_init,
            rom_bank0: bank16_init,
            rom_bank1: bank16_init,
            flash_ctrl: 0,
            sram,
            sram_dirty: false,
            eeprom,
            rtc,
            storage: None,
        })
    }

    /// Resets volatile mapper bank registers & serial interfaces while keeping persistent saves.
    pub fn reset(&mut self) {
        let (lin_init, bank16_init) = match self.mapper {
            WsMapperKind::Bandai2001 => (0x0F, 0x00FF),
            WsMapperKind::Bandai2003 => (0x3F, 0x03FF),
        };
        self.rom_bank_linear = lin_init;
        self.sram_bank = bank16_init;
        self.rom_bank0 = bank16_init;
        self.rom_bank1 = bank16_init;
        self.flash_ctrl = 0;
        if let Some(eep) = self.eeprom.as_mut() {
            eep.reset_interface();
        }
        self.rtc.reset_interface();
    }

    /// Reads a ROM byte at resolved power-of-two offset `idx`, applying any active CoW ROM cheat.
    #[inline(always)]
    fn read_rom_at(&self, idx: usize) -> u8 {
        let masked = idx & self.rom_mask;
        if !self.rom_patches.is_empty() {
            if let Ok(pos) = self.rom_patches.binary_search_by_key(&masked, |&(a, _)| a) {
                return self.rom_patches[pos].1;
            }
        }
        self.rom_pow2[masked]
    }

    /// Reads a byte from ROM Bank 0 (`$20000..$2FFFF`).
    #[inline(always)]
    pub fn read_rom_bank0(&self, offset16: u16) -> u8 {
        let addr = (usize::from(self.rom_bank0) << 16) | usize::from(offset16);
        self.read_rom_at(addr)
    }

    /// Reads a byte from ROM Bank 1 (`$30000..$3FFFF`).
    #[inline(always)]
    pub fn read_rom_bank1(&self, offset16: u16) -> u8 {
        let addr = (usize::from(self.rom_bank1) << 16) | usize::from(offset16);
        self.read_rom_at(addr)
    }

    /// Reads a byte from Linear ROM Bank (`$40000..$FFFFF`).
    #[inline(always)]
    pub fn read_rom_linear(&self, addr20: u32) -> u8 {
        let addr = (usize::from(self.rom_bank_linear) << 20) | ((addr20 as usize) & 0x000F_FFFF);
        self.read_rom_at(addr)
    }

    /// Reads a byte from Cart SRAM (`$10000..$1FFFF`), or from ROM bank `sram_bank` when Bandai
    /// 2003 self-flash mode (`$CE bit 0 == 1`) is active.
    #[inline(always)]
    pub fn read_sram(&self, offset16: u16) -> u8 {
        if (self.flash_ctrl & 0x01) != 0 {
            let addr = (usize::from(self.sram_bank) << 16) | usize::from(offset16);
            return self.read_rom_at(addr);
        }
        if self.sram.is_empty() {
            return 0xFF;
        }
        let full = (usize::from(self.sram_bank) << 16) | usize::from(offset16);
        self.sram[full % self.sram.len()]
    }

    /// Writes a byte to Cart SRAM (`$10000..$1FFFF`) and marks persistent storage dirty.
    #[inline(always)]
    pub fn write_sram(&mut self, offset16: u16, val: u8) {
        if (self.flash_ctrl & 0x01) != 0 || self.sram.is_empty() {
            return;
        }
        let full = (usize::from(self.sram_bank) << 16) | usize::from(offset16);
        let idx = full % self.sram.len();
        if self.sram[idx] != val {
            self.sram[idx] = val;
            self.sram_dirty = true;
        }
    }

    /// Direct cheat/debugger read from Cart SRAM (`offset` in `0..sram.len()`).
    #[inline]
    pub fn read_sram_direct(&self, offset: usize) -> Option<u8> {
        self.sram.get(offset).copied()
    }

    /// Direct cheat/debugger write to Cart SRAM (`offset` in `0..sram.len()`).
    #[inline]
    pub fn write_sram_direct(&mut self, offset: usize, val: u8) {
        if let Some(slot) = self.sram.get_mut(offset) {
            if *slot != val {
                *slot = val;
                self.sram_dirty = true;
            }
        }
    }

    /// Refreshes active Copy-on-Write ROM compare-and-replace cheat patches.
    pub fn sync_rom_cheats(&mut self, entries: &[CheatEntry]) {
        self.rom_patches.clear();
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
                let raw_off = addr as usize;
                if raw_off >= self.raw_rom.len() {
                    continue;
                }
                let mapped = (self.rom_front_pad + raw_off) & self.rom_mask;
                let orig = self.rom_pow2[mapped];
                if compare.is_none_or(|c| c == orig) {
                    self.rom_patches.push((mapped, value));
                }
            }
        }
        self.rom_patches.sort_unstable_by_key(|&(a, _)| a);
        // Keep last patch if duplicate addresses exist
        self.rom_patches.dedup_by(|a, b| {
            if a.0 == b.0 {
                b.1 = a.1;
                true
            } else {
                false
            }
        });
    }

    // ---- Mapper, External EEPROM & RTC I/O Ports (`$C0..$D5`) ----

    pub fn io_read8(&mut self, port: u8) -> u8 {
        match port {
            0xC0 | 0xCF => self.rom_bank_linear,
            0xC1 | 0xD0 => self.sram_bank as u8,
            0xD1 => (self.sram_bank >> 8) as u8,
            0xC2 | 0xD2 => self.rom_bank0 as u8,
            0xD3 => (self.rom_bank0 >> 8) as u8,
            0xC3 | 0xD4 => self.rom_bank1 as u8,
            0xD5 => (self.rom_bank1 >> 8) as u8,
            0xCE => self.flash_ctrl,
            0xC4 => self
                .eeprom
                .as_ref()
                .map_or(0xFF, WsEepromController::read_data_lo),
            0xC5 => self
                .eeprom
                .as_ref()
                .map_or(0xFF, WsEepromController::read_data_hi),
            0xC6 => self
                .eeprom
                .as_ref()
                .map_or(0xFF, WsEepromController::read_cmd_lo),
            0xC7 => self
                .eeprom
                .as_ref()
                .map_or(0xFF, WsEepromController::read_cmd_hi),
            0xC8 => self
                .eeprom
                .as_ref()
                .map_or(0xFF, WsEepromController::read_status),
            0xC9 => 0x00,
            0xCA => self.rtc.read_ctrl(),
            0xCB => self.rtc.read_data(),
            _ => 0xFF,
        }
    }

    pub fn io_write8(&mut self, port: u8, val: u8) {
        match port {
            0xC0 => {
                let mask = if self.mapper == WsMapperKind::Bandai2003 {
                    0x3F
                } else {
                    0x0F
                };
                self.rom_bank_linear = val & mask;
            }
            0xCF => {
                self.mapper = WsMapperKind::Bandai2003;
                self.rom_bank_linear = val & 0x3F;
            }
            0xC1 => {
                if self.mapper == WsMapperKind::Bandai2003 {
                    self.sram_bank = (self.sram_bank & 0x0300) | u16::from(val);
                } else {
                    self.sram_bank = u16::from(val);
                }
            }
            0xD0 => {
                self.mapper = WsMapperKind::Bandai2003;
                self.sram_bank = (self.sram_bank & 0x0300) | u16::from(val);
            }
            0xD1 => {
                self.mapper = WsMapperKind::Bandai2003;
                self.sram_bank = (self.sram_bank & 0x00FF) | (u16::from(val & 0x03) << 8);
            }
            0xC2 => {
                if self.mapper == WsMapperKind::Bandai2003 {
                    self.rom_bank0 = (self.rom_bank0 & 0x0300) | u16::from(val);
                } else {
                    self.rom_bank0 = u16::from(val);
                }
            }
            0xD2 => {
                self.mapper = WsMapperKind::Bandai2003;
                self.rom_bank0 = (self.rom_bank0 & 0x0300) | u16::from(val);
            }
            0xD3 => {
                self.mapper = WsMapperKind::Bandai2003;
                self.rom_bank0 = (self.rom_bank0 & 0x00FF) | (u16::from(val & 0x03) << 8);
            }
            0xC3 => {
                if self.mapper == WsMapperKind::Bandai2003 {
                    self.rom_bank1 = (self.rom_bank1 & 0x0300) | u16::from(val);
                } else {
                    self.rom_bank1 = u16::from(val);
                }
            }
            0xD4 => {
                self.mapper = WsMapperKind::Bandai2003;
                self.rom_bank1 = (self.rom_bank1 & 0x0300) | u16::from(val);
            }
            0xD5 => {
                self.mapper = WsMapperKind::Bandai2003;
                self.rom_bank1 = (self.rom_bank1 & 0x00FF) | (u16::from(val & 0x03) << 8);
            }
            0xCE => {
                self.mapper = WsMapperKind::Bandai2003;
                self.flash_ctrl = val;
            }
            0xC4 => {
                if let Some(eep) = self.eeprom.as_mut() {
                    eep.write_data_lo(val);
                }
            }
            0xC5 => {
                if let Some(eep) = self.eeprom.as_mut() {
                    eep.write_data_hi(val);
                }
            }
            0xC6 => {
                if let Some(eep) = self.eeprom.as_mut() {
                    eep.write_cmd_lo(val);
                }
            }
            0xC7 => {
                if let Some(eep) = self.eeprom.as_mut() {
                    eep.write_cmd_hi(val);
                }
            }
            0xC8 => {
                if let Some(eep) = self.eeprom.as_mut() {
                    eep.write_ctrl(val);
                }
            }
            0xC9 => {}
            0xCA => self.rtc.write_ctrl(val),
            0xCB => self.rtc.write_data(val),
            _ => {}
        }
    }

    // ---- Persistent Storage (Slot 1: SRAM / External EEPROM / RTC) ----

    /// Returns `true` if any battery-backed cartridge save device has unflushed writes.
    #[inline]
    pub fn is_persistent_dirty(&self) -> bool {
        self.sram_dirty
            || self.eeprom.as_ref().is_some_and(|e| e.dirty)
            || (self.rtc.present && self.rtc.dirty)
    }

    /// Clears dirty flags across all cartridge save devices.
    #[inline]
    pub fn clear_persistent_dirty(&mut self) {
        self.sram_dirty = false;
        if let Some(eep) = self.eeprom.as_mut() {
            eep.dirty = false;
        }
        self.rtc.dirty = false;
    }

    /// Exports persistent Slot 1 bytes:
    /// - Raw SRAM bytes (if cart has SRAM) OR raw External EEPROM bytes (if cart has EEPROM),
    /// - Followed by an optional 16-byte `WSRT` RTC tail when Seiko S-3511A RTC is present.
    pub fn export_persistent_bytes(&self) -> Vec<u8> {
        let base_len = if !self.sram.is_empty() {
            self.sram.len()
        } else if let Some(eep) = self.eeprom.as_ref() {
            eep.data.len()
        } else {
            0
        };
        let tail_len = if self.rtc.present {
            WS_RTC_TAIL_BYTES
        } else {
            0
        };
        let mut out = Vec::with_capacity(base_len + tail_len);
        if !self.sram.is_empty() {
            out.extend_from_slice(&self.sram);
        } else if let Some(eep) = self.eeprom.as_ref() {
            out.extend_from_slice(&eep.data);
        }
        if self.rtc.present {
            out.extend_from_slice(&self.rtc.export_tail_bytes());
        }
        out
    }

    /// Loads persisted Slot 1 bytes (SRAM / External EEPROM + optional 16-byte `WSRT` RTC tail).
    pub fn load_persistent_bytes(&mut self, bytes: &[u8]) {
        if bytes.is_empty() {
            return;
        }
        // Check for optional trailing 16-byte `WSRT` RTC footer first.
        let main_slice = if self.rtc.present
            && bytes.len() >= WS_RTC_TAIL_BYTES
            && bytes[bytes.len() - WS_RTC_TAIL_BYTES..bytes.len() - WS_RTC_TAIL_BYTES + 4]
                == WS_RTC_TAIL_MAGIC
        {
            let split = bytes.len() - WS_RTC_TAIL_BYTES;
            let _ = self.rtc.load_tail_bytes(&bytes[split..]);
            &bytes[..split]
        } else {
            bytes
        };

        if !self.sram.is_empty() {
            let n = main_slice.len().min(self.sram.len());
            self.sram[..n].copy_from_slice(&main_slice[..n]);
        } else if let Some(eep) = self.eeprom.as_mut() {
            eep.load_raw_bytes(main_slice);
        }
        self.clear_persistent_dirty();
    }

    /// Mounts a writable host [`BlockStorage`] for Slot 1 (`SRAM`/`EEPROM`/`RTC`) and loads data.
    pub fn mount_storage(&mut self, mut storage: Box<dyn BlockStorage>) -> Result<(), CoreError> {
        let existing = storage.read_all()?;
        if !existing.is_empty() {
            self.load_persistent_bytes(&existing);
        }
        self.storage = Some(storage);
        self.clear_persistent_dirty();
        Ok(())
    }

    /// Flushes dirty battery SRAM / External EEPROM / RTC writes back to mounted [`BlockStorage`].
    ///
    /// Writes the full `&bytes` payload first so `GrowableHostSaveStorage` expands automatically,
    /// falling back to the storage's current fixed length ONLY on [`StorageError::OutOfBounds`].
    pub fn flush_storage(&mut self) -> Result<(), CoreError> {
        if !self.is_persistent_dirty() {
            return Ok(());
        }
        let bytes = self.export_persistent_bytes();
        if let Some(storage) = self.storage.as_mut() {
            if storage.is_writable() && !bytes.is_empty() {
                match storage.write_at(0, &bytes) {
                    Ok(_) => {
                        storage.flush()?;
                    }
                    Err(StorageError::OutOfBounds { .. }) => {
                        let write_len = bytes.len().min(storage.len() as usize);
                        if write_len > 0 {
                            storage.write_at(0, &bytes[..write_len])?;
                            storage.flush()?;
                        }
                    }
                    Err(err) => return Err(CoreError::from(err)),
                }
            }
        }
        self.clear_persistent_dirty();
        Ok(())
    }

    pub fn save_state(&self) -> WsCartSaveState {
        WsCartSaveState {
            mapper: self.mapper,
            rom_bank_linear: self.rom_bank_linear,
            sram_bank: self.sram_bank,
            rom_bank0: self.rom_bank0,
            rom_bank1: self.rom_bank1,
            flash_ctrl: self.flash_ctrl,
            sram: self.sram.clone(),
            sram_dirty: self.sram_dirty,
            eeprom: self.eeprom.as_ref().map(WsEepromController::save_state),
            rtc: self.rtc.save_state(),
        }
    }

    pub fn load_state(&mut self, st: &WsCartSaveState) {
        self.mapper = st.mapper;
        self.rom_bank_linear = st.rom_bank_linear;
        self.sram_bank = st.sram_bank;
        self.rom_bank0 = st.rom_bank0;
        self.rom_bank1 = st.rom_bank1;
        self.flash_ctrl = st.flash_ctrl;
        if !self.sram.is_empty() {
            self.sram.fill(0);
            let n = st.sram.len().min(self.sram.len());
            self.sram[..n].copy_from_slice(&st.sram[..n]);
        }
        self.sram_dirty = st.sram_dirty;
        if let (Some(eep), Some(st_eep)) = (self.eeprom.as_mut(), st.eeprom.as_ref()) {
            eep.load_state(st_eep);
        }
        self.rtc.load_state(&st.rtc);
    }
}
