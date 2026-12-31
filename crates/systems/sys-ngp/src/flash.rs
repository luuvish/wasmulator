// SPDX-License-Identifier: MIT
//! SNK Neo Geo Pocket / Color cartridge ROM loader, clean-room Toshiba (`TC58FVB*`) & AMD
//! (`AM29F*`) JEDEC Flash command state machine over `CS0` (`$200000..$3FFFFF`) & `CS1`
//! (`$800000..$9FFFFF`), and compact sparse modified-sector persistence (`NGF1` + `.ngf` import).

use alloc::collections::BTreeMap;
use alloc::format;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;
use serde::{Deserialize, Serialize};
use wasmulator_core_api::{BlockStorage, CheatEntry, CheatKind, CoreError, StorageError};
use wasmulator_runtime::{crc32c, sha256};

use crate::profile::NGP_MAX_CHIP_BYTES;

/// Magic bytes for the compact sparse Flash persistence container (`"NGF1"`).
pub const NGF1_MAGIC: [u8; 4] = *b"NGF1";
/// Container format version for `NGF1`.
pub const NGF1_VERSION: u16 = 1;
/// Header length in bytes (`magic[4] + version[2] + flags[2] + count[4] + crc32c[4]`).
pub const NGF1_HEADER_LEN: usize = 16;

/// Toshiba Flash manufacturer ID (`TC58FVB*`).
pub const FLASH_MFR_TOSHIBA: u8 = 0x98;
/// AMD Flash manufacturer ID (`AM29F*`).
pub const FLASH_MFR_AMD: u8 = 0x01;
/// Samsung Flash manufacturer ID (`KM29*` / `K9F*`).
pub const FLASH_MFR_SAMSUNG: u8 = 0xEC;
/// Sharp Flash manufacturer ID (`LH28F*`).
pub const FLASH_MFR_SHARP: u8 = 0xB0;

/// Device ID for 4 Mbit (512 KiB) Flash chip.
pub const FLASH_DEV_4MBIT: u8 = 0xAB;
/// Device ID for 8 Mbit (1 MiB) Flash chip.
pub const FLASH_DEV_8MBIT: u8 = 0x2C;
/// Device ID for 16 Mbit (2 MiB) Flash chip.
pub const FLASH_DEV_16MBIT: u8 = 0x2F;

/// JEDEC Flash command FSM state for a single Flash chip (`CS0` or `CS1`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum FlashFsmState {
    #[default]
    ReadArray = 0,
    Unlock1 = 1,
    Unlock2 = 2,
    AutoSelect = 3,
    ByteProgram = 4,
    EraseSetup = 5,
    EraseUnlock1 = 6,
    EraseUnlock2 = 7,
    ProtectSetup = 8,
    ProtectUnlock1 = 9,
    ProtectUnlock2 = 10,
}

/// Geometry descriptor for a single Flash erase block/sector.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct FlashBlockDesc {
    pub index: u8,
    pub offset: u32,
    pub size: u32,
}

/// Parsed generic header metadata from `$00..$3F` of `CS0` (zero hardcoded commercial titles!).
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct NgpCartHeader {
    /// Entry PC from header bytes `$1C..=$1F` (masked to 24-bit bus).
    pub entry_pc: u32,
    /// Software catalog ID from `$20..=$21`.
    pub software_id: u16,
    /// Software revision byte from `$22`.
    pub software_version: u8,
    /// System compatibility byte from `$23` (`0x10` = Color K2GE, `0x00` = Mono K1GE).
    pub system_code: u8,
    /// Raw ASCII title bytes `$24..=$2F` trimmed of NUL/control characters.
    pub title: String,
}

impl NgpCartHeader {
    /// Parses a cartridge header from the first 64 bytes of a `.ngp`/`.ngc`/`.npc` ROM.
    pub fn parse(rom: &[u8]) -> Self {
        if rom.len() < 0x30 {
            return Self::default();
        }
        let entry_pc =
            u32::from_le_bytes([rom[0x1C], rom[0x1D], rom[0x1E], rom[0x1F]]) & 0x00FF_FFFF;
        let software_id = u16::from_le_bytes([rom[0x20], rom[0x21]]);
        let software_version = rom[0x22];
        let system_code = rom[0x23];
        let mut title = String::new();
        for &b in &rom[0x24..0x30] {
            if b == 0 {
                break;
            }
            if (0x20..=0x7E).contains(&b) {
                title.push(b as char);
            }
        }
        Self {
            entry_pc,
            software_id,
            software_version,
            system_code,
            title,
        }
    }

    /// Returns `true` when header byte `$23` marks this cartridge as Neo Geo Pocket Color (`0x10`).
    #[inline]
    pub const fn is_color_cart(&self) -> bool {
        self.system_code == 0x10
    }
}

/// Guest-only serializable snapshot of a single [`FlashChip`] (ZERO original ROM bytes!).
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct FlashChipSaveState {
    pub state: FlashFsmState,
    pub manufacturer_id: u8,
    pub protected_blocks: u64,
    pub modified_blocks: BTreeMap<u8, Vec<u8>>,
    pub total_programs: u64,
    pub total_erases: u64,
}

/// Single Toshiba (`TC58FVB*`) / AMD (`AM29F*`) Flash ROM chip mapped on `CS0` or `CS1`.
#[derive(Clone, Debug)]
pub struct FlashChip {
    /// Original immutable ROM slice loaded from cartridge media (never duplicated in saves!).
    base_rom: Vec<u8>,
    /// Logical Flash capacity (`512 KiB`, `1 MiB`, or `2 MiB`; `0` if chip not populated).
    logical_size: u32,
    /// JEDEC manufacturer ID (`0x98` Toshiba default; `0x01` AMD supported).
    pub manufacturer_id: u8,
    /// JEDEC device ID (`0xAB` = 4 Mbit, `0x2C` = 8 Mbit, `0x2F` = 16 Mbit).
    pub device_id: u8,
    /// Active JEDEC command state machine state.
    pub state: FlashFsmState,
    /// Bitmask of write-protected block indices (`0..64`).
    pub protected_blocks: u64,
    /// Sparse map of modified Flash blocks (`block_index -> full block bytes`).
    pub modified_blocks: BTreeMap<u8, Vec<u8>>,
    /// Active non-persistent ROM cheat byte overrides (`chip_offset -> value`).
    rom_cheats: BTreeMap<u32, u8>,
    /// Telemetry counters for `DebugInspector`.
    pub total_programs: u64,
    pub total_erases: u64,
    /// Dirty flag indicating unflushed Flash writes/erases.
    pub dirty: bool,
}

impl Default for FlashChip {
    fn default() -> Self {
        Self::empty()
    }
}

impl FlashChip {
    /// Constructs an unpopulated Flash chip (`CS1` on `<= 2 MiB` cartridges).
    pub fn empty() -> Self {
        Self {
            base_rom: Vec::new(),
            logical_size: 0,
            manufacturer_id: FLASH_MFR_TOSHIBA,
            device_id: FLASH_DEV_4MBIT,
            state: FlashFsmState::ReadArray,
            protected_blocks: 0,
            modified_blocks: BTreeMap::new(),
            rom_cheats: BTreeMap::new(),
            total_programs: 0,
            total_erases: 0,
            dirty: false,
        }
    }

    /// Constructs a populated Flash chip from its raw ROM bytes (up to `2 MiB`).
    pub fn from_rom(rom: Vec<u8>) -> Self {
        if rom.is_empty() {
            return Self::empty();
        }
        let clamped_len = rom.len().min(NGP_MAX_CHIP_BYTES);
        let mut base_rom = rom;
        base_rom.truncate(clamped_len);
        let (logical_size, device_id) = if clamped_len <= 512 * 1024 {
            (512 * 1024, FLASH_DEV_4MBIT)
        } else if clamped_len <= 1024 * 1024 {
            (1024 * 1024, FLASH_DEV_8MBIT)
        } else {
            (2 * 1024 * 1024, FLASH_DEV_16MBIT)
        };
        Self {
            base_rom,
            logical_size,
            manufacturer_id: FLASH_MFR_TOSHIBA,
            device_id,
            state: FlashFsmState::ReadArray,
            protected_blocks: 0,
            modified_blocks: BTreeMap::new(),
            rom_cheats: BTreeMap::new(),
            total_programs: 0,
            total_erases: 0,
            dirty: false,
        }
    }

    #[inline]
    pub const fn is_present(&self) -> bool {
        self.logical_size > 0
    }

    #[inline]
    pub const fn logical_size(&self) -> u32 {
        self.logical_size
    }

    #[inline]
    pub fn base_rom(&self) -> &[u8] {
        &self.base_rom
    }

    /// Resets the JEDEC command state machine back to `ReadArray` (preserving stored Flash data).
    #[inline]
    pub fn reset_fsm(&mut self) {
        self.state = FlashFsmState::ReadArray;
    }

    /// Number of hardware erase blocks on this chip (`11` for 4Mbit, `19` for 8Mbit, `35` for 16Mbit).
    #[inline]
    pub const fn block_count(&self) -> u8 {
        match self.logical_size {
            0 => 0,
            524_288 => 11,
            1_048_576 => 19,
            _ => 35,
        }
    }

    /// Returns the `(offset, size)` geometry of Flash erase block `idx` (Top Boot Block layout).
    pub const fn block_desc(&self, idx: u8) -> Option<FlashBlockDesc> {
        let count = self.block_count();
        if count == 0 || idx >= count {
            return None;
        }
        let main_blocks = count - 4;
        if idx < main_blocks {
            Some(FlashBlockDesc {
                index: idx,
                offset: (idx as u32) * 0x1_0000,
                size: 0x1_0000,
            })
        } else {
            let base = (main_blocks as u32) * 0x1_0000;
            match idx - main_blocks {
                0 => Some(FlashBlockDesc {
                    index: idx,
                    offset: base,
                    size: 0x8000,
                }),
                1 => Some(FlashBlockDesc {
                    index: idx,
                    offset: base + 0x8000,
                    size: 0x2000,
                }),
                2 => Some(FlashBlockDesc {
                    index: idx,
                    offset: base + 0xA000,
                    size: 0x2000,
                }),
                _ => Some(FlashBlockDesc {
                    index: idx,
                    offset: base + 0xC000,
                    size: 0x4000,
                }),
            }
        }
    }

    /// Resolves a byte offset inside this chip to its containing [`FlashBlockDesc`].
    pub const fn block_for_offset(&self, offset: u32) -> Option<FlashBlockDesc> {
        if self.logical_size == 0 || offset >= self.logical_size {
            return None;
        }
        let count = self.block_count();
        let main_blocks = count - 4;
        let main_end = (main_blocks as u32) * 0x1_0000;
        if offset < main_end {
            let idx = (offset >> 16) as u8;
            self.block_desc(idx)
        } else {
            let tail = offset - main_end;
            let sub = if tail < 0x8000 {
                0
            } else if tail < 0xA000 {
                1
            } else if tail < 0xC000 {
                2
            } else {
                3
            };
            self.block_desc(main_blocks + sub)
        }
    }

    #[inline]
    pub const fn is_block_protected(&self, block_idx: u8) -> bool {
        if block_idx >= 64 {
            return true;
        }
        (self.protected_blocks & (1u64 << block_idx)) != 0
    }

    /// Marks `block_idx` write-protected.
    pub fn protect_block(&mut self, block_idx: u8) {
        if block_idx < self.block_count() && block_idx < 64 {
            self.protected_blocks |= 1u64 << block_idx;
            self.dirty = true;
        }
    }

    /// Reads raw underlying storage byte at `offset` (checking sparse modified blocks first,
    /// falling back to original ROM, or `0xFF` for erased unwritten Flash space).
    #[inline]
    pub fn read_raw(&self, offset: u32) -> u8 {
        if !self.is_present() {
            return 0xFF;
        }
        let off = offset % self.logical_size;
        if let Some(desc) = self.block_for_offset(off) {
            if let Some(block_data) = self.modified_blocks.get(&desc.index) {
                let rel = (off - desc.offset) as usize;
                if let Some(&b) = block_data.get(rel) {
                    return b;
                }
            }
        }
        self.base_rom.get(off as usize).copied().unwrap_or(0xFF)
    }

    /// Side-effect-free bus read (`ReadArray` with ROM cheats applied, or `AutoSelect` ID bytes).
    #[inline]
    pub fn peek8(&self, offset: u32) -> u8 {
        if !self.is_present() {
            return 0xFF;
        }
        if self.state == FlashFsmState::AutoSelect {
            return match offset & 0x03 {
                0x00 => self.manufacturer_id,
                0x01 => self.device_id,
                0x02 => {
                    let off = offset % self.logical_size;
                    let prot = self
                        .block_for_offset(off)
                        .map(|d| self.is_block_protected(d.index))
                        .unwrap_or(false);
                    u8::from(prot)
                }
                _ => 0x80,
            };
        }
        let off = offset % self.logical_size;
        if let Some(&patched) = self.rom_cheats.get(&off) {
            return patched;
        }
        self.read_raw(off)
    }

    /// Bus read from this Flash chip.
    #[inline]
    pub fn read8(&mut self, offset: u32) -> u8 {
        self.peek8(offset)
    }

    /// Ensures `modified_blocks` contains a mutable backing buffer for `desc`, copying base ROM
    /// contents on first modification.
    fn ensure_modified_block(&mut self, desc: FlashBlockDesc) -> &mut Vec<u8> {
        let base_rom = &self.base_rom;
        self.modified_blocks.entry(desc.index).or_insert_with(|| {
            let size = desc.size as usize;
            let mut buf = vec![0xFFu8; size];
            let start = desc.offset as usize;
            if start < base_rom.len() {
                let copy_len = size.min(base_rom.len() - start);
                buf[..copy_len].copy_from_slice(&base_rom[start..start + copy_len]);
            }
            buf
        })
    }

    /// Programs one byte at `offset` using NOR Flash semantics (`old & val`).
    /// Returns `true` on success, `false` if chip absent, out of range, or block protected.
    pub fn program_byte(&mut self, offset: u32, val: u8) -> bool {
        if !self.is_present() {
            return false;
        }
        let off = offset % self.logical_size;
        let Some(desc) = self.block_for_offset(off) else {
            return false;
        };
        if self.is_block_protected(desc.index) {
            return false;
        }
        let rel = (off - desc.offset) as usize;
        let block = self.ensure_modified_block(desc);
        block[rel] &= val;
        self.total_programs = self.total_programs.saturating_add(1);
        self.dirty = true;
        true
    }

    /// Erases a single Flash block `block_idx` to `0xFF`. Returns `true` on success.
    pub fn erase_block(&mut self, block_idx: u8) -> bool {
        let Some(desc) = self.block_desc(block_idx) else {
            return false;
        };
        if self.is_block_protected(block_idx) {
            return false;
        }
        self.modified_blocks
            .insert(block_idx, vec![0xFFu8; desc.size as usize]);
        self.total_erases = self.total_erases.saturating_add(1);
        self.dirty = true;
        true
    }

    /// Erases every unprotected block on this chip to `0xFF`.
    pub fn erase_all(&mut self) {
        for idx in 0..self.block_count() {
            let _ = self.erase_block(idx);
        }
    }

    /// Handles a bus write to this Flash chip, advancing the Toshiba/AMD JEDEC state machine.
    pub fn write8(&mut self, offset: u32, val: u8) {
        if !self.is_present() {
            return;
        }
        let is_5555 = (offset & 0x7FFF) == 0x5555 || (offset & 0x0FFF) == 0x0555;
        let is_2aaa = (offset & 0x7FFF) == 0x2AAA || (offset & 0x0FFF) == 0x02AA;

        match self.state {
            FlashFsmState::ReadArray => {
                if is_5555 && val == 0xAA {
                    self.state = FlashFsmState::Unlock1;
                } else if val == 0xF0 {
                    self.state = FlashFsmState::ReadArray;
                }
            }
            FlashFsmState::Unlock1 => {
                if is_2aaa && val == 0x55 {
                    self.state = FlashFsmState::Unlock2;
                } else {
                    self.state = FlashFsmState::ReadArray;
                }
            }
            FlashFsmState::Unlock2 => {
                if is_5555 {
                    self.state = match val {
                        0x90 => FlashFsmState::AutoSelect,
                        0xA0 => FlashFsmState::ByteProgram,
                        0x80 => FlashFsmState::EraseSetup,
                        0x9A => FlashFsmState::ProtectSetup,
                        _ => FlashFsmState::ReadArray,
                    };
                } else {
                    self.state = FlashFsmState::ReadArray;
                }
            }
            FlashFsmState::AutoSelect => {
                if val == 0xF0 {
                    self.state = FlashFsmState::ReadArray;
                } else if is_5555 && val == 0xAA {
                    self.state = FlashFsmState::Unlock1;
                }
            }
            FlashFsmState::ByteProgram => {
                let _ = self.program_byte(offset, val);
                self.state = FlashFsmState::ReadArray;
            }
            FlashFsmState::EraseSetup => {
                if is_5555 && val == 0xAA {
                    self.state = FlashFsmState::EraseUnlock1;
                } else {
                    self.state = FlashFsmState::ReadArray;
                }
            }
            FlashFsmState::EraseUnlock1 => {
                if is_2aaa && val == 0x55 {
                    self.state = FlashFsmState::EraseUnlock2;
                } else {
                    self.state = FlashFsmState::ReadArray;
                }
            }
            FlashFsmState::EraseUnlock2 => {
                if is_5555 && val == 0x10 {
                    self.erase_all();
                } else if val == 0x30 {
                    let off = offset % self.logical_size;
                    if let Some(desc) = self.block_for_offset(off) {
                        let _ = self.erase_block(desc.index);
                    }
                }
                self.state = FlashFsmState::ReadArray;
            }
            FlashFsmState::ProtectSetup => {
                // Toshiba TC58FVB* Block Protect requires the full 6-cycle sequence:
                // 5555<-AA, 2AAA<-55, 5555<-9A, 5555<-AA, 2AAA<-55, block_addr<-9A.
                if is_5555 && val == 0xAA {
                    self.state = FlashFsmState::ProtectUnlock1;
                } else {
                    self.state = FlashFsmState::ReadArray;
                }
            }
            FlashFsmState::ProtectUnlock1 => {
                if is_2aaa && val == 0x55 {
                    self.state = FlashFsmState::ProtectUnlock2;
                } else {
                    self.state = FlashFsmState::ReadArray;
                }
            }
            FlashFsmState::ProtectUnlock2 => {
                if val == 0x9A {
                    let off = offset % self.logical_size;
                    if let Some(desc) = self.block_for_offset(off) {
                        self.protect_block(desc.index);
                    }
                }
                self.state = FlashFsmState::ReadArray;
            }
        }
    }

    pub fn save_state(&self) -> FlashChipSaveState {
        FlashChipSaveState {
            state: self.state,
            manufacturer_id: self.manufacturer_id,
            protected_blocks: self.protected_blocks,
            modified_blocks: self.modified_blocks.clone(),
            total_programs: self.total_programs,
            total_erases: self.total_erases,
        }
    }

    pub fn load_state(&mut self, st: &FlashChipSaveState) {
        let changed = self.modified_blocks != st.modified_blocks
            || self.protected_blocks != st.protected_blocks;
        self.state = st.state;
        self.manufacturer_id = st.manufacturer_id;
        self.protected_blocks = st.protected_blocks;
        self.modified_blocks = st.modified_blocks.clone();
        self.total_programs = st.total_programs;
        self.total_erases = st.total_erases;
        self.dirty = !self.modified_blocks.is_empty() || self.protected_blocks != 0 || changed;
    }
}

/// Guest-only SaveState snapshot covering both Flash chips (`CS0` + `CS1`).
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct NgpFlashSaveState {
    pub cs0: FlashChipSaveState,
    pub cs1: FlashChipSaveState,
}

/// Complete SNK Neo Geo Pocket / Color Cartridge (`CS0` + optional `CS1` Flash chips).
#[derive(Clone, Debug)]
pub struct NgpCartridge {
    pub cs0: FlashChip,
    pub cs1: FlashChip,
    pub header: NgpCartHeader,
    pub fingerprint: [u8; 32],
    pub total_rom_bytes: usize,
}

impl Default for NgpCartridge {
    fn default() -> Self {
        Self::empty()
    }
}

impl NgpCartridge {
    /// Constructs an empty (unmounted) cartridge.
    pub fn empty() -> Self {
        Self {
            cs0: FlashChip::empty(),
            cs1: FlashChip::empty(),
            header: NgpCartHeader::default(),
            fingerprint: [0u8; 32],
            total_rom_bytes: 0,
        }
    }

    /// Loads a `.ngp`/`.ngc`/`.npc` cartridge image (up to `4 MiB`: `2 MiB CS0` + `2 MiB CS1`).
    pub fn from_bytes(bytes: Vec<u8>) -> Result<Self, CoreError> {
        if bytes.is_empty() {
            return Err(CoreError::InvalidMedia(String::from(
                "NGP cartridge image is empty",
            )));
        }
        if bytes.len() > NGP_MAX_CHIP_BYTES * 2 {
            return Err(CoreError::InvalidMedia(format!(
                "NGP cartridge image too large ({} bytes, maximum {} bytes)",
                bytes.len(),
                NGP_MAX_CHIP_BYTES * 2
            )));
        }
        let fingerprint = sha256(&bytes);
        let header = NgpCartHeader::parse(&bytes);
        let total_rom_bytes = bytes.len();
        let (cs0_bytes, cs1_bytes) = if bytes.len() > NGP_MAX_CHIP_BYTES {
            let mut b = bytes;
            let cs1 = b.split_off(NGP_MAX_CHIP_BYTES);
            (b, cs1)
        } else {
            (bytes, Vec::new())
        };
        Ok(Self {
            cs0: FlashChip::from_rom(cs0_bytes),
            cs1: FlashChip::from_rom(cs1_bytes),
            header,
            fingerprint,
            total_rom_bytes,
        })
    }

    #[inline]
    pub const fn is_loaded(&self) -> bool {
        self.cs0.is_present()
    }

    /// Resets JEDEC state machines on both chips while preserving modified Flash sectors.
    pub fn reset_fsm(&mut self) {
        self.cs0.reset_fsm();
        self.cs1.reset_fsm();
    }

    #[inline]
    pub fn chip(&self, chip_idx: u8) -> &FlashChip {
        if chip_idx == 0 {
            &self.cs0
        } else {
            &self.cs1
        }
    }

    #[inline]
    pub fn chip_mut(&mut self, chip_idx: u8) -> &mut FlashChip {
        if chip_idx == 0 {
            &mut self.cs0
        } else {
            &mut self.cs1
        }
    }

    #[inline]
    pub fn read_cs0(&mut self, offset: u32) -> u8 {
        self.cs0.read8(offset)
    }

    #[inline]
    pub fn write_cs0(&mut self, offset: u32, val: u8) {
        self.cs0.write8(offset, val);
    }

    #[inline]
    pub fn read_cs1(&mut self, offset: u32) -> u8 {
        self.cs1.read8(offset)
    }

    #[inline]
    pub fn write_cs1(&mut self, offset: u32, val: u8) {
        self.cs1.write8(offset, val);
    }

    #[inline]
    pub fn peek_cs0(&self, offset: u32) -> u8 {
        self.cs0.peek8(offset)
    }

    #[inline]
    pub fn peek_cs1(&self, offset: u32) -> u8 {
        self.cs1.peek8(offset)
    }

    #[inline]
    pub const fn is_dirty(&self) -> bool {
        self.cs0.dirty || self.cs1.dirty
    }

    #[inline]
    pub fn clear_dirty(&mut self) {
        self.cs0.dirty = false;
        self.cs1.dirty = false;
    }

    /// Total count of sparsely modified Flash blocks across `CS0` and `CS1`.
    pub fn modified_block_count(&self) -> usize {
        self.cs0.modified_blocks.len() + self.cs1.modified_blocks.len()
    }

    /// Applies ROM patch cheats non-destructively (without marking Flash save dirty).
    pub fn sync_rom_cheats(&mut self, entries: &[CheatEntry]) {
        self.cs0.rom_cheats.clear();
        self.cs1.rom_cheats.clear();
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
                let (chip, off) = if (0x0020_0000..0x0040_0000).contains(&addr) {
                    (&mut self.cs0, addr - 0x0020_0000)
                } else if (0x0080_0000..0x00A0_0000).contains(&addr) {
                    (&mut self.cs1, addr - 0x0080_0000)
                } else if addr < NGP_MAX_CHIP_BYTES as u32 {
                    (&mut self.cs0, addr)
                } else {
                    continue;
                };
                if !chip.is_present() {
                    continue;
                }
                let masked_off = off % chip.logical_size();
                if let Some(cmp) = compare {
                    if chip.read_raw(masked_off) != cmp {
                        continue;
                    }
                }
                chip.rom_cheats.insert(masked_off, value);
            }
        }
    }

    /// Exports ONLY sparsely modified Flash sectors in compact tagged binary `NGF1` format
    /// (zero full-ROM duplication!). Returns an empty `Vec` if no Flash blocks were modified.
    pub fn export_sparse_flash(&self) -> Vec<u8> {
        let mut records = Vec::new();
        let mut count = 0u32;

        for (chip_id, chip) in [(0u8, &self.cs0), (1u8, &self.cs1)] {
            if !chip.is_present() {
                continue;
            }
            for (&block_idx, data) in &chip.modified_blocks {
                let Some(desc) = chip.block_desc(block_idx) else {
                    continue;
                };
                records.push(chip_id);
                records.push(block_idx);
                records.push(u8::from(chip.is_block_protected(block_idx)));
                records.push(0);
                records.extend_from_slice(&desc.offset.to_le_bytes());
                records.extend_from_slice(&(data.len() as u32).to_le_bytes());
                records.extend_from_slice(data);
                count += 1;
            }
            // Also record protected-only unmodified blocks if any
            if chip.protected_blocks != 0 {
                for block_idx in 0..chip.block_count() {
                    if chip.is_block_protected(block_idx)
                        && !chip.modified_blocks.contains_key(&block_idx)
                    {
                        if let Some(desc) = chip.block_desc(block_idx) {
                            records.push(chip_id);
                            records.push(block_idx);
                            records.push(1);
                            records.push(0);
                            records.extend_from_slice(&desc.offset.to_le_bytes());
                            records.extend_from_slice(&0u32.to_le_bytes());
                            count += 1;
                        }
                    }
                }
            }
        }

        if count == 0 {
            return Vec::new();
        }

        let checksum = crc32c(&records);
        let mut out = Vec::with_capacity(NGF1_HEADER_LEN + records.len());
        out.extend_from_slice(&NGF1_MAGIC);
        out.extend_from_slice(&NGF1_VERSION.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&count.to_le_bytes());
        out.extend_from_slice(&checksum.to_le_bytes());
        out.extend_from_slice(&records);
        out
    }

    /// Imports sparse Flash modifications from either `NGF1` format or classic `.ngf` (`0x0053`)
    /// sparse block files cleanly onto the currently mounted cartridge.
    pub fn import_sparse_flash(&mut self, bytes: &[u8]) -> Result<(), CoreError> {
        if bytes.is_empty() {
            return Ok(());
        }
        if bytes.len() >= NGF1_HEADER_LEN && bytes[0..4] == NGF1_MAGIC {
            return self.import_ngf1(bytes);
        }
        if bytes.len() >= 8 && u16::from_le_bytes([bytes[0], bytes[1]]) == 0x0053 {
            return self.import_legacy_ngf(bytes);
        }
        Err(CoreError::InvalidMedia(String::from(
            "unrecognized NGP Flash save container (expected NGF1 or .ngf)",
        )))
    }

    fn import_ngf1(&mut self, bytes: &[u8]) -> Result<(), CoreError> {
        let ver = u16::from_le_bytes([bytes[4], bytes[5]]);
        if ver != NGF1_VERSION {
            return Err(CoreError::InvalidMedia(format!(
                "unsupported NGF1 version {ver}"
            )));
        }
        let count = u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]);
        let expected_crc = u32::from_le_bytes([bytes[12], bytes[13], bytes[14], bytes[15]]);

        // Self-frame the payload by walking the `count` record headers first so trailing stale
        // bytes on fixed-size or non-truncating storages never cause false CRC32C failures.
        let payload_all = &bytes[NGF1_HEADER_LEN..];
        let mut expected_end = 0usize;
        for _ in 0..count {
            let hdr_end = expected_end.checked_add(12).ok_or_else(|| {
                CoreError::InvalidMedia(String::from("NGF1 Flash block record length overflow"))
            })?;
            if hdr_end > payload_all.len() {
                return Err(CoreError::InvalidMedia(String::from(
                    "truncated NGF1 Flash block record header",
                )));
            }
            let len = u32::from_le_bytes([
                payload_all[expected_end + 8],
                payload_all[expected_end + 9],
                payload_all[expected_end + 10],
                payload_all[expected_end + 11],
            ]) as usize;
            expected_end = hdr_end.checked_add(len).ok_or_else(|| {
                CoreError::InvalidMedia(String::from("NGF1 Flash block record length overflow"))
            })?;
            if expected_end > payload_all.len() {
                return Err(CoreError::InvalidMedia(String::from(
                    "truncated NGF1 Flash block record data",
                )));
            }
        }

        let payload = &payload_all[..expected_end];
        let actual_crc = crc32c(payload);
        if actual_crc != expected_crc {
            return Err(CoreError::InvalidMedia(format!(
                "corrupted NGF1 Flash save (crc32c {actual_crc:#010X} != {expected_crc:#010X})"
            )));
        }

        // Clear any prior sparse blocks/protections only after full header + CRC verification.
        self.cs0.modified_blocks.clear();
        self.cs1.modified_blocks.clear();
        self.cs0.protected_blocks = 0;
        self.cs1.protected_blocks = 0;

        let mut cursor = 0usize;
        for _ in 0..count {
            let chip_id = payload[cursor];
            let block_idx = payload[cursor + 1];
            let protected = payload[cursor + 2] != 0;
            let len = u32::from_le_bytes([
                payload[cursor + 8],
                payload[cursor + 9],
                payload[cursor + 10],
                payload[cursor + 11],
            ]) as usize;
            cursor += 12;
            let data = &payload[cursor..cursor + len];
            cursor += len;

            let chip = self.chip_mut(chip_id);
            if !chip.is_present() {
                continue;
            }
            if let Some(desc) = chip.block_desc(block_idx) {
                if len > 0 {
                    let mut buf = vec![0xFFu8; desc.size as usize];
                    let copy_len = len.min(buf.len());
                    buf[..copy_len].copy_from_slice(&data[..copy_len]);
                    chip.modified_blocks.insert(block_idx, buf);
                }
                if protected {
                    chip.protected_blocks |= 1u64 << block_idx;
                }
            }
        }
        self.clear_dirty();
        Ok(())
    }

    fn import_legacy_ngf(&mut self, bytes: &[u8]) -> Result<(), CoreError> {
        let count = u16::from_le_bytes([bytes[2], bytes[3]]);
        let mut cursor = 8usize;
        for _ in 0..count {
            if cursor + 8 > bytes.len() {
                return Err(CoreError::InvalidMedia(String::from(
                    "truncated legacy .ngf block header",
                )));
            }
            let addr = u32::from_le_bytes([
                bytes[cursor],
                bytes[cursor + 1],
                bytes[cursor + 2],
                bytes[cursor + 3],
            ]);
            let len = u32::from_le_bytes([
                bytes[cursor + 4],
                bytes[cursor + 5],
                bytes[cursor + 6],
                bytes[cursor + 7],
            ]) as usize;
            cursor += 8;
            if cursor + len > bytes.len() {
                return Err(CoreError::InvalidMedia(String::from(
                    "truncated legacy .ngf block payload",
                )));
            }
            let data = &bytes[cursor..cursor + len];
            cursor += len;

            let (chip_id, offset) = if (0x0020_0000..0x0040_0000).contains(&addr) {
                (0u8, addr - 0x0020_0000)
            } else if (0x0080_0000..0x00A0_0000).contains(&addr) {
                (1u8, addr - 0x0080_0000)
            } else {
                continue;
            };
            let chip = self.chip_mut(chip_id);
            if !chip.is_present() {
                continue;
            }
            // Merge patched bytes onto the existing block buffer (cloning base ROM on first touch)
            // so unmodified ROM code/assets and earlier records in the same block stay intact.
            let mut cur_off = offset;
            let mut src_pos = 0usize;
            while src_pos < len && cur_off < chip.logical_size() {
                let Some(desc) = chip.block_for_offset(cur_off) else {
                    break;
                };
                let rel = (cur_off - desc.offset) as usize;
                let avail = (desc.size as usize).saturating_sub(rel);
                let copy_len = (len - src_pos).min(avail);
                if copy_len == 0 {
                    break;
                }
                let buf = chip.ensure_modified_block(desc);
                buf[rel..rel + copy_len].copy_from_slice(&data[src_pos..src_pos + copy_len]);
                src_pos += copy_len;
                cur_off = cur_off.saturating_add(copy_len as u32);
            }
        }
        self.clear_dirty();
        Ok(())
    }

    /// Flushes dirty sparse Flash modifications to writable Slot 1 storage, auto-growing and
    /// truncating growable host files (falling back to clamped writes on fixed-size buffers).
    pub fn flush_storage(&mut self, storage: &mut dyn BlockStorage) -> Result<(), CoreError> {
        if !self.is_dirty() || !storage.is_writable() {
            return Ok(());
        }
        let mut payload = self.export_sparse_flash();
        if payload.is_empty() {
            // Write a valid 16-byte 0-record NGF1 header so non-truncating storages overwrite
            // any prior save instead of resurrecting deleted blocks on reload.
            let empty_crc = crc32c(&[]);
            payload.reserve_exact(NGF1_HEADER_LEN);
            payload.extend_from_slice(&NGF1_MAGIC);
            payload.extend_from_slice(&NGF1_VERSION.to_le_bytes());
            payload.extend_from_slice(&0u16.to_le_bytes());
            payload.extend_from_slice(&0u32.to_le_bytes());
            payload.extend_from_slice(&empty_crc.to_le_bytes());
        }

        let mut written = 0usize;
        while written < payload.len() {
            match storage.write_at(written as u64, &payload[written..]) {
                Ok(0) => break,
                Ok(n) => written += n,
                Err(StorageError::OutOfBounds { .. }) => {
                    let max_len = (storage.len() as usize).min(payload.len());
                    while written < max_len {
                        let n = storage.write_at(written as u64, &payload[written..max_len])?;
                        if n == 0 {
                            break;
                        }
                        written += n;
                    }
                    break;
                }
                Err(err) => return Err(CoreError::from(err)),
            }
        }
        storage.truncate(written as u64)?;
        storage.flush()?;
        self.clear_dirty();
        Ok(())
    }

    pub fn save_state(&self) -> NgpFlashSaveState {
        NgpFlashSaveState {
            cs0: self.cs0.save_state(),
            cs1: self.cs1.save_state(),
        }
    }

    pub fn load_state(&mut self, st: &NgpFlashSaveState) {
        self.cs0.load_state(&st.cs0);
        self.cs1.load_state(&st.cs1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct TruncatingMockStorage {
        data: Vec<u8>,
        truncate_calls: Vec<u64>,
        flush_calls: usize,
    }

    impl TruncatingMockStorage {
        fn new() -> Self {
            Self {
                data: Vec::new(),
                truncate_calls: Vec::new(),
                flush_calls: 0,
            }
        }
    }

    impl BlockStorage for TruncatingMockStorage {
        fn len(&self) -> u64 {
            self.data.len() as u64
        }

        fn is_writable(&self) -> bool {
            true
        }

        fn read_at(&mut self, offset: u64, out: &mut [u8]) -> Result<usize, StorageError> {
            let total = self.data.len() as u64;
            if offset > total {
                return Err(StorageError::OutOfBounds {
                    offset,
                    len: out.len(),
                    capacity: total,
                });
            }
            let start = offset as usize;
            let to_read = out.len().min(self.data.len() - start);
            out[..to_read].copy_from_slice(&self.data[start..start + to_read]);
            Ok(to_read)
        }

        fn write_at(&mut self, offset: u64, data: &[u8]) -> Result<usize, StorageError> {
            let start = offset as usize;
            let end = start + data.len();
            if end > self.data.len() {
                self.data.resize(end, 0);
            }
            self.data[start..end].copy_from_slice(data);
            Ok(data.len())
        }

        fn truncate(&mut self, new_len: u64) -> Result<(), StorageError> {
            self.truncate_calls.push(new_len);
            self.data.resize(new_len as usize, 0);
            Ok(())
        }

        fn flush(&mut self) -> Result<(), StorageError> {
            self.flush_calls += 1;
            Ok(())
        }
    }

    #[test]
    fn flush_storage_truncates_growable_storage_on_shrink_and_clear() {
        let base_rom = vec![0xFFu8; 512 * 1024];
        let mut cart = NgpCartridge::from_bytes(base_rom.clone()).unwrap();
        let state_empty = cart.save_state();

        // Modify block 0 (64 KiB) and capture 1-block state.
        assert!(cart.cs0.program_byte(0x0000_0040, 0x5A));
        let state_one_block = cart.save_state();
        let one_block_bytes = cart.export_sparse_flash();
        assert!(one_block_bytes.len() > NGF1_HEADER_LEN);

        // Also modify block 1 (64 KiB) and flush -> storage holds 2 blocks.
        assert!(cart.cs0.program_byte(0x0001_0080, 0xA5));
        let two_block_bytes = cart.export_sparse_flash();
        assert!(two_block_bytes.len() > one_block_bytes.len());

        let mut storage = TruncatingMockStorage::new();
        cart.flush_storage(&mut storage).unwrap();
        assert!(!cart.is_dirty());
        assert_eq!(storage.data, two_block_bytes);
        assert_eq!(storage.truncate_calls, vec![two_block_bytes.len() as u64]);
        assert_eq!(storage.flush_calls, 1);

        // Shrink back to 1 modified block and flush -> truncate(one_block_len) reclaims stale bytes.
        cart.load_state(&state_one_block);
        assert!(cart.is_dirty());
        cart.flush_storage(&mut storage).unwrap();
        assert!(!cart.is_dirty());
        assert_eq!(storage.data, one_block_bytes);
        assert_eq!(
            storage.truncate_calls,
            vec![two_block_bytes.len() as u64, one_block_bytes.len() as u64]
        );
        assert_eq!(storage.flush_calls, 2);

        let mut reloaded_one = NgpCartridge::from_bytes(base_rom.clone()).unwrap();
        reloaded_one.import_sparse_flash(&storage.data).unwrap();
        assert_eq!(reloaded_one.modified_block_count(), 1);
        assert_eq!(reloaded_one.cs0.read_raw(0x0000_0040), 0x5A);
        assert_eq!(reloaded_one.cs0.read_raw(0x0001_0080), 0xFF);

        // Clear all modified blocks and flush -> writes 16-byte 0-record NGF1 header + truncate(16).
        cart.load_state(&state_empty);
        assert!(cart.is_dirty());
        cart.flush_storage(&mut storage).unwrap();
        assert!(!cart.is_dirty());
        assert_eq!(storage.data.len(), NGF1_HEADER_LEN);
        assert_eq!(&storage.data[0..4], &NGF1_MAGIC);
        assert_eq!(
            u32::from_le_bytes([
                storage.data[8],
                storage.data[9],
                storage.data[10],
                storage.data[11],
            ]),
            0
        );
        assert_eq!(
            storage.truncate_calls,
            vec![
                two_block_bytes.len() as u64,
                one_block_bytes.len() as u64,
                NGF1_HEADER_LEN as u64,
            ]
        );
        assert_eq!(storage.flush_calls, 3);

        // Reloading the 16-byte clear header clears prior modified blocks cleanly.
        reloaded_one.import_sparse_flash(&storage.data).unwrap();
        assert_eq!(reloaded_one.modified_block_count(), 0);
        assert_eq!(reloaded_one.cs0.read_raw(0x0000_0040), 0xFF);
    }
}
