// SPDX-License-Identifier: MIT
//! Sega Saturn Internal `32 KiB` Backup RAM (`0x0018_0000`, slot `1`) and Expansion Cartridge
//! Slot (`CS0`/`CS1`: `None`, `1 MiB RAM`, `4 MiB RAM`, `512 KiB Backup`, `4 MiB Backup`, `ROM`,
//! with Cartridge Backup RAM persisted on slot `2`), plus clean-room `"BackUpRam Format"`
//! filesystem initialization and `BUP_*` HLE save-file operations.

use serde::{Deserialize, Serialize};

use crate::profile::{
    SaturnCartSlot, SATURN_BUP_CART_4M_BYTES, SATURN_BUP_CART_512K_BYTES, SATURN_BUP_INT_BYTES,
    SATURN_CART_RAM_1M_BYTES, SATURN_CART_RAM_4M_BYTES,
};

/// Clean-room Sega Saturn Backup RAM format signature (`16` bytes repeated 4 times in block 0).
pub const BUP_FORMAT_MAGIC: &[u8; 16] = b"BackUpRam Format";

/// Internal Backup RAM block size (`64` bytes × `512` blocks = `32 KiB`).
pub const BUP_INT_BLOCK_SIZE: usize = 64;
/// Cartridge `512 KiB` Backup RAM block size (`512` bytes × `1024` blocks = `512 KiB`).
pub const BUP_CART_512K_BLOCK_SIZE: usize = 512;
/// Cartridge `4 MiB` Backup RAM block size (`1024` bytes × `4096` blocks = `4 MiB`).
pub const BUP_CART_4M_BLOCK_SIZE: usize = 1024;

/// Formats a Saturn Backup RAM buffer with the standard clean-room `"BackUpRam Format"`
/// header in block `0`, clearing all remaining blocks to `0x00`.
pub fn format_backup_ram(buf: &mut [u8], block_size: usize) {
    buf.fill(0);
    let hdr_len = block_size.min(buf.len()).min(64);
    let mut off = 0usize;
    while off + 16 <= hdr_len {
        buf[off..off + 16].copy_from_slice(BUP_FORMAT_MAGIC);
        off += 16;
    }
}

/// Returns `true` if `buf` begins with the valid `"BackUpRam Format"` magic header.
#[inline]
pub fn is_backup_ram_formatted(buf: &[u8]) -> bool {
    buf.len() >= 16 && &buf[0..16] == BUP_FORMAT_MAGIC
}

/// Returns `true` if a Cartridge Backup RAM buffer contains non-empty user data beyond an
/// empty/all-zero buffer or blank freshly-formatted `"BackUpRam Format"` block-0 header.
#[inline]
pub fn cart_bup_has_user_data(buf: &[u8]) -> bool {
    if buf.is_empty() {
        return false;
    }
    if is_backup_ram_formatted(buf) {
        buf.get(64..).is_some_and(|rest| rest.iter().any(|&b| b != 0))
    } else {
        buf.iter().any(|&b| b != 0)
    }
}

/// Parsed clean-room Saturn Backup RAM directory entry (`BUP_Dir` / `BUP_Read` / `BUP_Write`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BupFileEntry {
    /// Up to 11 ASCII characters, null-padded.
    pub filename: [u8; 12],
    /// Up to 10 ASCII characters comment.
    pub comment: [u8; 11],
    /// Language code (`0=JP, 1=EN, 2=FR, 3=DE, 4=ES, 5=IT`).
    pub language: u8,
    /// Packed date timestamp (minutes since 1980-01-01 00:00).
    pub date: u32,
    /// File payload byte length.
    pub data_size: u32,
    /// Starting block index (`>= 2`).
    pub start_block: u16,
    /// Number of allocated blocks.
    pub block_count: u16,
}

/// Manages Internal `32 KiB` Backup RAM (slot `1`) and the Expansion Cartridge Slot
/// (`CS0`/`CS1`, Cart Backup persisted on slot `2`).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct BackupAndCart {
    /// `32 KiB` Internal Backup RAM (hardware odd-byte mapped at `0x0018_0000..=0x0018_FFFF`).
    pub internal_bup: Vec<u8>,
    pub internal_dirty: bool,
    /// Configured cartridge slot preference (`Auto`, `None`, `Ram1M`, `Ram4M`, `Bup512K`, `Bup4M`, `Rom`).
    pub configured_slot: SaturnCartSlot,
    /// Resolved active cartridge mode (`Auto` resolves to a concrete hardware cart type).
    pub active_cart: SaturnCartSlot,
    /// Extended RAM Cart (`1 MiB` or `4 MiB`, mapped in `CS0` `0x0240_0000..`).
    pub ext_ram: Vec<u8>,
    /// Cartridge Backup RAM (`512 KiB` or `4 MiB`, odd-byte mapped in `CS1` `0x0400_0000..`).
    pub cart_bup: Vec<u8>,
    pub cart_bup_dirty: bool,
    /// Optional read-only ROM cartridge data (`CS0` `0x0200_0000..`).
    pub cart_rom: Vec<u8>,
    /// True if user explicitly mounted a Cart Backup image on slot `2`.
    pub cart_bup_mounted: bool,
    /// Disc-auto-detected RAM cart hint (`None`, `Ram1M`, or `Ram4M`).
    pub disc_cart_hint: Option<SaturnCartSlot>,
}

impl Default for BackupAndCart {
    fn default() -> Self {
        Self::new(SaturnCartSlot::Auto)
    }
}

impl BackupAndCart {
    pub fn new(slot: SaturnCartSlot) -> Self {
        let mut internal_bup = vec![0u8; SATURN_BUP_INT_BYTES];
        format_backup_ram(&mut internal_bup, BUP_INT_BLOCK_SIZE);

        let mut this = Self {
            internal_bup,
            internal_dirty: false,
            configured_slot: slot,
            active_cart: SaturnCartSlot::None,
            ext_ram: Vec::new(),
            cart_bup: Vec::new(),
            cart_bup_dirty: false,
            cart_rom: Vec::new(),
            cart_bup_mounted: false,
            disc_cart_hint: None,
        };
        this.apply_slot_resolution();
        this
    }

    /// Re-evaluates `active_cart` and allocates/preserves backing storage for the active cart.
    pub fn apply_slot_resolution(&mut self) {
        let resolved = match self.configured_slot {
            SaturnCartSlot::Auto => {
                if let Some(hint) = self.disc_cart_hint {
                    hint
                } else if self.cart_bup_mounted && cart_bup_has_user_data(&self.cart_bup) {
                    if self.cart_bup.len() > SATURN_BUP_CART_512K_BYTES {
                        SaturnCartSlot::Bup4M
                    } else {
                        SaturnCartSlot::Bup512K
                    }
                } else {
                    // Default Auto to 4 MiB Extended RAM Cart so RAM-cart titles work immediately.
                    // An empty/all-zero/blank-formatted OPFS cart backup buffer never overrides Auto.
                    SaturnCartSlot::Ram4M
                }
            }
            explicit => explicit,
        };
        self.active_cart = resolved;

        match resolved {
            SaturnCartSlot::Ram1M => {
                if self.ext_ram.len() != SATURN_CART_RAM_1M_BYTES {
                    self.ext_ram = vec![0u8; SATURN_CART_RAM_1M_BYTES];
                }
            }
            SaturnCartSlot::Ram4M => {
                if self.ext_ram.len() != SATURN_CART_RAM_4M_BYTES {
                    self.ext_ram = vec![0u8; SATURN_CART_RAM_4M_BYTES];
                }
            }
            SaturnCartSlot::Bup512K => {
                self.ext_ram.clear();
                if self.cart_bup.len() != SATURN_BUP_CART_512K_BYTES {
                    let mut buf = vec![0u8; SATURN_BUP_CART_512K_BYTES];
                    if !self.cart_bup.is_empty() {
                        let copy = self.cart_bup.len().min(buf.len());
                        buf[..copy].copy_from_slice(&self.cart_bup[..copy]);
                    }
                    if !is_backup_ram_formatted(&buf) {
                        format_backup_ram(&mut buf, BUP_CART_512K_BLOCK_SIZE);
                    }
                    self.cart_bup = buf;
                }
            }
            SaturnCartSlot::Bup4M => {
                self.ext_ram.clear();
                if self.cart_bup.len() != SATURN_BUP_CART_4M_BYTES {
                    let mut buf = vec![0u8; SATURN_BUP_CART_4M_BYTES];
                    if !self.cart_bup.is_empty() {
                        let copy = self.cart_bup.len().min(buf.len());
                        buf[..copy].copy_from_slice(&self.cart_bup[..copy]);
                    }
                    if !is_backup_ram_formatted(&buf) {
                        format_backup_ram(&mut buf, BUP_CART_4M_BLOCK_SIZE);
                    }
                    self.cart_bup = buf;
                }
            }
            SaturnCartSlot::None | SaturnCartSlot::Rom | SaturnCartSlot::Auto => {
                self.ext_ram.clear();
            }
        }
    }

    /// Changes the configured cartridge slot and applies resolution.
    pub fn set_cart_slot(&mut self, slot: SaturnCartSlot) {
        self.configured_slot = slot;
        self.apply_slot_resolution();
    }

    /// Updates disc-detected cartridge hint (from `IP.BIN` product ID / metadata).
    pub fn set_disc_cart_hint(&mut self, hint: Option<SaturnCartSlot>) {
        self.disc_cart_hint = hint;
        self.apply_slot_resolution();
    }

    /// Clears transient extended RAM on hard reset while preserving battery-backed Internal &
    /// Cartridge Backup RAM.
    pub fn reset_volatile(&mut self) {
        self.ext_ram.fill(0);
    }

    /// Restores size invariants after SaveState load.
    pub fn post_load_restore(&mut self) {
        if self.internal_bup.len() != SATURN_BUP_INT_BYTES {
            self.internal_bup.resize(SATURN_BUP_INT_BYTES, 0);
        }
        self.apply_slot_resolution();
    }

    /// Loads external persistent Internal Backup RAM bytes (slot `1`).
    pub fn load_internal_bup(&mut self, raw: &[u8]) {
        self.internal_bup.fill(0);
        let n = raw.len().min(SATURN_BUP_INT_BYTES);
        self.internal_bup[..n].copy_from_slice(&raw[..n]);
        if !is_backup_ram_formatted(&self.internal_bup) && raw.iter().all(|&b| b == 0) {
            format_backup_ram(&mut self.internal_bup, BUP_INT_BLOCK_SIZE);
        }
        self.internal_dirty = false;
    }

    /// Loads external persistent Cartridge Backup RAM bytes (slot `2`).
    pub fn load_cart_bup(&mut self, raw: &[u8]) {
        let target_len = if raw.len() > SATURN_BUP_CART_512K_BYTES
            || matches!(self.configured_slot, SaturnCartSlot::Bup4M)
        {
            SATURN_BUP_CART_4M_BYTES
        } else {
            SATURN_BUP_CART_512K_BYTES
        };
        self.cart_bup = vec![0u8; target_len];
        let n = raw.len().min(target_len);
        self.cart_bup[..n].copy_from_slice(&raw[..n]);
        if !is_backup_ram_formatted(&self.cart_bup) && raw.iter().all(|&b| b == 0) {
            let bsz = if target_len == SATURN_BUP_CART_4M_BYTES {
                BUP_CART_4M_BLOCK_SIZE
            } else {
                BUP_CART_512K_BLOCK_SIZE
            };
            format_backup_ram(&mut self.cart_bup, bsz);
        }
        self.cart_bup_mounted = true;
        self.cart_bup_dirty = false;
        self.apply_slot_resolution();
    }

    /// Loads read-only ROM cartridge data (`SaturnCartSlot::Rom`).
    pub fn load_cart_rom(&mut self, rom: Vec<u8>) {
        self.cart_rom = rom;
        self.configured_slot = SaturnCartSlot::Rom;
        self.apply_slot_resolution();
    }

    #[inline]
    pub const fn any_dirty(&self) -> bool {
        self.internal_dirty || self.cart_bup_dirty
    }

    /// Hardware cartridge ID byte returned at `0x04FF_FFFF`.
    #[inline]
    pub const fn cart_id(&self) -> u8 {
        self.active_cart.hardware_id()
    }

    // ---- Internal 32 KiB Backup RAM (`0x0018_0000..=0x001F_FFFF`, odd-byte interleaved) ----

    #[inline]
    pub fn read_internal_bup_u8(&self, addr: u32) -> u8 {
        if (addr & 1) == 0 {
            0xFF
        } else {
            let idx = ((addr >> 1) as usize) & (SATURN_BUP_INT_BYTES - 1);
            self.internal_bup[idx]
        }
    }

    #[inline]
    pub fn write_internal_bup_u8(&mut self, addr: u32, val: u8) {
        if (addr & 1) != 0 {
            let idx = ((addr >> 1) as usize) & (SATURN_BUP_INT_BYTES - 1);
            if self.internal_bup[idx] != val {
                self.internal_bup[idx] = val;
                self.internal_dirty = true;
            }
        }
    }

    // ---- Cartridge CS0 (`0x0200_0000..=0x03FF_FFFF`: 1/4 MiB Extended RAM or ROM Cart) ----

    /// Maps a CS0 physical address (`0x0200_0000..=0x03FF_FFFF`) to an offset inside `ext_ram`
    /// when `Ram1M` or `Ram4M` is active.
    #[inline]
    pub fn map_cs0_ext_ram_offset(&self, addr: u32) -> Option<usize> {
        match self.active_cart {
            SaturnCartSlot::Ram1M => {
                if (0x0240_0000..=0x027F_FFFF).contains(&addr) && !self.ext_ram.is_empty() {
                    // Authentic Saturn 1 MiB DRAM Cart split mapping:
                    // 0x0240_0000..0x0247_FFFF (bank 0, 512 KiB) & 0x0260_0000..0x0267_FFFF (bank 1, 512 KiB).
                    let bank = ((addr & 0x0020_0000) >> 2) as usize;
                    let off = (addr & 0x0007_FFFF) as usize;
                    Some((bank | off) & (SATURN_CART_RAM_1M_BYTES - 1))
                } else {
                    None
                }
            }
            SaturnCartSlot::Ram4M => {
                if (0x0240_0000..=0x027F_FFFF).contains(&addr) && !self.ext_ram.is_empty() {
                    Some((addr & 0x003F_FFFF) as usize)
                } else {
                    None
                }
            }
            _ => None,
        }
    }

    #[inline]
    pub fn read_cs0_u8(&self, addr: u32) -> u8 {
        if let Some(off) = self.map_cs0_ext_ram_offset(addr) {
            return self.ext_ram[off];
        }
        if self.active_cart == SaturnCartSlot::Rom && !self.cart_rom.is_empty() {
            let off = ((addr - 0x0200_0000) as usize) % self.cart_rom.len();
            return self.cart_rom[off];
        }
        0xFF
    }

    #[inline]
    pub fn write_cs0_u8(&mut self, addr: u32, val: u8) -> Option<usize> {
        if let Some(off) = self.map_cs0_ext_ram_offset(addr) {
            self.ext_ram[off] = val;
            return Some(off);
        }
        None
    }

    // ---- Cartridge CS1 (`0x0400_0000..=0x04FF_FFFF`: Backup RAM Cart + Cart ID at 0x04FF_FFFF) ----

    #[inline]
    pub fn read_cs1_u8(&self, addr: u32) -> u8 {
        if addr == 0x04FF_FFFF || (addr & 0x00FF_FFFE) == 0x00FF_FFFE {
            return if (addr & 1) != 0 {
                self.cart_id()
            } else {
                0xFF
            };
        }
        match self.active_cart {
            SaturnCartSlot::Bup512K | SaturnCartSlot::Bup4M if !self.cart_bup.is_empty() => {
                if (addr & 1) == 0 {
                    0xFF
                } else {
                    let idx = ((addr.wrapping_sub(0x0400_0000) >> 1) as usize) % self.cart_bup.len();
                    self.cart_bup[idx]
                }
            }
            _ => 0xFF,
        }
    }

    #[inline]
    pub fn write_cs1_u8(&mut self, addr: u32, val: u8) {
        if matches!(
            self.active_cart,
            SaturnCartSlot::Bup512K | SaturnCartSlot::Bup4M
        ) && !self.cart_bup.is_empty()
            && (addr & 1) != 0
            && addr < 0x04FF_FF00
        {
            let idx = ((addr.wrapping_sub(0x0400_0000) >> 1) as usize) % self.cart_bup.len();
            if self.cart_bup[idx] != val {
                self.cart_bup[idx] = val;
                self.cart_bup_dirty = true;
            }
        }
    }

    // ---- Clean-Room `BUP_*` HLE Backup RAM Filesystem Operations ----

    /// Returns `(total_blocks, free_blocks, block_size)` for device `dev` (`0` = Internal, `1` = Cart).
    pub fn bup_stat(&self, dev: u32) -> Option<(u32, u32, u32)> {
        let (buf, bsz) = self.bup_device_slice(dev)?;
        let total = (buf.len() / bsz) as u32;
        if !is_backup_ram_formatted(buf) || total <= 2 {
            return Some((total, 0, bsz as u32));
        }
        let mut used = 2u32;
        for blk in 2..total as usize {
            let base = blk * bsz;
            if buf[base] != 0 || buf[base + 1] != 0 {
                used += 1;
            }
        }
        Some((total, total.saturating_sub(used), bsz as u32))
    }

    /// Formats backup device `dev` (`0` = Internal `32 KiB`, `1` = Cart Backup RAM).
    pub fn bup_format(&mut self, dev: u32) -> bool {
        match dev {
            0 => {
                format_backup_ram(&mut self.internal_bup, BUP_INT_BLOCK_SIZE);
                self.internal_dirty = true;
                true
            }
            1 if matches!(
                self.active_cart,
                SaturnCartSlot::Bup512K | SaturnCartSlot::Bup4M
            ) && !self.cart_bup.is_empty() =>
            {
                let bsz = if self.cart_bup.len() >= SATURN_BUP_CART_4M_BYTES {
                    BUP_CART_4M_BLOCK_SIZE
                } else {
                    BUP_CART_512K_BLOCK_SIZE
                };
                format_backup_ram(&mut self.cart_bup, bsz);
                self.cart_bup_dirty = true;
                true
            }
            _ => false,
        }
    }

    /// Writes a simple clean-room contiguous save file to backup device `dev` (`0` or `1`).
    pub fn bup_write_file(
        &mut self,
        dev: u32,
        name: &[u8],
        comment: &[u8],
        language: u8,
        date: u32,
        payload: &[u8],
    ) -> Result<u16, i32> {
        let bsz = match dev {
            0 => BUP_INT_BLOCK_SIZE,
            1 if matches!(
                self.active_cart,
                SaturnCartSlot::Bup512K | SaturnCartSlot::Bup4M
            ) && !self.cart_bup.is_empty() =>
            {
                if self.cart_bup.len() >= SATURN_BUP_CART_4M_BYTES {
                    BUP_CART_4M_BLOCK_SIZE
                } else {
                    BUP_CART_512K_BLOCK_SIZE
                }
            }
            _ => return Err(-1), // BUP_NON
        };

        let _ = self.bup_delete_file(dev, name);

        let buf = match dev {
            0 => &mut self.internal_bup,
            1 => &mut self.cart_bup,
            _ => return Err(-1),
        };
        if !is_backup_ram_formatted(buf) {
            return Err(-2); // BUP_UNFORMAT
        }
        let total_blocks = buf.len() / bsz;
        let payload_per_head = bsz.saturating_sub(36);
        let payload_per_cont = bsz.saturating_sub(4);
        let needed_blocks = if payload.len() <= payload_per_head {
            1
        } else {
            1 + (payload.len() - payload_per_head).div_ceil(payload_per_cont)
        };

        // Find `needed_blocks` free blocks starting from block 2.
        let mut free_list = Vec::with_capacity(needed_blocks);
        for blk in 2..total_blocks {
            let base = blk * bsz;
            if buf[base] == 0 && buf[base + 1] == 0 {
                free_list.push(blk as u16);
                if free_list.len() == needed_blocks {
                    break;
                }
            }
        }
        if free_list.len() < needed_blocks {
            return Err(-3); // BUP_NO_SPACE
        }

        let start_blk = free_list[0];
        let head = (start_blk as usize) * bsz;
        buf[head..head + bsz].fill(0);
        // Header marker 0x80000000 (occupied start block)
        buf[head] = 0x80;
        buf[head + 1] = 0x00;
        buf[head + 2] = 0x00;
        buf[head + 3] = 0x00;
        let nlen = name.len().min(11);
        buf[head + 4..head + 4 + nlen].copy_from_slice(&name[..nlen]);
        buf[head + 15] = language;
        let clen = comment.len().min(10);
        buf[head + 16..head + 16 + clen].copy_from_slice(&comment[..clen]);
        buf[head + 26..head + 30].copy_from_slice(&date.to_be_bytes());
        buf[head + 30..head + 34].copy_from_slice(&(payload.len() as u32).to_be_bytes());
        let next0 = free_list.get(1).copied().unwrap_or(0);
        buf[head + 34..head + 36].copy_from_slice(&next0.to_be_bytes());

        let mut cursor = 0usize;
        let first_chunk = payload.len().min(payload_per_head);
        buf[head + 36..head + 36 + first_chunk].copy_from_slice(&payload[..first_chunk]);
        cursor += first_chunk;

        for idx in 1..free_list.len() {
            let blk = free_list[idx] as usize;
            let base = blk * bsz;
            buf[base..base + bsz].fill(0);
            let next_blk = free_list.get(idx + 1).copied().unwrap_or(0);
            buf[base] = 0x40; // continuation block marker
            buf[base + 1] = 0x00;
            buf[base + 2..base + 4].copy_from_slice(&next_blk.to_be_bytes());
            let take = (payload.len() - cursor).min(payload_per_cont);
            buf[base + 4..base + 4 + take].copy_from_slice(&payload[cursor..cursor + take]);
            cursor += take;
        }

        if dev == 0 {
            self.internal_dirty = true;
        } else {
            self.cart_bup_dirty = true;
        }
        Ok(start_blk)
    }

    /// Reads a save file payload by `name` from backup device `dev` (`0` or `1`).
    pub fn bup_read_file(&self, dev: u32, name: &[u8]) -> Option<Vec<u8>> {
        let (buf, bsz) = self.bup_device_slice(dev)?;
        let entry = Self::find_bup_entry(buf, bsz, name)?;
        let total_blocks = buf.len() / bsz;
        let target_len = entry.data_size as usize;
        let mut out = Vec::with_capacity(target_len);

        let head = (entry.start_block as usize) * bsz;
        let payload_per_head = bsz.saturating_sub(36);
        let first = target_len.min(payload_per_head);
        out.extend_from_slice(&buf[head + 36..head + 36 + first]);

        let mut next = u16::from_be_bytes([buf[head + 34], buf[head + 35]]) as usize;
        let payload_per_cont = bsz.saturating_sub(4);
        let mut guard = 0usize;
        while out.len() < target_len && next >= 2 && next < total_blocks && guard < total_blocks {
            guard += 1;
            let base = next * bsz;
            let take = (target_len - out.len()).min(payload_per_cont);
            out.extend_from_slice(&buf[base + 4..base + 4 + take]);
            next = u16::from_be_bytes([buf[base + 2], buf[base + 3]]) as usize;
        }
        Some(out)
    }

    /// Deletes a save file by `name` from backup device `dev` (`0` or `1`).
    pub fn bup_delete_file(&mut self, dev: u32, name: &[u8]) -> bool {
        let (buf, bsz) = match dev {
            0 => (&mut self.internal_bup, BUP_INT_BLOCK_SIZE),
            1 if matches!(
                self.active_cart,
                SaturnCartSlot::Bup512K | SaturnCartSlot::Bup4M
            ) && !self.cart_bup.is_empty() =>
            {
                let b = if self.cart_bup.len() >= SATURN_BUP_CART_4M_BYTES {
                    BUP_CART_4M_BLOCK_SIZE
                } else {
                    BUP_CART_512K_BLOCK_SIZE
                };
                (&mut self.cart_bup, b)
            }
            _ => return false,
        };
        let Some(entry) = Self::find_bup_entry(buf, bsz, name) else {
            return false;
        };
        let total_blocks = buf.len() / bsz;
        let head = (entry.start_block as usize) * bsz;
        let mut next = u16::from_be_bytes([buf[head + 34], buf[head + 35]]) as usize;
        buf[head..head + bsz].fill(0);
        let mut guard = 0usize;
        while next >= 2 && next < total_blocks && guard < total_blocks {
            guard += 1;
            let base = next * bsz;
            next = u16::from_be_bytes([buf[base + 2], buf[base + 3]]) as usize;
            buf[base..base + bsz].fill(0);
        }
        if dev == 0 {
            self.internal_dirty = true;
        } else {
            self.cart_bup_dirty = true;
        }
        true
    }

    fn bup_device_slice(&self, dev: u32) -> Option<(&[u8], usize)> {
        match dev {
            0 => Some((&self.internal_bup, BUP_INT_BLOCK_SIZE)),
            1 if matches!(
                self.active_cart,
                SaturnCartSlot::Bup512K | SaturnCartSlot::Bup4M
            ) && !self.cart_bup.is_empty() =>
            {
                let bsz = if self.cart_bup.len() >= SATURN_BUP_CART_4M_BYTES {
                    BUP_CART_4M_BLOCK_SIZE
                } else {
                    BUP_CART_512K_BLOCK_SIZE
                };
                Some((&self.cart_bup, bsz))
            }
            _ => None,
        }
    }

    /// Lists all save files matching `prefix` (empty prefix matches every file) on `dev` (`0` or `1`).
    pub fn bup_list_dir(&self, dev: u32, prefix: &[u8]) -> Option<Vec<BupFileEntry>> {
        let (buf, bsz) = self.bup_device_slice(dev)?;
        if !is_backup_ram_formatted(buf) {
            return None;
        }
        let total_blocks = buf.len() / bsz;
        let mut out = Vec::new();
        for blk in 2..total_blocks {
            let head = blk * bsz;
            if buf[head] == 0x80 {
                let raw_name = &buf[head + 4..head + 15];
                let name_len = raw_name.iter().position(|&b| b == 0).unwrap_or(11);
                if !prefix.is_empty() && !raw_name[..name_len].starts_with(prefix) {
                    continue;
                }
                let mut filename = [0u8; 12];
                filename[..11].copy_from_slice(raw_name);
                let mut comment = [0u8; 11];
                comment[..10].copy_from_slice(&buf[head + 16..head + 26]);
                let language = buf[head + 15];
                let date = u32::from_be_bytes([
                    buf[head + 26],
                    buf[head + 27],
                    buf[head + 28],
                    buf[head + 29],
                ]);
                let data_size = u32::from_be_bytes([
                    buf[head + 30],
                    buf[head + 31],
                    buf[head + 32],
                    buf[head + 33],
                ]);
                let mut block_count = 1u16;
                let mut next = u16::from_be_bytes([buf[head + 34], buf[head + 35]]) as usize;
                let mut guard = 0usize;
                while next >= 2 && next < total_blocks && guard < total_blocks {
                    guard += 1;
                    block_count = block_count.saturating_add(1);
                    let base = next * bsz;
                    next = u16::from_be_bytes([buf[base + 2], buf[base + 3]]) as usize;
                }
                out.push(BupFileEntry {
                    filename,
                    comment,
                    language,
                    date,
                    data_size,
                    start_block: blk as u16,
                    block_count,
                });
            }
        }
        Some(out)
    }

    fn find_bup_entry(buf: &[u8], bsz: usize, name: &[u8]) -> Option<BupFileEntry> {
        if !is_backup_ram_formatted(buf) {
            return None;
        }
        let mut want = [0u8; 11];
        let nlen = name.len().min(11);
        want[..nlen].copy_from_slice(&name[..nlen]);
        let total_blocks = buf.len() / bsz;

        for blk in 2..total_blocks {
            let head = blk * bsz;
            if buf[head] == 0x80 && buf[head + 4..head + 15] == want {
                let mut filename = [0u8; 12];
                filename[..11].copy_from_slice(&buf[head + 4..head + 15]);
                let mut comment = [0u8; 11];
                comment[..10].copy_from_slice(&buf[head + 16..head + 26]);
                let language = buf[head + 15];
                let date = u32::from_be_bytes([
                    buf[head + 26],
                    buf[head + 27],
                    buf[head + 28],
                    buf[head + 29],
                ]);
                let data_size = u32::from_be_bytes([
                    buf[head + 30],
                    buf[head + 31],
                    buf[head + 32],
                    buf[head + 33],
                ]);
                let mut block_count = 1u16;
                let mut next = u16::from_be_bytes([buf[head + 34], buf[head + 35]]) as usize;
                let mut guard = 0usize;
                while next >= 2 && next < total_blocks && guard < total_blocks {
                    guard += 1;
                    block_count = block_count.saturating_add(1);
                    let base = next * bsz;
                    next = u16::from_be_bytes([buf[base + 2], buf[base + 3]]) as usize;
                }
                return Some(BupFileEntry {
                    filename,
                    comment,
                    language,
                    date,
                    data_size,
                    start_block: blk as u16,
                    block_count,
                });
            }
        }
        None
    }
}
