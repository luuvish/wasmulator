// SPDX-License-Identifier: MIT
//! Sega Mega-CD / Sega CD Backup RAM (BRAM) Persistence Subsystem:
//! - **Internal `8 KiB` Backup RAM** (`media_slots::BRAM_INTERNAL = 1`, mapped on Sub 68k
//!   `$FE0000..=$FE3FFF` odd bytes).
//! - **Optional `128 KiB` Backup RAM Cartridge** (`media_slots::BRAM_CART = 2`, mapped on Main
//!   68k `$400000..=$400001` size ID `0x04`, `$600000..=$63FFFF` odd bytes, `$700000..=$7FFFFF`
//!   write-protect register).
//! - Standard Sega Mega-CD 64-byte block formatting (`SEGA_CD_ROM` / `RAM_CARTRIDGE___` footer)
//!   and clean-room file directory operations consumed by `_BURAM` (`$005F16`) HLE stubs.

use serde::{Deserialize, Serialize};
use wasmulator_core_api::{BlockStorage, CoreError};

use crate::profile::{MCD_BRAM_CART_BYTES, MCD_BRAM_INTERNAL_BYTES};

/// Standard Sega Mega-CD BRAM block size (`64` bytes).
pub const BRAM_BLOCK_SIZE: usize = 64;

/// Standard sequential Sega Mega-CD `_BURAM` file record header size (`32` bytes).
pub const BRAM_RECORD_HEADER_SIZE: usize = 32;

/// Size ID byte returned at Main 68k `$400001` for a `128 KiB` Backup RAM Cartridge (`8 KiB << 4`).
pub const BRAM_CART_SIZE_ID_128K: u8 = 0x04;

/// Standard Sega Mega-CD formatted BRAM signature string at `len - 0x20` (official `01 00` version).
pub const BRAM_FORMAT_MAGIC_A: &[u8; 16] = b"SEGA_CD_ROM\x00\x01\x00\x00\x00";
/// Standard Sega Mega-CD formatted BRAM signature string at `len - 0x10`.
pub const BRAM_FORMAT_MAGIC_B: &[u8; 16] = b"RAM_CARTRIDGE___";

/// Maximum file name length in a Sega Mega-CD BRAM directory entry (`11` ASCII bytes).
pub const BRAM_FILENAME_LEN: usize = 11;

/// Clean-room metadata for one file stored in a Sega Mega-CD BRAM volume.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BramFileEntry {
    pub name: [u8; BRAM_FILENAME_LEN],
    /// Storage mode (`0x00` = uncompressed 64-byte blocks, `0xFF` = protected/raw).
    pub mode: u8,
    /// Starting 32-byte record index inside the BRAM volume.
    pub start_block: u16,
    /// File payload size in 64-byte blocks.
    pub block_count: u16,
}

/// Formats a Sega Mega-CD BRAM buffer (`8 KiB` internal or `128 KiB` cart) with the official
/// 64-byte volume footer block so both HLE `_BURAM` and BYO BIOS recognize it as a valid empty
/// volume (`free_blocks = (len / 64) - 1`: `0x007F` for 8 KiB, `0x07FF` for 128 KiB).
pub fn format_bram(buf: &mut [u8]) {
    buf.fill(0);
    if buf.len() < BRAM_BLOCK_SIZE * 2 {
        return;
    }
    let total_blocks = (buf.len() / BRAM_BLOCK_SIZE) as u16;
    // Reserve only the final 64-byte volume footer block matching official Sega CD BIOS format.
    let free_blocks = total_blocks.saturating_sub(1);
    let footer = buf.len() - BRAM_BLOCK_SIZE;

    // +0x00..+0x0F: 11 underscores + NUL + block size marker (`0x0000_0040`)
    buf[footer..footer + 11].fill(b'_');
    buf[footer + 11] = 0x00;
    buf[footer + 12..footer + 16].copy_from_slice(&[0x00, 0x00, 0x00, 0x40]);

    // +0x10..+0x17: four redundant copies of `free_blocks` (big-endian u16)
    let fb = free_blocks.to_be_bytes();
    for slot in 0..4 {
        let off = footer + 0x10 + slot * 2;
        buf[off] = fb[0];
        buf[off + 1] = fb[1];
    }
    // +0x18..+0x1F: four redundant copies of `file_count` (`0x0000`)
    buf[footer + 0x18..footer + 0x20].fill(0);

    // +0x20..+0x3F: official Sega Mega-CD BRAM identification strings (`SEGA_CD_ROM\0\x01\0\0\0`)
    buf[footer + 0x20..footer + 0x30].copy_from_slice(BRAM_FORMAT_MAGIC_A);
    buf[footer + 0x30..footer + 0x40].copy_from_slice(BRAM_FORMAT_MAGIC_B);
}

/// Returns `true` when `buf` carries the official Sega Mega-CD formatted BRAM footer signature.
pub fn is_bram_formatted(buf: &[u8]) -> bool {
    if buf.len() < BRAM_BLOCK_SIZE * 2 {
        return false;
    }
    let footer = buf.len() - BRAM_BLOCK_SIZE;
    &buf[footer + 0x20..footer + 0x30] == BRAM_FORMAT_MAGIC_A
        && &buf[footer + 0x30..footer + 0x40] == BRAM_FORMAT_MAGIC_B
}

/// Exclusive byte end of the sequential file record region (immediately before the 64-byte footer).
#[inline]
fn data_area_end(buf: &[u8]) -> usize {
    buf.len().saturating_sub(BRAM_BLOCK_SIZE)
}

struct ScannedRecord {
    entry: BramFileEntry,
    record_start: usize,
    payload_start: usize,
    payload_len: usize,
    record_end: usize,
}

/// Walks sequential 32-byte-header `_BURAM` file records starting from byte offset `0`.
/// Returns `(records, used_bytes)`.
fn scan_records(buf: &[u8]) -> (Vec<ScannedRecord>, usize) {
    if !is_bram_formatted(buf) {
        return (Vec::new(), 0);
    }
    let limit = data_area_end(buf);
    let mut cursor = 0usize;
    let mut records = Vec::new();
    while cursor + BRAM_RECORD_HEADER_SIZE <= limit {
        if buf[cursor] == 0 {
            break;
        }
        let mut name = [0u8; BRAM_FILENAME_LEN];
        name.copy_from_slice(&buf[cursor..cursor + BRAM_FILENAME_LEN]);
        let mode = buf[cursor + 11];
        let block_count = u16::from_be_bytes([buf[cursor + 14], buf[cursor + 15]]);
        if block_count == 0 {
            break;
        }
        let payload_start = cursor + BRAM_RECORD_HEADER_SIZE;
        let payload_len = usize::from(block_count) * BRAM_BLOCK_SIZE;
        let Some(record_end) = payload_start.checked_add(payload_len) else {
            break;
        };
        if record_end > limit {
            break;
        }
        records.push(ScannedRecord {
            entry: BramFileEntry {
                name,
                mode,
                start_block: (cursor / BRAM_RECORD_HEADER_SIZE) as u16,
                block_count,
            },
            record_start: cursor,
            payload_start,
            payload_len,
            record_end,
        });
        cursor = record_end;
    }
    (records, cursor)
}

fn write_record_header(
    buf: &mut [u8],
    off: usize,
    name: &[u8; BRAM_FILENAME_LEN],
    mode: u8,
    block_count: u16,
) {
    buf[off..off + BRAM_RECORD_HEADER_SIZE].fill(0);
    buf[off..off + BRAM_FILENAME_LEN].copy_from_slice(name);
    buf[off + 11] = mode;
    let start_unit = (off / BRAM_RECORD_HEADER_SIZE) as u16;
    buf[off + 12..off + 14].copy_from_slice(&start_unit.to_be_bytes());
    let bc = block_count.to_be_bytes();
    buf[off + 14..off + 16].copy_from_slice(&bc);
    // Redundant 4× BE block-count copies in +0x10..+0x17 matching official Sega BRAM style.
    for slot in 0..4 {
        let p = off + 0x10 + slot * 2;
        buf[p] = bc[0];
        buf[p + 1] = bc[1];
    }
}

fn update_footer_counts(buf: &mut [u8]) {
    if !is_bram_formatted(buf) {
        return;
    }
    let (records, used_bytes) = scan_records(buf);
    let free_blocks = (data_area_end(buf).saturating_sub(used_bytes) / BRAM_BLOCK_SIZE) as u16;
    let file_count = records.len() as u16;
    let footer = buf.len() - BRAM_BLOCK_SIZE;

    let fb = free_blocks.to_be_bytes();
    for slot in 0..4 {
        let off = footer + 0x10 + slot * 2;
        buf[off] = fb[0];
        buf[off + 1] = fb[1];
    }
    let fc = file_count.to_be_bytes();
    for slot in 0..4 {
        let off = footer + 0x18 + slot * 2;
        buf[off] = fc[0];
        buf[off + 1] = fc[1];
    }
}

/// Lists all active files in a formatted Sega Mega-CD BRAM volume.
pub fn bram_list_files(buf: &[u8]) -> Vec<BramFileEntry> {
    scan_records(buf).0.into_iter().map(|r| r.entry).collect()
}

/// Returns `(free_blocks, file_count)` for a formatted BRAM volume.
pub fn bram_stats(buf: &[u8]) -> (u16, u16) {
    if !is_bram_formatted(buf) {
        return (0, 0);
    }
    let (records, used_bytes) = scan_records(buf);
    let free = (data_area_end(buf).saturating_sub(used_bytes) / BRAM_BLOCK_SIZE) as u16;
    (free, records.len() as u16)
}

/// Searches a formatted BRAM volume for a file with exact 11-byte `name`.
pub fn bram_find_file(buf: &[u8], name: &[u8; BRAM_FILENAME_LEN]) -> Option<BramFileEntry> {
    bram_list_files(buf).into_iter().find(|e| &e.name == name)
}

/// Reads the raw block payload of `name` from a formatted BRAM volume.
pub fn bram_read_file(buf: &[u8], name: &[u8; BRAM_FILENAME_LEN]) -> Option<(u8, Vec<u8>)> {
    let (records, _) = scan_records(buf);
    let rec = records.into_iter().find(|r| &r.entry.name == name)?;
    Some((
        rec.entry.mode,
        buf[rec.payload_start..rec.payload_start + rec.payload_len].to_vec(),
    ))
}

/// Deletes `name` from a formatted BRAM volume, compacting subsequent sequential records and
/// updating all four redundant `free_blocks` and `file_count` footer copies.
pub fn bram_delete_file(buf: &mut [u8], name: &[u8; BRAM_FILENAME_LEN]) -> bool {
    if !is_bram_formatted(buf) {
        return false;
    }
    let (records, used_bytes) = scan_records(buf);
    let Some(pos) = records.iter().position(|r| &r.entry.name == name) else {
        return false;
    };
    let rec_start = records[pos].record_start;
    let rec_end = records[pos].record_end;
    let removed_len = rec_end - rec_start;
    let new_used = used_bytes - removed_len;

    if rec_end < used_bytes {
        buf.copy_within(rec_end..used_bytes, rec_start);
    }
    buf[new_used..used_bytes].fill(0);

    // Refresh `start_block` header metadata on shifted records.
    for rec in records.iter().skip(pos + 1) {
        let shifted_start = rec.record_start - removed_len;
        let start_unit = (shifted_start / BRAM_RECORD_HEADER_SIZE) as u16;
        buf[shifted_start + 12..shifted_start + 14].copy_from_slice(&start_unit.to_be_bytes());
    }

    update_footer_counts(buf);
    true
}

/// Writes (or replaces) a sequential 32-byte-header file record in a formatted BRAM volume,
/// padding payload to a 64-byte block boundary. Returns `Some(blocks_written)` or `None` if out
/// of space or unformatted.
pub fn bram_write_file(
    buf: &mut [u8],
    name: &[u8; BRAM_FILENAME_LEN],
    mode: u8,
    data: &[u8],
) -> Option<u16> {
    if !is_bram_formatted(buf) || name[0] == 0 {
        return None;
    }

    let blocks_needed = data.len().div_ceil(BRAM_BLOCK_SIZE).max(1);
    let payload_len = blocks_needed.checked_mul(BRAM_BLOCK_SIZE)?;
    let record_len = BRAM_RECORD_HEADER_SIZE.checked_add(payload_len)?;
    let limit = data_area_end(buf);

    let (records, used_bytes) = scan_records(buf);
    let existing_len = records
        .iter()
        .find(|r| &r.entry.name == name)
        .map_or(0, |r| r.record_end - r.record_start);
    let projected_used = used_bytes.saturating_sub(existing_len);
    if projected_used.checked_add(record_len)? > limit {
        return None;
    }

    if existing_len > 0 {
        let _ = bram_delete_file(buf, name);
    }

    let (_, append_off) = scan_records(buf);
    if append_off.checked_add(record_len)? > limit {
        return None;
    }

    write_record_header(buf, append_off, name, mode, blocks_needed as u16);
    let payload_start = append_off + BRAM_RECORD_HEADER_SIZE;
    buf[payload_start..payload_start + payload_len].fill(0);
    let copy_len = data.len().min(payload_len);
    buf[payload_start..payload_start + copy_len].copy_from_slice(&data[..copy_len]);

    update_footer_counts(buf);
    Some(blocks_needed as u16)
}

/// Deterministic guest-only SaveState snapshot of Internal & Cart Backup RAM.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct McdBramSaveState {
    pub internal: Vec<u8>,
    pub cart: Vec<u8>,
    pub cart_enabled: bool,
    pub cart_write_enabled: bool,
}

/// Unified Mega-CD Backup RAM manager (Internal `8 KiB` + Optional `128 KiB` Cartridge).
pub struct McdBram {
    /// Internal `8 KiB` Backup RAM (`$FE0000..=$FE3FFF` odd bytes on Sub 68k).
    pub internal: Box<[u8; MCD_BRAM_INTERNAL_BYTES]>,
    /// Optional `128 KiB` Backup RAM Cartridge (`$600000..=$63FFFF` odd bytes on Main 68k).
    pub cart: Box<[u8; MCD_BRAM_CART_BYTES]>,
    /// Whether the `128 KiB` Backup RAM Cartridge is inserted.
    pub cart_enabled: bool,
    /// Cartridge RAM write-protect latch (`$7FFFFF` bit 0: `true` = writable).
    pub cart_write_enabled: bool,
    /// Dirty tracking flags for debounced OPFS / host persistence.
    pub internal_dirty: bool,
    pub cart_dirty: bool,
    /// Optional host `BlockStorage` backing for slot `1` (`BRAM_INTERNAL`).
    internal_storage: Option<Box<dyn BlockStorage>>,
    /// Optional host `BlockStorage` backing for slot `2` (`BRAM_CART`).
    cart_storage: Option<Box<dyn BlockStorage>>,
}

impl McdBram {
    pub fn new(cart_enabled: bool) -> Self {
        let mut internal = Box::new([0u8; MCD_BRAM_INTERNAL_BYTES]);
        let mut cart = Box::new([0u8; MCD_BRAM_CART_BYTES]);
        format_bram(internal.as_mut_slice());
        format_bram(cart.as_mut_slice());
        Self {
            internal,
            cart,
            cart_enabled,
            cart_write_enabled: false,
            internal_dirty: false,
            cart_dirty: false,
            internal_storage: None,
            cart_storage: None,
        }
    }

    /// Resets volatile cartridge write-protect register while preserving battery-backed RAM.
    pub fn reset(&mut self) {
        self.cart_write_enabled = false;
    }

    /// Ensures both volumes are formatted if currently all-zero (blank fresh battery RAM).
    pub fn ensure_formatted(&mut self) {
        if self.internal.iter().all(|&b| b == 0) {
            format_bram(self.internal.as_mut_slice());
        }
        if self.cart.iter().all(|&b| b == 0) {
            format_bram(self.cart.as_mut_slice());
        }
    }

    /// Returns `true` if either Internal BRAM or Cart BRAM has unsaved writes.
    #[inline]
    pub const fn is_dirty(&self) -> bool {
        self.internal_dirty || self.cart_dirty
    }

    // ---- Sub 68k Internal BRAM (`$FE0000..=$FE3FFF`, odd bytes) ----

    #[inline]
    pub fn read_internal8(&self, addr: u32) -> u8 {
        if (addr & 1) == 0 {
            0x00
        } else {
            let idx = ((addr >> 1) as usize) & (MCD_BRAM_INTERNAL_BYTES - 1);
            self.internal[idx]
        }
    }

    #[inline]
    pub fn write_internal8(&mut self, addr: u32, val: u8) {
        if (addr & 1) != 0 {
            let idx = ((addr >> 1) as usize) & (MCD_BRAM_INTERNAL_BYTES - 1);
            if self.internal[idx] != val {
                self.internal[idx] = val;
                self.internal_dirty = true;
            }
        }
    }

    // ---- Main 68k Backup RAM Cartridge (`$400000..=$7FFFFF`) ----

    #[inline]
    pub fn read_cart8(&self, addr: u32) -> u8 {
        if !self.cart_enabled {
            return 0xFF;
        }
        let a = addr & 0x00FF_FFFF;
        match a {
            0x40_0000..=0x5F_FFFF => {
                if (a & 1) == 1 {
                    BRAM_CART_SIZE_ID_128K
                } else {
                    0x00
                }
            }
            0x60_0000..=0x6F_FFFF => {
                if (a & 1) == 1 {
                    let idx = ((a >> 1) as usize) & (MCD_BRAM_CART_BYTES - 1);
                    self.cart[idx]
                } else {
                    0x00
                }
            }
            0x70_0000..=0x7F_FFFF => {
                if (a & 1) == 1 {
                    u8::from(self.cart_write_enabled)
                } else {
                    0x00
                }
            }
            _ => 0xFF,
        }
    }

    #[inline]
    pub fn write_cart8(&mut self, addr: u32, val: u8) {
        if !self.cart_enabled {
            return;
        }
        let a = addr & 0x00FF_FFFF;
        match a {
            0x60_0000..=0x6F_FFFF => {
                if (a & 1) == 1 && self.cart_write_enabled {
                    let idx = ((a >> 1) as usize) & (MCD_BRAM_CART_BYTES - 1);
                    if self.cart[idx] != val {
                        self.cart[idx] = val;
                        self.cart_dirty = true;
                    }
                }
            }
            0x70_0000..=0x7F_FFFF if (a & 1) == 1 => {
                self.cart_write_enabled = (val & 0x01) != 0;
            }
            _ => {}
        }
    }

    // ---- Host BlockStorage Persistence (Slots 1 & 2) ----

    /// Mounts persistent host storage for Internal `8 KiB` BRAM (slot `1`).
    pub fn mount_internal_storage(
        &mut self,
        mut storage: Box<dyn BlockStorage>,
    ) -> Result<(), CoreError> {
        let raw = storage.read_all()?;
        self.internal.fill(0);
        if raw.is_empty() || raw.iter().all(|&b| b == 0) {
            format_bram(self.internal.as_mut_slice());
        } else {
            let n = raw.len().min(MCD_BRAM_INTERNAL_BYTES);
            self.internal[..n].copy_from_slice(&raw[..n]);
        }
        self.internal_storage = Some(storage);
        self.internal_dirty = false;
        Ok(())
    }

    /// Mounts persistent host storage for `128 KiB` Backup RAM Cartridge (slot `2`).
    pub fn mount_cart_storage(
        &mut self,
        mut storage: Box<dyn BlockStorage>,
    ) -> Result<(), CoreError> {
        let raw = storage.read_all()?;
        self.cart.fill(0);
        if raw.is_empty() || raw.iter().all(|&b| b == 0) {
            format_bram(self.cart.as_mut_slice());
        } else {
            let n = raw.len().min(MCD_BRAM_CART_BYTES);
            self.cart[..n].copy_from_slice(&raw[..n]);
        }
        self.cart_storage = Some(storage);
        self.cart_dirty = false;
        Ok(())
    }

    pub fn eject_internal_storage(&mut self) -> Result<(), CoreError> {
        let _ = self.flush_internal();
        self.internal_storage = None;
        Ok(())
    }

    pub fn eject_cart_storage(&mut self) -> Result<(), CoreError> {
        let _ = self.flush_cart();
        self.cart_storage = None;
        Ok(())
    }

    pub fn flush_internal(&mut self) -> Result<(), CoreError> {
        if self.internal_dirty {
            if let Some(st) = self.internal_storage.as_mut() {
                if st.is_writable() {
                    let _ = st.write_at(0, self.internal.as_slice())?;
                    st.flush()?;
                }
            }
            self.internal_dirty = false;
        }
        Ok(())
    }

    pub fn flush_cart(&mut self) -> Result<(), CoreError> {
        if self.cart_dirty {
            if let Some(st) = self.cart_storage.as_mut() {
                if st.is_writable() {
                    let _ = st.write_at(0, self.cart.as_slice())?;
                    st.flush()?;
                }
            }
            self.cart_dirty = false;
        }
        Ok(())
    }

    pub fn flush_all(&mut self) -> Result<(), CoreError> {
        self.flush_internal()?;
        self.flush_cart()?;
        Ok(())
    }

    pub fn export_internal_bytes(&self) -> Vec<u8> {
        self.internal.to_vec()
    }

    pub fn export_cart_bytes(&self) -> Vec<u8> {
        if self.cart_enabled {
            self.cart.to_vec()
        } else {
            Vec::new()
        }
    }

    // ---- SaveState ----

    pub fn save_state(&self) -> McdBramSaveState {
        McdBramSaveState {
            internal: self.internal.to_vec(),
            cart: self.cart.to_vec(),
            cart_enabled: self.cart_enabled,
            cart_write_enabled: self.cart_write_enabled,
        }
    }

    pub fn load_state(&mut self, st: &McdBramSaveState) {
        self.internal.fill(0);
        let n_int = st.internal.len().min(MCD_BRAM_INTERNAL_BYTES);
        self.internal[..n_int].copy_from_slice(&st.internal[..n_int]);

        self.cart.fill(0);
        let n_cart = st.cart.len().min(MCD_BRAM_CART_BYTES);
        self.cart[..n_cart].copy_from_slice(&st.cart[..n_cart]);

        self.cart_enabled = st.cart_enabled;
        self.cart_write_enabled = st.cart_write_enabled;
    }
}
