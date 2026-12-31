// SPDX-License-Identifier: MIT
//! Nintendo Virtual Boy Cartridge Battery SRAM (`$0600_0000..$06FF_FFFF`, `8 KiB` – `64 KiB`)
//! persisted cleanly to media Slot 1 with auto-growing `flush_storage`.

use alloc::boxed::Box;
use alloc::vec;
use alloc::vec::Vec;
use serde::{Deserialize, Serialize};
use wasmulator_core_api::{BlockStorage, CoreError, StorageError};

/// Default Virtual Boy cartridge battery SRAM size (`8 KiB`).
pub const VB_SRAM_DEFAULT_BYTES: usize = 8 * 1024;

/// Maximum Virtual Boy cartridge battery SRAM size (`64 KiB`, matching `VB_SRAM_MASK = 0xFFFF`).
pub const VB_SRAM_MAX_BYTES: usize = 64 * 1024;

/// Serializable guest-only snapshot of [`VbSram`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct VbSramSaveState {
    pub active_len: u32,
    pub dirty: bool,
    pub data: Vec<u8>,
}

/// Battery-backed Virtual Boy Cartridge SRAM (`8 KiB` default, auto-expanding up to `64 KiB`).
pub struct VbSram {
    /// Full `64 KiB` backing array (`$0600_0000..$0600_FFFF`).
    pub data: Box<[u8; VB_SRAM_MAX_BYTES]>,
    /// Active persistent byte length (`8 KiB` default; auto-grows to `16/32/64 KiB` on write).
    pub active_len: usize,
    /// True if written since last flush/load.
    pub dirty: bool,
    /// Optional mounted writable host [`BlockStorage`] (Slot 1).
    pub storage: Option<Box<dyn BlockStorage>>,
}

impl Default for VbSram {
    fn default() -> Self {
        Self::new()
    }
}

impl VbSram {
    /// Constructs zero-initialized `8 KiB` active / `64 KiB` max battery SRAM.
    pub fn new() -> Self {
        Self {
            data: vec![0u8; VB_SRAM_MAX_BYTES]
                .into_boxed_slice()
                .try_into()
                .unwrap_or_else(|_| unreachable!()),
            active_len: VB_SRAM_DEFAULT_BYTES,
            dirty: false,
            storage: None,
        }
    }

    /// Rounds a byte length up to a canonical power-of-two SRAM size in `8 KiB..=64 KiB`.
    #[inline]
    pub const fn normalize_size(len: usize) -> usize {
        if len <= VB_SRAM_DEFAULT_BYTES {
            VB_SRAM_DEFAULT_BYTES
        } else if len <= 16 * 1024 {
            16 * 1024
        } else if len <= 32 * 1024 {
            32 * 1024
        } else {
            VB_SRAM_MAX_BYTES
        }
    }

    /// Clears SRAM contents back to zero (used only when explicitly resetting without persistence).
    pub fn clear(&mut self) {
        self.data.fill(0);
        self.active_len = VB_SRAM_DEFAULT_BYTES;
        self.dirty = false;
    }

    #[inline]
    fn ensure_len(&mut self, offset: usize) {
        if offset >= self.active_len {
            self.active_len = Self::normalize_size(offset + 1);
        }
    }

    /// Reads 1 byte from SRAM offset (`addr & 0xFFFF`).
    #[inline]
    pub fn read8(&self, offset: usize) -> u8 {
        self.data[offset & (VB_SRAM_MAX_BYTES - 1)]
    }

    /// Reads little-endian 16-bit halfword from SRAM offset.
    #[inline]
    pub fn read16(&self, offset: usize) -> u16 {
        let a = offset & (VB_SRAM_MAX_BYTES - 2);
        u16::from_le_bytes([self.data[a], self.data[a + 1]])
    }

    /// Reads little-endian 32-bit word from SRAM offset.
    #[inline]
    pub fn read32(&self, offset: usize) -> u32 {
        let a = offset & (VB_SRAM_MAX_BYTES - 4);
        u32::from_le_bytes([
            self.data[a],
            self.data[a + 1],
            self.data[a + 2],
            self.data[a + 3],
        ])
    }

    /// Writes 1 byte to SRAM offset, auto-growing `active_len` up to `64 KiB` and marking dirty.
    #[inline]
    pub fn write8(&mut self, offset: usize, val: u8) {
        let idx = offset & (VB_SRAM_MAX_BYTES - 1);
        self.ensure_len(idx);
        if self.data[idx] != val {
            self.data[idx] = val;
            self.dirty = true;
        }
    }

    /// Writes little-endian 16-bit halfword to SRAM offset.
    #[inline]
    pub fn write16(&mut self, offset: usize, val: u16) {
        let a = offset & (VB_SRAM_MAX_BYTES - 2);
        let bytes = val.to_le_bytes();
        self.ensure_len(a + 1);
        if self.data[a] != bytes[0] || self.data[a + 1] != bytes[1] {
            self.data[a] = bytes[0];
            self.data[a + 1] = bytes[1];
            self.dirty = true;
        }
    }

    /// Writes little-endian 32-bit word to SRAM offset.
    #[inline]
    pub fn write32(&mut self, offset: usize, val: u32) {
        let a = offset & (VB_SRAM_MAX_BYTES - 4);
        let bytes = val.to_le_bytes();
        self.ensure_len(a + 3);
        if self.data[a..a + 4] != bytes {
            self.data[a..a + 4].copy_from_slice(&bytes);
            self.dirty = true;
        }
    }

    /// Exports active persistent SRAM bytes (`8 KiB` – `64 KiB`).
    pub fn export_persistent_bytes(&self) -> Vec<u8> {
        self.data[..self.active_len].to_vec()
    }

    /// Loads persistent SRAM bytes (`8 KiB` – `64 KiB`), resetting `dirty = false`.
    pub fn load_persistent_bytes(&mut self, bytes: &[u8]) {
        if bytes.is_empty() {
            return;
        }
        let n = bytes.len().min(VB_SRAM_MAX_BYTES);
        self.data.fill(0);
        self.data[..n].copy_from_slice(&bytes[..n]);
        self.active_len = Self::normalize_size(n);
        self.dirty = false;
    }

    /// Mounts a host writable [`BlockStorage`] for Slot 1 (`SRAM`) and loads existing contents.
    pub fn mount_storage(&mut self, mut storage: Box<dyn BlockStorage>) -> Result<(), CoreError> {
        let existing = storage.read_all()?;
        if !existing.is_empty() {
            self.load_persistent_bytes(&existing);
        }
        self.storage = Some(storage);
        self.dirty = false;
        Ok(())
    }

    /// Flushes dirty SRAM writes back to mounted [`BlockStorage`].
    ///
    /// Attempts to write the full `active_len` (`8 KiB` – `64 KiB`) first so growable host
    /// storage expands automatically, falling back to fixed storage capacity only on
    /// [`StorageError::OutOfBounds`].
    pub fn flush_storage(&mut self) -> Result<(), CoreError> {
        if !self.dirty {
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
        self.dirty = false;
        Ok(())
    }

    /// Captures deterministic SaveState snapshot of active SRAM bytes.
    pub fn save_state(&self) -> VbSramSaveState {
        VbSramSaveState {
            active_len: self.active_len as u32,
            dirty: self.dirty,
            data: self.data[..self.active_len].to_vec(),
        }
    }

    /// Restores deterministic SaveState snapshot of SRAM bytes.
    pub fn load_state(&mut self, st: &VbSramSaveState) {
        self.data.fill(0);
        let n = st.data.len().min(VB_SRAM_MAX_BYTES);
        self.data[..n].copy_from_slice(&st.data[..n]);
        self.active_len = Self::normalize_size((st.active_len as usize).max(n));
        self.dirty = st.dirty;
    }
}
