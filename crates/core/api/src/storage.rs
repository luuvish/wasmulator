// SPDX-License-Identifier: MIT
//! Synchronous block storage and firmware provider contracts.

use alloc::collections::BTreeMap;
use alloc::string::{String, ToString};
use alloc::vec;
use alloc::vec::Vec;
use core::fmt;

/// Errors returned by [`BlockStorage`] implementations.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum StorageError {
    OutOfBounds {
        offset: u64,
        len: usize,
        capacity: u64,
    },
    ReadOnly,
    Io(String),
    CorruptedData(String),
    LockConflict,
    NotFound(String),
}

impl fmt::Display for StorageError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::OutOfBounds {
                offset,
                len,
                capacity,
            } => {
                write!(f, "storage read/write out of bounds: offset={offset}, len={len}, capacity={capacity}")
            }
            Self::ReadOnly => f.write_str("storage medium is read-only"),
            Self::Io(msg) => write!(f, "storage I/O error: {msg}"),
            Self::CorruptedData(msg) => write!(f, "corrupted storage container: {msg}"),
            Self::LockConflict => f.write_str("exclusive OPFS lock conflict across tabs"),
            Self::NotFound(name) => write!(f, "storage item not found: {name}"),
        }
    }
}

#[cfg(feature = "std")]
impl std::error::Error for StorageError {}

/// Synchronous random-access media/save storage trait used inside `Machine::run_frame`.
pub trait BlockStorage: Send {
    /// Total byte length of this storage medium.
    fn len(&self) -> u64;

    /// Returns `true` when the medium has zero bytes.
    #[inline]
    fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Returns `true` if `write_at` is supported.
    #[inline]
    fn is_writable(&self) -> bool {
        false
    }

    /// Reads up to `out.len()` bytes starting at `offset`, returning the byte count read.
    fn read_at(&mut self, offset: u64, out: &mut [u8]) -> Result<usize, StorageError>;

    /// Reads exactly `out.len()` bytes starting at `offset` or returns `OutOfBounds`.
    fn read_exact_at(&mut self, offset: u64, out: &mut [u8]) -> Result<(), StorageError> {
        let total = self.len();
        let end = offset
            .checked_add(out.len() as u64)
            .ok_or(StorageError::OutOfBounds {
                offset,
                len: out.len(),
                capacity: total,
            })?;
        if end > total {
            return Err(StorageError::OutOfBounds {
                offset,
                len: out.len(),
                capacity: total,
            });
        }
        let mut done = 0;
        while done < out.len() {
            let n = self.read_at(offset + done as u64, &mut out[done..])?;
            if n == 0 {
                return Err(StorageError::OutOfBounds {
                    offset: offset + done as u64,
                    len: out.len() - done,
                    capacity: total,
                });
            }
            done += n;
        }
        Ok(())
    }

    /// Writes `data` starting at `offset`, returning the byte count written.
    fn write_at(&mut self, _offset: u64, _data: &[u8]) -> Result<usize, StorageError> {
        Err(StorageError::ReadOnly)
    }

    /// Resizes/truncates the storage medium to `new_len` bytes when backed by a growable
    /// medium (such as variable-length sparse Flash saves). Fixed-size and read-only storage
    /// implementations default to a no-op.
    fn truncate(&mut self, _new_len: u64) -> Result<(), StorageError> {
        Ok(())
    }

    /// Flushes dirty buffered writes to underlying persistent host storage.
    fn flush(&mut self) -> Result<(), StorageError> {
        Ok(())
    }

    /// Returns `true` if unflushed writes exist.
    #[inline]
    fn is_dirty(&self) -> bool {
        false
    }

    /// Reads the entire storage into a `Vec<u8>` (intended for small media `<= 64 MiB`).
    fn read_all(&mut self) -> Result<Vec<u8>, StorageError> {
        let len = usize::try_from(self.len()).map_err(|_| StorageError::OutOfBounds {
            offset: 0,
            len: usize::MAX,
            capacity: self.len(),
        })?;
        let mut buf = vec![0u8; len];
        if len > 0 {
            self.read_exact_at(0, &mut buf)?;
        }
        Ok(buf)
    }
}

/// In-memory [`BlockStorage`] backed by a contiguous `Vec<u8>`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct MemoryBlockStorage {
    data: Vec<u8>,
    writable: bool,
    dirty: bool,
}

impl MemoryBlockStorage {
    pub fn new_read_only(data: Vec<u8>) -> Self {
        Self {
            data,
            writable: false,
            dirty: false,
        }
    }

    pub fn new_writable(data: Vec<u8>) -> Self {
        Self {
            data,
            writable: true,
            dirty: false,
        }
    }

    pub fn new_zeroed(len: usize, writable: bool) -> Self {
        Self {
            data: vec![0u8; len],
            writable,
            dirty: false,
        }
    }

    #[inline]
    pub fn as_slice(&self) -> &[u8] {
        &self.data
    }

    #[inline]
    pub fn into_inner(self) -> Vec<u8> {
        self.data
    }

    #[inline]
    pub fn mark_clean(&mut self) {
        self.dirty = false;
    }
}

impl BlockStorage for MemoryBlockStorage {
    #[inline]
    fn len(&self) -> u64 {
        self.data.len() as u64
    }

    #[inline]
    fn is_writable(&self) -> bool {
        self.writable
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
        let avail = self.data.len() - start;
        let to_read = out.len().min(avail);
        out[..to_read].copy_from_slice(&self.data[start..start + to_read]);
        Ok(to_read)
    }

    fn write_at(&mut self, offset: u64, data: &[u8]) -> Result<usize, StorageError> {
        if !self.writable {
            return Err(StorageError::ReadOnly);
        }
        let total = self.data.len() as u64;
        let end = offset
            .checked_add(data.len() as u64)
            .ok_or(StorageError::OutOfBounds {
                offset,
                len: data.len(),
                capacity: total,
            })?;
        if end > total {
            return Err(StorageError::OutOfBounds {
                offset,
                len: data.len(),
                capacity: total,
            });
        }
        let start = offset as usize;
        self.data[start..start + data.len()].copy_from_slice(data);
        if !data.is_empty() {
            self.dirty = true;
        }
        Ok(data.len())
    }

    fn flush(&mut self) -> Result<(), StorageError> {
        self.dirty = false;
        Ok(())
    }

    #[inline]
    fn is_dirty(&self) -> bool {
        self.dirty
    }
}

/// Host-supplied local firmware/BIOS/wavebank provider (strictly local BYO or open firmware).
pub trait FirmwareProvider {
    fn get_firmware(&self, slot_id: &str) -> Option<&[u8]>;

    #[inline]
    fn has_firmware(&self, slot_id: &str) -> bool {
        self.get_firmware(slot_id).is_some()
    }
}

/// Empty [`FirmwareProvider`] returning `None` for all slots.
#[derive(Copy, Clone, Debug, Default)]
pub struct EmptyFirmwareProvider;

impl FirmwareProvider for EmptyFirmwareProvider {
    #[inline]
    fn get_firmware(&self, _slot_id: &str) -> Option<&[u8]> {
        None
    }
}

/// In-memory [`FirmwareProvider`] keyed by slot identifier.
#[derive(Clone, Debug, Default)]
pub struct MemoryFirmwareProvider {
    slots: BTreeMap<String, Vec<u8>>,
}

impl MemoryFirmwareProvider {
    pub fn new() -> Self {
        Self {
            slots: BTreeMap::new(),
        }
    }

    pub fn insert(&mut self, slot_id: impl AsRef<str>, bytes: Vec<u8>) {
        self.slots.insert(slot_id.as_ref().to_string(), bytes);
    }

    pub fn remove(&mut self, slot_id: &str) -> Option<Vec<u8>> {
        self.slots.remove(slot_id)
    }
}

impl FirmwareProvider for MemoryFirmwareProvider {
    fn get_firmware(&self, slot_id: &str) -> Option<&[u8]> {
        self.slots.get(slot_id).map(Vec::as_slice)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn memory_block_storage_rw_and_bounds() {
        let mut ro = MemoryBlockStorage::new_read_only(vec![1, 2, 3, 4]);
        let mut out = [0u8; 2];
        assert_eq!(ro.read_at(1, &mut out).unwrap(), 2);
        assert_eq!(out, [2, 3]);
        assert_eq!(ro.write_at(0, &[9]), Err(StorageError::ReadOnly));

        let mut rw = MemoryBlockStorage::new_writable(vec![0u8; 8]);
        assert!(!rw.is_dirty());
        assert_eq!(rw.write_at(4, &[0xAA, 0xBB]).unwrap(), 2);
        assert!(rw.is_dirty());
        rw.flush().unwrap();
        assert!(!rw.is_dirty());
        assert_eq!(&rw.as_slice()[4..6], &[0xAA, 0xBB]);
        assert!(matches!(
            rw.read_exact_at(7, &mut out),
            Err(StorageError::OutOfBounds { .. })
        ));
        // Fixed-size MemoryBlockStorage inherits the default no-op truncate().
        rw.truncate(2).unwrap();
        assert_eq!(rw.len(), 8);
        ro.truncate(0).unwrap();
        assert_eq!(ro.len(), 4);
    }
}
