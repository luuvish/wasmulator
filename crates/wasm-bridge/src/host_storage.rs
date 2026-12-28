// SPDX-License-Identifier: MIT
//! Synchronous host `BlockStorage` bridge for large media (>64 MiB `FileReaderSync` / OPFS).

use wasmulator_core_api::{BlockStorage, StorageError};

/// Host-provided synchronous read/write/flush callbacks backing [`HostBlockStorage`].
pub trait HostBlockCallbacks: Send {
    fn read_at(&mut self, handle: u32, offset: u64, out: &mut [u8]) -> Result<usize, StorageError>;

    fn write_at(
        &mut self,
        _handle: u32,
        _offset: u64,
        _data: &[u8],
    ) -> Result<usize, StorageError> {
        Err(StorageError::ReadOnly)
    }

    fn flush(&mut self, _handle: u32) -> Result<(), StorageError> {
        Ok(())
    }
}

/// Synchronous [`BlockStorage`] delegating chunk transfers to the Web Worker host (typically
/// wrapped inside `LruBlockCache` with 64 KiB blocks).
pub struct HostBlockStorage<C: HostBlockCallbacks> {
    handle: u32,
    total_len: u64,
    writable: bool,
    dirty: bool,
    callbacks: C,
}

impl<C: HostBlockCallbacks> HostBlockStorage<C> {
    pub fn new(handle: u32, total_len: u64, writable: bool, callbacks: C) -> Self {
        Self {
            handle,
            total_len,
            writable,
            dirty: false,
            callbacks,
        }
    }

    #[inline]
    pub const fn handle(&self) -> u32 {
        self.handle
    }
}

impl<C: HostBlockCallbacks> BlockStorage for HostBlockStorage<C> {
    #[inline]
    fn len(&self) -> u64 {
        self.total_len
    }

    #[inline]
    fn is_writable(&self) -> bool {
        self.writable
    }

    fn read_at(&mut self, offset: u64, out: &mut [u8]) -> Result<usize, StorageError> {
        if offset > self.total_len {
            return Err(StorageError::OutOfBounds {
                offset,
                len: out.len(),
                capacity: self.total_len,
            });
        }
        if out.is_empty() || offset == self.total_len {
            return Ok(0);
        }
        let max_len = out.len().min((self.total_len - offset) as usize);
        self.callbacks
            .read_at(self.handle, offset, &mut out[..max_len])
    }

    fn write_at(&mut self, offset: u64, data: &[u8]) -> Result<usize, StorageError> {
        if !self.writable {
            return Err(StorageError::ReadOnly);
        }
        let end = offset
            .checked_add(data.len() as u64)
            .ok_or(StorageError::OutOfBounds {
                offset,
                len: data.len(),
                capacity: self.total_len,
            })?;
        if end > self.total_len {
            return Err(StorageError::OutOfBounds {
                offset,
                len: data.len(),
                capacity: self.total_len,
            });
        }
        let n = self.callbacks.write_at(self.handle, offset, data)?;
        if n > 0 {
            self.dirty = true;
        }
        Ok(n)
    }

    fn flush(&mut self) -> Result<(), StorageError> {
        self.callbacks.flush(self.handle)?;
        self.dirty = false;
        Ok(())
    }

    #[inline]
    fn is_dirty(&self) -> bool {
        self.dirty
    }
}

/// Optional raw WASM host import callbacks (`host_block_read` / `host_block_write` /
/// `host_block_flush`) enabled by the `host-block-imports` Cargo feature for >64 MiB cores.
#[cfg(all(target_arch = "wasm32", feature = "host-block-imports"))]
pub mod wasm_extern {
    use super::*;

    extern "C" {
        fn host_block_read(
            handle: u32,
            offset_lo: u32,
            offset_hi: u32,
            dst_ptr: u32,
            len: u32,
        ) -> i32;
        fn host_block_write(
            handle: u32,
            offset_lo: u32,
            offset_hi: u32,
            src_ptr: u32,
            len: u32,
        ) -> i32;
        fn host_block_flush(handle: u32) -> i32;
    }

    /// Zero-size callback adapter forwarding directly to Web Worker linear-memory host imports.
    #[derive(Copy, Clone, Debug, Default)]
    pub struct WasmExternBlockCallbacks;

    impl HostBlockCallbacks for WasmExternBlockCallbacks {
        fn read_at(
            &mut self,
            handle: u32,
            offset: u64,
            out: &mut [u8],
        ) -> Result<usize, StorageError> {
            let lo = offset as u32;
            let hi = (offset >> 32) as u32;
            let rc = unsafe {
                host_block_read(handle, lo, hi, out.as_mut_ptr() as u32, out.len() as u32)
            };
            if rc < 0 {
                Err(StorageError::Io(format!(
                    "host_block_read failed with status {rc}"
                )))
            } else {
                Ok(rc as usize)
            }
        }

        fn write_at(
            &mut self,
            handle: u32,
            offset: u64,
            data: &[u8],
        ) -> Result<usize, StorageError> {
            let lo = offset as u32;
            let hi = (offset >> 32) as u32;
            let rc = unsafe {
                host_block_write(handle, lo, hi, data.as_ptr() as u32, data.len() as u32)
            };
            if rc < 0 {
                Err(StorageError::Io(format!(
                    "host_block_write failed with status {rc}"
                )))
            } else {
                Ok(rc as usize)
            }
        }

        fn flush(&mut self, handle: u32) -> Result<(), StorageError> {
            let rc = unsafe { host_block_flush(handle) };
            if rc < 0 {
                Err(StorageError::Io(format!(
                    "host_block_flush failed with status {rc}"
                )))
            } else {
                Ok(())
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use wasmulator_runtime_common::LruBlockCache;

    struct VecHostCallbacks {
        data: Vec<u8>,
        flushes: u32,
    }

    impl HostBlockCallbacks for VecHostCallbacks {
        fn read_at(
            &mut self,
            _handle: u32,
            offset: u64,
            out: &mut [u8],
        ) -> Result<usize, StorageError> {
            let off = offset as usize;
            let n = out.len().min(self.data.len().saturating_sub(off));
            out[..n].copy_from_slice(&self.data[off..off + n]);
            Ok(n)
        }

        fn write_at(
            &mut self,
            _handle: u32,
            offset: u64,
            data: &[u8],
        ) -> Result<usize, StorageError> {
            let off = offset as usize;
            self.data[off..off + data.len()].copy_from_slice(data);
            Ok(data.len())
        }

        fn flush(&mut self, _handle: u32) -> Result<(), StorageError> {
            self.flushes += 1;
            Ok(())
        }
    }

    #[test]
    fn host_block_storage_integrates_with_lru_cache() {
        let cb = VecHostCallbacks {
            data: (0..2048).map(|i| (i & 0xFF) as u8).collect(),
            flushes: 0,
        };
        let storage = HostBlockStorage::new(7, 2048, true, cb);
        let mut lru = LruBlockCache::with_block_size(storage, 512, 2);

        let mut buf = [0u8; 16];
        lru.read_exact_at(500, &mut buf).unwrap();
        assert_eq!(buf[0], (500 & 0xFF) as u8);
        assert_eq!(buf[15], (515 & 0xFF) as u8);

        lru.write_at(500, &[0x42, 0x43]).unwrap();
        assert!(lru.is_dirty());
        lru.flush().unwrap();
        assert!(!lru.is_dirty());
        assert_eq!(lru.inner().handle(), 7);
    }
}
