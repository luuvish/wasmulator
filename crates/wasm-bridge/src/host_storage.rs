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
        let remaining = self.total_len - offset;
        let max_len = (out.len() as u64).min(remaining) as usize;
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

/// Optional browser-native WASM host import callbacks registered on `globalThis`
/// (`__wasmulator_host_block_read` / `__wasmulator_host_block_write` /
/// `__wasmulator_host_block_flush`), enabled by the `host-block-imports` Cargo feature for
/// >64 MiB streaming cores (NDS/PSP).
///
/// Uses `#[wasm_bindgen(js_namespace = globalThis)]` instead of raw `extern "C"` so
/// `wasm-bindgen --target web` emits zero bare `'env'` ES module imports.
#[cfg(all(target_arch = "wasm32", feature = "host-block-imports"))]
pub mod wasm_extern {
    use wasm_bindgen::prelude::{wasm_bindgen, JsValue};

    use super::*;

    #[wasm_bindgen]
    extern "C" {
        #[wasm_bindgen(catch, js_namespace = globalThis, js_name = __wasmulator_host_block_read)]
        fn host_block_read(
            handle: u32,
            offset_lo: u32,
            offset_hi: u32,
            dst_ptr: u32,
            len: u32,
        ) -> Result<i32, JsValue>;

        #[wasm_bindgen(catch, js_namespace = globalThis, js_name = __wasmulator_host_block_write)]
        fn host_block_write(
            handle: u32,
            offset_lo: u32,
            offset_hi: u32,
            src_ptr: u32,
            len: u32,
        ) -> Result<i32, JsValue>;

        #[wasm_bindgen(catch, js_namespace = globalThis, js_name = __wasmulator_host_block_flush)]
        fn host_block_flush(handle: u32) -> Result<i32, JsValue>;
    }

    fn js_err_string(err: JsValue) -> String {
        err.as_string().unwrap_or_else(|| format!("{err:?}"))
    }

    /// Zero-size callback adapter forwarding directly to Web Worker `globalThis` linear-memory
    /// host block functions.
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
            let req_len = out.len().min(i32::MAX as usize);
            let rc = host_block_read(handle, lo, hi, out.as_mut_ptr() as u32, req_len as u32)
                .map_err(|e| {
                    StorageError::Io(format!(
                        "__wasmulator_host_block_read threw: {}",
                        js_err_string(e)
                    ))
                })?;
            if rc < 0 {
                Err(StorageError::Io(format!(
                    "__wasmulator_host_block_read failed with status {rc}"
                )))
            } else {
                Ok((rc as usize).min(req_len))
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
            let req_len = data.len().min(i32::MAX as usize);
            let rc = host_block_write(handle, lo, hi, data.as_ptr() as u32, req_len as u32)
                .map_err(|e| {
                    StorageError::Io(format!(
                        "__wasmulator_host_block_write threw: {}",
                        js_err_string(e)
                    ))
                })?;
            if rc < 0 {
                Err(StorageError::Io(format!(
                    "__wasmulator_host_block_write failed with status {rc}"
                )))
            } else {
                Ok((rc as usize).min(req_len))
            }
        }

        fn flush(&mut self, handle: u32) -> Result<(), StorageError> {
            let rc = host_block_flush(handle).map_err(|e| {
                StorageError::Io(format!(
                    "__wasmulator_host_block_flush threw: {}",
                    js_err_string(e)
                ))
            })?;
            if rc < 0 {
                Err(StorageError::Io(format!(
                    "__wasmulator_host_block_flush failed with status {rc}"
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

    #[test]
    fn host_block_storage_handles_over_4gib_offsets_without_truncation() {
        struct SyntheticCallbacks;

        impl HostBlockCallbacks for SyntheticCallbacks {
            fn read_at(
                &mut self,
                _handle: u32,
                offset: u64,
                out: &mut [u8],
            ) -> Result<usize, StorageError> {
                for (i, b) in out.iter_mut().enumerate() {
                    *b = ((offset + i as u64) & 0xFF) as u8;
                }
                Ok(out.len())
            }
        }

        let len_4gib: u64 = 1u64 << 32;
        let mut storage = HostBlockStorage::new(1, len_4gib, false, SyntheticCallbacks);
        let mut buf = [0u8; 8];
        assert_eq!(storage.read_at(0, &mut buf).unwrap(), 8);
        assert_eq!(buf, [0, 1, 2, 3, 4, 5, 6, 7]);
        assert_eq!(storage.read_at(len_4gib - 4, &mut buf).unwrap(), 4);
        assert_eq!(&buf[..4], &[0xFC, 0xFD, 0xFE, 0xFF]);
    }
}
