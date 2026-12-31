// SPDX-License-Identifier: MIT
//! Shared 0-copy OS file-backed [`BlockStorage`] and media slot helpers used by both
//! `crates/host/server` (`wasmulator-local-server`) and `apps/cli` (`wasmulator-cli`).

use std::fs::{self, File};
use std::io::{self, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};

use wasmulator_core_api::{BlockStorage, StorageError, SystemId};
use wasmulator_runtime::{LruBlockCache, LRU_BLOCK_SIZE};

/// Default native host LRU cache block count (`1024 × 64 KiB = 64 MiB`).
pub const DEFAULT_HOST_LRU_BLOCKS: usize = 1024;

/// 0-copy synchronous random-access [`BlockStorage`] backed directly by `std::fs::File`.
pub struct HostFileBlockStorage {
    file: File,
    len: u64,
    writable: bool,
    dirty: bool,
}

impl HostFileBlockStorage {
    /// Opens an existing host file in read-only mode with zero full-file copies.
    pub fn open_read_only(path: &Path) -> io::Result<Self> {
        let file = File::open(path)?;
        let len = file.metadata()?.len();
        Ok(Self {
            file,
            len,
            writable: false,
            dirty: false,
        })
    }

    /// Opens an existing host file in read-write mode so writes flush directly to disk.
    pub fn open_read_write(path: &Path) -> io::Result<Self> {
        let file = fs::OpenOptions::new().read(true).write(true).open(path)?;
        let len = file.metadata()?.len();
        Ok(Self {
            file,
            len,
            writable: true,
            dirty: false,
        })
    }
}

impl BlockStorage for HostFileBlockStorage {
    fn len(&self) -> u64 {
        self.len
    }

    fn is_writable(&self) -> bool {
        self.writable
    }

    fn read_at(&mut self, offset: u64, out: &mut [u8]) -> Result<usize, StorageError> {
        if offset > self.len {
            return Err(StorageError::OutOfBounds {
                offset,
                len: out.len(),
                capacity: self.len,
            });
        }
        let avail = (self.len - offset) as usize;
        let to_read = out.len().min(avail);
        if to_read == 0 {
            return Ok(0);
        }
        self.file
            .seek(SeekFrom::Start(offset))
            .map_err(|e| StorageError::Io(e.to_string()))?;
        self.file
            .read(&mut out[..to_read])
            .map_err(|e| StorageError::Io(e.to_string()))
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
                capacity: self.len,
            })?;
        if end > self.len {
            return Err(StorageError::OutOfBounds {
                offset,
                len: data.len(),
                capacity: self.len,
            });
        }
        self.file
            .seek(SeekFrom::Start(offset))
            .map_err(|e| StorageError::Io(e.to_string()))?;
        let n = self
            .file
            .write(data)
            .map_err(|e| StorageError::Io(e.to_string()))?;
        if n > 0 {
            self.dirty = true;
        }
        Ok(n)
    }

    fn flush(&mut self) -> Result<(), StorageError> {
        self.file
            .flush()
            .map_err(|e| StorageError::Io(e.to_string()))?;
        self.dirty = false;
        Ok(())
    }

    fn is_dirty(&self) -> bool {
        self.dirty
    }
}

/// Opens a 0-copy [`HostFileBlockStorage`] wrapped in a 64 KiB [`LruBlockCache`].
pub fn open_host_file_lru(
    path: &Path,
    cache_blocks: usize,
) -> io::Result<LruBlockCache<HostFileBlockStorage>> {
    let storage = HostFileBlockStorage::open_read_only(path)?;
    Ok(LruBlockCache::with_block_size(
        storage,
        LRU_BLOCK_SIZE,
        cache_blocks.max(16),
    ))
}

/// Lazy-create growable file-backed [`BlockStorage`] for battery SRAM / Memory Cards.
///
/// Opens an existing save file immediately so its contents load into SRAM, or defers creating a
/// new save file until the first dirty `write_at` flush so read-only runs leave no 0-byte stubs.
pub struct GrowableHostSaveStorage {
    path: PathBuf,
    file: Option<File>,
    len: u64,
    dirty: bool,
}

impl GrowableHostSaveStorage {
    /// Opens an existing save file or defers creation until first write.
    pub fn open_or_defer(path: PathBuf) -> io::Result<Self> {
        if path.is_file() {
            let file = fs::OpenOptions::new().read(true).write(true).open(&path)?;
            let len = file.metadata()?.len();
            Ok(Self {
                path,
                file: Some(file),
                len,
                dirty: false,
            })
        } else {
            Ok(Self {
                path,
                file: None,
                len: 0,
                dirty: false,
            })
        }
    }

    /// Convenience alias accepting `&Path` (used by CLI battery SRAM helpers).
    pub fn open_or_create(path: &Path) -> io::Result<Self> {
        Self::open_or_defer(path.to_path_buf())
    }

    fn ensure_open(&mut self) -> Result<&mut File, StorageError> {
        if self.file.is_none() {
            if let Some(parent) = self.path.parent() {
                if !parent.as_os_str().is_empty() {
                    fs::create_dir_all(parent).map_err(|e| StorageError::Io(e.to_string()))?;
                }
            }
            let file = fs::OpenOptions::new()
                .read(true)
                .write(true)
                .create(true)
                .truncate(false)
                .open(&self.path)
                .map_err(|e| StorageError::Io(e.to_string()))?;
            self.len = file
                .metadata()
                .map_err(|e| StorageError::Io(e.to_string()))?
                .len();
            self.file = Some(file);
        }
        Ok(self.file.as_mut().expect("file opened"))
    }
}

impl BlockStorage for GrowableHostSaveStorage {
    fn len(&self) -> u64 {
        self.len
    }

    fn is_writable(&self) -> bool {
        true
    }

    fn read_at(&mut self, offset: u64, out: &mut [u8]) -> Result<usize, StorageError> {
        if offset > self.len {
            return Err(StorageError::OutOfBounds {
                offset,
                len: out.len(),
                capacity: self.len,
            });
        }
        let avail = (self.len - offset) as usize;
        let to_read = out.len().min(avail);
        if to_read == 0 {
            return Ok(0);
        }
        let Some(file) = self.file.as_mut() else {
            return Ok(0);
        };
        file.seek(SeekFrom::Start(offset))
            .map_err(|e| StorageError::Io(e.to_string()))?;
        file.read(&mut out[..to_read])
            .map_err(|e| StorageError::Io(e.to_string()))
    }

    fn write_at(&mut self, offset: u64, data: &[u8]) -> Result<usize, StorageError> {
        let _ = offset
            .checked_add(data.len() as u64)
            .ok_or(StorageError::OutOfBounds {
                offset,
                len: data.len(),
                capacity: self.len,
            })?;
        let file = self.ensure_open()?;
        file.seek(SeekFrom::Start(offset))
            .map_err(|e| StorageError::Io(e.to_string()))?;
        let n = file
            .write(data)
            .map_err(|e| StorageError::Io(e.to_string()))?;
        if n > 0 {
            self.len = self.len.max(offset + n as u64);
            self.dirty = true;
        }
        Ok(n)
    }

    fn flush(&mut self) -> Result<(), StorageError> {
        if let Some(file) = self.file.as_mut() {
            file.flush().map_err(|e| StorageError::Io(e.to_string()))?;
        }
        self.dirty = false;
        Ok(())
    }

    fn is_dirty(&self) -> bool {
        self.dirty
    }
}

/// Infers the most likely [`SystemId`] from a media file extension.
#[must_use]
pub fn infer_system_from_extension(ext: &str) -> Option<SystemId> {
    match ext.trim().to_ascii_lowercase().as_str() {
        "nes" | "unf" | "fds" => Some(SystemId::Nes),
        "mx1" | "mx2" | "rom" | "cas" => Some(SystemId::Msx),
        "sfc" | "smc" | "swc" | "fig" => Some(SystemId::Snes),
        "nds" | "dsi" | "srl" => Some(SystemId::Nds),
        "cso" | "pbp" | "prx" | "elf" => Some(SystemId::Psp),
        "gba" => Some(SystemId::Gba),
        "gb" | "gbc" => Some(SystemId::Gb),
        "psexe" | "psx" | "m3u" => Some(SystemId::Psx),
        "pce" | "sgx" => Some(SystemId::Pce),
        "d88" | "d77" | "t88" | "cmt" => Some(SystemId::Pc88),
        "md" | "gen" | "smd" | "68k" => Some(SystemId::Md),
        "sms" | "gg" | "sg" => Some(SystemId::Sms),
        "xdf" | "dim" | "hdf" | "hds" => Some(SystemId::X68k),
        "fdi" | "d98" | "hdm" | "nfd" | "hdi" | "nhd" | "thd" => Some(SystemId::Pc98),
        "z64" | "v64" | "n64" => Some(SystemId::N64),
        "gdi" | "cdi" | "vmu" | "vms" | "dci" => Some(SystemId::Dc),
        "bup" => Some(SystemId::Saturn),
        "32x" => Some(SystemId::Sega32x),
        "iso" | "cue" | "chd" | "bin" => Some(SystemId::Psx),
        _ => None,
    }
}

/// Resolves the canonical primary media slot ID for `(system, path)`.
#[must_use]
pub fn resolve_media_slot_for_path(system: SystemId, path: &Path) -> u8 {
    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    match (system, ext.as_str()) {
        (SystemId::Msx, "dsk") => 2,
        (SystemId::Msx, "cas") => 4,
        (SystemId::Snes, "srm" | "sav") => 1,
        (SystemId::Nds, "sav" | "dsv") => 1,
        (SystemId::Psp, "sav" | "img" | "ms0") => 1,
        (SystemId::Gba, "sav" | "srm" | "eep" | "fla") => 1,
        (SystemId::Gb, "sav" | "rtc") => 1,
        (SystemId::Psx, "mcr" | "mcd" | "mc0") => 1,
        (SystemId::Psx, "mc1") => 2,
        (SystemId::Pce, "cue" | "bin" | "iso" | "chd") => 1,
        (SystemId::Pce, "brm" | "sav") => 2,
        (SystemId::Pc88, "t88" | "cmt") => 2,
        (SystemId::Md, "srm" | "sav" | "eep") => 1,
        (SystemId::Sms, "sav" | "srm" | "eep") => 1,
        (SystemId::X68k, "hdf" | "hds") => 2,
        (SystemId::Pc98, "hdi" | "nhd" | "thd") => 2,
        (SystemId::Pc98, "cue" | "iso" | "chd") => 3,
        (SystemId::N64, "eep" | "sra" | "fla" | "sav" | "srm") => 1,
        (SystemId::N64, "mpk" | "mpk1") => 2,
        (SystemId::N64, "mpk2") => 3,
        (SystemId::N64, "mpk3") => 4,
        (SystemId::N64, "mpk4") => 5,
        (SystemId::Dc, "vmu" | "vms" | "dci" | "vmu1" | "vmua" | "vmua1" | "sav") => 1,
        (SystemId::Dc, "vmu2" | "vmub" | "vmub1") => 2,
        (SystemId::Dc, "vmu3" | "vmuc" | "vmuc1") => 3,
        (SystemId::Dc, "vmu4" | "vmud" | "vmud1") => 4,
        (SystemId::Saturn, "bup" | "sav" | "bup1" | "int") => 1,
        (SystemId::Saturn, "bup2" | "cart" | "bupcart") => 2,
        (SystemId::Sega32x, "srm" | "sav" | "eep" | "ram") => 1,
        _ => 0,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU64, Ordering};

    static SEQ: AtomicU64 = AtomicU64::new(0);

    fn temp_dir(tag: &str) -> PathBuf {
        let n = SEQ.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "wasmulator_engine_storage_{tag}_{}_{n}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn host_file_block_storage_zero_copy_reads_through_64k_lru() {
        let dir = temp_dir("lru");
        let file_path = dir.join("large_dummy.iso");

        let mut expected = vec![0u8; 256 * 1024];
        for (i, b) in expected.iter_mut().enumerate() {
            *b = ((i.wrapping_mul(31)) ^ (i >> 8)) as u8;
        }
        fs::write(&file_path, &expected).unwrap();

        let mut cached = open_host_file_lru(&file_path, 16).unwrap();
        assert_eq!(cached.len(), expected.len() as u64);

        let mut out = vec![0u8; 4096];
        cached.read_exact_at(65_536 - 1024, &mut out).unwrap();
        assert_eq!(&out[..], &expected[65_536 - 1024..65_536 + 3072]);
        assert_eq!(cached.stats().misses, 2);

        let mut hit = vec![0u8; 256];
        cached.read_exact_at(65_536 + 100, &mut hit).unwrap();
        assert_eq!(&hit[..], &expected[65_536 + 100..65_536 + 356]);
        assert_eq!(cached.stats().hits, 1);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn growable_host_save_storage_defers_creation_until_first_write() {
        let dir = temp_dir("save");
        let save_path = dir.join("battery.srm");

        let mut store = GrowableHostSaveStorage::open_or_create(&save_path).unwrap();
        assert_eq!(store.len(), 0);
        assert!(store.read_all().unwrap().is_empty());
        assert!(!save_path.exists());

        store.write_at(0, &[0xDE, 0xAD, 0xBE, 0xEF]).unwrap();
        assert!(store.is_dirty());
        store.flush().unwrap();
        assert!(!store.is_dirty());
        assert_eq!(fs::read(&save_path).unwrap(), vec![0xDE, 0xAD, 0xBE, 0xEF]);

        let mut reopened = GrowableHostSaveStorage::open_or_defer(save_path).unwrap();
        assert_eq!(reopened.read_all().unwrap(), vec![0xDE, 0xAD, 0xBE, 0xEF]);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn infers_n64_extensions_and_media_slots() {
        for ext in ["z64", "v64", "n64", "Z64", "V64", "N64"] {
            assert_eq!(infer_system_from_extension(ext), Some(SystemId::N64));
        }
        assert_eq!(
            resolve_media_slot_for_path(SystemId::N64, Path::new("demo.z64")),
            0
        );
        assert_eq!(
            resolve_media_slot_for_path(SystemId::N64, Path::new("demo.v64")),
            0
        );
        assert_eq!(
            resolve_media_slot_for_path(SystemId::N64, Path::new("demo.n64")),
            0
        );
        for save in ["game.eep", "game.sra", "game.fla", "game.sav", "game.srm"] {
            assert_eq!(
                resolve_media_slot_for_path(SystemId::N64, Path::new(save)),
                1
            );
        }
        assert_eq!(
            resolve_media_slot_for_path(SystemId::N64, Path::new("p1.mpk")),
            2
        );
        assert_eq!(
            resolve_media_slot_for_path(SystemId::N64, Path::new("p2.mpk2")),
            3
        );
        assert_eq!(
            resolve_media_slot_for_path(SystemId::N64, Path::new("p3.mpk3")),
            4
        );
        assert_eq!(
            resolve_media_slot_for_path(SystemId::N64, Path::new("p4.mpk4")),
            5
        );
    }

    #[test]
    fn infers_dc_extensions_and_media_slots() {
        for ext in ["gdi", "cdi", "vmu", "vms", "dci", "GDI", "CDI", "VMU"] {
            assert_eq!(infer_system_from_extension(ext), Some(SystemId::Dc));
        }
        for disc in ["disc.gdi", "disc.chd", "disc.cdi", "homebrew.elf", "1st_read.bin"] {
            assert_eq!(
                resolve_media_slot_for_path(SystemId::Dc, Path::new(disc)),
                0
            );
        }
        for vmu_a in ["slot.vmu", "slot.vms", "slot.dci", "a1.vmu1", "a1.vmua1"] {
            assert_eq!(
                resolve_media_slot_for_path(SystemId::Dc, Path::new(vmu_a)),
                1
            );
        }
        assert_eq!(
            resolve_media_slot_for_path(SystemId::Dc, Path::new("b1.vmu2")),
            2
        );
        assert_eq!(
            resolve_media_slot_for_path(SystemId::Dc, Path::new("c1.vmu3")),
            3
        );
        assert_eq!(
            resolve_media_slot_for_path(SystemId::Dc, Path::new("d1.vmu4")),
            4
        );
    }

    #[test]
    fn infers_saturn_and_32x_extensions_and_media_slots() {
        assert_eq!(infer_system_from_extension("bup"), Some(SystemId::Saturn));
        assert_eq!(infer_system_from_extension("BUP"), Some(SystemId::Saturn));
        assert_eq!(infer_system_from_extension("32x"), Some(SystemId::Sega32x));
        assert_eq!(infer_system_from_extension("32X"), Some(SystemId::Sega32x));

        for disc in ["game.cue", "game.chd", "game.iso", "homebrew.elf", "boot.bin"] {
            assert_eq!(
                resolve_media_slot_for_path(SystemId::Saturn, Path::new(disc)),
                0
            );
        }
        assert_eq!(
            resolve_media_slot_for_path(SystemId::Saturn, Path::new("internal.bup")),
            1
        );
        assert_eq!(
            resolve_media_slot_for_path(SystemId::Saturn, Path::new("internal.sav")),
            1
        );
        assert_eq!(
            resolve_media_slot_for_path(SystemId::Saturn, Path::new("cart.bup2")),
            2
        );

        for cart in ["game.32x", "game.md", "game.gen", "game.bin"] {
            assert_eq!(
                resolve_media_slot_for_path(SystemId::Sega32x, Path::new(cart)),
                0
            );
        }
        for save in ["game.srm", "game.sav", "game.eep", "game.ram"] {
            assert_eq!(
                resolve_media_slot_for_path(SystemId::Sega32x, Path::new(save)),
                1
            );
        }
    }
}
