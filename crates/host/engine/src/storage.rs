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
    fill_byte: u8,
    dirty: bool,
}

impl GrowableHostSaveStorage {
    /// Opens an existing save file or defers creation until first write.
    pub fn open_or_defer(path: PathBuf) -> io::Result<Self> {
        Self::open_or_defer_with_capacity(path, 0, 0x00)
    }

    /// Opens an existing save file or defers creation with a fixed logical capacity and blank fill
    /// byte (`fill_byte`) for systems whose persistence layer clamps flushes to `storage.len()`
    /// (e.g. Neo Geo 2 KiB Memory Card / 64 KiB MVS NVRAM and CPS 128 B 93C46 EEPROM).
    pub fn open_or_defer_with_capacity(
        path: PathBuf,
        default_len: u64,
        fill_byte: u8,
    ) -> io::Result<Self> {
        if path.is_file() {
            let file = fs::OpenOptions::new().read(true).write(true).open(&path)?;
            let len = file.metadata()?.len().max(default_len);
            Ok(Self {
                path,
                file: Some(file),
                len,
                fill_byte,
                dirty: false,
            })
        } else {
            Ok(Self {
                path,
                file: None,
                len: default_len,
                fill_byte,
                dirty: false,
            })
        }
    }

    /// Convenience alias accepting `&Path` (used by CLI battery SRAM helpers).
    pub fn open_or_create(path: &Path) -> io::Result<Self> {
        Self::open_or_defer(path.to_path_buf())
    }

    /// Convenience alias accepting `&Path` with a default logical capacity and blank fill byte.
    pub fn open_or_create_with_capacity(
        path: &Path,
        default_len: u64,
        fill_byte: u8,
    ) -> io::Result<Self> {
        Self::open_or_defer_with_capacity(path.to_path_buf(), default_len, fill_byte)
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
            self.len = self.len.max(
                file.metadata()
                    .map_err(|e| StorageError::Io(e.to_string()))?
                    .len(),
            );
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
            out[..to_read].fill(self.fill_byte);
            return Ok(to_read);
        };
        let file_len = file
            .metadata()
            .map_err(|e| StorageError::Io(e.to_string()))?
            .len();
        if offset >= file_len {
            out[..to_read].fill(self.fill_byte);
            return Ok(to_read);
        }
        file.seek(SeekFrom::Start(offset))
            .map_err(|e| StorageError::Io(e.to_string()))?;
        let n = file
            .read(&mut out[..to_read])
            .map_err(|e| StorageError::Io(e.to_string()))?;
        if n < to_read {
            out[n..to_read].fill(self.fill_byte);
        }
        Ok(to_read)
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
        if !data.is_empty() {
            file.write_all(data)
                .map_err(|e| StorageError::Io(e.to_string()))?;
            self.len = self.len.max(offset + data.len() as u64);
            self.dirty = true;
        }
        Ok(data.len())
    }

    fn truncate(&mut self, new_len: u64) -> Result<(), StorageError> {
        if let Some(file) = self.file.as_mut() {
            file.set_len(new_len)
                .map_err(|e| StorageError::Io(e.to_string()))?;
            self.dirty = true;
        }
        self.len = new_len;
        Ok(())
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

/// Probes an existing `.hdf` file's header (blocks `0..16`, up to 8 KiB) to disambiguate
/// Commodore Amiga HDD images (`RDSK`, `DOS\0..7`, `SFS\0`, `PFS\1`, `PFS\3`, `PDS\3`) from
/// Sharp X68000 SASI/SCSI images (`X68SCSI1` & headerless `.hdf` -> `X68k` non-regression).
#[must_use]
pub fn probe_hdf_is_amiga(path: &Path) -> bool {
    let Ok(mut f) = File::open(path) else {
        return false;
    };
    let mut buf = [0u8; 16 * 512];
    let mut n = 0usize;
    while n < buf.len() {
        match f.read(&mut buf[n..]) {
            Ok(0) => break,
            Ok(k) => n += k,
            Err(_) => return false,
        }
    }
    if n >= 8 && &buf[0..8] == b"X68SCSI1" {
        return false;
    }
    if n >= 4
        && ((&buf[0..3] == b"DOS" && buf[3] <= 7)
            || &buf[0..4] == b"SFS\0"
            || (&buf[0..3] == b"PFS" && (buf[3] == 1 || buf[3] == 3))
            || &buf[0..4] == b"PDS\x03")
    {
        return true;
    }
    for blk in 0..16usize {
        let off = blk * 512;
        if off + 4 > n {
            break;
        }
        if &buf[off..off + 4] == b"RDSK" {
            return true;
        }
    }
    false
}

/// Minimum ColecoVision cartridge size (`8 KiB`) for `$AA55`/`$55AA` header probing on `.bin`/`.rom`.
pub const COLECO_PROBE_MIN_BYTES: u64 = 8 * 1024;
/// Maximum ColecoVision MegaCart size (`1 MiB`) for `$AA55`/`$55AA` header probing on `.bin`/`.rom`.
pub const COLECO_PROBE_MAX_BYTES: u64 = 1024 * 1024;

/// Probes an existing `.bin` or `.rom` file for Phase 21 header signatures:
/// - Atari 7800 `.a78` (`"ATARI7800"` at offset `1..10`)
/// - Atari Lynx `.lnx` (`"LYNX"` at `0..4`) or BLL `.o` (`0x80 0x08 .... "BS93"`)
/// - ColecoVision (`$AA $55` or `$55 $AA` at `0..2`) strictly within `8 KiB..=1 MiB` while
///   excluding NES (`"NES\x1A"`), Mega Drive (`"SEGA"` at `0x100`), and Master System / Game Gear
///   (`"TMR SEGA"` at `0x1FF0`/`0x3FF0`/`0x7FF0`).
#[must_use]
pub fn probe_phase21_system(path: &Path) -> Option<SystemId> {
    let mut f = File::open(path).ok()?;
    let file_len = f.metadata().ok()?.len();
    let mut head = [0u8; 512];
    let mut head_len = 0usize;
    while head_len < head.len() {
        match f.read(&mut head[head_len..]) {
            Ok(0) => break,
            Ok(k) => head_len += k,
            Err(_) => return None,
        }
    }

    // Never hijack iNES ROMs.
    if head_len >= 4 && &head[0..4] == b"NES\x1A" {
        return None;
    }

    if head_len >= 10 && &head[1..10] == b"ATARI7800" {
        return Some(SystemId::Atari);
    }

    if (head_len >= 4 && &head[0..4] == b"LYNX")
        || (head_len >= 10 && head[0] == 0x80 && head[1] == 0x08 && &head[6..10] == b"BS93")
    {
        return Some(SystemId::Lynx);
    }

    if head_len >= 2
        && ((head[0] == 0xAA && head[1] == 0x55) || (head[0] == 0x55 && head[1] == 0xAA))
        && (COLECO_PROBE_MIN_BYTES..=COLECO_PROBE_MAX_BYTES).contains(&file_len)
    {
        // Exclude Mega Drive / Genesis headers ("SEGA" at $0100).
        if head_len >= 0x104 && &head[0x100..0x104] == b"SEGA" {
            return None;
        }
        // Exclude Master System / Game Gear headers ("TMR SEGA" at $7FF0 / $3FF0 / $1FF0).
        for sms_off in [0x7FF0u64, 0x3FF0u64, 0x1FF0u64] {
            if file_len >= sms_off + 8 && f.seek(SeekFrom::Start(sms_off)).is_ok() {
                let mut sig = [0u8; 8];
                if f.read_exact(&mut sig).is_ok() && &sig == b"TMR SEGA" {
                    return None;
                }
            }
        }
        return Some(SystemId::Coleco);
    }

    None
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
        "neo" => Some(SystemId::NeoGeo),
        "cps" | "cps1" | "cps2" => Some(SystemId::Cps),
        "ws" | "wsc" => Some(SystemId::Ws),
        "ngp" | "ngc" | "npc" | "ngf" => Some(SystemId::Ngp),
        "vb" | "vboy" => Some(SystemId::Vb),
        "com" | "exe" | "ima" | "vhd" | "img" => Some(SystemId::Dos),
        "hd0" | "cmos" => Some(SystemId::FmTowns),
        "prg" | "crt" | "d64" | "g64" | "t64" | "tap" | "ef" => Some(SystemId::C64),
        "adf" => Some(SystemId::Amiga),
        "col" => Some(SystemId::Coleco),
        "a26" | "a78" | "hsc" => Some(SystemId::Atari),
        "lnx" | "lyx" | "o" => Some(SystemId::Lynx),
        "iso" | "cue" | "chd" | "bin" => Some(SystemId::Psx),
        _ => None,
    }
}

/// Returns the default `(byte_capacity, blank_fill_byte)` for fixed-size persistent save slots
/// whose system engines clamp flushes to `storage.len()`.
#[must_use]
pub const fn default_save_capacity_for_slot(system: SystemId, slot_id: u8) -> Option<(u64, u8)> {
    match (system, slot_id) {
        (SystemId::NeoGeo, 1) => Some((2 * 1024, 0x00)),
        (SystemId::NeoGeo, 2) => Some((64 * 1024, 0x00)),
        (SystemId::Cps, 1) => Some((128, 0xFF)),
        (SystemId::Atari, 1) => Some((4 * 1024, 0xFF)),
        (SystemId::Atari, 2) => Some((32 * 1024, 0xFF)),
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
    if system == SystemId::NeoGeo {
        let stem_has_nvram = path
            .file_stem()
            .and_then(|s| s.to_str())
            .is_some_and(|s| s.to_ascii_lowercase().contains("nvram"));
        return match ext.as_str() {
            "nv" | "nvram" | "srm" => 2,
            "sav" | "mem" | "mcr" | "" if stem_has_nvram => 2,
            "mem" | "mcr" | "sav" => 1,
            _ => 0,
        };
    }
    if system == SystemId::Dos {
        let stem = path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("")
            .to_ascii_lowercase();
        return match ext.as_str() {
            "exe" | "com" => 4,
            "cue" | "iso" | "chd" | "bin" => 3,
            "vhd" | "wcov" => 2,
            "img" => {
                let is_large_hdd = fs::metadata(path)
                    .map(|m| m.len() > 4 * 1024 * 1024)
                    .unwrap_or(false);
                if is_large_hdd
                    || stem.contains("hdd")
                    || stem.contains("hd0")
                    || stem.contains("hdc")
                    || stem.contains("diskc")
                {
                    2
                } else {
                    0
                }
            }
            "ima" => 0,
            _ => 0,
        };
    }
    if system == SystemId::FmTowns {
        let stem = path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("")
            .to_ascii_lowercase();
        return match ext.as_str() {
            "cue" | "iso" | "chd" | "m3u" => 0,
            "d88" | "fdi" => 1,
            "bin" => {
                let is_floppy_sized = fs::metadata(path)
                    .map(|m| m.len() > 0 && m.len() <= 4 * 1024 * 1024)
                    .unwrap_or(false);
                if is_floppy_sized || stem.contains("fdd") || stem.contains("floppy") {
                    1
                } else {
                    0
                }
            }
            "hdi" | "hd0" | "wcov" => 3,
            "cmos" | "sav" => 4,
            _ => 0,
        };
    }
    if system == SystemId::Mcd {
        let stem_has_cart = path
            .file_stem()
            .and_then(|s| s.to_str())
            .is_some_and(|s| s.to_ascii_lowercase().contains("cart"));
        return match ext.as_str() {
            "crm" | "brm2" | "cart" | "brmcart" => 2,
            "brm" | "sav" | "srm" if stem_has_cart => 2,
            "brm" | "sav" | "srm" | "brm1" | "int" => 1,
            _ => 0,
        };
    }
    if system == SystemId::C64 {
        let stem = path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("")
            .to_ascii_lowercase();
        return match ext.as_str() {
            "d64" | "g64" => 1,
            "t64" | "tap" => 2,
            "prg" => 3,
            "ef" | "sav" => 4,
            "crt" => {
                let is_easyflash = stem.contains("easyflash")
                    || File::open(path)
                        .ok()
                        .and_then(|mut f| {
                            let mut hdr = [0u8; 24];
                            f.read_exact(&mut hdr).ok()?;
                            Some(
                                &hdr[0..16] == b"C64 CARTRIDGE   "
                                    && u16::from_be_bytes([hdr[22], hdr[23]]) == 32,
                            )
                        })
                        .unwrap_or(false);
                if is_easyflash {
                    4
                } else {
                    0
                }
            }
            _ => 0,
        };
    }
    if system == SystemId::Amiga {
        return match ext.as_str() {
            "hdf" | "wcov" => 4,
            "adf" => 0,
            _ => 0,
        };
    }
    if system == SystemId::Coleco {
        return match ext.as_str() {
            "sav" | "eep" | "srm" => 1,
            _ => 0,
        };
    }
    if system == SystemId::Atari {
        let stem = path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("")
            .to_ascii_lowercase();
        return match ext.as_str() {
            "hsc" | "nv" | "nvram" => 1,
            "eep" => 2,
            "sav" => {
                if stem.contains("savekey") || stem.contains("atarivox") || stem.contains("eep") {
                    2
                } else {
                    1
                }
            }
            _ => 0,
        };
    }
    if system == SystemId::Lynx {
        return match ext.as_str() {
            "eep" | "sav" => 1,
            _ => 0,
        };
    }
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
        (SystemId::Cps, "eep" | "nv" | "nvram" | "sav" | "srm") => 1,
        (SystemId::Ws, "sav" | "srm" | "eep" | "rtc") => 1,
        (SystemId::Ngp, "ngf" | "sav" | "fla" | "srm") => 1,
        (SystemId::Vb, "sav" | "srm") => 1,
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
    fn growable_host_save_storage_truncate_shrinks_and_clears_backing_file() {
        let dir = temp_dir("truncate");
        let save_path = dir.join("sparse_flash.ngf");

        // 1. Truncating a deferred (not-yet-created) file to 0 must NOT create a 0-byte stub.
        let mut store = GrowableHostSaveStorage::open_or_create(&save_path).unwrap();
        store.truncate(0).unwrap();
        assert_eq!(store.len(), 0);
        assert!(store.is_empty());
        assert!(!save_path.exists());

        // 2. Write a 64-byte payload, flush, then overwrite with a shorter 16-byte payload + truncate(16).
        let large_payload: Vec<u8> = (0u8..64).collect();
        assert_eq!(store.write_at(0, &large_payload).unwrap(), 64);
        assert_eq!(store.len(), 64);
        store.flush().unwrap();
        assert_eq!(fs::metadata(&save_path).unwrap().len(), 64);

        let short_payload = b"NGF1\x01\x00\x00\x00\x00\x00\x00\x00\xDE\xAD\xBE\xEF";
        assert_eq!(store.write_at(0, short_payload).unwrap(), 16);
        store.truncate(16).unwrap();
        assert_eq!(store.len(), 16);
        assert!(store.is_dirty());
        store.flush().unwrap();
        assert!(!store.is_dirty());

        // Backing OS file must be physically truncated to 16 bytes with zero stale trailing bytes.
        assert_eq!(fs::metadata(&save_path).unwrap().len(), 16);
        assert_eq!(fs::read(&save_path).unwrap(), short_payload);
        assert_eq!(store.read_all().unwrap(), short_payload);

        // Reopen from disk and confirm length and bytes match exact truncated payload.
        let mut reopened = GrowableHostSaveStorage::open_or_defer(save_path.clone()).unwrap();
        assert_eq!(reopened.len(), 16);
        assert_eq!(reopened.read_all().unwrap(), short_payload);

        // 3. Truncate to 0 and flush -> backing OS file physically shrinks to 0 bytes.
        reopened.truncate(0).unwrap();
        assert_eq!(reopened.len(), 0);
        assert!(reopened.is_empty());
        assert!(reopened.is_dirty());
        reopened.flush().unwrap();
        assert!(!reopened.is_dirty());
        assert_eq!(fs::metadata(&save_path).unwrap().len(), 0);
        assert!(fs::read(&save_path).unwrap().is_empty());
        assert!(reopened.read_all().unwrap().is_empty());

        // Reopening a 0-byte truncated save reports len == 0 and can grow cleanly on subsequent writes.
        let mut reopened_empty = GrowableHostSaveStorage::open_or_defer(save_path.clone()).unwrap();
        assert_eq!(reopened_empty.len(), 0);
        assert!(reopened_empty.read_all().unwrap().is_empty());
        assert_eq!(reopened_empty.write_at(0, b"NGF1").unwrap(), 4);
        assert_eq!(reopened_empty.len(), 4);
        reopened_empty.flush().unwrap();
        assert_eq!(fs::read(&save_path).unwrap(), b"NGF1");

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn growable_host_save_storage_preserves_default_len_and_autogrows_to_cps_8320_bytes() {
        const CPS_EEPROM_BYTES: usize = 128;
        const CPS_BOARD_NVRAM_BYTES: usize = 8192;
        const CPS_FULL_SAVE_BYTES: usize = CPS_EEPROM_BYTES + CPS_BOARD_NVRAM_BYTES;

        let dir = temp_dir("cps_autogrow");

        // 1. Direct deferred auto-grow from default_len = 128 to full 8320 B (128 B EEPROM + 8 KiB Board NVRAM).
        let direct_path = dir.join("board_direct.eep");
        let mut store = GrowableHostSaveStorage::open_or_defer_with_capacity(
            direct_path.clone(),
            CPS_EEPROM_BYTES as u64,
            0xFF,
        )
        .unwrap();
        assert_eq!(store.len(), CPS_EEPROM_BYTES as u64);
        assert!(!direct_path.exists());

        let mut buf_8320 = vec![0u8; CPS_FULL_SAVE_BYTES];
        buf_8320[0] = 0xC0;
        buf_8320[1] = 0xDE;
        for (i, b) in buf_8320[2..].iter_mut().enumerate() {
            *b = ((i.wrapping_mul(37)) ^ (i >> 5) ^ 0xA5) as u8;
        }

        let written = store.write_at(0, &buf_8320).unwrap();
        assert_eq!(written, CPS_FULL_SAVE_BYTES);
        assert_eq!(store.len(), CPS_FULL_SAVE_BYTES as u64);
        assert!(store.is_dirty());
        store.flush().unwrap();
        assert!(!store.is_dirty());
        assert_eq!(fs::read(&direct_path).unwrap(), buf_8320);

        // Reopen with default_len = 128 and verify all 8320 bytes persist intact.
        let mut reopened = GrowableHostSaveStorage::open_or_defer_with_capacity(
            direct_path,
            CPS_EEPROM_BYTES as u64,
            0xFF,
        )
        .unwrap();
        assert_eq!(reopened.len(), CPS_FULL_SAVE_BYTES as u64);
        assert_eq!(reopened.read_all().unwrap(), buf_8320);

        // 2. Short initial write on a deferred file must NOT collapse self.len below default_len.
        let short_path = dir.join("board_short_then_grow.eep");
        let mut store2 = GrowableHostSaveStorage::open_or_defer_with_capacity(
            short_path.clone(),
            CPS_EEPROM_BYTES as u64,
            0xFF,
        )
        .unwrap();
        assert_eq!(store2.len(), CPS_EEPROM_BYTES as u64);
        assert_eq!(store2.write_at(0, &[0xC0, 0xDE]).unwrap(), 2);
        assert_eq!(
            store2.len(),
            CPS_EEPROM_BYTES as u64,
            "ensure_open() must never shrink self.len below default_len on deferred create"
        );
        let snap_128 = store2.read_all().unwrap();
        assert_eq!(snap_128.len(), CPS_EEPROM_BYTES);
        assert_eq!(&snap_128[0..2], &[0xC0, 0xDE]);
        assert!(snap_128[2..].iter().all(|&b| b == 0xFF));

        // Subsequent 8320 B write auto-grows cleanly and survives reopen.
        assert_eq!(store2.write_at(0, &buf_8320).unwrap(), CPS_FULL_SAVE_BYTES);
        assert_eq!(store2.len(), CPS_FULL_SAVE_BYTES as u64);
        store2.flush().unwrap();

        let mut reopened2 = GrowableHostSaveStorage::open_or_defer_with_capacity(
            short_path,
            CPS_EEPROM_BYTES as u64,
            0xFF,
        )
        .unwrap();
        assert_eq!(reopened2.len(), CPS_FULL_SAVE_BYTES as u64);
        assert_eq!(reopened2.read_all().unwrap(), buf_8320);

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
        for disc in [
            "disc.gdi",
            "disc.chd",
            "disc.cdi",
            "homebrew.elf",
            "1st_read.bin",
        ] {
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

        for disc in [
            "game.cue",
            "game.chd",
            "game.iso",
            "homebrew.elf",
            "boot.bin",
        ] {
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

    #[test]
    fn infers_neogeo_and_cps_extensions_and_media_slots() {
        assert_eq!(infer_system_from_extension("neo"), Some(SystemId::NeoGeo));
        assert_eq!(infer_system_from_extension("NEO"), Some(SystemId::NeoGeo));
        for ext in ["cps", "cps1", "cps2", "CPS", "CPS1", "CPS2"] {
            assert_eq!(infer_system_from_extension(ext), Some(SystemId::Cps));
        }

        for cart in [
            "game.neo",
            "game.zip",
            "game.bin",
            "game.rom",
            "nvram_test.neo",
        ] {
            assert_eq!(
                resolve_media_slot_for_path(SystemId::NeoGeo, Path::new(cart)),
                0
            );
        }
        for memcard in [
            "neogeo-memcard.mem",
            "card.mem",
            "card.mcr",
            "game.sav",
            "saves/nvram/game.sav",
        ] {
            assert_eq!(
                resolve_media_slot_for_path(SystemId::NeoGeo, Path::new(memcard)),
                1
            );
        }
        for nvram in [
            "neogeo-mvs-nvram.sav",
            "NEOGEO-MVS-NVRAM.SAV",
            "neogeo-mvs-nvram.nv",
            "game.srm",
            "mvs.nv",
            "mvs.nvram",
            "mvs.srm",
        ] {
            assert_eq!(
                resolve_media_slot_for_path(SystemId::NeoGeo, Path::new(nvram)),
                2
            );
        }

        for romset in ["game.cps", "game.cps1", "game.cps2", "game.zip", "game.bin"] {
            assert_eq!(
                resolve_media_slot_for_path(SystemId::Cps, Path::new(romset)),
                0
            );
        }
        for save in ["game.eep", "game.nv", "game.nvram", "game.sav", "game.srm"] {
            assert_eq!(
                resolve_media_slot_for_path(SystemId::Cps, Path::new(save)),
                1
            );
        }
    }

    #[test]
    fn infers_ws_ngp_vb_extensions_and_media_slots() {
        for ext in ["ws", "wsc", "WS", "WSC"] {
            assert_eq!(infer_system_from_extension(ext), Some(SystemId::Ws));
        }
        for ext in ["ngp", "ngc", "npc", "ngf", "NGP", "NGC", "NPC", "NGF"] {
            assert_eq!(infer_system_from_extension(ext), Some(SystemId::Ngp));
        }
        for ext in ["vb", "vboy", "VB", "VBOY"] {
            assert_eq!(infer_system_from_extension(ext), Some(SystemId::Vb));
        }

        for cart in ["game.ws", "game.wsc", "game.bin", "game.rom"] {
            assert_eq!(
                resolve_media_slot_for_path(SystemId::Ws, Path::new(cart)),
                0
            );
        }
        for save in ["game.sav", "game.srm", "game.eep", "game.rtc"] {
            assert_eq!(
                resolve_media_slot_for_path(SystemId::Ws, Path::new(save)),
                1
            );
        }

        for cart in ["game.ngp", "game.ngc", "game.npc", "game.bin"] {
            assert_eq!(
                resolve_media_slot_for_path(SystemId::Ngp, Path::new(cart)),
                0
            );
        }
        for save in ["game.ngf", "game.sav", "game.fla", "game.srm"] {
            assert_eq!(
                resolve_media_slot_for_path(SystemId::Ngp, Path::new(save)),
                1
            );
        }

        for cart in ["game.vb", "game.vboy", "game.bin"] {
            assert_eq!(
                resolve_media_slot_for_path(SystemId::Vb, Path::new(cart)),
                0
            );
        }
        for save in ["game.sav", "game.srm"] {
            assert_eq!(
                resolve_media_slot_for_path(SystemId::Vb, Path::new(save)),
                1
            );
        }

        // WS, NGP, and VB auto-grow on write (default capacity is None so blank files start empty).
        assert_eq!(default_save_capacity_for_slot(SystemId::Ws, 1), None);
        assert_eq!(default_save_capacity_for_slot(SystemId::Ngp, 1), None);
        assert_eq!(default_save_capacity_for_slot(SystemId::Vb, 1), None);
    }

    #[test]
    fn infers_dos_fmtowns_mcd_extensions_and_media_slots() {
        for ext in ["com", "exe", "ima", "vhd", "img", "COM", "EXE", "VHD"] {
            assert_eq!(infer_system_from_extension(ext), Some(SystemId::Dos));
        }
        for ext in ["hd0", "cmos", "HD0", "CMOS"] {
            assert_eq!(infer_system_from_extension(ext), Some(SystemId::FmTowns));
        }

        // DOS slots: 0=FDD_A, 2=HDD_C, 3=CDROM, 4=EXEC
        assert_eq!(
            resolve_media_slot_for_path(SystemId::Dos, Path::new("boot.ima")),
            0
        );
        assert_eq!(
            resolve_media_slot_for_path(SystemId::Dos, Path::new("floppy.img")),
            0
        );
        assert_eq!(
            resolve_media_slot_for_path(SystemId::Dos, Path::new("dos_hdd.img")),
            2
        );
        assert_eq!(
            resolve_media_slot_for_path(SystemId::Dos, Path::new("drivec.vhd")),
            2
        );
        assert_eq!(
            resolve_media_slot_for_path(SystemId::Dos, Path::new("drivec.wcov")),
            2
        );
        assert_eq!(
            resolve_media_slot_for_path(SystemId::Dos, Path::new("disc.cue")),
            3
        );
        assert_eq!(
            resolve_media_slot_for_path(SystemId::Dos, Path::new("disc.iso")),
            3
        );
        assert_eq!(
            resolve_media_slot_for_path(SystemId::Dos, Path::new("game.com")),
            4
        );
        assert_eq!(
            resolve_media_slot_for_path(SystemId::Dos, Path::new("game.exe")),
            4
        );

        // FM Towns slots: 0=CDROM, 1=FDD0, 3=HDD0, 4=CMOS
        assert_eq!(
            resolve_media_slot_for_path(SystemId::FmTowns, Path::new("towns.cue")),
            0
        );
        assert_eq!(
            resolve_media_slot_for_path(SystemId::FmTowns, Path::new("towns.iso")),
            0
        );
        assert_eq!(
            resolve_media_slot_for_path(SystemId::FmTowns, Path::new("towns.chd")),
            0
        );
        assert_eq!(
            resolve_media_slot_for_path(SystemId::FmTowns, Path::new("disk.d88")),
            1
        );
        assert_eq!(
            resolve_media_slot_for_path(SystemId::FmTowns, Path::new("disk.fdi")),
            1
        );
        assert_eq!(
            resolve_media_slot_for_path(SystemId::FmTowns, Path::new("fdd0.bin")),
            1
        );
        assert_eq!(
            resolve_media_slot_for_path(SystemId::FmTowns, Path::new("scsi.hdi")),
            3
        );
        assert_eq!(
            resolve_media_slot_for_path(SystemId::FmTowns, Path::new("scsi.hd0")),
            3
        );
        assert_eq!(
            resolve_media_slot_for_path(SystemId::FmTowns, Path::new("scsi.wcov")),
            3
        );
        assert_eq!(
            resolve_media_slot_for_path(SystemId::FmTowns, Path::new("fmtowns.cmos")),
            4
        );
        assert_eq!(
            resolve_media_slot_for_path(SystemId::FmTowns, Path::new("fmtowns-cmos.sav")),
            4
        );

        // Mega-CD slots: 0=DISC, 1=BRAM_INTERNAL, 2=BRAM_CART
        assert_eq!(
            resolve_media_slot_for_path(SystemId::Mcd, Path::new("disc.cue")),
            0
        );
        assert_eq!(
            resolve_media_slot_for_path(SystemId::Mcd, Path::new("disc.chd")),
            0
        );
        assert_eq!(
            resolve_media_slot_for_path(SystemId::Mcd, Path::new("disc.iso")),
            0
        );
        assert_eq!(
            resolve_media_slot_for_path(SystemId::Mcd, Path::new("mcd-bram-int.brm")),
            1
        );
        assert_eq!(
            resolve_media_slot_for_path(SystemId::Mcd, Path::new("internal.sav")),
            1
        );
        assert_eq!(
            resolve_media_slot_for_path(SystemId::Mcd, Path::new("mcd-bram-cart.brm")),
            2
        );
        assert_eq!(
            resolve_media_slot_for_path(SystemId::Mcd, Path::new("backup.brm2")),
            2
        );
        assert_eq!(
            resolve_media_slot_for_path(SystemId::Mcd, Path::new("cart_save.sav")),
            2
        );
    }

    #[test]
    fn infers_c64_and_amiga_extensions_and_media_slots() {
        for ext in ["prg", "crt", "d64", "g64", "t64", "tap", "ef", "PRG", "D64"] {
            assert_eq!(infer_system_from_extension(ext), Some(SystemId::C64));
        }
        assert_eq!(infer_system_from_extension("adf"), Some(SystemId::Amiga));
        assert_eq!(infer_system_from_extension("ADF"), Some(SystemId::Amiga));
        // Extension-only `.hdf` must keep X68000 non-regression; header probing lives in CLI auto-detect.
        assert_eq!(infer_system_from_extension("hdf"), Some(SystemId::X68k));

        // C64 slots: 0=CARTRIDGE, 1=DISK8, 2=TAPE, 3=PRG, 4=EASYFLASH
        assert_eq!(
            resolve_media_slot_for_path(SystemId::C64, Path::new("game.crt")),
            0
        );
        assert_eq!(
            resolve_media_slot_for_path(SystemId::C64, Path::new("disk.d64")),
            1
        );
        assert_eq!(
            resolve_media_slot_for_path(SystemId::C64, Path::new("disk.g64")),
            1
        );
        assert_eq!(
            resolve_media_slot_for_path(SystemId::C64, Path::new("tape.t64")),
            2
        );
        assert_eq!(
            resolve_media_slot_for_path(SystemId::C64, Path::new("tape.tap")),
            2
        );
        assert_eq!(
            resolve_media_slot_for_path(SystemId::C64, Path::new("demo.prg")),
            3
        );
        assert_eq!(
            resolve_media_slot_for_path(SystemId::C64, Path::new("easyflash_save.crt")),
            4
        );
        assert_eq!(
            resolve_media_slot_for_path(SystemId::C64, Path::new("flash.ef")),
            4
        );
        assert_eq!(
            resolve_media_slot_for_path(SystemId::C64, Path::new("flash.sav")),
            4
        );

        // Amiga slots: 0=DF0, 4=HDF0 (.hdf / .wcov)
        assert_eq!(
            resolve_media_slot_for_path(SystemId::Amiga, Path::new("boot.adf")),
            0
        );
        assert_eq!(
            resolve_media_slot_for_path(SystemId::Amiga, Path::new("wb31.hdf")),
            4
        );
        assert_eq!(
            resolve_media_slot_for_path(SystemId::Amiga, Path::new("wb31.wcov")),
            4
        );
    }

    #[test]
    fn infers_coleco_atari_lynx_extensions_and_media_slots() {
        assert_eq!(infer_system_from_extension("col"), Some(SystemId::Coleco));
        assert_eq!(infer_system_from_extension("COL"), Some(SystemId::Coleco));
        for ext in ["a26", "a78", "hsc", "A26", "A78"] {
            assert_eq!(infer_system_from_extension(ext), Some(SystemId::Atari));
        }
        for ext in ["lnx", "lyx", "o", "LNX", "LYX", "O"] {
            assert_eq!(infer_system_from_extension(ext), Some(SystemId::Lynx));
        }
        // Preserve extension-only non-regression for `.rom` (MSX) and `.bin` (PSX).
        assert_eq!(infer_system_from_extension("rom"), Some(SystemId::Msx));
        assert_eq!(infer_system_from_extension("bin"), Some(SystemId::Psx));

        // ColecoVision slots: 0=CARTRIDGE, 1=SAVE
        assert_eq!(
            resolve_media_slot_for_path(SystemId::Coleco, Path::new("game.col")),
            0
        );
        assert_eq!(
            resolve_media_slot_for_path(SystemId::Coleco, Path::new("game.eep")),
            1
        );
        assert_eq!(
            resolve_media_slot_for_path(SystemId::Coleco, Path::new("game.sav")),
            1
        );

        // Atari 2600/7800 slots: 0=CARTRIDGE, 1=HSC_NVRAM, 2=SAVEKEY_EEPROM
        assert_eq!(
            resolve_media_slot_for_path(SystemId::Atari, Path::new("demo.a26")),
            0
        );
        assert_eq!(
            resolve_media_slot_for_path(SystemId::Atari, Path::new("demo.a78")),
            0
        );
        assert_eq!(
            resolve_media_slot_for_path(SystemId::Atari, Path::new("scores.hsc")),
            1
        );
        assert_eq!(
            resolve_media_slot_for_path(SystemId::Atari, Path::new("scores.nvram")),
            1
        );
        assert_eq!(
            resolve_media_slot_for_path(SystemId::Atari, Path::new("savekey.eep")),
            2
        );
        assert_eq!(
            resolve_media_slot_for_path(SystemId::Atari, Path::new("savekey_slot.sav")),
            2
        );
        assert_eq!(
            resolve_media_slot_for_path(SystemId::Atari, Path::new("hsc_backup.sav")),
            1
        );
        assert_eq!(
            default_save_capacity_for_slot(SystemId::Atari, 1),
            Some((4 * 1024, 0xFF))
        );
        assert_eq!(
            default_save_capacity_for_slot(SystemId::Atari, 2),
            Some((32 * 1024, 0xFF))
        );

        // Atari Lynx slots: 0=CART, 1=EEPROM
        assert_eq!(
            resolve_media_slot_for_path(SystemId::Lynx, Path::new("demo.lnx")),
            0
        );
        assert_eq!(
            resolve_media_slot_for_path(SystemId::Lynx, Path::new("demo.lyx")),
            0
        );
        assert_eq!(
            resolve_media_slot_for_path(SystemId::Lynx, Path::new("homebrew.o")),
            0
        );
        assert_eq!(
            resolve_media_slot_for_path(SystemId::Lynx, Path::new("save.eep")),
            1
        );
        assert_eq!(
            resolve_media_slot_for_path(SystemId::Lynx, Path::new("save.sav")),
            1
        );
    }

    #[test]
    fn probe_hdf_is_amiga_disambiguates_amiga_and_x68k_headers() {
        let dir = temp_dir("probe_hdf");

        // Amiga RDB ("RDSK") at block 0 and block 3
        let rdsk0 = dir.join("rdsk0.hdf");
        let mut b = vec![0u8; 4096];
        b[0..4].copy_from_slice(b"RDSK");
        fs::write(&rdsk0, &b).unwrap();
        assert!(probe_hdf_is_amiga(&rdsk0));

        let rdsk3 = dir.join("rdsk3.hdf");
        let mut b3 = vec![0u8; 4096];
        b3[3 * 512..3 * 512 + 4].copy_from_slice(b"RDSK");
        fs::write(&rdsk3, &b3).unwrap();
        assert!(probe_hdf_is_amiga(&rdsk3));

        // Amiga OFS/FFS/SFS/PFS partition headers
        for (name, magic) in [
            ("dos0.hdf", *b"DOS\0"),
            ("dos3.hdf", *b"DOS\x03"),
            ("dos7.hdf", *b"DOS\x07"),
            ("sfs0.hdf", *b"SFS\0"),
            ("pfs1.hdf", *b"PFS\x01"),
            ("pfs3.hdf", *b"PFS\x03"),
            ("pds3.hdf", *b"PDS\x03"),
        ] {
            let p = dir.join(name);
            let mut img = vec![0u8; 1024];
            img[0..4].copy_from_slice(&magic);
            fs::write(&p, &img).unwrap();
            assert!(probe_hdf_is_amiga(&p), "expected {name} to probe as Amiga");
        }

        // Sharp X68000 SASI/SCSI & headerless `.hdf` must stay false (X68k non-regression)
        let x68 = dir.join("human68k.hdf");
        let mut x68_img = vec![0u8; 4096];
        x68_img[0..8].copy_from_slice(b"X68SCSI1");
        fs::write(&x68, &x68_img).unwrap();
        assert!(!probe_hdf_is_amiga(&x68));

        let headerless = dir.join("raw.hdf");
        fs::write(&headerless, vec![0u8; 4096]).unwrap();
        assert!(!probe_hdf_is_amiga(&headerless));

        // Non-existent path returns false cleanly
        assert!(!probe_hdf_is_amiga(&dir.join("missing.hdf")));

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn growable_host_save_storage_grows_short_lynx_eeprom_without_truncation() {
        let dir = temp_dir("lynx_eeprom_grow");
        let eep_path = dir.join("game.eep");

        // Pre-populate an existing 128 B (93C46) EEPROM file on disk.
        let mut init_128 = vec![0xFFu8; 128];
        init_128[0..4].copy_from_slice(&[0xDE, 0xAD, 0xBE, 0xEF]);
        fs::write(&eep_path, &init_128).unwrap();

        // Grow to 512 B (93C66) and flush without truncation.
        let mut store = GrowableHostSaveStorage::open_or_defer(eep_path.clone()).unwrap();
        assert_eq!(store.len(), 128);
        let mut payload_512 = vec![0x5Au8; 512];
        payload_512[0..4].copy_from_slice(&[0xDE, 0xAD, 0xBE, 0xEF]);
        payload_512[508..512].copy_from_slice(&[0xCA, 0xFE, 0xBA, 0xBE]);
        assert_eq!(store.write_at(0, &payload_512).unwrap(), 512);
        assert_eq!(store.len(), 512);
        store.flush().unwrap();
        assert_eq!(fs::read(&eep_path).unwrap(), payload_512);

        // Grow further to 2048 B (93C86) and verify reopen round-trip.
        let mut payload_2048 = vec![0xA5u8; 2048];
        payload_2048[0..512].copy_from_slice(&payload_512);
        payload_2048[2044..2048].copy_from_slice(&[0x13, 0x37, 0xC0, 0xDE]);
        assert_eq!(store.write_at(0, &payload_2048).unwrap(), 2048);
        assert_eq!(store.len(), 2048);
        store.flush().unwrap();

        let mut reopened = GrowableHostSaveStorage::open_or_defer(eep_path).unwrap();
        assert_eq!(reopened.len(), 2048);
        assert_eq!(reopened.read_all().unwrap(), payload_2048);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn probe_phase21_system_guards_coleco_size_and_excludes_a2600_md_sms_nes() {
        let dir = temp_dir("probe_p21");

        // 4 KiB Atari 2600 `.bin` starting with TAX; EOR zp,X ($AA $55) must NOT detect as Coleco.
        let a26_bin = dir.join("vcs_4k.bin");
        let mut a26_data = vec![0xEAu8; 4096];
        a26_data[0] = 0xAA;
        a26_data[1] = 0x55;
        fs::write(&a26_bin, &a26_data).unwrap();
        assert_eq!(probe_phase21_system(&a26_bin), None);

        // Mega Drive `.bin` with $AA $55 at 0..2 and "SEGA" at 0x100 must NOT detect as Coleco.
        let md_bin = dir.join("genesis.bin");
        let mut md_data = vec![0u8; 16 * 1024];
        md_data[0] = 0xAA;
        md_data[1] = 0x55;
        md_data[0x100..0x104].copy_from_slice(b"SEGA");
        fs::write(&md_bin, &md_data).unwrap();
        assert_eq!(probe_phase21_system(&md_bin), None);

        // SMS `.bin` with $55 $AA at 0..2 and "TMR SEGA" at 0x7FF0 must NOT detect as Coleco.
        let sms_bin = dir.join("master_system.bin");
        let mut sms_data = vec![0u8; 32 * 1024];
        sms_data[0] = 0x55;
        sms_data[1] = 0xAA;
        sms_data[0x7FF0..0x7FF8].copy_from_slice(b"TMR SEGA");
        fs::write(&sms_bin, &sms_data).unwrap();
        assert_eq!(probe_phase21_system(&sms_bin), None);

        // NES header in `.bin` must NOT detect as Phase 21.
        let nes_bin = dir.join("ines.bin");
        let mut nes_data = vec![0u8; 16 * 1024];
        nes_data[0..4].copy_from_slice(b"NES\x1A");
        fs::write(&nes_bin, &nes_data).unwrap();
        assert_eq!(probe_phase21_system(&nes_bin), None);

        // Oversized (> 1 MiB) `.bin` starting with $AA $55 (e.g. CD track) must NOT detect as Coleco.
        let big_bin = dir.join("cd_track.bin");
        let mut big_data = vec![0u8; 1024 * 1024 + 512];
        big_data[0] = 0xAA;
        big_data[1] = 0x55;
        fs::write(&big_bin, &big_data).unwrap();
        assert_eq!(probe_phase21_system(&big_bin), None);

        // Valid 8 KiB & 32 KiB Coleco `.bin`/`.rom` ($AA55 and $55AA) detect as Coleco.
        let col_aa55 = dir.join("coleco_8k.bin");
        let mut c1 = vec![0u8; 8192];
        c1[0] = 0xAA;
        c1[1] = 0x55;
        fs::write(&col_aa55, &c1).unwrap();
        assert_eq!(probe_phase21_system(&col_aa55), Some(SystemId::Coleco));

        let col_55aa = dir.join("coleco_32k.rom");
        let mut c2 = vec![0u8; 32 * 1024];
        c2[0] = 0x55;
        c2[1] = 0xAA;
        fs::write(&col_55aa, &c2).unwrap();
        assert_eq!(probe_phase21_system(&col_55aa), Some(SystemId::Coleco));

        // Valid Atari 7800 header in `.bin` detects as Atari.
        let a78_bin = dir.join("prosystem.bin");
        let mut a78 = vec![0u8; 128 + 16 * 1024];
        a78[0] = 1;
        a78[1..10].copy_from_slice(b"ATARI7800");
        fs::write(&a78_bin, &a78).unwrap();
        assert_eq!(probe_phase21_system(&a78_bin), Some(SystemId::Atari));

        // Valid Lynx `.lnx` and BLL `.o` headers in `.bin` detect as Lynx.
        let lnx_bin = dir.join("handheld.bin");
        let mut lnx = vec![0u8; 64 + 1024];
        lnx[0..4].copy_from_slice(b"LYNX");
        fs::write(&lnx_bin, &lnx).unwrap();
        assert_eq!(probe_phase21_system(&lnx_bin), Some(SystemId::Lynx));

        let bll_bin = dir.join("homebrew.bin");
        let mut bll = vec![0u8; 128];
        bll[0] = 0x80;
        bll[1] = 0x08;
        bll[6..10].copy_from_slice(b"BS93");
        fs::write(&bll_bin, &bll).unwrap();
        assert_eq!(probe_phase21_system(&bll_bin), Some(SystemId::Lynx));

        let _ = fs::remove_dir_all(&dir);
    }
}
