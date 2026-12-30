// SPDX-License-Identifier: MIT
//! Dual Media Source & Jailed Native Persistence for the Local Native Bridge:
//! 1. [`HostFileBlockStorage`]: 0-copy `std::fs::File` `BlockStorage` wrapped in a 64 KiB
//!    [`LruBlockCache`] (64 MiB default) for jailed `--roms-dir` local libraries (instant boot on
//!    multi-GiB optical images with zero full-file copies).
//! 2. [`GrowableHostSaveStorage`]: Lazy-create persistent save storage inside jailed `--saves-dir`.
//! 3. [`RemoteChunkBlockStorage`]: Synchronous `BlockStorage` for browser drag-and-drop files
//!    `> 64 MiB` that issues `BlockReadReq` (`0x40`) over the WebSocket transport, awaits
//!    `BlockReadResp` (`0x41`), and caches in 64 KiB LRU blocks.

use std::collections::HashMap;
use std::fs::{self, File};
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{mpsc, Arc, Mutex};
use std::time::Duration;

use serde::{Deserialize, Serialize};
use wasmulator_core_api::{BlockStorage, StorageError, SystemId};
use wasmulator_runtime_common::{LruBlockCache, LRU_BLOCK_SIZE};

use crate::error::BridgeError;
use crate::protocol::{BlockReadReq, BlockReadResp, BlockReadStatus};
use crate::security::JailedDir;

/// Media files `<= 64 MiB` upload inline from browser drag-and-drop; `> 64 MiB` stream via
/// 64 KiB remote chunks (`BlockReadReq` / `BlockReadResp`).
pub const DRAG_INLINE_THRESHOLD_BYTES: u64 = 64 * 1024 * 1024;

/// Default native bridge LRU cache block count (`1024 × 64 KiB = 64 MiB`).
pub const DEFAULT_BRIDGE_LRU_BLOCKS: usize = 1024;

/// Default timeout waiting for browser `BlockReadResp` chunk replies.
pub const DEFAULT_REMOTE_BLOCK_TIMEOUT: Duration = Duration::from_secs(10);

/// 0-copy synchronous random-access [`BlockStorage`] backed directly by `std::fs::File`.
pub struct HostFileBlockStorage {
    file: File,
    len: u64,
    writable: bool,
    dirty: bool,
}

impl HostFileBlockStorage {
    pub fn open_read_only(path: &Path) -> Result<Self, BridgeError> {
        let file = File::open(path)?;
        let len = file.metadata()?.len();
        Ok(Self {
            file,
            len,
            writable: false,
            dirty: false,
        })
    }

    pub fn open_read_write(path: &Path) -> Result<Self, BridgeError> {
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
) -> Result<LruBlockCache<HostFileBlockStorage>, BridgeError> {
    let storage = HostFileBlockStorage::open_read_only(path)?;
    Ok(LruBlockCache::with_block_size(
        storage,
        LRU_BLOCK_SIZE,
        cache_blocks.max(16),
    ))
}

/// Lazy-create growable file-backed [`BlockStorage`] for jailed battery SRAM / Memory Cards.
pub struct GrowableHostSaveStorage {
    path: PathBuf,
    file: Option<File>,
    len: u64,
    dirty: bool,
}

impl GrowableHostSaveStorage {
    pub fn open_or_defer(path: PathBuf) -> Result<Self, BridgeError> {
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

/// Abstract synchronous request/response transport used by [`RemoteChunkBlockStorage`] to fetch
/// random-access blocks from the connected browser tab (`BlockReadReq` / `BlockReadResp`).
pub trait RemoteBlockTransport: Send + Sync {
    fn request_block(&self, req: BlockReadReq, timeout: Duration) -> Result<BlockReadResp, StorageError>;
}

/// Thread-safe broker correlating outgoing `BlockReadReq` (`0x40`) packets sent over a WebSocket
/// writer with incoming `BlockReadResp` (`0x41`) frames delivered asynchronously by the reader thread.
pub struct BlockReadBroker {
    next_req_id: AtomicU32,
    pending: Mutex<HashMap<u32, mpsc::Sender<BlockReadResp>>>,
    send_req: Box<dyn Fn(BlockReadReq) -> Result<(), String> + Send + Sync>,
}

impl BlockReadBroker {
    pub fn new<F>(send_req: F) -> Self
    where
        F: Fn(BlockReadReq) -> Result<(), String> + Send + Sync + 'static,
    {
        Self {
            next_req_id: AtomicU32::new(1),
            pending: Mutex::new(HashMap::new()),
            send_req: Box::new(send_req),
        }
    }

    /// Allocates the next unique `req_id` and waits synchronously for the matching `BlockReadResp`.
    pub fn issue_read(
        &self,
        slot_id: u8,
        offset: u64,
        length: u32,
        timeout: Duration,
    ) -> Result<BlockReadResp, StorageError> {
        let req_id = self.next_req_id.fetch_add(1, Ordering::Relaxed);
        let (tx, rx) = mpsc::channel();
        {
            let mut guard = self
                .pending
                .lock()
                .map_err(|_| StorageError::Io(String::from("block broker mutex poisoned")))?;
            guard.insert(req_id, tx);
        }

        let req = BlockReadReq {
            req_id,
            slot_id,
            offset,
            length,
        };
        if let Err(err) = (self.send_req)(req) {
            if let Ok(mut guard) = self.pending.lock() {
                guard.remove(&req_id);
            }
            return Err(StorageError::Io(format!(
                "failed to send BlockReadReq #{req_id}: {err}"
            )));
        }

        match rx.recv_timeout(timeout) {
            Ok(resp) => Ok(resp),
            Err(err) => {
                if let Ok(mut guard) = self.pending.lock() {
                    guard.remove(&req_id);
                }
                Err(StorageError::Io(format!(
                    "BlockReadReq #{req_id} timed out or disconnected: {err}"
                )))
            }
        }
    }

    /// Delivers an incoming `BlockReadResp` (`0x41`) from the WebSocket reader thread.
    pub fn resolve(&self, resp: BlockReadResp) -> bool {
        let tx_opt = self
            .pending
            .lock()
            .ok()
            .and_then(|mut map| map.remove(&resp.req_id));
        if let Some(tx) = tx_opt {
            tx.send(resp).is_ok()
        } else {
            false
        }
    }

    /// Cancels all in-flight block read waiters (called on WebSocket disconnect).
    pub fn cancel_all(&self) {
        if let Ok(mut map) = self.pending.lock() {
            map.clear();
        }
    }
}

impl RemoteBlockTransport for BlockReadBroker {
    fn request_block(
        &self,
        req: BlockReadReq,
        timeout: Duration,
    ) -> Result<BlockReadResp, StorageError> {
        self.issue_read(req.slot_id, req.offset, req.length, timeout)
    }
}

/// Synchronous [`BlockStorage`] for large (`> 64 MiB`) browser drag-and-drop files.
///
/// Always wrap inside [`LruBlockCache`] (`open_remote_chunk_lru`) so guest sequential/random
/// reads coalesce into 64 KiB WebSocket `BlockReadReq` fetches.
pub struct RemoteChunkBlockStorage {
    slot_id: u8,
    len: u64,
    transport: Arc<dyn RemoteBlockTransport>,
    timeout: Duration,
}

impl RemoteChunkBlockStorage {
    pub fn new(slot_id: u8, len: u64, transport: Arc<dyn RemoteBlockTransport>) -> Self {
        Self {
            slot_id,
            len,
            transport,
            timeout: DEFAULT_REMOTE_BLOCK_TIMEOUT,
        }
    }

    pub fn with_timeout(mut self, timeout: Duration) -> Self {
        self.timeout = timeout;
        self
    }
}

impl BlockStorage for RemoteChunkBlockStorage {
    fn len(&self) -> u64 {
        self.len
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

        let req_len = u32::try_from(to_read).unwrap_or(LRU_BLOCK_SIZE as u32);
        let resp = self.transport.request_block(
            BlockReadReq {
                req_id: 0,
                slot_id: self.slot_id,
                offset,
                length: req_len,
            },
            self.timeout,
        )?;

        match resp.status {
            BlockReadStatus::Ok => {
                let copy_len = resp.data.len().min(to_read);
                out[..copy_len].copy_from_slice(&resp.data[..copy_len]);
                Ok(copy_len)
            }
            BlockReadStatus::Eof => Ok(0),
            BlockReadStatus::IoError => Err(StorageError::Io(format!(
                "browser reported IoError for slot {} offset {offset}",
                self.slot_id
            ))),
        }
    }
}

/// Wraps a [`RemoteChunkBlockStorage`] inside a 64 KiB [`LruBlockCache`].
pub fn open_remote_chunk_lru(
    slot_id: u8,
    size_bytes: u64,
    transport: Arc<dyn RemoteBlockTransport>,
    cache_blocks: usize,
) -> LruBlockCache<RemoteChunkBlockStorage> {
    let remote = RemoteChunkBlockStorage::new(slot_id, size_bytes, transport);
    LruBlockCache::with_block_size(remote, LRU_BLOCK_SIZE, cache_blocks.max(16))
}

/// Single media file entry exposed by `list_library` ControlReq.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct LibraryEntry {
    pub path: String,
    pub name: String,
    #[serde(rename = "sizeBytes")]
    pub size_bytes: u64,
    pub extension: String,
    #[serde(rename = "inferredSystem", skip_serializing_if = "Option::is_none")]
    pub inferred_system: Option<String>,
}

/// Infers the most likely [`SystemId`] slug from a media file extension.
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
        "iso" | "cue" | "chd" | "bin" => Some(SystemId::Psx),
        _ => None,
    }
}

/// Resolves the primary media slot ID for `(system, path)` matching `apps/cli/src/factory.rs`.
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
        _ => 0,
    }
}

/// Manages jailed local ROM, save, and firmware directories for a bridge instance.
#[derive(Clone, Debug, Default)]
pub struct BridgeMediaManager {
    pub roms_dir: Option<JailedDir>,
    pub saves_dir: Option<JailedDir>,
    pub firmware_dir: Option<JailedDir>,
    pub lru_cache_blocks: usize,
}

impl BridgeMediaManager {
    pub fn from_paths(
        roms: Option<&Path>,
        saves: Option<&Path>,
        firmware: Option<&Path>,
    ) -> Result<Self, BridgeError> {
        let roms_dir = roms.map(JailedDir::new).transpose()?;
        let saves_dir = saves.map(JailedDir::create_or_open).transpose()?;
        let firmware_dir = firmware.map(JailedDir::new).transpose()?;
        Ok(Self {
            roms_dir,
            saves_dir,
            firmware_dir,
            lru_cache_blocks: DEFAULT_BRIDGE_LRU_BLOCKS,
        })
    }

    #[inline]
    pub fn has_local_library(&self) -> bool {
        self.roms_dir.is_some()
    }

    /// Scans the jailed `--roms-dir` (up to 6 directories deep) and returns sorted library items.
    pub fn list_library(&self) -> Result<Vec<LibraryEntry>, BridgeError> {
        let Some(ref jail) = self.roms_dir else {
            return Ok(Vec::new());
        };
        let files = jail.list_files(6)?;
        Ok(files
            .into_iter()
            .map(|f| {
                let ext = Path::new(&f.name)
                    .extension()
                    .and_then(|e| e.to_str())
                    .unwrap_or("")
                    .to_ascii_lowercase();
                let inferred_system = infer_system_from_extension(&ext).map(|s| s.as_str().to_string());
                LibraryEntry {
                    path: f.rel_path,
                    name: f.name,
                    size_bytes: f.size_bytes,
                    extension: ext,
                    inferred_system,
                }
            })
            .collect())
    }

    /// Resolves and opens a jailed ROM file as a 0-copy 64 KiB LRU [`BlockStorage`].
    pub fn open_jailed_rom(
        &self,
        rel_path: &str,
    ) -> Result<(PathBuf, Box<dyn BlockStorage>), BridgeError> {
        let jail = self.roms_dir.as_ref().ok_or_else(|| {
            BridgeError::Security(String::from("--roms-dir is not configured on this bridge"))
        })?;
        let canonical = jail.resolve_existing(rel_path)?;
        let lru = open_host_file_lru(&canonical, self.lru_cache_blocks)?;
        Ok((canonical, Box::new(lru)))
    }

    /// Resolves a sibling file referenced by a `.cue` sheet strictly inside `--roms-dir`.
    pub fn open_jailed_cue_track(
        &self,
        cue_canonical: &Path,
        track_filename: &str,
    ) -> Result<Box<dyn BlockStorage>, BridgeError> {
        let jail = self.roms_dir.as_ref().ok_or_else(|| {
            BridgeError::Security(String::from("--roms-dir is not configured on this bridge"))
        })?;
        let cue_parent = cue_canonical.parent().unwrap_or_else(|| jail.root());
        let rel_parent = cue_parent.strip_prefix(jail.root()).map_err(|_| {
            BridgeError::Security(String::from("cue parent outside jailed --roms-dir"))
        })?;
        let leaf = Path::new(track_filename)
            .file_name()
            .and_then(|s| s.to_str())
            .ok_or_else(|| {
                BridgeError::Security(format!("invalid .cue track filename '{track_filename}'"))
            })?;
        let rel_str = if rel_parent.as_os_str().is_empty() {
            leaf.to_string()
        } else {
            format!("{}/{leaf}", rel_parent.to_string_lossy().replace('\\', "/"))
        };
        let canonical = jail.resolve_existing(&rel_str)?;
        let lru = open_host_file_lru(&canonical, self.lru_cache_blocks)?;
        Ok(Box::new(lru))
    }

    /// Opens or defers a jailed persistent save file inside `--saves-dir`.
    pub fn open_jailed_save(&self, rel_path: &str) -> Result<Box<dyn BlockStorage>, BridgeError> {
        let jail = self.saves_dir.as_ref().ok_or_else(|| {
            BridgeError::Security(String::from("--saves-dir is not configured on this bridge"))
        })?;
        let target = jail.resolve_for_write(rel_path)?;
        Ok(Box::new(GrowableHostSaveStorage::open_or_defer(target)?))
    }

    /// Reads a jailed firmware file from `--firmware-dir`.
    pub fn read_jailed_firmware(&self, rel_path: &str) -> Result<Vec<u8>, BridgeError> {
        let jail = self.firmware_dir.as_ref().ok_or_else(|| {
            BridgeError::Security(String::from(
                "--firmware-dir is not configured on this bridge",
            ))
        })?;
        let canonical = jail.resolve_existing(rel_path)?;
        Ok(fs::read(canonical)?)
    }

    /// Writes a `.wstate` save state file safely inside `--saves-dir`.
    pub fn write_jailed_savestate(&self, rel_path: &str, bytes: &[u8]) -> Result<PathBuf, BridgeError> {
        let jail = self.saves_dir.as_ref().ok_or_else(|| {
            BridgeError::Security(String::from("--saves-dir is not configured on this bridge"))
        })?;
        let target = jail.resolve_for_write(rel_path)?;
        if let Some(parent) = target.parent() {
            fs::create_dir_all(parent)?;
        }
        fs::write(&target, bytes)?;
        Ok(target)
    }

    /// Reads a `.wstate` save state file safely from `--saves-dir`.
    pub fn read_jailed_savestate(&self, rel_path: &str) -> Result<Vec<u8>, BridgeError> {
        let jail = self.saves_dir.as_ref().ok_or_else(|| {
            BridgeError::Security(String::from("--saves-dir is not configured on this bridge"))
        })?;
        let canonical = jail.resolve_existing(rel_path)?;
        Ok(fs::read(canonical)?)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::security::generate_token_128;

    #[test]
    fn host_file_block_storage_zero_copy_reads_through_64k_lru() {
        let dir = std::env::temp_dir().join(format!(
            "wasmulator_media_test_{}_{}",
            std::process::id(),
            generate_token_128().unwrap()
        ));
        fs::create_dir_all(&dir).unwrap();
        let file_path = dir.join("large_dummy.iso");

        // Write 256 KiB patterned file (4 x 64 KiB LRU blocks).
        let mut expected = vec![0u8; 256 * 1024];
        for (i, b) in expected.iter_mut().enumerate() {
            *b = ((i.wrapping_mul(31)) ^ (i >> 8)) as u8;
        }
        fs::write(&file_path, &expected).unwrap();

        let mut cached = open_host_file_lru(&file_path, 16).unwrap();
        assert_eq!(cached.len(), expected.len() as u64);

        // Cross-block read spanning blocks 1 and 2.
        let mut out = vec![0u8; 4096];
        cached.read_exact_at(65_536 - 1024, &mut out).unwrap();
        assert_eq!(&out[..], &expected[65_536 - 1024..65_536 + 3072]);
        assert_eq!(cached.stats().misses, 2);

        // Second read inside block 1 hits LRU cache with zero file I/O.
        let mut hit = vec![0u8; 256];
        cached.read_exact_at(65_536 + 100, &mut hit).unwrap();
        assert_eq!(&hit[..], &expected[65_536 + 100..65_536 + 356]);
        assert_eq!(cached.stats().hits, 1);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn remote_chunk_block_storage_issues_64k_block_requests_and_caches_in_lru() {
        // Simulate a 192 KiB browser Blob answered on a separate responder thread via BlockReadBroker.
        let mut backing = vec![0u8; 192 * 1024];
        for (i, b) in backing.iter_mut().enumerate() {
            *b = ((i * 17 + 5) & 0xFF) as u8;
        }
        let backing_clone = backing.clone();
        let (req_tx, req_rx) = mpsc::channel::<BlockReadReq>();
        let req_count = Arc::new(AtomicU32::new(0));
        let req_count_responder = Arc::clone(&req_count);

        let broker = Arc::new(BlockReadBroker::new(move |req| {
            req_tx.send(req).map_err(|e| e.to_string())
        }));
        let broker_weak = Arc::downgrade(&broker);

        let responder = std::thread::spawn(move || {
            while let Ok(req) = req_rx.recv() {
                req_count_responder.fetch_add(1, Ordering::Relaxed);
                let start = req.offset as usize;
                let end = (start + req.length as usize).min(backing_clone.len());
                let resp = if start >= backing_clone.len() {
                    BlockReadResp {
                        req_id: req.req_id,
                        status: BlockReadStatus::Eof,
                        data: Vec::new(),
                    }
                } else {
                    BlockReadResp {
                        req_id: req.req_id,
                        status: BlockReadStatus::Ok,
                        data: backing_clone[start..end].to_vec(),
                    }
                };
                if let Some(strong) = broker_weak.upgrade() {
                    strong.resolve(resp);
                } else {
                    break;
                }
            }
        });

        let mut storage = open_remote_chunk_lru(0, backing.len() as u64, broker.clone(), 8);

        // Read across 64 KiB boundary -> triggers exactly two 64 KiB BlockReadReq round-trips.
        let mut buf = vec![0u8; 8192];
        storage.read_exact_at(65_536 - 2048, &mut buf).unwrap();
        assert_eq!(&buf[..], &backing[65_536 - 2048..65_536 + 6144]);
        assert_eq!(req_count.load(Ordering::Relaxed), 2);

        // Subsequent reads inside the cached 64 KiB blocks trigger ZERO new network requests.
        let mut buf2 = vec![0u8; 512];
        storage.read_exact_at(65_536 + 500, &mut buf2).unwrap();
        assert_eq!(&buf2[..], &backing[65_536 + 500..65_536 + 1012]);
        assert_eq!(req_count.load(Ordering::Relaxed), 2);
        assert_eq!(storage.stats().hits, 1);

        drop(storage);
        drop(broker);
        responder.join().unwrap();
    }
}
