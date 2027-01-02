// SPDX-License-Identifier: MIT
//! Dual Media Source & Jailed Native Persistence for the Local Native Server:
//! 1. Jailed `--roms-dir`, `--saves-dir`, and `--firmware-dir` access via [`ServerMediaManager`],
//!    backed by [`wasmulator_native_engine::HostFileBlockStorage`] + 64 KiB LRU caching and
//!    [`wasmulator_native_engine::GrowableHostSaveStorage`].
//! 2. [`RemoteChunkBlockStorage`]: Synchronous [`BlockStorage`] for browser drag-and-drop files
//!    `> 64 MiB` that issues `BlockReadReq` (`0x40`) over the WebSocket transport, awaits
//!    `BlockReadResp` (`0x41`), and caches in 64 KiB LRU blocks.

use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{mpsc, Arc, Mutex};
use std::time::Duration;

use serde::{Deserialize, Serialize};
use wasmulator_core_api::{BlockStorage, StorageError};
use wasmulator_native_engine::{
    default_save_capacity_for_slot, infer_system_from_extension, open_host_file_lru,
    probe_hdf_is_amiga, probe_phase21_system, GrowableHostSaveStorage, DEFAULT_HOST_LRU_BLOCKS,
};
use wasmulator_runtime::{LruBlockCache, LRU_BLOCK_SIZE};

use crate::error::ServerError;
use crate::protocol::{BlockReadReq, BlockReadResp, BlockReadStatus};
use crate::security::JailedDir;

/// Media files `<= 64 MiB` upload inline from browser drag-and-drop; `> 64 MiB` stream via
/// 64 KiB remote chunks (`BlockReadReq` / `BlockReadResp`).
pub const DRAG_INLINE_THRESHOLD_BYTES: u64 = 64 * 1024 * 1024;

/// Default local server LRU cache block count (`1024 × 64 KiB = 64 MiB`).
pub const DEFAULT_SERVER_LRU_BLOCKS: usize = DEFAULT_HOST_LRU_BLOCKS;

/// Default timeout waiting for browser `BlockReadResp` chunk replies.
pub const DEFAULT_REMOTE_BLOCK_TIMEOUT: Duration = Duration::from_secs(10);

/// Abstract synchronous request/response transport used by [`RemoteChunkBlockStorage`] to fetch
/// random-access blocks from the connected browser tab (`BlockReadReq` / `BlockReadResp`).
pub trait RemoteBlockTransport: Send + Sync {
    fn request_block(
        &self,
        req: BlockReadReq,
        timeout: Duration,
    ) -> Result<BlockReadResp, StorageError>;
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

/// Manages jailed local ROM, save, and firmware directories for a local server instance.
#[derive(Clone, Debug, Default)]
pub struct ServerMediaManager {
    pub roms_dir: Option<JailedDir>,
    pub saves_dir: Option<JailedDir>,
    pub firmware_dir: Option<JailedDir>,
    pub lru_cache_blocks: usize,
}

impl ServerMediaManager {
    pub fn from_paths(
        roms: Option<&Path>,
        saves: Option<&Path>,
        firmware: Option<&Path>,
    ) -> Result<Self, ServerError> {
        let roms_dir = roms.map(JailedDir::new).transpose()?;
        let saves_dir = saves.map(JailedDir::create_or_open).transpose()?;
        let firmware_dir = firmware.map(JailedDir::new).transpose()?;
        Ok(Self {
            roms_dir,
            saves_dir,
            firmware_dir,
            lru_cache_blocks: DEFAULT_SERVER_LRU_BLOCKS,
        })
    }

    #[inline]
    pub fn has_local_library(&self) -> bool {
        self.roms_dir.is_some()
    }

    /// Scans the jailed `--roms-dir` (up to 6 directories deep) and returns sorted library items.
    pub fn list_library(&self) -> Result<Vec<LibraryEntry>, ServerError> {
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
                let inferred_system = if ext == "hdf" {
                    let is_amiga = jail
                        .resolve_existing(&f.rel_path)
                        .ok()
                        .is_some_and(|p| probe_hdf_is_amiga(&p));
                    Some(String::from(if is_amiga { "amiga" } else { "x68k" }))
                } else if ext == "bin" || ext == "rom" {
                    let probed = jail
                        .resolve_existing(&f.rel_path)
                        .ok()
                        .and_then(|p| probe_phase21_system(&p));
                    probed
                        .or_else(|| infer_system_from_extension(&ext))
                        .map(|s| s.as_str().to_string())
                } else {
                    infer_system_from_extension(&ext).map(|s| s.as_str().to_string())
                };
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
    ) -> Result<(PathBuf, Box<dyn BlockStorage>), ServerError> {
        let jail = self.roms_dir.as_ref().ok_or_else(|| {
            ServerError::Security(String::from("--roms-dir is not configured on this server"))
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
    ) -> Result<Box<dyn BlockStorage>, ServerError> {
        let jail = self.roms_dir.as_ref().ok_or_else(|| {
            ServerError::Security(String::from("--roms-dir is not configured on this server"))
        })?;
        let cue_parent = cue_canonical.parent().unwrap_or_else(|| jail.root());
        let rel_parent = cue_parent.strip_prefix(jail.root()).map_err(|_| {
            ServerError::Security(String::from("cue parent outside jailed --roms-dir"))
        })?;
        let leaf = Path::new(track_filename)
            .file_name()
            .and_then(|s| s.to_str())
            .ok_or_else(|| {
                ServerError::Security(format!("invalid .cue track filename '{track_filename}'"))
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

    /// Resolves a relative disc entry listed inside a jailed `.m3u` playlist strictly within
    /// `--roms-dir`, rejecting `..` traversal, absolute/drive/backslash paths, and symlink escapes.
    pub fn resolve_jailed_playlist_entry(
        &self,
        playlist_canonical: &Path,
        entry_rel: &str,
    ) -> Result<PathBuf, ServerError> {
        let jail = self.roms_dir.as_ref().ok_or_else(|| {
            ServerError::Security(String::from("--roms-dir is not configured on this server"))
        })?;
        let playlist_parent = playlist_canonical.parent().unwrap_or_else(|| jail.root());
        let rel_parent = playlist_parent.strip_prefix(jail.root()).map_err(|_| {
            ServerError::Security(String::from("playlist parent outside jailed --roms-dir"))
        })?;
        // Validate the playlist entry itself BEFORE joining with `rel_parent` so leading `/`,
        // drive prefixes, backslashes, or `..` components are always rejected.
        let entry_parts = JailedDir::validate_rel_components(entry_rel.trim())?;
        let joined_entry = entry_parts.join("/");
        let rel_str = if rel_parent.as_os_str().is_empty() {
            joined_entry
        } else {
            format!(
                "{}/{joined_entry}",
                rel_parent.to_string_lossy().replace('\\', "/")
            )
        };
        let canonical = jail.resolve_existing(&rel_str)?;
        if !canonical.is_file() {
            return Err(ServerError::Session(format!(
                ".m3u playlist entry '{entry_rel}' is not a regular file"
            )));
        }
        Ok(canonical)
    }

    /// Opens an already-canonicalized jailed ROM path inside `--roms-dir` as a 0-copy 64 KiB LRU.
    pub fn open_jailed_canonical_rom(
        &self,
        canonical: &Path,
    ) -> Result<Box<dyn BlockStorage>, ServerError> {
        let jail = self.roms_dir.as_ref().ok_or_else(|| {
            ServerError::Security(String::from("--roms-dir is not configured on this server"))
        })?;
        if !canonical.starts_with(jail.root()) {
            return Err(ServerError::Security(String::from(
                "resolved ROM path escapes jailed --roms-dir",
            )));
        }
        let lru = open_host_file_lru(canonical, self.lru_cache_blocks)?;
        Ok(Box::new(lru))
    }

    /// Opens or defers a jailed persistent save file inside `--saves-dir`.
    pub fn open_jailed_save(&self, rel_path: &str) -> Result<Box<dyn BlockStorage>, ServerError> {
        let jail = self.saves_dir.as_ref().ok_or_else(|| {
            ServerError::Security(String::from("--saves-dir is not configured on this server"))
        })?;
        let target = jail.resolve_for_write(rel_path)?;
        Ok(Box::new(GrowableHostSaveStorage::open_or_defer(target)?))
    }

    /// Opens or defers a jailed persistent save file with system/slot-appropriate default sizing.
    pub fn open_jailed_save_for_slot(
        &self,
        rel_path: &str,
        system: wasmulator_core_api::SystemId,
        slot_id: u8,
    ) -> Result<Box<dyn BlockStorage>, ServerError> {
        let jail = self.saves_dir.as_ref().ok_or_else(|| {
            ServerError::Security(String::from("--saves-dir is not configured on this server"))
        })?;
        let target = jail.resolve_for_write(rel_path)?;
        let store = if let Some((cap, fill)) = default_save_capacity_for_slot(system, slot_id) {
            GrowableHostSaveStorage::open_or_defer_with_capacity(target, cap, fill)?
        } else {
            GrowableHostSaveStorage::open_or_defer(target)?
        };
        Ok(Box::new(store))
    }

    /// Reads a jailed firmware file from `--firmware-dir`.
    pub fn read_jailed_firmware(&self, rel_path: &str) -> Result<Vec<u8>, ServerError> {
        let jail = self.firmware_dir.as_ref().ok_or_else(|| {
            ServerError::Security(String::from(
                "--firmware-dir is not configured on this server",
            ))
        })?;
        let canonical = jail.resolve_existing(rel_path)?;
        Ok(fs::read(canonical)?)
    }

    /// Writes a `.wstate` save state file safely inside `--saves-dir`.
    pub fn write_jailed_savestate(
        &self,
        rel_path: &str,
        bytes: &[u8],
    ) -> Result<PathBuf, ServerError> {
        let jail = self.saves_dir.as_ref().ok_or_else(|| {
            ServerError::Security(String::from("--saves-dir is not configured on this server"))
        })?;
        let target = jail.resolve_for_write(rel_path)?;
        if let Some(parent) = target.parent() {
            fs::create_dir_all(parent)?;
        }
        fs::write(&target, bytes)?;
        Ok(target)
    }

    /// Reads a `.wstate` save state file safely from `--saves-dir`.
    pub fn read_jailed_savestate(&self, rel_path: &str) -> Result<Vec<u8>, ServerError> {
        let jail = self.saves_dir.as_ref().ok_or_else(|| {
            ServerError::Security(String::from("--saves-dir is not configured on this server"))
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
    fn remote_chunk_block_storage_issues_64k_block_requests_and_caches_in_lru() {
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

        let mut buf = vec![0u8; 8192];
        storage.read_exact_at(65_536 - 2048, &mut buf).unwrap();
        assert_eq!(&buf[..], &backing[65_536 - 2048..65_536 + 6144]);
        assert_eq!(req_count.load(Ordering::Relaxed), 2);

        let mut buf2 = vec![0u8; 512];
        storage.read_exact_at(65_536 + 500, &mut buf2).unwrap();
        assert_eq!(&buf2[..], &backing[65_536 + 500..65_536 + 1012]);
        assert_eq!(req_count.load(Ordering::Relaxed), 2);
        assert_eq!(storage.stats().hits, 1);

        drop(storage);
        drop(broker);
        responder.join().unwrap();
    }

    #[test]
    fn list_library_disambiguates_amiga_and_x68k_hdf_images() {
        let dir = std::env::temp_dir().join(format!(
            "wasmulator_media_hdf_probe_{}_{}",
            std::process::id(),
            generate_token_128().unwrap()
        ));
        fs::create_dir_all(&dir).unwrap();

        let mut amiga_rdsk = vec![0u8; 4096];
        amiga_rdsk[512..516].copy_from_slice(b"RDSK");
        fs::write(dir.join("workbench_rdb.hdf"), &amiga_rdsk).unwrap();

        let mut amiga_ffs = vec![0u8; 1024];
        amiga_ffs[0..4].copy_from_slice(b"DOS\x03");
        fs::write(dir.join("dh0_ffs.hdf"), &amiga_ffs).unwrap();

        let mut x68k_scsi = vec![0u8; 1024];
        x68k_scsi[0..8].copy_from_slice(b"X68SCSI1");
        fs::write(dir.join("human68k.hdf"), &x68k_scsi).unwrap();

        fs::write(dir.join("raw_headerless.hdf"), vec![0u8; 2048]).unwrap();

        let mgr = ServerMediaManager::from_paths(Some(&dir), None, None).unwrap();
        let items = mgr.list_library().unwrap();
        let by_name: HashMap<&str, Option<&str>> = items
            .iter()
            .map(|e| (e.name.as_str(), e.inferred_system.as_deref()))
            .collect();

        assert_eq!(by_name.get("workbench_rdb.hdf"), Some(&Some("amiga")));
        assert_eq!(by_name.get("dh0_ffs.hdf"), Some(&Some("amiga")));
        assert_eq!(by_name.get("human68k.hdf"), Some(&Some("x68k")));
        assert_eq!(by_name.get("raw_headerless.hdf"), Some(&Some("x68k")));

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn list_library_probes_phase21_bin_and_rom_headers_without_false_positives() {
        let dir = std::env::temp_dir().join(format!(
            "wasmulator_media_p21_probe_{}_{}",
            std::process::id(),
            generate_token_128().unwrap()
        ));
        fs::create_dir_all(&dir).unwrap();

        // Valid Phase 21 extensions + headered .bin/.rom files.
        let mut coleco_bin = vec![0u8; 8192];
        coleco_bin[0..2].copy_from_slice(&[0xAA, 0x55]);
        fs::write(dir.join("coleco_cart.bin"), &coleco_bin).unwrap();
        fs::write(dir.join("coleco_fast.rom"), {
            let mut b = vec![0u8; 16 * 1024];
            b[0..2].copy_from_slice(&[0x55, 0xAA]);
            b
        })
        .unwrap();
        fs::write(dir.join("native.col"), &coleco_bin).unwrap();

        let mut a78_bin = vec![0u8; 128 + 16 * 1024];
        a78_bin[0] = 1;
        a78_bin[1..10].copy_from_slice(b"ATARI7800");
        fs::write(dir.join("prosystem.bin"), &a78_bin).unwrap();
        fs::write(dir.join("prosystem.a78"), &a78_bin).unwrap();

        let mut lnx_bin = vec![0u8; 64 + 1024];
        lnx_bin[0..4].copy_from_slice(b"LYNX");
        fs::write(dir.join("handheld.bin"), &lnx_bin).unwrap();
        fs::write(dir.join("handheld.lnx"), &lnx_bin).unwrap();

        // Collision guards: 4 KiB $AA $55 Atari 2600 .bin, Mega Drive .bin, SMS .bin, MSX .rom.
        let mut a26_4k = vec![0xEAu8; 4096];
        a26_4k[0..2].copy_from_slice(&[0xAA, 0x55]);
        fs::write(dir.join("a2600_4k.bin"), &a26_4k).unwrap();

        let mut md_bin = vec![0u8; 16 * 1024];
        md_bin[0..2].copy_from_slice(&[0xAA, 0x55]);
        md_bin[0x100..0x104].copy_from_slice(b"SEGA");
        fs::write(dir.join("megadrive.bin"), &md_bin).unwrap();

        let mut sms_bin = vec![0u8; 32 * 1024];
        sms_bin[0..2].copy_from_slice(&[0x55, 0xAA]);
        sms_bin[0x7FF0..0x7FF8].copy_from_slice(b"TMR SEGA");
        fs::write(dir.join("sms.bin"), &sms_bin).unwrap();

        let mut msx_rom = vec![0u8; 16 * 1024];
        msx_rom[0..2].copy_from_slice(b"AB");
        fs::write(dir.join("msx_game.rom"), &msx_rom).unwrap();

        let mgr = ServerMediaManager::from_paths(Some(&dir), None, None).unwrap();
        let items = mgr.list_library().unwrap();
        let by_name: HashMap<&str, Option<&str>> = items
            .iter()
            .map(|e| (e.name.as_str(), e.inferred_system.as_deref()))
            .collect();

        assert_eq!(by_name.get("coleco_cart.bin"), Some(&Some("coleco")));
        assert_eq!(by_name.get("coleco_fast.rom"), Some(&Some("coleco")));
        assert_eq!(by_name.get("native.col"), Some(&Some("coleco")));
        assert_eq!(by_name.get("prosystem.bin"), Some(&Some("atari")));
        assert_eq!(by_name.get("prosystem.a78"), Some(&Some("atari")));
        assert_eq!(by_name.get("handheld.bin"), Some(&Some("lynx")));
        assert_eq!(by_name.get("handheld.lnx"), Some(&Some("lynx")));

        assert_ne!(by_name.get("a2600_4k.bin"), Some(&Some("coleco")));
        assert_ne!(by_name.get("megadrive.bin"), Some(&Some("coleco")));
        assert_ne!(by_name.get("sms.bin"), Some(&Some("coleco")));
        assert_eq!(by_name.get("msx_game.rom"), Some(&Some("msx")));

        let _ = fs::remove_dir_all(&dir);
    }
}
