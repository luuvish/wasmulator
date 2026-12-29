// SPDX-License-Identifier: MIT
//! Clean-room HLE `IoFileMgrForUser` & `sceUmdUser` filesystem/disc layer unifying:
//! - `umd0:/` & `disc0:/` (on-demand ISO9660 streaming + raw 2048B sector reads from [`UmdDisc`])
//! - `ms0:/` (in-memory writable VFS serialized into SaveStates & exportable to Slot 1 `WMS0`)
//! - `flash0:/` (clean-room virtual open font metadata fallback; zero proprietary firmware files)

use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};

use crate::bus::PspMemory;
use crate::loader::{IsoDirEntry, UmdDisc};

/// Magic 4CC for serialized Slot 1 Memory Stick `ms0:/` container images.
pub const MS0_CONTAINER_MAGIC: [u8; 4] = *b"WMS0";

/// PSP `sceIoOpen` flags.
pub const PSP_O_RDONLY: u32 = 0x0001;
pub const PSP_O_WRONLY: u32 = 0x0002;
pub const PSP_O_RDWR: u32 = 0x0003;
pub const PSP_O_APPEND: u32 = 0x0100;
pub const PSP_O_CREAT: u32 = 0x0200;
pub const PSP_O_TRUNC: u32 = 0x0400;

/// PSP `sceIoLseek` origins.
pub const PSP_SEEK_SET: i32 = 0;
pub const PSP_SEEK_CUR: i32 = 1;
pub const PSP_SEEK_END: i32 = 2;

/// PSP `sceUmd` drive status flags.
pub const PSP_UMD_NOT_PRESENT: u32 = 0x01;
pub const PSP_UMD_PRESENT: u32 = 0x02;
pub const PSP_UMD_CHANGED: u32 = 0x04;
pub const PSP_UMD_INITING: u32 = 0x08;
pub const PSP_UMD_INITED: u32 = 0x10;
pub const PSP_UMD_READY: u32 = 0x20;

/// Common PSP I/O error codes.
pub const SCE_ERROR_ERRNO_ENOENT: i32 = 0x8001_0002u32 as i32;
pub const SCE_ERROR_ERRNO_EBADF: i32 = 0x8001_0009u32 as i32;
pub const SCE_ERROR_ERRNO_EEXIST: i32 = 0x8001_0011u32 as i32;
pub const SCE_ERROR_ERRNO_EINVAL: i32 = 0x8001_0016u32 as i32;
pub const SCE_ERROR_ERRNO_EROFS: i32 = 0x8001_001Eu32 as i32;

/// Virtual filesystem backing kind for an open PSP file descriptor.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum OpenFileKind {
    /// Writable file inside `ms0:/` VFS (normalized path e.g. `"PSP/SAVEDATA/SLOT0/DATA.BIN"`).
    Ms0File { rel_path: String },
    /// Read-only ISO9660 file on UMD (`umd0:/` or `disc0:/`).
    UmdFile { lba: u32, size: u64 },
    /// Raw block device (`"umd0:"`) addressed in 2048-byte logical sectors.
    UmdRawBlock { total_sectors: u64 },
    /// Clean-room virtual `flash0:/` asset (e.g. open fallback font placeholder).
    Flash0Virtual { data: Vec<u8> },
    /// Standard console streams (`stdin`/`stdout`/`stderr` fds 0/1/2).
    StdStream,
}

/// Active open file descriptor entry.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct OpenFileDesc {
    pub fd: i32,
    pub flags: u32,
    pub pos: u64,
    pub kind: OpenFileKind,
    #[serde(default)]
    pub last_async_result: Option<i64>,
    #[serde(default)]
    pub async_priority: i32,
    #[serde(default)]
    pub async_callback: Option<(i32, u32)>,
    #[serde(default)]
    pub pending_close: bool,
}

impl OpenFileDesc {
    fn new(fd: i32, flags: u32, pos: u64, kind: OpenFileKind) -> Self {
        Self {
            fd,
            flags,
            pos,
            kind,
            last_async_result: None,
            async_priority: 0x20,
            async_callback: None,
            pending_close: false,
        }
    }
}

/// Metadata entry yielded by `sceIoDread`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct VfsDirEntry {
    pub name: String,
    pub size: u64,
    pub is_dir: bool,
}

/// Active open directory iterator handle (`sceIoDopen` / `sceIoDread` / `sceIoDclose`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct OpenDirDesc {
    pub dd: i32,
    pub entries: Vec<VfsDirEntry>,
    pub cursor: usize,
}

/// Serializable Memory Stick (`ms0:/`) container snapshot.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Ms0VfsSnapshot {
    pub dirs: BTreeSet<String>,
    pub files: BTreeMap<String, Vec<u8>>,
}

/// Clean-room `IoFileMgrForUser` + `sceUmdUser` state.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct IoVfsState {
    pub cwd: String,
    pub ms0_dirs: BTreeSet<String>,
    pub ms0_files: BTreeMap<String, Vec<u8>>,
    pub ms0_dirty: bool,
    pub open_files: Vec<OpenFileDesc>,
    pub open_dirs: Vec<OpenDirDesc>,
    pub next_fd: i32,
    pub umd_activated: bool,
    pub umd_callback_id: Option<i32>,
    pub stdout_log: Vec<u8>,
}

impl Default for IoVfsState {
    fn default() -> Self {
        Self::new()
    }
}

impl IoVfsState {
    pub fn new() -> Self {
        let mut ms0_dirs = BTreeSet::new();
        ms0_dirs.insert(String::new());
        ms0_dirs.insert(String::from("PSP"));
        ms0_dirs.insert(String::from("PSP/GAME"));
        ms0_dirs.insert(String::from("PSP/SAVEDATA"));

        let open_files = vec![
            OpenFileDesc::new(0, PSP_O_RDONLY, 0, OpenFileKind::StdStream),
            OpenFileDesc::new(1, PSP_O_WRONLY, 0, OpenFileKind::StdStream),
            OpenFileDesc::new(2, PSP_O_WRONLY, 0, OpenFileKind::StdStream),
        ];

        Self {
            cwd: String::from("ms0:/"),
            ms0_dirs,
            ms0_files: BTreeMap::new(),
            ms0_dirty: false,
            open_files,
            open_dirs: Vec::new(),
            next_fd: 3,
            umd_activated: false,
            umd_callback_id: None,
            stdout_log: Vec::new(),
        }
    }

    /// Resets volatile open handles while preserving `ms0:/` persistent Memory Stick contents.
    pub fn reset_handles_keep_ms0(&mut self, default_cwd: &str) {
        self.cwd = default_cwd.to_string();
        self.open_files.retain(|f| f.fd < 3);
        self.open_dirs.clear();
        self.next_fd = 3;
        self.umd_activated = false;
        self.umd_callback_id = None;
        self.stdout_log.clear();
    }

    /// Exports `ms0:/` VFS contents as a compact deterministic `WMS0` container byte blob.
    pub fn export_ms0_container(&self) -> Vec<u8> {
        let snap = Ms0VfsSnapshot {
            dirs: self.ms0_dirs.clone(),
            files: self.ms0_files.clone(),
        };
        let mut out = Vec::with_capacity(256);
        out.extend_from_slice(&MS0_CONTAINER_MAGIC);
        out.extend_from_slice(&1u16.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        if let Ok(payload) = postcard::to_allocvec(&snap) {
            out.extend_from_slice(&payload);
        }
        out
    }

    /// Imports `ms0:/` VFS contents from a `WMS0` container byte blob (ignoring empty buffers).
    pub fn import_ms0_container(&mut self, bytes: &[u8]) -> bool {
        if bytes.len() < 8 || bytes[0..4] != MS0_CONTAINER_MAGIC {
            return false;
        }
        if let Ok(snap) = postcard::from_bytes::<Ms0VfsSnapshot>(&bytes[8..]) {
            self.ms0_dirs = snap.dirs;
            self.ms0_dirs.insert(String::new());
            self.ms0_dirs.insert(String::from("PSP"));
            self.ms0_dirs.insert(String::from("PSP/GAME"));
            self.ms0_dirs.insert(String::from("PSP/SAVEDATA"));
            self.ms0_files = snap.files;
            self.ms0_dirty = false;
            true
        } else {
            false
        }
    }

    /// Splits a PSP path (`"ms0:/PSP/SAVEDATA/foo"`, `"disc0:/PSP_GAME/PARAM.SFO"`, `"umd0:"`,
    /// or relative path) into `(device, normalized_rel_path)`.
    pub fn resolve_path(&self, raw: &str) -> (String, String) {
        let trimmed = raw.trim().replace('\\', "/");
        let full = if trimmed.contains(':') {
            trimmed
        } else {
            let base = self.cwd.trim_end_matches('/');
            let rel = trimmed.trim_start_matches('/');
            if rel.is_empty() {
                format!("{base}/")
            } else {
                format!("{base}/{rel}")
            }
        };

        let (dev_raw, rest) = full.split_once(':').unwrap_or(("ms0", &full));
        let dev = dev_raw.to_ascii_lowercase();
        let mut parts: Vec<&str> = Vec::new();
        for seg in rest.split('/') {
            if seg.is_empty() || seg == "." {
                continue;
            }
            if seg == ".." {
                let _ = parts.pop();
            } else {
                parts.push(seg);
            }
        }
        (dev, parts.join("/"))
    }

    /// Ensures parent directories exist inside `ms0:/` for `rel_path`.
    fn ensure_ms0_parents(&mut self, rel_path: &str) {
        let mut acc = String::new();
        let mut iter = rel_path.split('/').peekable();
        while let Some(seg) = iter.next() {
            if iter.peek().is_none() {
                break;
            }
            if !acc.is_empty() {
                acc.push('/');
            }
            acc.push_str(seg);
            self.ms0_dirs.insert(acc.clone());
        }
    }

    /// Direct helper to write a file into `ms0:/` (also used by `sceUtilitySavedata`).
    pub fn write_ms0_file(&mut self, rel_path: &str, data: Vec<u8>) {
        let (_, norm) = self.resolve_path(&format!("ms0:/{rel_path}"));
        self.ensure_ms0_parents(&norm);
        self.ms0_files.insert(norm, data);
        self.ms0_dirty = true;
    }

    /// Direct helper to read a file from `ms0:/`.
    pub fn read_ms0_file(&self, rel_path: &str) -> Option<&[u8]> {
        let (_, norm) = self.resolve_path(&format!("ms0:/{rel_path}"));
        self.ms0_files.get(&norm).map(Vec::as_slice)
    }

    /// Direct helper to delete a file from `ms0:/`.
    pub fn remove_ms0_file(&mut self, rel_path: &str) -> bool {
        let (_, norm) = self.resolve_path(&format!("ms0:/{rel_path}"));
        let removed = self.ms0_files.remove(&norm).is_some();
        if removed {
            self.ms0_dirty = true;
        }
        removed
    }

    /// Implements `sceIoOpen(path, flags, mode)`.
    pub fn io_open(&mut self, path: &str, flags: u32, umd: Option<&mut UmdDisc>) -> i32 {
        let trimmed = path.trim();
        if trimmed.eq_ignore_ascii_case("umd0:") || trimmed.eq_ignore_ascii_case("umd0:/") {
            let Some(disc) = umd else {
                return SCE_ERROR_ERRNO_ENOENT;
            };
            let fd = self.next_fd;
            self.next_fd = self.next_fd.saturating_add(1);
            self.open_files.push(OpenFileDesc::new(
                fd,
                flags,
                0,
                OpenFileKind::UmdRawBlock {
                    total_sectors: disc.total_sectors(),
                },
            ));
            return fd;
        }

        let (dev, rel) = self.resolve_path(trimmed);
        match dev.as_str() {
            "ms0" | "host0" | "ef0" => {
                let writable = (flags & PSP_O_WRONLY) != 0;
                if !self.ms0_files.contains_key(&rel) {
                    if (flags & PSP_O_CREAT) != 0 || writable {
                        self.ensure_ms0_parents(&rel);
                        self.ms0_files.insert(rel.clone(), Vec::new());
                        self.ms0_dirty = true;
                    } else {
                        return SCE_ERROR_ERRNO_ENOENT;
                    }
                } else if (flags & PSP_O_TRUNC) != 0 && writable {
                    if let Some(buf) = self.ms0_files.get_mut(&rel) {
                        buf.clear();
                        self.ms0_dirty = true;
                    }
                }
                let pos = if (flags & PSP_O_APPEND) != 0 {
                    self.ms0_files.get(&rel).map_or(0, |b| b.len() as u64)
                } else {
                    0
                };
                let fd = self.next_fd;
                self.next_fd = self.next_fd.saturating_add(1);
                self.open_files.push(OpenFileDesc::new(
                    fd,
                    flags,
                    pos,
                    OpenFileKind::Ms0File { rel_path: rel },
                ));
                fd
            }
            "umd0" | "disc0" => {
                if (flags & PSP_O_WRONLY) != 0 {
                    return SCE_ERROR_ERRNO_EROFS;
                }
                let Some(disc) = umd else {
                    return SCE_ERROR_ERRNO_ENOENT;
                };
                let Ok(Some(entry)) = disc.find_entry(&rel) else {
                    return SCE_ERROR_ERRNO_ENOENT;
                };
                if entry.is_dir {
                    return SCE_ERROR_ERRNO_EINVAL;
                }
                let fd = self.next_fd;
                self.next_fd = self.next_fd.saturating_add(1);
                self.open_files.push(OpenFileDesc::new(
                    fd,
                    flags,
                    0,
                    OpenFileKind::UmdFile {
                        lba: entry.lba,
                        size: u64::from(entry.size),
                    },
                ));
                fd
            }
            "flash0" => {
                if (flags & PSP_O_WRONLY) != 0 {
                    return SCE_ERROR_ERRNO_EROFS;
                }
                // Virtual clean-room open fallback metadata for `flash0:/font/...`.
                if rel.to_ascii_lowercase().starts_with("font/") {
                    let placeholder = b"WMLT-OPEN-FONT-FALLBACK".to_vec();
                    let fd = self.next_fd;
                    self.next_fd = self.next_fd.saturating_add(1);
                    self.open_files.push(OpenFileDesc::new(
                        fd,
                        flags,
                        0,
                        OpenFileKind::Flash0Virtual { data: placeholder },
                    ));
                    fd
                } else {
                    SCE_ERROR_ERRNO_ENOENT
                }
            }
            _ => SCE_ERROR_ERRNO_ENOENT,
        }
    }

    /// Implements `sceIoClose(fd)`.
    pub fn io_close(&mut self, fd: i32) -> i32 {
        if fd < 3 {
            return 0;
        }
        if let Some(pos) = self.open_files.iter().position(|f| f.fd == fd) {
            self.open_files.remove(pos);
            0
        } else {
            SCE_ERROR_ERRNO_EBADF
        }
    }

    /// Implements `sceIoRead(fd, dst_addr, size)`.
    pub fn io_read(
        &mut self,
        fd: i32,
        dst_addr: u32,
        size: u32,
        mem: &mut PspMemory,
        mut umd: Option<&mut UmdDisc>,
    ) -> i32 {
        let Some(idx) = self.open_files.iter().position(|f| f.fd == fd) else {
            return SCE_ERROR_ERRNO_EBADF;
        };
        if size == 0 {
            return 0;
        }
        let kind = self.open_files[idx].kind.clone();
        let pos = self.open_files[idx].pos;
        let req = size as usize;

        match kind {
            OpenFileKind::StdStream => 0,
            OpenFileKind::Ms0File { rel_path } => {
                let Some(buf) = self.ms0_files.get(&rel_path) else {
                    return SCE_ERROR_ERRNO_ENOENT;
                };
                let start = (pos as usize).min(buf.len());
                let n = req.min(buf.len() - start);
                mem.write_bytes(dst_addr, &buf[start..start + n]);
                self.open_files[idx].pos = pos.saturating_add(n as u64);
                n as i32
            }
            OpenFileKind::Flash0Virtual { data } => {
                let start = (pos as usize).min(data.len());
                let n = req.min(data.len() - start);
                mem.write_bytes(dst_addr, &data[start..start + n]);
                self.open_files[idx].pos = pos.saturating_add(n as u64);
                n as i32
            }
            OpenFileKind::UmdFile { lba, size: fsize } => {
                let Some(disc) = umd.as_deref_mut() else {
                    return SCE_ERROR_ERRNO_ENOENT;
                };
                if pos >= fsize {
                    return 0;
                }
                let avail = (fsize - pos).min(req as u64) as usize;
                // Stream in 16 KiB chunks to prevent large transient allocations.
                let mut chunk = [0u8; 16 * 1024];
                let mut done = 0usize;
                let base_off = u64::from(lba) * 2048 + pos;
                while done < avail {
                    let take = (avail - done).min(chunk.len());
                    match disc.read_bytes_at(base_off + done as u64, &mut chunk[..take]) {
                        Ok(0) => break,
                        Ok(got) => {
                            mem.write_bytes(dst_addr.wrapping_add(done as u32), &chunk[..got]);
                            done += got;
                        }
                        Err(_) => return SCE_ERROR_ERRNO_EINVAL,
                    }
                }
                self.open_files[idx].pos = pos.saturating_add(done as u64);
                done as i32
            }
            OpenFileKind::UmdRawBlock { total_sectors } => {
                let Some(disc) = umd else {
                    return SCE_ERROR_ERRNO_ENOENT;
                };
                // On PSP `umd0:` raw block device, `size` and `pos` are in 2048-byte sectors!
                if pos >= total_sectors {
                    return 0;
                }
                let sectors = (total_sectors - pos).min(u64::from(size)) as usize;
                let mut sector_buf = [0u8; 2048];
                let mut read_sectors = 0usize;
                for s in 0..sectors {
                    let byte_off = (pos + s as u64) * 2048;
                    if disc.read_bytes_at(byte_off, &mut sector_buf).is_err() {
                        break;
                    }
                    mem.write_bytes(dst_addr.wrapping_add((s * 2048) as u32), &sector_buf);
                    read_sectors += 1;
                }
                self.open_files[idx].pos = pos.saturating_add(read_sectors as u64);
                read_sectors as i32
            }
        }
    }

    /// Implements `sceIoWrite(fd, src_addr, size)`.
    pub fn io_write(&mut self, fd: i32, src_addr: u32, size: u32, mem: &PspMemory) -> i32 {
        let Some(idx) = self.open_files.iter().position(|f| f.fd == fd) else {
            return SCE_ERROR_ERRNO_EBADF;
        };
        if size == 0 {
            return 0;
        }
        let len = (size as usize).min(16 * 1024 * 1024);
        let mut data = vec![0u8; len];
        mem.read_bytes(src_addr, &mut data);

        match &self.open_files[idx].kind {
            OpenFileKind::StdStream => {
                if self.stdout_log.len() < 64 * 1024 {
                    let take = data.len().min(64 * 1024 - self.stdout_log.len());
                    self.stdout_log.extend_from_slice(&data[..take]);
                }
                data.len() as i32
            }
            OpenFileKind::Ms0File { rel_path } => {
                let rel = rel_path.clone();
                let flags = self.open_files[idx].flags;
                let mut pos = self.open_files[idx].pos as usize;
                let entry = self.ms0_files.entry(rel).or_default();
                if (flags & PSP_O_APPEND) != 0 {
                    pos = entry.len();
                }
                let end = pos.saturating_add(data.len());
                if end > entry.len() {
                    entry.resize(end, 0);
                }
                entry[pos..end].copy_from_slice(&data);
                self.open_files[idx].pos = end as u64;
                self.ms0_dirty = true;
                data.len() as i32
            }
            OpenFileKind::UmdFile { .. }
            | OpenFileKind::UmdRawBlock { .. }
            | OpenFileKind::Flash0Virtual { .. } => SCE_ERROR_ERRNO_EROFS,
        }
    }

    /// Implements `sceIoLseek` / `sceIoLseek32`.
    pub fn io_lseek(&mut self, fd: i32, offset: i64, whence: i32) -> i64 {
        let Some(idx) = self.open_files.iter().position(|f| f.fd == fd) else {
            return i64::from(SCE_ERROR_ERRNO_EBADF);
        };
        let cur_len = match &self.open_files[idx].kind {
            OpenFileKind::StdStream => 0u64,
            OpenFileKind::Ms0File { rel_path } => {
                self.ms0_files.get(rel_path).map_or(0, |b| b.len() as u64)
            }
            OpenFileKind::UmdFile { size, .. } => *size,
            OpenFileKind::UmdRawBlock { total_sectors } => *total_sectors,
            OpenFileKind::Flash0Virtual { data } => data.len() as u64,
        };
        let base = match whence {
            PSP_SEEK_SET => 0i64,
            PSP_SEEK_CUR => self.open_files[idx].pos as i64,
            PSP_SEEK_END => cur_len as i64,
            _ => return i64::from(SCE_ERROR_ERRNO_EINVAL),
        };
        let new_pos = base.saturating_add(offset);
        if new_pos < 0 {
            return i64::from(SCE_ERROR_ERRNO_EINVAL);
        }
        self.open_files[idx].pos = new_pos as u64;
        new_pos
    }

    /// Writes a standard 64-byte `SceIoStat` struct into guest RAM at `stat_addr`.
    fn write_io_stat(mem: &mut PspMemory, stat_addr: u32, size: u64, is_dir: bool) {
        if stat_addr == 0 {
            return;
        }
        let mut raw = [0u8; 64];
        let mode: u32 = if is_dir { 0x11FF } else { 0x21FF };
        let attr: u32 = if is_dir { 0x10 } else { 0x20 };
        raw[0..4].copy_from_slice(&mode.to_le_bytes());
        raw[4..8].copy_from_slice(&attr.to_le_bytes());
        raw[8..16].copy_from_slice(&size.to_le_bytes());
        // Deterministic timestamps (2025-01-01 00:00:00) at offsets 16, 32, 48 (16 bytes each)
        for off in [16usize, 32, 48] {
            raw[off..off + 2].copy_from_slice(&2025u16.to_le_bytes());
            raw[off + 2..off + 4].copy_from_slice(&1u16.to_le_bytes());
            raw[off + 4..off + 6].copy_from_slice(&1u16.to_le_bytes());
        }
        mem.write_bytes(stat_addr, &raw);
    }

    /// Implements `sceIoGetstat(path, stat_addr)`.
    pub fn io_getstat(
        &self,
        path: &str,
        stat_addr: u32,
        mem: &mut PspMemory,
        umd: Option<&mut UmdDisc>,
    ) -> i32 {
        let (dev, rel) = self.resolve_path(path);
        match dev.as_str() {
            "ms0" | "host0" | "ef0" => {
                if let Some(buf) = self.ms0_files.get(&rel) {
                    Self::write_io_stat(mem, stat_addr, buf.len() as u64, false);
                    return 0;
                }
                if self.ms0_dirs.contains(&rel) {
                    Self::write_io_stat(mem, stat_addr, 0, true);
                    return 0;
                }
                SCE_ERROR_ERRNO_ENOENT
            }
            "umd0" | "disc0" => {
                let Some(disc) = umd else {
                    return SCE_ERROR_ERRNO_ENOENT;
                };
                if rel.is_empty() {
                    Self::write_io_stat(mem, stat_addr, 0, true);
                    return 0;
                }
                match disc.find_entry(&rel) {
                    Ok(Some(e)) => {
                        Self::write_io_stat(mem, stat_addr, u64::from(e.size), e.is_dir);
                        0
                    }
                    _ => SCE_ERROR_ERRNO_ENOENT,
                }
            }
            "flash0" => {
                let lower = rel.to_ascii_lowercase();
                if lower.is_empty() || lower == "font" {
                    Self::write_io_stat(mem, stat_addr, 0, true);
                    0
                } else if lower.starts_with("font/") {
                    Self::write_io_stat(mem, stat_addr, 23, false);
                    0
                } else {
                    SCE_ERROR_ERRNO_ENOENT
                }
            }
            _ => SCE_ERROR_ERRNO_ENOENT,
        }
    }

    /// Implements `sceIoDopen(path)`.
    pub fn io_dopen(&mut self, path: &str, umd: Option<&mut UmdDisc>) -> i32 {
        let (dev, rel) = self.resolve_path(path);
        let entries: Vec<VfsDirEntry> = match dev.as_str() {
            "ms0" | "host0" | "ef0" => {
                if !self.ms0_dirs.contains(&rel) {
                    return SCE_ERROR_ERRNO_ENOENT;
                }
                let prefix = if rel.is_empty() {
                    String::new()
                } else {
                    format!("{rel}/")
                };
                let mut list = Vec::new();
                for d in &self.ms0_dirs {
                    if let Some(child) = d.strip_prefix(&prefix) {
                        if !child.is_empty() && !child.contains('/') {
                            list.push(VfsDirEntry {
                                name: child.to_string(),
                                size: 0,
                                is_dir: true,
                            });
                        }
                    }
                }
                for (f, data) in &self.ms0_files {
                    if let Some(child) = f.strip_prefix(&prefix) {
                        if !child.is_empty() && !child.contains('/') {
                            list.push(VfsDirEntry {
                                name: child.to_string(),
                                size: data.len() as u64,
                                is_dir: false,
                            });
                        }
                    }
                }
                list
            }
            "umd0" | "disc0" => {
                let Some(disc) = umd else {
                    return SCE_ERROR_ERRNO_ENOENT;
                };
                let Ok(iso_entries) = disc.list_dir(&rel) else {
                    return SCE_ERROR_ERRNO_ENOENT;
                };
                iso_entries
                    .into_iter()
                    .map(|e: IsoDirEntry| VfsDirEntry {
                        name: e.name,
                        size: u64::from(e.size),
                        is_dir: e.is_dir,
                    })
                    .collect()
            }
            "flash0" => {
                if rel.eq_ignore_ascii_case("font") {
                    vec![VfsDirEntry {
                        name: String::from("ltn0.pgf"),
                        size: 23,
                        is_dir: false,
                    }]
                } else {
                    Vec::new()
                }
            }
            _ => return SCE_ERROR_ERRNO_ENOENT,
        };

        let dd = self.next_fd;
        self.next_fd = self.next_fd.saturating_add(1);
        self.open_dirs.push(OpenDirDesc {
            dd,
            entries,
            cursor: 0,
        });
        dd
    }

    /// Implements `sceIoDread(dd, dirent_addr)` writing `SceIoDirent` (64B `SceIoStat` + 256B `d_name`).
    pub fn io_dread(&mut self, dd: i32, dirent_addr: u32, mem: &mut PspMemory) -> i32 {
        let Some(d) = self.open_dirs.iter_mut().find(|d| d.dd == dd) else {
            return SCE_ERROR_ERRNO_EBADF;
        };
        if d.cursor >= d.entries.len() {
            return 0;
        }
        let ent = d.entries[d.cursor].clone();
        d.cursor += 1;
        if dirent_addr != 0 {
            Self::write_io_stat(mem, dirent_addr, ent.size, ent.is_dir);
            mem.write_cstr(dirent_addr.wrapping_add(64), 256, &ent.name);
        }
        1
    }

    /// Implements `sceIoDclose(dd)`.
    pub fn io_dclose(&mut self, dd: i32) -> i32 {
        if let Some(pos) = self.open_dirs.iter().position(|d| d.dd == dd) {
            self.open_dirs.remove(pos);
            0
        } else {
            SCE_ERROR_ERRNO_EBADF
        }
    }

    /// Implements `sceIoMkdir(path, mode)`.
    pub fn io_mkdir(&mut self, path: &str) -> i32 {
        let (dev, rel) = self.resolve_path(path);
        if !matches!(dev.as_str(), "ms0" | "host0" | "ef0") {
            return SCE_ERROR_ERRNO_EROFS;
        }
        if self.ms0_dirs.contains(&rel) {
            return SCE_ERROR_ERRNO_EEXIST;
        }
        self.ensure_ms0_parents(&rel);
        self.ms0_dirs.insert(rel);
        self.ms0_dirty = true;
        0
    }

    /// Implements `sceIoRmdir(path)`.
    pub fn io_rmdir(&mut self, path: &str) -> i32 {
        let (dev, rel) = self.resolve_path(path);
        if !matches!(dev.as_str(), "ms0" | "host0" | "ef0") {
            return SCE_ERROR_ERRNO_EROFS;
        }
        if self.ms0_dirs.remove(&rel) {
            self.ms0_dirty = true;
            0
        } else {
            SCE_ERROR_ERRNO_ENOENT
        }
    }

    /// Implements `sceIoRemove(path)`.
    pub fn io_remove(&mut self, path: &str) -> i32 {
        let (dev, rel) = self.resolve_path(path);
        if !matches!(dev.as_str(), "ms0" | "host0" | "ef0") {
            return SCE_ERROR_ERRNO_EROFS;
        }
        if self.ms0_files.remove(&rel).is_some() {
            self.ms0_dirty = true;
            0
        } else {
            SCE_ERROR_ERRNO_ENOENT
        }
    }

    /// Implements `sceIoRename(old_path, new_path)`.
    pub fn io_rename(&mut self, old_path: &str, new_path: &str) -> i32 {
        let (dev1, rel1) = self.resolve_path(old_path);
        let (dev2, rel2) = self.resolve_path(new_path);
        if dev1 != dev2 || !matches!(dev1.as_str(), "ms0" | "host0" | "ef0") {
            return SCE_ERROR_ERRNO_EROFS;
        }
        if let Some(data) = self.ms0_files.remove(&rel1) {
            self.ensure_ms0_parents(&rel2);
            self.ms0_files.insert(rel2, data);
            self.ms0_dirty = true;
            0
        } else {
            SCE_ERROR_ERRNO_ENOENT
        }
    }

    /// Implements `sceIoChdir(path)`.
    pub fn io_chdir(&mut self, path: &str) -> i32 {
        let (dev, rel) = self.resolve_path(path);
        self.cwd = if rel.is_empty() {
            format!("{dev}:/")
        } else {
            format!("{dev}:/{rel}/")
        };
        0
    }

    /// Implements `sceIoOpenAsync(path, flags, mode)`.
    pub fn io_open_async(&mut self, path: &str, flags: u32, umd: Option<&mut UmdDisc>) -> i32 {
        let fd = self.io_open(path, flags, umd);
        if fd >= 0 {
            if let Some(desc) = self.open_files.iter_mut().find(|f| f.fd == fd) {
                desc.last_async_result = Some(i64::from(fd));
            }
        }
        fd
    }

    /// Implements `sceIoReadAsync(fd, dst_addr, size)`.
    pub fn io_read_async(
        &mut self,
        fd: i32,
        dst_addr: u32,
        size: u32,
        mem: &mut PspMemory,
        umd: Option<&mut UmdDisc>,
    ) -> i32 {
        if !self.open_files.iter().any(|f| f.fd == fd) {
            return SCE_ERROR_ERRNO_EBADF;
        }
        let n = self.io_read(fd, dst_addr, size, mem, umd);
        if let Some(desc) = self.open_files.iter_mut().find(|f| f.fd == fd) {
            desc.last_async_result = Some(i64::from(n));
        }
        0
    }

    /// Implements `sceIoWriteAsync(fd, src_addr, size)`.
    pub fn io_write_async(&mut self, fd: i32, src_addr: u32, size: u32, mem: &PspMemory) -> i32 {
        if !self.open_files.iter().any(|f| f.fd == fd) {
            return SCE_ERROR_ERRNO_EBADF;
        }
        let n = self.io_write(fd, src_addr, size, mem);
        if let Some(desc) = self.open_files.iter_mut().find(|f| f.fd == fd) {
            desc.last_async_result = Some(i64::from(n));
        }
        0
    }

    /// Implements `sceIoLseekAsync` / `sceIoLseek32Async`.
    pub fn io_lseek_async(&mut self, fd: i32, offset: i64, whence: i32) -> i32 {
        if !self.open_files.iter().any(|f| f.fd == fd) {
            return SCE_ERROR_ERRNO_EBADF;
        }
        let pos = self.io_lseek(fd, offset, whence);
        if let Some(desc) = self.open_files.iter_mut().find(|f| f.fd == fd) {
            desc.last_async_result = Some(pos);
        }
        0
    }

    /// Implements `sceIoCloseAsync(fd)` (defers descriptor removal until `WaitAsync`/`PollAsync`).
    pub fn io_close_async(&mut self, fd: i32) -> i32 {
        let Some(desc) = self.open_files.iter_mut().find(|f| f.fd == fd) else {
            return SCE_ERROR_ERRNO_EBADF;
        };
        desc.pending_close = fd >= 3;
        desc.last_async_result = Some(0);
        0
    }

    /// Implements `sceIoWaitAsync`, `sceIoWaitAsyncCB`, and `sceIoPollAsync`.
    pub fn io_wait_async(&mut self, fd: i32, res_addr: u32, mem: &mut PspMemory) -> i32 {
        let Some(pos) = self.open_files.iter().position(|f| f.fd == fd) else {
            return SCE_ERROR_ERRNO_EBADF;
        };
        let result = self.open_files[pos].last_async_result.take().unwrap_or(0);
        let should_close = self.open_files[pos].pending_close;
        if res_addr != 0 {
            mem.write32(res_addr, result as u32);
            mem.write32(res_addr.wrapping_add(4), (result >> 32) as u32);
        }
        if should_close {
            self.open_files.remove(pos);
        }
        0
    }

    /// Implements `sceIoChangeAsyncPriority(fd, priority)`.
    pub fn io_change_async_priority(&mut self, fd: i32, priority: i32) -> i32 {
        if fd == -1 {
            return 0;
        }
        if let Some(desc) = self.open_files.iter_mut().find(|f| f.fd == fd) {
            desc.async_priority = priority;
            0
        } else {
            SCE_ERROR_ERRNO_EBADF
        }
    }

    /// Implements `sceIoSetAsyncCallback(fd, cbid, argp)`.
    pub fn io_set_async_callback(&mut self, fd: i32, cbid: i32, argp: u32) -> i32 {
        if let Some(desc) = self.open_files.iter_mut().find(|f| f.fd == fd) {
            desc.async_callback = (cbid >= 0).then_some((cbid, argp));
            0
        } else {
            SCE_ERROR_ERRNO_EBADF
        }
    }

    /// Returns current `sceUmdGetDriveStat` flags.
    pub fn umd_drive_stat(&self, umd_present: bool) -> u32 {
        if !umd_present {
            PSP_UMD_NOT_PRESENT
        } else if self.umd_activated {
            PSP_UMD_PRESENT | PSP_UMD_INITED | PSP_UMD_READY
        } else {
            PSP_UMD_PRESENT
        }
    }
}
