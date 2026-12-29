// SPDX-License-Identifier: MIT
//! Clean-room Zero-Key PSP Executable & UMD ISO/CSO Loader:
//! - Detects & cleanly rejects encrypted `~PSP` executables with
//!   `CoreError::EncryptedMediaUnsupported` (zero proprietary Kirk AES/ECDSA keys).
//! - Parses static ELF32 LE MIPS (`ET_EXEC = 2`), relocatable PSP PRX (`ET_PRX = 0xFFA0`,
//!   `R_MIPS_32`/`26`/`HI16`/`LO16`, `.rodata.sceModuleInfo` & `.lib.stub` NID stub patching),
//!   `EBOOT.PBP` (`\0PBP` + `PARAM.SFO` + `DATA.PSP`), and on-demand UMD ISO9660 over synchronous
//!   `Box<dyn BlockStorage>` with transparent `CsoBlockStorage` + 64 KiB `LruBlockCache`
//!   (instant boot on 1.5+ GiB discs with zero full-file buffering).
//! - Includes [`build_synthetic_smoke_elf`]: a clean-room MIPS32 + VFPU + GE 3D + Audio/SasCore +
//!   ThreadMan + `ms0:/` + loopback `sceNet` smoke/benchmark homebrew ELF.

use wasmulator_core_api::{BlockStorage, CoreError};
use wasmulator_psp_ge::regs::{cmd, encode_ge_float24, pack_ge_cmd};
use wasmulator_runtime_common::{
    CsoBlockStorage, LruBlockCache, Sha256, DEFAULT_WASM_CACHE_BLOCKS,
};

use crate::bus::{PspMemory, USER_RAM_BASE};
use crate::hle::{encode_import_stub, nid_for_syscall, PspHleKernel, SyscallId};

/// Magic header for encrypted PSP executables (`~PSP`) — strictly rejected (zero keys!).
pub const ENCRYPTED_PSP_MAGIC: [u8; 4] = *b"~PSP";
/// Magic header for ELF32 executables.
pub const ELF_MAGIC: [u8; 4] = *b"\x7FELF";
/// Magic header for `EBOOT.PBP` containers.
pub const PBP_MAGIC: [u8; 4] = *b"\0PBP";
/// Magic header for `PARAM.SFO` metadata tables.
pub const SFO_MAGIC: [u8; 4] = *b"\0PSF";
/// Magic header for CSO v1 compressed UMD images.
pub const CSO_MAGIC: [u8; 4] = *b"CISO";

/// Standard static MIPS ELF type.
pub const ET_EXEC: u16 = 2;
/// Relocatable PSP PRX ELF type.
pub const ET_PRX: u16 = 0xFFA0;
/// Program header type for loadable segments.
pub const PT_LOAD: u32 = 1;
/// Program header / section type for PSP PRX relocations.
pub const PT_PRXRELOC: u32 = 0x7000_00A0;
/// Standard ELF relocation section type (`SHT_REL`).
pub const SHT_REL: u32 = 9;
/// Default relocation base address for `ET_PRX` modules in User RAM.
pub const PRX_DEFAULT_LOAD_BASE: u32 = 0x0890_0000;

/// Exact clean-room neutral rejection message for encrypted `~PSP` media.
pub const ENCRYPTED_PSP_NOTICE: &str =
    "encrypted ~PSP executables require user-decrypted images; wasmulator includes zero proprietary keys";

/// Parsed `PARAM.SFO` title metadata.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct SfoMetadata {
    pub title: String,
    pub disc_id: String,
    pub disc_version: String,
    pub category: String,
    pub memsize: u32,
}

/// Parses a `PARAM.SFO` (`\0PSF`) binary table cleanly.
pub fn parse_param_sfo(bytes: &[u8]) -> Option<SfoMetadata> {
    if bytes.len() < 20 || bytes[0..4] != SFO_MAGIC {
        return None;
    }
    let key_table_off = u32::from_le_bytes(bytes[8..12].try_into().ok()?) as usize;
    let data_table_off = u32::from_le_bytes(bytes[12..16].try_into().ok()?) as usize;
    let num_entries = u32::from_le_bytes(bytes[16..20].try_into().ok()?) as usize;
    let mut meta = SfoMetadata::default();

    for i in 0..num_entries.min(256) {
        let entry_off = 20 + i * 16;
        if entry_off + 16 > bytes.len() {
            break;
        }
        let k_off = u16::from_le_bytes([bytes[entry_off], bytes[entry_off + 1]]) as usize;
        let fmt = u16::from_le_bytes([bytes[entry_off + 2], bytes[entry_off + 3]]);
        let data_len =
            u32::from_le_bytes(bytes[entry_off + 4..entry_off + 8].try_into().ok()?) as usize;
        let d_off =
            u32::from_le_bytes(bytes[entry_off + 12..entry_off + 16].try_into().ok()?) as usize;

        let k_start = key_table_off.checked_add(k_off)?;
        if k_start >= bytes.len() {
            continue;
        }
        let k_end = bytes[k_start..]
            .iter()
            .position(|&b| b == 0)
            .map_or(bytes.len(), |p| k_start + p);
        let key = String::from_utf8_lossy(&bytes[k_start..k_end]);

        let d_start = data_table_off.checked_add(d_off)?;
        let d_end = d_start.checked_add(data_len)?.min(bytes.len());
        if d_start >= d_end {
            continue;
        }
        let val_slice = &bytes[d_start..d_end];

        match (key.as_ref(), fmt) {
            ("TITLE", 0x0204 | 0x0004) => {
                meta.title = trim_cstr(val_slice);
            }
            ("DISC_ID", 0x0204 | 0x0004) => {
                meta.disc_id = trim_cstr(val_slice);
            }
            ("DISC_VERSION", 0x0204 | 0x0004) => {
                meta.disc_version = trim_cstr(val_slice);
            }
            ("CATEGORY", 0x0204 | 0x0004) => {
                meta.category = trim_cstr(val_slice);
            }
            ("MEMSIZE", 0x0404) if val_slice.len() >= 4 => {
                meta.memsize = u32::from_le_bytes(val_slice[0..4].try_into().unwrap());
            }
            _ => {}
        }
    }
    Some(meta)
}

fn trim_cstr(slice: &[u8]) -> String {
    let end = slice.iter().position(|&b| b == 0).unwrap_or(slice.len());
    String::from_utf8_lossy(&slice[..end]).into_owned()
}

/// Directory entry decoded on demand from an ISO9660 directory sector.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct IsoDirEntry {
    pub name: String,
    pub lba: u32,
    pub size: u32,
    pub is_dir: bool,
}

/// Wrapper permitting `Box<dyn BlockStorage>` to sit inside `CsoBlockStorage` / `LruBlockCache`.
struct BoxedStorage(Box<dyn BlockStorage>);

impl BlockStorage for BoxedStorage {
    #[inline]
    fn len(&self) -> u64 {
        self.0.len()
    }

    #[inline]
    fn is_writable(&self) -> bool {
        self.0.is_writable()
    }

    #[inline]
    fn read_at(
        &mut self,
        offset: u64,
        out: &mut [u8],
    ) -> Result<usize, wasmulator_core_api::StorageError> {
        self.0.read_at(offset, out)
    }

    #[inline]
    fn write_at(
        &mut self,
        offset: u64,
        data: &[u8],
    ) -> Result<usize, wasmulator_core_api::StorageError> {
        self.0.write_at(offset, data)
    }

    #[inline]
    fn flush(&mut self) -> Result<(), wasmulator_core_api::StorageError> {
        self.0.flush()
    }

    #[inline]
    fn is_dirty(&self) -> bool {
        self.0.is_dirty()
    }
}

/// On-demand streaming UMD ISO9660 disc reader backed by `LruBlockCache` (wrapping
/// `CsoBlockStorage` transparently when the underlying image is CSO v1).
///
/// Never loads full multi-gigabyte images into memory; reads 2048-byte ISO sectors on demand.
pub struct UmdDisc {
    storage: Box<dyn BlockStorage>,
    total_sectors: u64,
    volume_id: String,
    root_lba: u32,
    root_size: u32,
    pub sfo: Option<SfoMetadata>,
    pub fingerprint: [u8; 32],
}

impl UmdDisc {
    /// Opens an ISO9660 or CSO v1 UMD image from `storage` with 64 KiB LRU caching.
    pub fn open(mut storage: Box<dyn BlockStorage>) -> Result<Self, CoreError> {
        let mut magic = [0u8; 4];
        storage.read_exact_at(0, &mut magic)?;

        let mut cached: Box<dyn BlockStorage> = if magic == CSO_MAGIC {
            let cso = CsoBlockStorage::open(BoxedStorage(storage))?;
            Box::new(LruBlockCache::new(cso, DEFAULT_WASM_CACHE_BLOCKS))
        } else {
            Box::new(LruBlockCache::new(
                BoxedStorage(storage),
                DEFAULT_WASM_CACHE_BLOCKS,
            ))
        };

        // Read Primary Volume Descriptor at sector 16 (`offset = 32768`).
        let mut pvd = [0u8; 2048];
        cached.read_exact_at(16 * 2048, &mut pvd)?;
        if pvd[0] != 1 || &pvd[1..6] != b"CD001" {
            return Err(CoreError::InvalidMedia(String::from(
                "missing ISO9660 Primary Volume Descriptor (CD001) at sector 16",
            )));
        }

        let vol_sectors = u32::from_le_bytes(pvd[80..84].try_into().unwrap());
        let total_sectors = u64::from(vol_sectors).max(cached.len() / 2048);
        let volume_id = String::from_utf8_lossy(&pvd[40..72]).trim().to_string();

        // Root directory record lives at PVD offset 156 (34 bytes).
        let root_lba = u32::from_le_bytes(pvd[156 + 2..156 + 6].try_into().unwrap());
        let root_size = u32::from_le_bytes(pvd[156 + 10..156 + 14].try_into().unwrap());

        let mut disc = Self {
            storage: cached,
            total_sectors,
            volume_id,
            root_lba,
            root_size,
            sfo: None,
            fingerprint: [0u8; 32],
        };

        let mut hasher = Sha256::new();
        hasher.update(&pvd);
        hasher.update(&disc.storage.len().to_le_bytes());
        if let Ok(Some(sfo_bytes)) = disc.read_file("PSP_GAME/PARAM.SFO", 256 * 1024) {
            hasher.update(&sfo_bytes);
            disc.sfo = parse_param_sfo(&sfo_bytes);
        }
        disc.fingerprint = hasher.finalize();

        Ok(disc)
    }

    #[inline]
    pub fn total_sectors(&self) -> u64 {
        self.total_sectors
    }

    #[inline]
    pub fn byte_len(&self) -> u64 {
        self.storage.len()
    }

    #[inline]
    pub fn volume_id(&self) -> &str {
        &self.volume_id
    }

    /// Reads raw bytes at `offset` directly through the 64 KiB LRU cache (supports > 4 GiB `u64`).
    pub fn read_bytes_at(&mut self, offset: u64, dst: &mut [u8]) -> Result<usize, CoreError> {
        Ok(self.storage.read_at(offset, dst)?)
    }

    /// Lists entries inside an ISO9660 directory extent `(lba, size)`.
    fn read_dir_extent(&mut self, lba: u32, size: u32) -> Result<Vec<IsoDirEntry>, CoreError> {
        let byte_len = (size as usize).min(256 * 1024);
        let mut raw = vec![0u8; byte_len];
        let base_off = u64::from(lba) * 2048;
        self.storage.read_exact_at(base_off, &mut raw)?;

        let mut entries = Vec::new();
        let mut pos = 0usize;
        while pos < raw.len() {
            let rec_len = raw[pos] as usize;
            if rec_len == 0 {
                // Advance to next 2048-byte sector boundary.
                pos = (pos & !2047) + 2048;
                continue;
            }
            if pos + 33 > raw.len() || pos + rec_len > raw.len() {
                break;
            }
            let entry_lba = u32::from_le_bytes(raw[pos + 2..pos + 6].try_into().unwrap());
            let entry_size = u32::from_le_bytes(raw[pos + 10..pos + 14].try_into().unwrap());
            let flags = raw[pos + 25];
            let name_len = raw[pos + 32] as usize;
            if pos + 33 + name_len <= pos + rec_len && name_len > 0 {
                let name_bytes = &raw[pos + 33..pos + 33 + name_len];
                // Skip '.' (`0x00`) and '..' (`0x01`) special ISO9660 entries.
                if !(name_len == 1 && (name_bytes[0] == 0 || name_bytes[0] == 1)) {
                    let raw_name = String::from_utf8_lossy(name_bytes);
                    let clean_name = raw_name
                        .split(';')
                        .next()
                        .unwrap_or(&raw_name)
                        .trim_end_matches('.')
                        .to_string();
                    entries.push(IsoDirEntry {
                        name: clean_name,
                        lba: entry_lba,
                        size: entry_size,
                        is_dir: (flags & 0x02) != 0,
                    });
                }
            }
            pos += rec_len;
        }
        Ok(entries)
    }

    /// Resolves a slash-separated path (case-insensitive) on the ISO9660 filesystem.
    pub fn find_entry(&mut self, path: &str) -> Result<Option<IsoDirEntry>, CoreError> {
        let segments: Vec<&str> = path
            .trim_matches('/')
            .split('/')
            .filter(|s| !s.is_empty() && *s != ".")
            .collect();
        if segments.is_empty() {
            return Ok(Some(IsoDirEntry {
                name: String::new(),
                lba: self.root_lba,
                size: self.root_size,
                is_dir: true,
            }));
        }

        let mut cur_lba = self.root_lba;
        let mut cur_size = self.root_size;
        for (idx, seg) in segments.iter().enumerate() {
            let children = self.read_dir_extent(cur_lba, cur_size)?;
            let found = children
                .into_iter()
                .find(|e| e.name.eq_ignore_ascii_case(seg));
            let Some(ent) = found else {
                return Ok(None);
            };
            if idx + 1 == segments.len() {
                return Ok(Some(ent));
            }
            if !ent.is_dir {
                return Ok(None);
            }
            cur_lba = ent.lba;
            cur_size = ent.size;
        }
        Ok(None)
    }

    /// Lists entries inside directory `path` (`""` = root).
    pub fn list_dir(&mut self, path: &str) -> Result<Vec<IsoDirEntry>, CoreError> {
        let Some(ent) = self.find_entry(path)? else {
            return Err(CoreError::InvalidMedia(format!(
                "ISO dir not found: {path}"
            )));
        };
        if !ent.is_dir {
            return Err(CoreError::InvalidMedia(format!(
                "ISO path is not a directory: {path}"
            )));
        }
        self.read_dir_extent(ent.lba, ent.size)
    }

    /// Reads an entire ISO9660 file up to `max_bytes`.
    pub fn read_file(
        &mut self,
        path: &str,
        max_bytes: usize,
    ) -> Result<Option<Vec<u8>>, CoreError> {
        let Some(ent) = self.find_entry(path)? else {
            return Ok(None);
        };
        if ent.is_dir {
            return Ok(None);
        }
        let len = (ent.size as usize).min(max_bytes);
        let mut out = vec![0u8; len];
        let base_off = u64::from(ent.lba) * 2048;
        self.storage.read_exact_at(base_off, &mut out)?;
        Ok(Some(out))
    }

    /// Locates the bootable unencrypted executable (`PSP_GAME/SYSDIR/EBOOT.BIN` or `BOOT.BIN`),
    /// cleanly rejecting encrypted `~PSP` images with `CoreError::EncryptedMediaUnsupported`.
    pub fn extract_boot_executable(&mut self) -> Result<Vec<u8>, CoreError> {
        let max_exec_bytes = 32 * 1024 * 1024;
        let mut saw_encrypted = false;

        for candidate in ["PSP_GAME/SYSDIR/EBOOT.BIN", "PSP_GAME/SYSDIR/BOOT.BIN"] {
            if let Some(bytes) = self.read_file(candidate, max_exec_bytes)? {
                if bytes.len() >= 4 && bytes[0..4] == ENCRYPTED_PSP_MAGIC {
                    saw_encrypted = true;
                    continue;
                }
                if bytes.len() >= 4 && bytes[0..4] == ELF_MAGIC {
                    return Ok(bytes);
                }
            }
        }

        if saw_encrypted {
            return Err(CoreError::EncryptedMediaUnsupported(ENCRYPTED_PSP_NOTICE));
        }

        Err(CoreError::InvalidMedia(String::from(
            "UMD image missing unencrypted PSP_GAME/SYSDIR/EBOOT.BIN or BOOT.BIN",
        )))
    }
}

/// Extracted `EBOOT.PBP` container sections.
#[derive(Clone, Debug)]
pub struct ParsedPbp {
    pub sfo: Option<SfoMetadata>,
    pub data_psp: Vec<u8>,
}

/// Parses an `EBOOT.PBP` (`\0PBP`) container, extracting `PARAM.SFO` and `DATA.PSP`.
pub fn parse_pbp(bytes: &[u8]) -> Result<ParsedPbp, CoreError> {
    if bytes.len() < 40 || bytes[0..4] != PBP_MAGIC {
        return Err(CoreError::InvalidMedia(String::from(
            "invalid EBOOT.PBP magic header",
        )));
    }
    let mut offsets = [0usize; 8];
    for (i, slot) in offsets.iter_mut().enumerate() {
        let off = 8 + i * 4;
        *slot = u32::from_le_bytes(bytes[off..off + 4].try_into().unwrap()) as usize;
    }

    let sfo_start = offsets[0].min(bytes.len());
    let sfo_end = offsets[1].clamp(sfo_start, bytes.len());
    let sfo = if sfo_end > sfo_start {
        parse_param_sfo(&bytes[sfo_start..sfo_end])
    } else {
        None
    };

    let psp_start = offsets[6].min(bytes.len());
    let psp_end = offsets[7].clamp(psp_start, bytes.len());
    let data_psp = bytes[psp_start..psp_end].to_vec();
    if data_psp.len() >= 4 && data_psp[0..4] == ENCRYPTED_PSP_MAGIC {
        return Err(CoreError::EncryptedMediaUnsupported(ENCRYPTED_PSP_NOTICE));
    }
    if data_psp.len() < 4 || data_psp[0..4] != ELF_MAGIC {
        return Err(CoreError::InvalidMedia(String::from(
            "EBOOT.PBP DATA.PSP section does not contain a valid ELF/PRX executable",
        )));
    }

    Ok(ParsedPbp { sfo, data_psp })
}

/// Result of loading an unencrypted static ELF32 or relocatable PSP PRX into guest RAM.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LoadedElfInfo {
    pub entry_pc: u32,
    pub gp: u32,
    pub image_start: u32,
    pub image_end: u32,
    pub is_prx: bool,
    pub module_name: String,
    pub imports_linked: usize,
    pub relocations_applied: usize,
}

/// Loads an unencrypted MIPS32 little-endian static ELF (`ET_EXEC`) or relocatable PSP PRX
/// (`ET_PRX = 0xFFA0`) into `mem`, applies PRX relocations, reserves the image range in `sysmem`,
/// and links `.lib.stub` NID import stubs to HLE syscalls (`jr $ra; syscall N`).
pub fn load_elf_or_prx(
    bytes: &[u8],
    mem: &mut PspMemory,
    hle: &mut PspHleKernel,
) -> Result<LoadedElfInfo, CoreError> {
    if bytes.len() >= 4 && bytes[0..4] == ENCRYPTED_PSP_MAGIC {
        return Err(CoreError::EncryptedMediaUnsupported(ENCRYPTED_PSP_NOTICE));
    }
    if bytes.len() < 52 || bytes[0..4] != ELF_MAGIC {
        return Err(CoreError::InvalidMedia(String::from(
            "executable does not start with ELF magic",
        )));
    }
    if bytes[4] != 1 || bytes[5] != 1 {
        return Err(CoreError::UnsupportedFormat(String::from(
            "only 32-bit little-endian ELF executables are supported",
        )));
    }
    let e_type = u16::from_le_bytes([bytes[16], bytes[17]]);
    let e_machine = u16::from_le_bytes([bytes[18], bytes[19]]);
    if e_machine != 8 {
        return Err(CoreError::UnsupportedFormat(format!(
            "unsupported ELF e_machine {e_machine} (expected MIPS = 8)"
        )));
    }
    if e_type != ET_EXEC && e_type != ET_PRX {
        return Err(CoreError::UnsupportedFormat(format!(
            "unsupported ELF e_type 0x{e_type:04X} (expected ET_EXEC or ET_PRX)"
        )));
    }

    let is_prx = e_type == ET_PRX;
    let base_addr = if is_prx { PRX_DEFAULT_LOAD_BASE } else { 0 };
    let e_entry = u32::from_le_bytes(bytes[24..28].try_into().unwrap());
    let e_phoff = u32::from_le_bytes(bytes[28..32].try_into().unwrap()) as usize;
    let e_shoff = u32::from_le_bytes(bytes[32..36].try_into().unwrap()) as usize;
    let e_phentsize = u16::from_le_bytes([bytes[42], bytes[43]]) as usize;
    let e_phnum = u16::from_le_bytes([bytes[44], bytes[45]]) as usize;
    let e_shentsize = u16::from_le_bytes([bytes[46], bytes[47]]) as usize;
    let e_shnum = u16::from_le_bytes([bytes[48], bytes[49]]) as usize;
    let e_shstrndx = u16::from_le_bytes([bytes[50], bytes[51]]) as usize;

    let mut seg_addrs: Vec<u32> = Vec::new();
    let mut prx_reloc_phdrs: Vec<(usize, usize)> = Vec::new();
    let mut mod_info_paddr: Option<u32> = None;
    let mut image_start = u32::MAX;
    let mut image_end = 0u32;

    // 1. Load PT_LOAD segments and collect PT_PRXRELOC program headers.
    for i in 0..e_phnum {
        let off = e_phoff.saturating_add(i * e_phentsize);
        if off + 32 > bytes.len() {
            break;
        }
        let p_type = u32::from_le_bytes(bytes[off..off + 4].try_into().unwrap());
        let p_offset = u32::from_le_bytes(bytes[off + 4..off + 8].try_into().unwrap()) as usize;
        let p_vaddr = u32::from_le_bytes(bytes[off + 8..off + 12].try_into().unwrap());
        let p_paddr = u32::from_le_bytes(bytes[off + 12..off + 16].try_into().unwrap());
        let p_filesz = u32::from_le_bytes(bytes[off + 16..off + 20].try_into().unwrap()) as usize;
        let p_memsz = u32::from_le_bytes(bytes[off + 20..off + 24].try_into().unwrap()) as usize;

        if p_type == PT_LOAD {
            let dst = if is_prx {
                base_addr.wrapping_add(p_vaddr & 0x7FFF_FFFF)
            } else {
                p_vaddr
            };
            seg_addrs.push(dst);
            if mod_info_paddr.is_none() && p_paddr != 0 && p_paddr != p_vaddr {
                mod_info_paddr = Some(p_paddr & 0x7FFF_FFFF);
            }
            if p_filesz > 0 {
                let end = p_offset.saturating_add(p_filesz).min(bytes.len());
                if p_offset < end {
                    mem.write_bytes(dst, &bytes[p_offset..end]);
                }
            }
            if p_memsz > p_filesz {
                mem.zero_bytes(dst.wrapping_add(p_filesz as u32), p_memsz - p_filesz);
            }
            image_start = image_start.min(dst);
            image_end = image_end.max(dst.wrapping_add(p_memsz.max(p_filesz) as u32));
        } else if p_type == PT_PRXRELOC && p_filesz >= 8 {
            prx_reloc_phdrs.push((p_offset, p_filesz));
        }
    }

    if seg_addrs.is_empty() {
        return Err(CoreError::InvalidMedia(String::from(
            "ELF/PRX contains no PT_LOAD program headers",
        )));
    }

    // Helper to look up section header string table names cleanly.
    let shstr_slice: &[u8] = if e_shoff > 0 && e_shstrndx < e_shnum && e_shentsize >= 40 {
        let s_off = e_shoff + e_shstrndx * e_shentsize;
        if s_off + 24 <= bytes.len() {
            let off =
                u32::from_le_bytes(bytes[s_off + 16..s_off + 20].try_into().unwrap()) as usize;
            let sz = u32::from_le_bytes(bytes[s_off + 20..s_off + 24].try_into().unwrap()) as usize;
            let end = off.saturating_add(sz).min(bytes.len());
            if off < end {
                &bytes[off..end]
            } else {
                &[]
            }
        } else {
            &[]
        }
    } else {
        &[]
    };

    let mut sec_modinfo_addr: Option<u32> = None;
    let mut sec_lib_stub: Option<(u32, u32)> = None;
    let mut sec_relocs: Vec<(usize, usize)> = Vec::new();

    if e_shoff > 0 && e_shentsize >= 40 {
        for i in 0..e_shnum {
            let off = e_shoff.saturating_add(i * e_shentsize);
            if off + 40 > bytes.len() {
                break;
            }
            let sh_name = u32::from_le_bytes(bytes[off..off + 4].try_into().unwrap()) as usize;
            let sh_type = u32::from_le_bytes(bytes[off + 4..off + 8].try_into().unwrap());
            let sh_addr = u32::from_le_bytes(bytes[off + 12..off + 16].try_into().unwrap());
            let sh_offset =
                u32::from_le_bytes(bytes[off + 16..off + 20].try_into().unwrap()) as usize;
            let sh_size =
                u32::from_le_bytes(bytes[off + 20..off + 24].try_into().unwrap()) as usize;

            let name = if sh_name < shstr_slice.len() {
                trim_cstr(&shstr_slice[sh_name..])
            } else {
                String::new()
            };

            let mapped_addr = if is_prx {
                base_addr.wrapping_add(sh_addr)
            } else {
                sh_addr
            };

            if name == ".rodata.sceModuleInfo" && sh_size >= 52 {
                sec_modinfo_addr = Some(mapped_addr);
            } else if name == ".lib.stub" && sh_size >= 20 {
                sec_lib_stub = Some((mapped_addr, mapped_addr.wrapping_add(sh_size as u32)));
            }
            if is_prx && (sh_type == PT_PRXRELOC || sh_type == SHT_REL) && sh_size >= 8 {
                sec_relocs.push((sh_offset, sh_size));
            }
        }
    }

    // 2. Apply PRX relocations (preferring PT_PRXRELOC phdrs, falling back to SHT_PRXRELOC/SHT_REL).
    let mut relocations_applied = 0usize;
    if is_prx {
        let reloc_tables = if !prx_reloc_phdrs.is_empty() {
            prx_reloc_phdrs
        } else {
            sec_relocs
        };
        for (r_off, r_size) in reloc_tables {
            relocations_applied += apply_prx_relocations(bytes, r_off, r_size, &seg_addrs, mem);
        }
    }

    // 3. Parse `.rodata.sceModuleInfo` (`SceModuleInfo`, 52 bytes) if present.
    let mut module_name = String::from("user_module");
    let mut gp = 0u32;
    let mut stub_range: Option<(u32, u32)> = sec_lib_stub;

    let modinfo_guest_addr = sec_modinfo_addr.or_else(|| {
        mod_info_paddr.map(|pa| {
            if is_prx {
                base_addr.wrapping_add(pa)
            } else if pa >= USER_RAM_BASE {
                pa
            } else {
                seg_addrs[0].wrapping_add(pa)
            }
        })
    });

    if let Some(mi_addr) = modinfo_guest_addr {
        // SceModuleInfo layout:
        // +0x00: attr (u16), +0x02: version (u16), +0x04: name ([u8; 28]),
        // +0x20: gp (u32), +0x24: ent_top (u32), +0x28: ent_end (u32),
        // +0x2C: stub_top (u32), +0x30: stub_end (u32)
        let parsed_name = mem.read_cstr(mi_addr.wrapping_add(4), 28);
        if !parsed_name.is_empty() {
            module_name = parsed_name;
        }
        let raw_gp = mem.read32(mi_addr.wrapping_add(0x20));
        if raw_gp != 0 {
            gp = if is_prx && raw_gp < USER_RAM_BASE {
                base_addr.wrapping_add(raw_gp)
            } else {
                raw_gp
            };
        }
        let raw_stub_top = mem.read32(mi_addr.wrapping_add(0x2C));
        let raw_stub_end = mem.read32(mi_addr.wrapping_add(0x30));
        if raw_stub_end > raw_stub_top {
            let st_top = if is_prx && raw_stub_top < USER_RAM_BASE {
                base_addr.wrapping_add(raw_stub_top)
            } else {
                raw_stub_top
            };
            let st_end = if is_prx && raw_stub_end < USER_RAM_BASE {
                base_addr.wrapping_add(raw_stub_end)
            } else {
                raw_stub_end
            };
            stub_range = Some((st_top, st_end));
        }
    }

    // 4. Patch `.lib.stub` NID import tables into `jr $ra; syscall N` stubs.
    let mut imports_linked = 0usize;
    if let Some((stub_top, stub_end)) = stub_range {
        imports_linked = link_lib_stubs(stub_top, stub_end, mem, hle);
    }

    // 5. Reserve loaded image span inside SysMem User Partition 2 so heap allocs never overlap.
    if image_end > image_start && image_start >= USER_RAM_BASE {
        hle.sysmem.reserve_fixed(
            2,
            &module_name,
            image_start,
            image_end.saturating_sub(image_start),
        );
    }

    let entry_pc = if is_prx {
        base_addr.wrapping_add(e_entry)
    } else {
        e_entry
    };

    Ok(LoadedElfInfo {
        entry_pc,
        gp,
        image_start,
        image_end,
        is_prx,
        module_name,
        imports_linked,
        relocations_applied,
    })
}

/// Applies PSP PRX MIPS relocations (`R_MIPS_32`, `R_MIPS_26`, `R_MIPS_HI16`/`LO16`, `R_MIPS_16`).
fn apply_prx_relocations(
    bytes: &[u8],
    reloc_off: usize,
    reloc_size: usize,
    seg_addrs: &[u32],
    mem: &mut PspMemory,
) -> usize {
    let end = reloc_off.saturating_add(reloc_size).min(bytes.len());
    let mut pos = reloc_off;
    let mut count = 0usize;
    // Track pending R_MIPS_HI16 instructions waiting for a paired R_MIPS_LO16 (handles signed LO16 borrow).
    let mut pending_hi16: Vec<(u32, u32)> = Vec::new();

    while pos + 8 <= end {
        let r_offset = u32::from_le_bytes(bytes[pos..pos + 4].try_into().unwrap());
        let r_info = u32::from_le_bytes(bytes[pos + 4..pos + 8].try_into().unwrap());
        pos += 8;

        let r_type = r_info & 0xFF;
        let ofs_base_idx = ((r_info >> 8) & 0xFF) as usize;
        let addr_base_idx = ((r_info >> 16) & 0xFF) as usize;
        let ofs_base = seg_addrs.get(ofs_base_idx).copied().unwrap_or(seg_addrs[0]);
        let addr_base = seg_addrs
            .get(addr_base_idx)
            .copied()
            .unwrap_or(seg_addrs[0]);
        let target_addr = ofs_base.wrapping_add(r_offset);

        match r_type {
            0 => {} // R_MIPS_NONE
            1 => {
                // R_MIPS_16
                let word = mem.read32(target_addr);
                let imm = (word & 0xFFFF).wrapping_add(addr_base) & 0xFFFF;
                mem.write32(target_addr, (word & 0xFFFF_0000) | imm);
                count += 1;
            }
            2 => {
                // R_MIPS_32
                let val = mem.read32(target_addr).wrapping_add(addr_base);
                mem.write32(target_addr, val);
                count += 1;
            }
            4 => {
                // R_MIPS_26 (J / JAL)
                let word = mem.read32(target_addr);
                let orig = (word & 0x03FF_FFFF) << 2;
                let relocated = orig.wrapping_add(addr_base);
                mem.write32(
                    target_addr,
                    (word & 0xFC00_0000) | ((relocated >> 2) & 0x03FF_FFFF),
                );
                count += 1;
            }
            5 => {
                // R_MIPS_HI16 (deferred until paired R_MIPS_LO16 arrives)
                pending_hi16.push((target_addr, addr_base));
                count += 1;
            }
            6 => {
                // R_MIPS_LO16
                let lo_word = mem.read32(target_addr);
                let lo_signed = (lo_word & 0xFFFF) as i16 as i32;
                for (hi_addr, hi_base) in pending_hi16.drain(..) {
                    let hi_word = mem.read32(hi_addr);
                    let combined = (((hi_word & 0xFFFF) << 16) as i32)
                        .wrapping_add(lo_signed)
                        .wrapping_add(hi_base as i32) as u32;
                    let new_hi = combined.wrapping_add(0x8000) >> 16;
                    mem.write32(hi_addr, (hi_word & 0xFFFF_0000) | (new_hi & 0xFFFF));
                }
                let new_lo = (lo_signed.wrapping_add(addr_base as i32) as u32) & 0xFFFF;
                mem.write32(target_addr, (lo_word & 0xFFFF_0000) | new_lo);
                count += 1;
            }
            _ => {}
        }
    }

    // Flush any unpaired HI16 cleanly.
    for (hi_addr, hi_base) in pending_hi16 {
        let hi_word = mem.read32(hi_addr);
        let new_hi = ((hi_word & 0xFFFF) << 16).wrapping_add(hi_base) >> 16;
        mem.write32(hi_addr, (hi_word & 0xFFFF_0000) | (new_hi & 0xFFFF));
    }

    count
}

/// Scans PSP `.lib.stub` entries in `[stub_top, stub_end)` and patches every imported function
/// stub with `jr $ra; syscall <code>`.
fn link_lib_stubs(
    stub_top: u32,
    stub_end: u32,
    mem: &mut PspMemory,
    hle: &mut PspHleKernel,
) -> usize {
    let mut cursor = stub_top;
    let mut linked = 0usize;
    while cursor.saturating_add(20) <= stub_end {
        let lib_name_ptr = mem.read32(cursor);
        let len_words = u32::from(mem.read8(cursor.wrapping_add(8))).max(5);
        let stub_count = u32::from(mem.read16(cursor.wrapping_add(10)));
        let nid_table = mem.read32(cursor.wrapping_add(12));
        let stub_table = mem.read32(cursor.wrapping_add(16));

        let lib_name = mem.read_cstr(lib_name_ptr, 64);
        if nid_table != 0 && stub_table != 0 {
            for i in 0..stub_count.min(1024) {
                let nid = mem.read32(nid_table.wrapping_add(i * 4));
                let code = hle.allocate_syscall_code(&lib_name, nid);
                let [w0, w1] = encode_import_stub(code);
                let stub_addr = stub_table.wrapping_add(i * 8);
                mem.write32(stub_addr, w0);
                mem.write32(stub_addr.wrapping_add(4), w1);
                linked += 1;
            }
        }
        cursor = cursor.wrapping_add(len_words * 4);
    }
    linked
}

/// Computes a fast deterministic SHA-256 fingerprint for an ELF/PRX/PBP executable.
pub fn fingerprint_executable(bytes: &[u8]) -> [u8; 32] {
    let mut h = Sha256::new();
    h.update(&(bytes.len() as u64).to_le_bytes());
    let take = bytes.len().min(64 * 1024);
    h.update(&bytes[..take]);
    h.finalize()
}

// ============================================================================
// Clean-Room Built-In Synthetic PSP Homebrew ELF Generator (`build_synthetic_smoke_elf`)
// ============================================================================

/// Builds a genuine, clean-room MIPS32 ELF32 PSP homebrew binary exercising:
/// 1. Real Allegrex MIPS32 + COP1 FPU + COP2 VFPU vector/matrix arithmetic (`lv.q`/`vadd.q`/`sv.q`)
/// 2. `.rodata.sceModuleInfo` + `.lib.stub` NID dynamic stub linking
/// 3. `sceDisplaySetMode`, `sceDisplaySetFrameBuf`, `sceDisplayWaitVblankStart`
/// 4. `sceGeListEnQueue` + `sceGeDrawSync` emitting animated 3D `SHADER_PSP_GU` triangles (both
///    `WGP1` command buffer and headless SW3D pixels!) modulated by frame count + analog stick
/// 5. `sceCtrlReadBufferPositive` responding to D-Pad/buttons + 2-axis analog stick
/// 6. `sceAudioChReserve` + `sceAudioOutputPanned` + `sceSasCore` producing real 48 kHz audio
/// 7. `ThreadManForUser` (`sceKernelCreateThread`/`StartThread`/`CreateSema`/`SignalSema`/`WaitSema`)
/// 8. `SysMemUserForUser` (`sceKernelAllocPartitionMemory`/`GetBlockHeadAddr`)
/// 9. `IoFileMgrForUser` (`ms0:/smoke.bin` write + read-back verification)
/// 10. Loopback network init (`sceNetInit`/`sceWlanGetSwitchState`/`sceNetAdhocInit`)
pub fn build_synthetic_smoke_elf() -> Vec<u8> {
    // Fixed layout inside User RAM (`0x0890_0000`):
    // - 0x0890_0000: .text (code + worker thread + import stubs)
    // - 0x0890_1000: .rodata (sceModuleInfo, .lib.stub, library/file strings, NID tables)
    // - 0x0890_2000: .data (GE display list, 3D vertices, VFPU vectors, audio PCM buffer, SceCtrlData, scratch)
    const BASE: u32 = 0x0890_0000;
    const TEXT_VADDR: u32 = BASE;
    const RODATA_VADDR: u32 = BASE + 0x1000;
    const DATA_VADDR: u32 = BASE + 0x2000;

    // Data buffer addresses
    const CTRL_BUF: u32 = DATA_VADDR; // 16 bytes SceCtrlData
    const VFPU_VEC_A: u32 = DATA_VADDR + 0x0040; // 16-byte aligned [f32; 4]
    const VFPU_VEC_B: u32 = DATA_VADDR + 0x0050; // 16-byte aligned [f32; 4]
    const VFPU_VEC_OUT: u32 = DATA_VADDR + 0x0060; // 16-byte aligned [f32; 4]
    const GE_VERTS: u32 = DATA_VADDR + 0x0100; // 3 x 16B through vertices (color8888 + 3 x f32 pos)
    const GE_LIST: u32 = DATA_VADDR + 0x0200; // GE display list commands
    const AUDIO_PCM: u32 = DATA_VADDR + 0x0400; // 256 stereo frames = 1024 bytes
    const SAS_CORE_BUF: u32 = DATA_VADDR + 0x0900; // 256 bytes SasCore struct
    const SAS_PCM_SRC: u32 = DATA_VADDR + 0x0A00; // 128 i16 samples tone source
    const IO_WRITE_BUF: u32 = DATA_VADDR + 0x0C00; // "WMLT-PSP-SMOKE\0"
    const IO_READ_BUF: u32 = DATA_VADDR + 0x0C40; // read-back target
    const TELEMETRY_ADDR: u32 = DATA_VADDR + 0x0D00; // [0]=frame_cnt, [4]=worker_done, [8]=heap_addr, [12]=io_read_magic, [16]=wlan_state, [20]=audio_ch, [24]=buttons, [28]=analog_packed

    // Imported syscalls grouped by library
    let imports: &[(&str, &[SyscallId])] = &[
        (
            "sceDisplay",
            &[
                SyscallId::DisplaySetMode,
                SyscallId::DisplaySetFrameBuf,
                SyscallId::DisplayWaitVblankStart,
            ],
        ),
        (
            "sceGe_user",
            &[SyscallId::GeListEnQueue, SyscallId::GeDrawSync],
        ),
        (
            "sceCtrl",
            &[
                SyscallId::CtrlSetSamplingMode,
                SyscallId::CtrlReadBufferPositive,
            ],
        ),
        (
            "sceAudio",
            &[SyscallId::AudioChReserve, SyscallId::AudioOutputPanned],
        ),
        (
            "sceSasCore",
            &[
                SyscallId::SasInit,
                SyscallId::SasSetVoicePCM,
                SyscallId::SasSetKeyOn,
                SyscallId::SasCore,
            ],
        ),
        (
            "ThreadManForUser",
            &[
                SyscallId::KernelCreateThread,
                SyscallId::KernelStartThread,
                SyscallId::KernelExitThread,
                SyscallId::KernelDelayThread,
                SyscallId::KernelCreateSema,
                SyscallId::KernelSignalSema,
                SyscallId::KernelWaitSema,
            ],
        ),
        (
            "SysMemUserForUser",
            &[
                SyscallId::KernelAllocPartitionMemory,
                SyscallId::KernelGetBlockHeadAddr,
            ],
        ),
        (
            "IoFileMgrForUser",
            &[
                SyscallId::IoOpen,
                SyscallId::IoWrite,
                SyscallId::IoRead,
                SyscallId::IoClose,
            ],
        ),
        ("sceNet", &[SyscallId::NetInit]),
        ("sceWlanDrv", &[SyscallId::WlanGetSwitchState]),
        ("sceNetAdhoc", &[SyscallId::NetAdhocInit]),
    ];

    // Reserve stub table at `TEXT_VADDR + 0x0800` (each stub = 8 bytes)
    const STUB_CODE_BASE: u32 = TEXT_VADDR + 0x0800;
    let mut stub_addrs: Vec<(SyscallId, u32)> = Vec::new();
    let mut cur_stub = STUB_CODE_BASE;
    for &(_, ids) in imports {
        for &id in ids {
            stub_addrs.push((id, cur_stub));
            cur_stub += 8;
        }
    }
    let stub_of = |id: SyscallId| -> u32 {
        stub_addrs
            .iter()
            .find(|&&(sid, _)| sid == id)
            .map(|&(_, a)| a)
            .expect("smoke ELF stub exists")
    };

    // Build `.rodata` (`0x1000` bytes):
    // +0x000: SceModuleInfo (52 bytes)
    // +0x040: .lib.stub array (imports.len() * 20 bytes)
    // +0x200: NID tables
    // +0x400: NUL-terminated strings (library names + worker/sema/file/heap names)
    let mut rodata = vec![0u8; 0x1000];
    let mut str_cursor = 0x400usize;
    let mut push_str = |ro: &mut [u8], s: &str| -> u32 {
        let addr = RODATA_VADDR + str_cursor as u32;
        let b = s.as_bytes();
        ro[str_cursor..str_cursor + b.len()].copy_from_slice(b);
        ro[str_cursor + b.len()] = 0;
        str_cursor = (str_cursor + b.len() + 4) & !3;
        addr
    };

    let worker_name_addr = push_str(&mut rodata, "smoke_worker");
    let sema_name_addr = push_str(&mut rodata, "smoke_sema");
    let heap_name_addr = push_str(&mut rodata, "smoke_heap");
    let file_path_addr = push_str(&mut rodata, "ms0:/smoke.bin");

    let stub_top = RODATA_VADDR + 0x040;
    let mut stub_ent_off = 0x040usize;
    let mut nid_cursor = 0x200usize;
    let mut stub_code_cursor = STUB_CODE_BASE;

    for &(lib_name, ids) in imports {
        let lib_str_addr = push_str(&mut rodata, lib_name);
        let nid_table_addr = RODATA_VADDR + nid_cursor as u32;
        for &id in ids {
            let nid = nid_for_syscall(id).expect("known NID");
            rodata[nid_cursor..nid_cursor + 4].copy_from_slice(&nid.to_le_bytes());
            nid_cursor += 4;
        }
        // SceLibraryStubTable (20 bytes)
        rodata[stub_ent_off..stub_ent_off + 4].copy_from_slice(&lib_str_addr.to_le_bytes());
        rodata[stub_ent_off + 4..stub_ent_off + 6].copy_from_slice(&0x0001u16.to_le_bytes());
        rodata[stub_ent_off + 6..stub_ent_off + 8].copy_from_slice(&0x4001u16.to_le_bytes());
        rodata[stub_ent_off + 8] = 5; // len = 5 words
        rodata[stub_ent_off + 9] = 0; // vstub_count
        rodata[stub_ent_off + 10..stub_ent_off + 12]
            .copy_from_slice(&(ids.len() as u16).to_le_bytes());
        rodata[stub_ent_off + 12..stub_ent_off + 16].copy_from_slice(&nid_table_addr.to_le_bytes());
        rodata[stub_ent_off + 16..stub_ent_off + 20]
            .copy_from_slice(&stub_code_cursor.to_le_bytes());
        stub_ent_off += 20;
        stub_code_cursor += (ids.len() as u32) * 8;
    }
    let stub_end = RODATA_VADDR + stub_ent_off as u32;

    // Populate SceModuleInfo at rodata[0..52]
    rodata[0..2].copy_from_slice(&0u16.to_le_bytes());
    rodata[2..4].copy_from_slice(&0x0101u16.to_le_bytes());
    let mod_name = b"wasmulator_psp_smoke";
    rodata[4..4 + mod_name.len()].copy_from_slice(mod_name);
    rodata[0x20..0x24].copy_from_slice(&DATA_VADDR.to_le_bytes()); // gp
    rodata[0x2C..0x30].copy_from_slice(&stub_top.to_le_bytes());
    rodata[0x30..0x34].copy_from_slice(&stub_end.to_le_bytes());

    // Build `.data` (`0x1000` bytes) with initial VFPU vectors, GE 3D triangle vertices,
    // GE display list, SasCore waveform, and I/O payload.
    let mut data = vec![0u8; 0x1000];
    let write_data_u32 = |buf: &mut [u8], addr: u32, val: u32| {
        let off = (addr - DATA_VADDR) as usize;
        buf[off..off + 4].copy_from_slice(&val.to_le_bytes());
    };
    let write_data_f32 = |buf: &mut [u8], addr: u32, val: f32| {
        write_data_u32(buf, addr, val.to_bits());
    };

    // VFPU vec A = [240.0, 56.0, 0.5, 1.0], vec B = [2.0, 1.0, 0.0, 0.0]
    for (i, &v) in [240.0f32, 56.0, 0.5, 1.0].iter().enumerate() {
        write_data_f32(&mut data, VFPU_VEC_A + (i * 4) as u32, v);
    }
    for (i, &v) in [2.0f32, 1.0, 0.0, 0.0].iter().enumerate() {
        write_data_f32(&mut data, VFPU_VEC_B + (i * 4) as u32, v);
    }

    // 3 Through-mode colored vertices (color: RGBA8888, pos: f32 x, y, z -> 16 bytes each):
    // VTYPE = COLOR_8888 (7 << 2 = 0x1C) | POS_FLOAT (3 << 7 = 0x180) | THROUGH (1 << 23)
    let verts: [(u32, f32, f32, f32); 3] = [
        (0xFF33_D8FF, 240.0, 44.0, 0.5),  // Top apex (warm gold)
        (0xFFFF_AA28, 120.0, 228.0, 0.5), // Bottom-left (bright cyan)
        (0xFF66_44FF, 360.0, 228.0, 0.5), // Bottom-right (coral pink)
    ];
    for (i, &(col, x, y, z)) in verts.iter().enumerate() {
        let base = GE_VERTS + (i * 16) as u32;
        write_data_u32(&mut data, base, col);
        write_data_f32(&mut data, base + 4, x);
        write_data_f32(&mut data, base + 8, y);
        write_data_f32(&mut data, base + 12, z);
    }

    // GE Display List at GE_LIST:
    // Clear 480x272 to deep space blue + draw colored animated triangle + FINISH + END!
    let vtype_through_c8888_p32f: u32 = (7 << 2) | (3 << 7) | (1 << 23);
    let clear_verts_addr = DATA_VADDR + 0x0180;
    // Clear sprite (2 vertices): (0,0) -> (480,272), dark navy color 0xFF281810
    write_data_u32(&mut data, clear_verts_addr, 0xFF28_1810);
    write_data_f32(&mut data, clear_verts_addr + 4, 0.0);
    write_data_f32(&mut data, clear_verts_addr + 8, 0.0);
    write_data_f32(&mut data, clear_verts_addr + 12, 1.0);
    write_data_u32(&mut data, clear_verts_addr + 16, 0xFF28_1810);
    write_data_f32(&mut data, clear_verts_addr + 20, 480.0);
    write_data_f32(&mut data, clear_verts_addr + 24, 272.0);
    write_data_f32(&mut data, clear_verts_addr + 28, 1.0);

    let ge_cmds: &[u32] = &[
        pack_ge_cmd(cmd::FBP, 0x000000),
        pack_ge_cmd(cmd::FBW, 512 | (0x04 << 16)),
        pack_ge_cmd(cmd::PSM, 3), // 8888
        pack_ge_cmd(cmd::REGION1, 0),
        pack_ge_cmd(cmd::REGION2, 479 | (271 << 10)),
        pack_ge_cmd(cmd::SCISSOR1, 0),
        pack_ge_cmd(cmd::SCISSOR2, 479 | (271 << 10)),
        pack_ge_cmd(cmd::XSCALE, encode_ge_float24(240.0)),
        pack_ge_cmd(cmd::YSCALE, encode_ge_float24(-136.0)),
        pack_ge_cmd(cmd::XPOS, encode_ge_float24(240.0)),
        pack_ge_cmd(cmd::YPOS, encode_ge_float24(136.0)),
        pack_ge_cmd(cmd::VTYPE, vtype_through_c8888_p32f),
        // Clear pass using CLEAR mode + SPRITES
        pack_ge_cmd(cmd::CLEAR, 1 | (1 << 8) | (1 << 10)),
        pack_ge_cmd(cmd::BASE, (clear_verts_addr >> 8) & 0x00FF_0000),
        pack_ge_cmd(cmd::VADDR, clear_verts_addr & 0x00FF_FFFF),
        pack_ge_cmd(cmd::PRIM, (6 << 16) | 2), // Sprites (2 verts)
        pack_ge_cmd(cmd::CLEAR, 0),
        // Draw colored 3D/through triangle
        pack_ge_cmd(cmd::BASE, (GE_VERTS >> 8) & 0x00FF_0000),
        pack_ge_cmd(cmd::VADDR, GE_VERTS & 0x00FF_FFFF),
        pack_ge_cmd(cmd::PRIM, (3 << 16) | 3), // Triangles (3 verts)
        pack_ge_cmd(cmd::FINISH, 0),
        pack_ge_cmd(cmd::END, 0),
    ];
    for (i, &w) in ge_cmds.iter().enumerate() {
        write_data_u32(&mut data, GE_LIST + (i * 4) as u32, w);
    }

    // SasCore PCM source (128 samples clean triangle wave)
    for i in 0..128usize {
        let phase = (i % 32) as i32;
        let sample = if phase < 16 {
            (phase - 8) * 1024
        } else {
            (24 - phase) * 1024
        } as i16;
        let off = (SAS_PCM_SRC - DATA_VADDR) as usize + i * 2;
        data[off..off + 2].copy_from_slice(&sample.to_le_bytes());
    }

    // `ms0:/smoke.bin` payload (`"WMLT"` = 0x544C_4D57)
    let smoke_msg = b"WMLT-PSP-SMOKE\0\0";
    let io_off = (IO_WRITE_BUF - DATA_VADDR) as usize;
    data[io_off..io_off + smoke_msg.len()].copy_from_slice(smoke_msg);

    // MIPS32 + VFPU mini-assembler helpers
    let mut code: Vec<u32> = Vec::new();
    let lui = |rt: u32, imm: u16| -> u32 { (0x0F << 26) | (rt << 16) | u32::from(imm) };
    let ori = |rt: u32, rs: u32, imm: u16| -> u32 {
        (0x0D << 26) | (rs << 21) | (rt << 16) | u32::from(imm)
    };
    let addiu = |rt: u32, rs: u32, imm: i16| -> u32 {
        (0x09 << 26) | (rs << 21) | (rt << 16) | u32::from(imm as u16)
    };
    let addu = |rd: u32, rs: u32, rt: u32| -> u32 { (rs << 21) | (rt << 16) | (rd << 11) | 0x21 };
    let lw = |rt: u32, imm: i16, rs: u32| -> u32 {
        (0x23 << 26) | (rs << 21) | (rt << 16) | u32::from(imm as u16)
    };
    let lbu = |rt: u32, imm: i16, rs: u32| -> u32 {
        (0x24 << 26) | (rs << 21) | (rt << 16) | u32::from(imm as u16)
    };
    let sw = |rt: u32, imm: i16, rs: u32| -> u32 {
        (0x2B << 26) | (rs << 21) | (rt << 16) | u32::from(imm as u16)
    };
    let jal = |target: u32| -> u32 { (0x03 << 26) | ((target >> 2) & 0x03FF_FFFF) };
    let j = |target: u32| -> u32 { (0x02 << 26) | ((target >> 2) & 0x03FF_FFFF) };
    let sll = |rd: u32, rt: u32, sa: u32| -> u32 { (rt << 16) | (rd << 11) | (sa << 6) };
    let andi = |rt: u32, rs: u32, imm: u16| -> u32 {
        (0x0C << 26) | (rs << 21) | (rt << 16) | u32::from(imm)
    };
    // COP1 FPU helpers: mtc1, cvt.s.w, add.s, swc1, lwc1
    let mtc1 = |rt: u32, fs: u32| -> u32 { (0x11 << 26) | (0x04 << 21) | (rt << 16) | (fs << 11) };
    let cvt_s_w =
        |fd: u32, fs: u32| -> u32 { (0x11 << 26) | (0x14 << 21) | (fs << 11) | (fd << 6) | 0x20 };
    let add_s = |fd: u32, fs: u32, ft: u32| -> u32 {
        (0x11 << 26) | (0x10 << 21) | (ft << 16) | (fs << 11) | (fd << 6)
    };
    let lwc1 = |ft: u32, imm: i16, rs: u32| -> u32 {
        (0x31 << 26) | (rs << 21) | (ft << 16) | u32::from(imm as u16)
    };
    let swc1 = |ft: u32, imm: i16, rs: u32| -> u32 {
        (0x39 << 26) | (rs << 21) | (ft << 16) | u32::from(imm as u16)
    };
    // VFPU helpers: lv.q, sv.q, vadd.q
    let lvq = |vt: u32, imm: i16, rs: u32| -> u32 {
        (0x36 << 26)
            | (rs << 21)
            | ((vt & 0x1F) << 16)
            | (u32::from(imm as u16) & 0xFFFC)
            | ((vt >> 5) & 1)
    };
    let svq = |vt: u32, imm: i16, rs: u32| -> u32 {
        (0x3E << 26)
            | (rs << 21)
            | ((vt & 0x1F) << 16)
            | (u32::from(imm as u16) & 0xFFFC)
            | ((vt >> 5) & 1)
    };
    let vadd_q = |vd: u32, vs: u32, vt: u32| -> u32 {
        (0x18 << 26) | ((vt & 0x7F) << 16) | (1 << 15) | ((vs & 0x7F) << 8) | (1 << 7) | (vd & 0x7F)
    };

    let emit_li = |c: &mut Vec<u32>, rt: u32, val: u32| {
        c.push(lui(rt, (val >> 16) as u16));
        c.push(ori(rt, rt, (val & 0xFFFF) as u16));
    };
    let emit_call = |c: &mut Vec<u32>, target: u32| {
        c.push(jal(target));
        c.push(0); // nop delay slot
    };

    // Reserve worker thread entry at `TEXT_VADDR + 0x0600`!
    const WORKER_PC: u32 = TEXT_VADDR + 0x0600;

    // ---- Main Startup (`TEXT_VADDR`) ----
    // $s0 = TELEMETRY_ADDR
    emit_li(&mut code, 16, TELEMETRY_ADDR);

    // 1. sceDisplaySetMode(0, 480, 272)
    code.push(addiu(4, 0, 0));
    code.push(addiu(5, 0, 480));
    code.push(addiu(6, 0, 272));
    emit_call(&mut code, stub_of(SyscallId::DisplaySetMode));

    // 2. sceDisplaySetFrameBuf(0x0400_0000, 512, 3, 1)
    emit_li(&mut code, 4, 0x0400_0000);
    code.push(addiu(5, 0, 512));
    code.push(addiu(6, 0, 3));
    code.push(addiu(7, 0, 1));
    emit_call(&mut code, stub_of(SyscallId::DisplaySetFrameBuf));

    // 3. sceCtrlSetSamplingMode(1 = Analog)
    code.push(addiu(4, 0, 1));
    emit_call(&mut code, stub_of(SyscallId::CtrlSetSamplingMode));

    // 4. sceKernelAllocPartitionMemory(2, "smoke_heap", 0, 4096, 0) + GetBlockHeadAddr
    code.push(addiu(4, 0, 2));
    emit_li(&mut code, 5, heap_name_addr);
    code.push(addiu(6, 0, 0));
    code.push(addiu(7, 0, 4096));
    code.push(addiu(8, 0, 0));
    emit_call(&mut code, stub_of(SyscallId::KernelAllocPartitionMemory));
    code.push(addu(4, 2, 0));
    emit_call(&mut code, stub_of(SyscallId::KernelGetBlockHeadAddr));
    code.push(sw(2, 8, 16)); // telemetry[8] = heap_addr

    // 5. ms0:/smoke.bin write & read-back verification
    emit_li(&mut code, 4, file_path_addr);
    code.push(addiu(5, 0, 0x0602)); // WRONLY | CREAT | TRUNC
    code.push(addiu(6, 0, 0x1FF));
    emit_call(&mut code, stub_of(SyscallId::IoOpen));
    code.push(addu(17, 2, 0)); // $s1 = fd
    code.push(addu(4, 17, 0));
    emit_li(&mut code, 5, IO_WRITE_BUF);
    code.push(addiu(6, 0, 16));
    emit_call(&mut code, stub_of(SyscallId::IoWrite));
    code.push(addu(4, 17, 0));
    emit_call(&mut code, stub_of(SyscallId::IoClose));

    emit_li(&mut code, 4, file_path_addr);
    code.push(addiu(5, 0, 1)); // RDONLY
    code.push(addiu(6, 0, 0));
    emit_call(&mut code, stub_of(SyscallId::IoOpen));
    code.push(addu(17, 2, 0));
    code.push(addu(4, 17, 0));
    emit_li(&mut code, 5, IO_READ_BUF);
    code.push(addiu(6, 0, 16));
    emit_call(&mut code, stub_of(SyscallId::IoRead));
    code.push(addu(4, 17, 0));
    emit_call(&mut code, stub_of(SyscallId::IoClose));
    emit_li(&mut code, 9, IO_READ_BUF);
    code.push(lw(10, 0, 9));
    code.push(sw(10, 12, 16)); // telemetry[12] = "WMLT" (0x544C4D57)

    // 6. Loopback Network init check
    emit_li(&mut code, 4, 0x20000);
    code.push(addiu(5, 0, 32));
    code.push(addiu(6, 0, 0));
    code.push(addiu(7, 0, 32));
    code.push(addiu(8, 0, 0));
    emit_call(&mut code, stub_of(SyscallId::NetInit));
    emit_call(&mut code, stub_of(SyscallId::NetAdhocInit));
    emit_call(&mut code, stub_of(SyscallId::WlanGetSwitchState));
    code.push(sw(2, 16, 16)); // telemetry[16] = wlan switch (1)

    // 7. Create Semaphore + Worker Thread, start worker, wait on semaphore
    emit_li(&mut code, 4, sema_name_addr);
    code.push(addiu(5, 0, 0));
    code.push(addiu(6, 0, 0));
    code.push(addiu(7, 0, 1));
    emit_call(&mut code, stub_of(SyscallId::KernelCreateSema));
    code.push(addu(18, 2, 0)); // $s2 = sema_uid

    emit_li(&mut code, 4, worker_name_addr);
    emit_li(&mut code, 5, WORKER_PC);
    code.push(addiu(6, 0, 24)); // higher priority than main (32)
    code.push(addiu(7, 0, 0x4000));
    code.push(addiu(8, 0, 0));
    code.push(addiu(9, 0, 0));
    emit_call(&mut code, stub_of(SyscallId::KernelCreateThread));
    code.push(addu(4, 2, 0));
    code.push(addiu(5, 0, 4));
    // Store sema_uid at DATA_VADDR+0x0D40 to pass to worker thread
    code.push(sw(18, 0x40, 16));
    code.push(addiu(6, 16, 0x40));
    emit_call(&mut code, stub_of(SyscallId::KernelStartThread));
    code.push(addu(4, 18, 0));
    code.push(addiu(5, 0, 1));
    code.push(addiu(6, 0, 0));
    emit_call(&mut code, stub_of(SyscallId::KernelWaitSema));

    // 8. Reserve Audio Channel (256 stereo frames) & Init SasCore voice 0
    code.push(addiu(4, 0, -1));
    code.push(addiu(5, 0, 256));
    code.push(addiu(6, 0, 0)); // Stereo
    emit_call(&mut code, stub_of(SyscallId::AudioChReserve));
    code.push(addu(19, 2, 0)); // $s3 = audio_ch
    code.push(sw(19, 20, 16)); // telemetry[20] = audio_ch

    emit_li(&mut code, 4, SAS_CORE_BUF);
    code.push(addiu(5, 0, 256)); // grain = 256
    code.push(addiu(6, 0, 32));
    code.push(addiu(7, 0, 0)); // Stereo
    emit_li(&mut code, 8, 44_100);
    emit_call(&mut code, stub_of(SyscallId::SasInit));

    emit_li(&mut code, 4, SAS_CORE_BUF);
    code.push(addiu(5, 0, 0)); // voice 0
    emit_li(&mut code, 6, SAS_PCM_SRC);
    code.push(addiu(7, 0, 128)); // 128 samples
    code.push(addiu(8, 0, 1)); // loop = true
    emit_call(&mut code, stub_of(SyscallId::SasSetVoicePCM));

    emit_li(&mut code, 4, SAS_CORE_BUF);
    code.push(addiu(5, 0, 0));
    emit_call(&mut code, stub_of(SyscallId::SasSetKeyOn));

    // $s4 = frame counter (0)
    code.push(addiu(20, 0, 0));

    // ---- Main Per-Frame Loop ----
    let loop_pc = TEXT_VADDR + (code.len() as u32) * 4;

    // A. Increment frame counter -> telemetry[0]
    code.push(addiu(20, 20, 1));
    code.push(sw(20, 0, 16));

    // B. sceCtrlReadBufferPositive(CTRL_BUF, 1)
    emit_li(&mut code, 4, CTRL_BUF);
    code.push(addiu(5, 0, 1));
    emit_call(&mut code, stub_of(SyscallId::CtrlReadBufferPositive));

    // Read buttons -> telemetry[24], lx/ly -> telemetry[28]
    emit_li(&mut code, 9, CTRL_BUF);
    code.push(lw(10, 4, 9)); // buttons
    code.push(sw(10, 24, 16));
    code.push(lbu(11, 8, 9)); // lx (0..255)
    code.push(lbu(12, 9, 9)); // ly (0..255)
    code.push(sll(13, 12, 8));
    code.push(addu(13, 13, 11));
    code.push(sw(13, 28, 16));

    // C. Real VFPU vector math: C020.q = C000.q + C010.q -> store to VFPU_VEC_OUT
    emit_li(&mut code, 9, VFPU_VEC_A);
    code.push(lvq(0, 0, 9)); // C000 = VFPU_VEC_A
    code.push(lvq(1, (VFPU_VEC_B - VFPU_VEC_A) as i16, 9)); // C010 = VFPU_VEC_B
    code.push(vadd_q(2, 0, 1)); // C020 = C000 + C010
    code.push(svq(2, (VFPU_VEC_OUT - VFPU_VEC_A) as i16, 9)); // VFPU_VEC_OUT = C020

    // D. Modulate triangle apex X & Y via FPU from frame counter + analog stick (lx-128, ly-128)
    // apex_x = 240.0 + ((frame & 63) - 32) + (lx - 128)
    code.push(andi(14, 20, 63));
    code.push(addiu(14, 14, -32));
    code.push(addiu(11, 11, -128));
    code.push(addu(14, 14, 11));
    code.push(mtc1(14, 2)); // $f2 = int offset_x
    code.push(cvt_s_w(2, 2)); // $f2 = float(offset_x)
    emit_li(&mut code, 9, VFPU_VEC_A);
    code.push(lwc1(4, 0, 9)); // $f4 = 240.0
    code.push(add_s(6, 4, 2)); // $f6 = 240.0 + offset_x
    emit_li(&mut code, 15, GE_VERTS);
    code.push(swc1(6, 4, 15)); // vertex[0].x = $f6

    // apex_y = 56.0 + ((ly - 128) >> 1)
    code.push(addiu(12, 12, -128));
    code.push(mtc1(12, 3));
    code.push(cvt_s_w(3, 3));
    code.push(lwc1(5, 4, 9)); // $f5 = 56.0
    code.push(add_s(7, 5, 3));
    code.push(swc1(7, 8, 15)); // vertex[0].y = $f7

    // E. Submit GE display list -> sceGeListEnQueue(GE_LIST, 0, -1, 0) + sceGeDrawSync(0)
    emit_li(&mut code, 4, GE_LIST);
    code.push(addiu(5, 0, 0));
    code.push(addiu(6, 0, -1));
    code.push(addiu(7, 0, 0));
    emit_call(&mut code, stub_of(SyscallId::GeListEnQueue));
    code.push(addiu(4, 0, 0));
    emit_call(&mut code, stub_of(SyscallId::GeDrawSync));

    // F. Synthesize 256-sample grain via SasCore -> output to sceAudioOutputPanned (2x per frame -> 512..768 samples)
    emit_li(&mut code, 4, SAS_CORE_BUF);
    emit_li(&mut code, 5, AUDIO_PCM);
    emit_call(&mut code, stub_of(SyscallId::SasCore));

    code.push(addu(4, 19, 0));
    emit_li(&mut code, 5, 0x8000);
    emit_li(&mut code, 6, 0x8000);
    emit_li(&mut code, 7, AUDIO_PCM);
    emit_call(&mut code, stub_of(SyscallId::AudioOutputPanned));

    emit_li(&mut code, 4, SAS_CORE_BUF);
    emit_li(&mut code, 5, AUDIO_PCM);
    emit_call(&mut code, stub_of(SyscallId::SasCore));

    code.push(addu(4, 19, 0));
    emit_li(&mut code, 5, 0x8000);
    emit_li(&mut code, 6, 0x8000);
    emit_li(&mut code, 7, AUDIO_PCM);
    emit_call(&mut code, stub_of(SyscallId::AudioOutputPanned));

    emit_li(&mut code, 4, SAS_CORE_BUF);
    emit_li(&mut code, 5, AUDIO_PCM);
    emit_call(&mut code, stub_of(SyscallId::SasCore));

    code.push(addu(4, 19, 0));
    emit_li(&mut code, 5, 0x8000);
    emit_li(&mut code, 6, 0x8000);
    emit_li(&mut code, 7, AUDIO_PCM);
    emit_call(&mut code, stub_of(SyscallId::AudioOutputPanned));

    // G. Wait for next VBlank!
    emit_call(&mut code, stub_of(SyscallId::DisplayWaitVblankStart));

    // Loop back forever
    code.push(j(loop_pc));
    code.push(0);

    // ---- Worker Thread Entry (`WORKER_PC = TEXT_VADDR + 0x0600`) ----
    let mut worker: Vec<u32> = Vec::new();
    // $a1 = argp -> lw $s0, 0($a1) = sema_uid
    worker.push(lw(16, 0, 5));
    // Delay briefly (100 us) to exercise ThreadMan delay wakeup
    worker.push(addiu(4, 0, 100));
    emit_call(&mut worker, stub_of(SyscallId::KernelDelayThread));
    // Mark telemetry[4] = 0xCAFE_BEEF
    emit_li(&mut worker, 9, TELEMETRY_ADDR);
    emit_li(&mut worker, 10, 0xCAFE_BEEF);
    worker.push(sw(10, 4, 9));
    // Signal semaphore & exit
    worker.push(addu(4, 16, 0));
    worker.push(addiu(5, 0, 1));
    emit_call(&mut worker, stub_of(SyscallId::KernelSignalSema));
    worker.push(addiu(4, 0, 0));
    emit_call(&mut worker, stub_of(SyscallId::KernelExitThread));

    // Assemble `.text` (`0x1000` bytes)
    let mut text = vec![0u8; 0x1000];
    assert!(code.len() * 4 <= 0x0600, "main smoke code overflow");
    for (i, &w) in code.iter().enumerate() {
        text[i * 4..i * 4 + 4].copy_from_slice(&w.to_le_bytes());
    }
    assert!(worker.len() * 4 <= 0x0200, "worker smoke code overflow");
    for (i, &w) in worker.iter().enumerate() {
        let off = 0x0600 + i * 4;
        text[off..off + 4].copy_from_slice(&w.to_le_bytes());
    }

    // Assemble minimal clean ELF32 (52B ELF header + 32B PT_LOAD covering 0x3000 bytes at 0x0890_0000)
    // With p_paddr pointing to `.rodata.sceModuleInfo` (`RODATA_VADDR`)!
    let mut elf = vec![0u8; 0x100 + 0x3000];
    elf[0..4].copy_from_slice(&ELF_MAGIC);
    elf[4] = 1; // ELFCLASS32
    elf[5] = 1; // ELFDATA2LSB
    elf[6] = 1; // EV_CURRENT
    elf[16..18].copy_from_slice(&ET_EXEC.to_le_bytes());
    elf[18..20].copy_from_slice(&8u16.to_le_bytes()); // EM_MIPS
    elf[20..24].copy_from_slice(&1u32.to_le_bytes());
    elf[24..28].copy_from_slice(&TEXT_VADDR.to_le_bytes()); // e_entry
    elf[28..32].copy_from_slice(&52u32.to_le_bytes()); // e_phoff
    elf[40..42].copy_from_slice(&52u16.to_le_bytes()); // e_ehsize
    elf[42..44].copy_from_slice(&32u16.to_le_bytes()); // e_phentsize
    elf[44..46].copy_from_slice(&1u16.to_le_bytes()); // e_phnum

    // Program header 0: PT_LOAD (`0x3000` bytes from file offset `0x100` to `0x0890_0000`)
    let ph = 52usize;
    elf[ph..ph + 4].copy_from_slice(&PT_LOAD.to_le_bytes());
    elf[ph + 4..ph + 8].copy_from_slice(&0x100u32.to_le_bytes()); // p_offset
    elf[ph + 8..ph + 12].copy_from_slice(&BASE.to_le_bytes()); // p_vaddr
    elf[ph + 12..ph + 16].copy_from_slice(&RODATA_VADDR.to_le_bytes()); // p_paddr -> SceModuleInfo
    elf[ph + 16..ph + 20].copy_from_slice(&0x3000u32.to_le_bytes()); // p_filesz
    elf[ph + 20..ph + 24].copy_from_slice(&0x3000u32.to_le_bytes()); // p_memsz
    elf[ph + 24..ph + 28].copy_from_slice(&7u32.to_le_bytes()); // PF_R | PF_W | PF_X
    elf[ph + 28..ph + 32].copy_from_slice(&0x1000u32.to_le_bytes()); // p_align

    elf[0x100..0x1100].copy_from_slice(&text);
    elf[0x1100..0x2100].copy_from_slice(&rodata);
    elf[0x2100..0x3100].copy_from_slice(&data);
    elf
}
