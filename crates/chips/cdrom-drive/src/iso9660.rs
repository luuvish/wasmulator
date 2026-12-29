// SPDX-License-Identifier: MIT
//! Clean-room ECMA-119 ISO9660 filesystem reader and PS1 `SYSTEM.CNF` / `PS-X EXE` loader.

use alloc::format;
use alloc::string::{String, ToString};
use alloc::vec;
use alloc::vec::Vec;
use serde::{Deserialize, Serialize};

use crate::error::CdError;
use crate::msf::USER_DATA_SIZE;
use crate::CdImage;

/// LBA of the first ISO9660 Volume Descriptor (Primary Volume Descriptor).
pub const ISO9660_PVD_LBA: u32 = 16;
/// Standard ISO9660 identifier bytes (`b"CD001"`).
pub const ISO9660_STANDARD_ID: &[u8; 5] = b"CD001";
/// PS1 executable magic header (`b"PS-X EXE"`).
pub const PSX_EXE_MAGIC: &[u8; 8] = b"PS-X EXE";
/// Standard PS-X EXE header size in bytes (1 sector).
pub const PSX_EXE_HEADER_SIZE: usize = 2048;

/// Maximum safety limit when loading a single ISO9660 file into memory (`64 MiB`).
const MAX_ISO_FILE_BYTES: u32 = 64 * 1024 * 1024;

/// Parsed ISO9660 Directory Record.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct DirectoryRecord {
    /// Raw file/directory identifier (may contain `;1` version suffix).
    pub name: String,
    /// First Logical Block Address (extent location) of this file or directory.
    pub lba: u32,
    /// Data length in bytes.
    pub size: u32,
    /// ISO9660 file flags (bit 1 = directory, bit 0 = hidden, bit 7 = multi-extent).
    pub flags: u8,
}

impl DirectoryRecord {
    /// Returns `true` if this entry represents a directory.
    #[inline]
    pub const fn is_directory(&self) -> bool {
        (self.flags & 0x02) != 0
    }

    /// Returns `true` if this entry represents a regular file.
    #[inline]
    pub const fn is_file(&self) -> bool {
        !self.is_directory()
    }

    /// Returns the entry name with any trailing `;version` (e.g. `;1`) stripped.
    pub fn name_without_version(&self) -> &str {
        strip_iso_version(&self.name)
    }
}

/// Parsed ISO9660 Primary Volume Descriptor (volume descriptor type `0x01`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PrimaryVolumeDescriptor {
    pub system_id: String,
    pub volume_id: String,
    pub volume_space_size: u32,
    pub logical_block_size: u16,
    pub root_directory: DirectoryRecord,
}

/// Strips a trailing `;version` suffix (e.g. `SYSTEM.CNF;1` -> `SYSTEM.CNF`).
#[inline]
pub fn strip_iso_version(name: &str) -> &str {
    match name.rfind(';') {
        Some(idx) => &name[..idx],
        None => name,
    }
}

fn parse_directory_record(slice: &[u8]) -> Result<(DirectoryRecord, usize), CdError> {
    if slice.is_empty() {
        return Err(CdError::CorruptedData(String::from(
            "empty ISO9660 directory record",
        )));
    }
    let rec_len = slice[0] as usize;
    if rec_len < 34 || rec_len > slice.len() {
        return Err(CdError::CorruptedData(format!(
            "invalid ISO9660 directory record length {rec_len}"
        )));
    }
    let lba = u32::from_le_bytes([slice[2], slice[3], slice[4], slice[5]]);
    let size = u32::from_le_bytes([slice[10], slice[11], slice[12], slice[13]]);
    let flags = slice[25];
    let name_len = slice[32] as usize;
    if 33 + name_len > rec_len {
        return Err(CdError::CorruptedData(String::from(
            "ISO9660 directory record name exceeds record length",
        )));
    }
    let raw_name = &slice[33..33 + name_len];
    let name = if raw_name == [0x00] {
        String::from(".")
    } else if raw_name == [0x01] {
        String::from("..")
    } else {
        // ISO9660 d-characters are ASCII; preserve printable ASCII cleanly.
        raw_name
            .iter()
            .map(|&b| if b.is_ascii() { b as char } else { '_' })
            .collect()
    };

    Ok((
        DirectoryRecord {
            name,
            lba,
            size,
            flags,
        },
        rec_len,
    ))
}

fn trim_iso_ascii(bytes: &[u8]) -> String {
    let s: String = bytes
        .iter()
        .take_while(|&&b| b != 0)
        .map(|&b| if b.is_ascii() { b as char } else { ' ' })
        .collect();
    s.trim().to_string()
}

/// Clean-room ISO9660 filesystem reader operating over any [`CdImage`].
pub struct Iso9660Fs;

impl Iso9660Fs {
    /// Reads and parses the Primary Volume Descriptor starting at LBA 16.
    pub fn read_pvd<I: CdImage + ?Sized>(disc: &mut I) -> Result<PrimaryVolumeDescriptor, CdError> {
        let mut sector = [0u8; USER_DATA_SIZE];
        for step in 0..32u32 {
            let lba = ISO9660_PVD_LBA + step;
            disc.read_sector_data(lba, &mut sector)?;
            if &sector[1..6] != ISO9660_STANDARD_ID {
                return Err(CdError::InvalidFormat(format!(
                    "missing ISO9660 CD001 signature at LBA {lba}"
                )));
            }
            let vd_type = sector[0];
            if vd_type == 0xFF {
                break;
            }
            if vd_type == 0x01 {
                let system_id = trim_iso_ascii(&sector[8..40]);
                let volume_id = trim_iso_ascii(&sector[40..72]);
                let volume_space_size =
                    u32::from_le_bytes([sector[80], sector[81], sector[82], sector[83]]);
                let logical_block_size = u16::from_le_bytes([sector[128], sector[129]]);
                let (root_directory, _) = parse_directory_record(&sector[156..190])?;
                return Ok(PrimaryVolumeDescriptor {
                    system_id,
                    volume_id,
                    volume_space_size,
                    logical_block_size,
                    root_directory,
                });
            }
        }
        Err(CdError::InvalidFormat(String::from(
            "ISO9660 Primary Volume Descriptor not found",
        )))
    }

    /// Lists all non-special entries inside directory `dir` (skipping `.` and `..`).
    pub fn list_directory<I: CdImage + ?Sized>(
        disc: &mut I,
        dir: &DirectoryRecord,
    ) -> Result<Vec<DirectoryRecord>, CdError> {
        if !dir.is_directory() {
            return Err(CdError::InvalidFormat(format!(
                "'{}' is not an ISO9660 directory",
                dir.name
            )));
        }
        let sector_count = dir.size.div_ceil(USER_DATA_SIZE as u32);
        let mut entries = Vec::new();
        let mut sector = [0u8; USER_DATA_SIZE];

        for s in 0..sector_count {
            disc.read_sector_data(dir.lba + s, &mut sector)?;
            let mut pos = 0usize;
            while pos < USER_DATA_SIZE {
                let rec_len = sector[pos] as usize;
                if rec_len == 0 {
                    // Remaining bytes in this sector are zero padding; advance to next sector.
                    break;
                }
                if pos + rec_len > USER_DATA_SIZE {
                    return Err(CdError::CorruptedData(String::from(
                        "ISO9660 directory record crosses sector boundary",
                    )));
                }
                let (record, consumed) = parse_directory_record(&sector[pos..pos + rec_len])?;
                if record.name != "." && record.name != ".." {
                    entries.push(record);
                }
                pos += consumed;
            }
        }
        Ok(entries)
    }

    /// Resolves a path (case-insensitive, `/` or `\`, optional `cdrom:` prefix, optional `;1`
    /// version suffix) to its [`DirectoryRecord`].
    pub fn find_entry<I: CdImage + ?Sized>(
        disc: &mut I,
        path: &str,
    ) -> Result<DirectoryRecord, CdError> {
        let pvd = Self::read_pvd(disc)?;
        let normalized = strip_cdrom_prefix(path.trim());
        let components: Vec<&str> = normalized
            .split(['/', '\\'])
            .filter(|c| !c.is_empty() && *c != ".")
            .collect();

        let mut current = pvd.root_directory;
        if components.is_empty() {
            return Ok(current);
        }

        for (i, comp) in components.iter().enumerate() {
            let want = strip_iso_version(comp);
            let entries = Self::list_directory(disc, &current)?;
            let found = entries
                .into_iter()
                .find(|e| e.name_without_version().eq_ignore_ascii_case(want))
                .ok_or_else(|| CdError::NotFound(path.to_string()))?;
            if i + 1 < components.len() && !found.is_directory() {
                return Err(CdError::NotFound(path.to_string()));
            }
            current = found;
        }

        Ok(current)
    }

    /// Reads the exact byte contents of an ISO9660 file described by `record`.
    pub fn read_record_bytes<I: CdImage + ?Sized>(
        disc: &mut I,
        record: &DirectoryRecord,
    ) -> Result<Vec<u8>, CdError> {
        if record.is_directory() {
            return Err(CdError::InvalidFormat(format!(
                "cannot read directory '{}' as file",
                record.name
            )));
        }
        if record.size > MAX_ISO_FILE_BYTES {
            return Err(CdError::InvalidFormat(format!(
                "ISO9660 file '{}' size {} exceeds safety cap",
                record.name, record.size
            )));
        }
        let total = record.size as usize;
        let mut out = vec![0u8; total];
        let mut sector = [0u8; USER_DATA_SIZE];
        let mut copied = 0usize;
        let mut sec_idx = 0u32;

        while copied < total {
            disc.read_sector_data(record.lba + sec_idx, &mut sector)?;
            let take = (total - copied).min(USER_DATA_SIZE);
            out[copied..copied + take].copy_from_slice(&sector[..take]);
            copied += take;
            sec_idx += 1;
        }
        Ok(out)
    }

    /// Locates and reads a file at `path` directly from any [`CdImage`].
    pub fn read_file<I: CdImage + ?Sized>(disc: &mut I, path: &str) -> Result<Vec<u8>, CdError> {
        let rec = Self::find_entry(disc, path)?;
        Self::read_record_bytes(disc, &rec)
    }
}

/// Strips optional PS1/BIOS device prefix (`cdrom:`, `cdrom0:`, etc.) case-insensitively.
fn strip_cdrom_prefix(path: &str) -> &str {
    let lower_prefix = path.get(..6);
    if let Some(p) = lower_prefix {
        if p.eq_ignore_ascii_case("cdrom:") {
            return &path[6..];
        }
    }
    let lower_prefix7 = path.get(..7);
    if let Some(p) = lower_prefix7 {
        if p.eq_ignore_ascii_case("cdrom0:") {
            return &path[7..];
        }
    }
    path
}

// ============================================================================
// PS1 Boot Metadata: SYSTEM.CNF & PS-X EXE Header
// ============================================================================

/// Parsed PlayStation `SYSTEM.CNF` boot configuration file.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SystemCnf {
    /// Boot executable path (e.g. `cdrom:\MAIN.EXE;1`).
    pub boot: String,
    /// Optional kernel TCB (Task Control Block) count (`TCB = ...`, hex).
    pub tcb: Option<u32>,
    /// Optional kernel event count (`EVENT = ...`, hex).
    pub event: Option<u32>,
    /// Optional initial stack pointer (`STACK = ...`, hex).
    pub stack: Option<u32>,
}

impl SystemCnf {
    /// Parses `SYSTEM.CNF` text (`KEY = VALUE` lines, hex numbers for `TCB`/`EVENT`/`STACK`).
    pub fn parse(text: &str) -> Result<Self, CdError> {
        let mut boot = None;
        let mut tcb = None;
        let mut event = None;
        let mut stack = None;

        for raw_line in text.lines() {
            let line = raw_line.trim().trim_end_matches('\0');
            if line.is_empty() || line.starts_with('#') || line.starts_with(';') {
                continue;
            }
            let Some((k, v)) = line.split_once('=') else {
                continue;
            };
            let key = k.trim().to_ascii_uppercase();
            let val = v.trim();
            match key.as_str() {
                "BOOT" => boot = Some(val.to_string()),
                "TCB" => tcb = parse_hex_u32(val),
                "EVENT" => event = parse_hex_u32(val),
                "STACK" => stack = parse_hex_u32(val),
                _ => {}
            }
        }

        let boot = boot.ok_or_else(|| {
            CdError::InvalidFormat(String::from("SYSTEM.CNF missing required BOOT entry"))
        })?;
        Ok(Self {
            boot,
            tcb,
            event,
            stack,
        })
    }

    /// Reads and parses `SYSTEM.CNF` from the root of `disc`.
    pub fn read_from_disc<I: CdImage + ?Sized>(disc: &mut I) -> Result<Self, CdError> {
        let bytes = Iso9660Fs::read_file(disc, "SYSTEM.CNF")?;
        let text = core::str::from_utf8(&bytes)
            .map_err(|_| CdError::InvalidFormat(String::from("SYSTEM.CNF is not valid UTF-8")))?;
        Self::parse(text)
    }

    /// Returns the boot executable path stripped of any `cdrom:` device prefix.
    #[inline]
    pub fn boot_iso_path(&self) -> &str {
        strip_cdrom_prefix(&self.boot)
    }
}

fn parse_hex_u32(val: &str) -> Option<u32> {
    let trimmed = val
        .trim()
        .strip_prefix("0x")
        .or_else(|| val.trim().strip_prefix("0X"))
        .unwrap_or(val.trim());
    u32::from_str_radix(trimmed, 16).ok()
}

/// Parsed 2048-byte PlayStation `PS-X EXE` executable header.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PsxExeHeader {
    pub initial_pc: u32,
    pub initial_gp: u32,
    pub load_addr: u32,
    pub file_size: u32,
    pub bss_addr: u32,
    pub bss_size: u32,
    pub sp_base: u32,
    pub sp_offset: u32,
    /// Optional ASCII marker string at offset `0x4C` (commonly indicates NTSC/PAL region).
    pub marker: String,
}

impl PsxExeHeader {
    /// Parses a `PS-X EXE` 2048-byte header from `bytes`.
    pub fn parse(bytes: &[u8]) -> Result<Self, CdError> {
        if bytes.len() < PSX_EXE_HEADER_SIZE {
            return Err(CdError::InvalidFormat(format!(
                "PS-X EXE smaller than {PSX_EXE_HEADER_SIZE}-byte header ({} bytes)",
                bytes.len()
            )));
        }
        if &bytes[0..8] != PSX_EXE_MAGIC {
            return Err(CdError::InvalidFormat(String::from(
                "invalid PS-X EXE magic header",
            )));
        }
        let read_u32 = |off: usize| -> u32 {
            u32::from_le_bytes([bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]])
        };
        let marker = trim_iso_ascii(&bytes[0x4C..0x80]);
        Ok(Self {
            initial_pc: read_u32(0x10),
            initial_gp: read_u32(0x14),
            load_addr: read_u32(0x18),
            file_size: read_u32(0x1C),
            bss_addr: read_u32(0x28),
            bss_size: read_u32(0x2C),
            sp_base: read_u32(0x30),
            sp_offset: read_u32(0x34),
            marker,
        })
    }

    /// Computes initial stack pointer (`sp_base + sp_offset`), or `None` if `sp_base == 0`.
    #[inline]
    pub const fn initial_sp(&self) -> Option<u32> {
        if self.sp_base == 0 {
            None
        } else {
            Some(self.sp_base.wrapping_add(self.sp_offset))
        }
    }
}

/// Reads `SYSTEM.CNF` and loads the boot `PS-X EXE` directly from any [`CdImage`].
///
/// Returns `(system_cnf, parsed_header, full_exe_bytes)` where `full_exe_bytes` includes the
/// 2048-byte `PS-X EXE` header followed by executable text/data payload.
pub fn read_boot_executable<I: CdImage + ?Sized>(
    disc: &mut I,
) -> Result<(SystemCnf, PsxExeHeader, Vec<u8>), CdError> {
    let cnf = SystemCnf::read_from_disc(disc)?;
    let exe_bytes = Iso9660Fs::read_file(disc, cnf.boot_iso_path())?;
    let header = PsxExeHeader::parse(&exe_bytes)?;
    Ok((cnf, header, exe_bytes))
}
