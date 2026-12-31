// SPDX-License-Identifier: MIT
//! Clean-room Sega Saturn Media Detector & Loader:
//! - Boots `.cue/.bin`, `.chd` (v4/v5), and `.iso` optical discs via `wasmulator-cdrom-drive`:
//!   parses the Sega Saturn `IP.BIN` header (`"SEGA SEGASATURN"`, area symbols `J/U/E`,
//!   first-read load address, IP size, title, and cartridge hint) and loads the initial boot
//!   binary from ISO9660 or IP.BIN into `1 MiB` Work RAM High (`0x0600_4000` default).
//! - Boots standalone Big-Endian 32-bit SH-2 `.elf` (`ELFCLASS32`, `ELFDATA2MSB`, `EM_SH = 42`,
//!   matching `libyaul` and Jo Engine Saturn homebrew ELFs!) and flat `.bin` homebrew binaries
//!   directly into WRAM-H (`0x0600_4000`) / WRAM-L (`0x0020_0000`).

use wasmulator_cdrom_drive::{
    is_chd_storage, strip_iso_version, CdImage, DirectoryRecord, Iso9660Fs, OpenedDisc,
    ISO9660_STANDARD_ID, USER_DATA_SIZE,
};
use wasmulator_core_api::{BlockStorage, CoreError};
use wasmulator_runtime::sha256;

use crate::profile::{SaturnCartSlot, SaturnRegion, SATURN_WRAM_H_BYTES, SATURN_WRAM_L_BYTES};

/// ELF32 magic bytes (`\x7FELF`).
pub const ELF_MAGIC: [u8; 4] = *b"\x7FELF";
/// ELF `e_machine` constant for Hitachi/Renesas SuperH (`EM_SH = 42`).
pub const ELF_MACHINE_SH: u16 = 42;
const PT_LOAD: u32 = 1;

/// Default Sega Saturn Work RAM High address for `IP.BIN` (`0x0600_2000`) and boot binary (`0x0600_4000`).
pub const SATURN_IP_LOAD_ADDR: u32 = 0x0600_2000;
pub const SATURN_BOOT_ENTRY_PC: u32 = 0x0600_4000;
pub const SATURN_BOOT_WRAM_OFFSET: usize = 0x0000_4000;

/// Detected Saturn boot media class.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub enum LoadedMediaKind {
    #[default]
    BuiltInSmoke,
    Elf,
    FlatBin,
    Disc,
}

/// Auto-detected media wrapper returned by [`open_auto_media`].
pub enum AutoDetectedMedia {
    Disc(Box<dyn CdImage>),
    Elf { bytes: Vec<u8>, fingerprint: [u8; 32] },
    FlatBin { bytes: Vec<u8>, fingerprint: [u8; 32] },
}

/// Parsed clean-room metadata from Sega Saturn `IP.BIN` (LBA 0, first 256 bytes).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct SaturnIpBinInfo {
    pub hardware_id: String,
    pub product_number: String,
    pub area_symbols: String,
    pub title: String,
    pub ip_size: u32,
    pub first_read_addr: u32,
    pub detected_region: Option<SaturnRegion>,
    pub cart_hint: Option<SaturnCartSlot>,
}

impl SaturnIpBinInfo {
    /// Parses Sega Saturn `IP.BIN` header bytes (`>= 256` bytes).
    pub fn parse(raw: &[u8]) -> Option<Self> {
        if raw.len() < 256 {
            return None;
        }
        let hw = ascii_trim(&raw[0x00..0x10]);
        if !hw.starts_with("SEGA SEGASATURN") {
            return None;
        }
        let product_number = ascii_trim(&raw[0x20..0x2A]);
        let area_symbols = ascii_trim(&raw[0x40..0x50]);
        let title = ascii_trim(&raw[0x60..0xD0]);
        let ip_size = u32::from_be_bytes([raw[0xE0], raw[0xE1], raw[0xE2], raw[0xE3]]);
        let raw_first = u32::from_be_bytes([raw[0xF0], raw[0xF1], raw[0xF2], raw[0xF3]]);
        let first_read_addr = if (0x0600_0000..=0x060F_FFFC).contains(&raw_first)
            || (0x0020_0000..=0x002F_FFFC).contains(&raw_first)
        {
            raw_first
        } else {
            SATURN_BOOT_ENTRY_PC
        };

        let detected_region = if area_symbols.contains('E')
            && !area_symbols.contains('U')
            && !area_symbols.contains('J')
        {
            Some(SaturnRegion::Pal)
        } else if area_symbols.contains('J') && !area_symbols.contains('U') {
            Some(SaturnRegion::NtscJ)
        } else if area_symbols.contains('U') {
            Some(SaturnRegion::NtscU)
        } else {
            None
        };

        let cart_hint = if title.to_ascii_uppercase().contains("4MB") {
            Some(SaturnCartSlot::Ram4M)
        } else if title.to_ascii_uppercase().contains("1MB") {
            Some(SaturnCartSlot::Ram1M)
        } else {
            None
        };

        Some(Self {
            hardware_id: hw,
            product_number,
            area_symbols,
            title,
            ip_size,
            first_read_addr,
            detected_region,
            cart_hint,
        })
    }
}

/// Result of loading a Saturn disc, `.elf`, or `.bin` into WRAM-H / WRAM-L.
#[derive(Clone, Debug)]
pub struct BootLoadResult {
    pub kind: LoadedMediaKind,
    pub entry_pc: u32,
    pub detected_region: Option<SaturnRegion>,
    pub cart_hint: Option<SaturnCartSlot>,
    pub fingerprint: [u8; 32],
    pub ip_bin: Option<SaturnIpBinInfo>,
}

/// Returns `true` if `bytes` begins with a valid Big-Endian 32-bit SuperH (SH-2) ELF header
/// (`ELFCLASS32`, `ELFDATA2MSB`, `EM_SH = 42` — standard for `libyaul` / Jo Engine Saturn ELFs).
#[inline]
pub fn is_sh2_elf(bytes: &[u8]) -> bool {
    if bytes.len() < 52 || bytes[0..4] != ELF_MAGIC {
        return false;
    }
    let ei_class = bytes[4]; // 1 = ELFCLASS32
    let ei_data = bytes[5]; // 2 = ELFDATA2MSB (Big-Endian SH-2!)
    let e_machine = u16::from_be_bytes([bytes[18], bytes[19]]);
    ei_class == 1 && ei_data == 2 && e_machine == ELF_MACHINE_SH
}

/// Loads a Big-Endian 32-bit SH-2 ELF executable into Saturn `1 MiB` WRAM-H (`0x0600_0000`)
/// and `1 MiB` WRAM-L (`0x0020_0000`) and returns its entry point `PC`.
pub fn load_elf_sh2(
    elf: &[u8],
    wram_h: &mut [u8],
    wram_l: &mut [u8],
) -> Result<u32, CoreError> {
    if !is_sh2_elf(elf) {
        return Err(CoreError::InvalidMedia(String::from(
            "expected big-endian 32-bit SuperH (SH-2) ELF executable",
        )));
    }
    let e_entry = u32::from_be_bytes([elf[24], elf[25], elf[26], elf[27]]);
    let e_phoff = u32::from_be_bytes([elf[28], elf[29], elf[30], elf[31]]) as usize;
    let e_phentsize = u16::from_be_bytes([elf[42], elf[43]]) as usize;
    let e_phnum = u16::from_be_bytes([elf[44], elf[45]]) as usize;

    if e_phnum == 0 || e_phentsize < 32 {
        return Err(CoreError::InvalidMedia(String::from(
            "SH-2 ELF has no valid program headers",
        )));
    }

    let mut loaded_any = false;
    for i in 0..e_phnum {
        let off = e_phoff.saturating_add(i.saturating_mul(e_phentsize));
        if off + 32 > elf.len() {
            return Err(CoreError::InvalidMedia(String::from(
                "truncated SH-2 ELF program header table",
            )));
        }
        let p_type = u32::from_be_bytes([elf[off], elf[off + 1], elf[off + 2], elf[off + 3]]);
        if p_type != PT_LOAD {
            continue;
        }
        let p_offset =
            u32::from_be_bytes([elf[off + 4], elf[off + 5], elf[off + 6], elf[off + 7]]) as usize;
        let p_vaddr =
            u32::from_be_bytes([elf[off + 8], elf[off + 9], elf[off + 10], elf[off + 11]]);
        let p_paddr =
            u32::from_be_bytes([elf[off + 12], elf[off + 13], elf[off + 14], elf[off + 15]]);
        let p_filesz =
            u32::from_be_bytes([elf[off + 16], elf[off + 17], elf[off + 18], elf[off + 19]])
                as usize;
        let p_memsz =
            u32::from_be_bytes([elf[off + 20], elf[off + 21], elf[off + 22], elf[off + 23]])
                as usize;

        if p_offset.saturating_add(p_filesz) > elf.len() || p_memsz > SATURN_WRAM_H_BYTES {
            return Err(CoreError::InvalidMedia(String::from(
                "SH-2 ELF PT_LOAD segment exceeds file or 1 MiB RAM bounds",
            )));
        }
        let addr = (if p_paddr != 0 { p_paddr } else { p_vaddr }) & 0x1FFF_FFFF;
        let (target_ram, base_off) = if (0x0020_0000..=0x003F_FFFF).contains(&addr) {
            (&mut *wram_l, (addr & (SATURN_WRAM_L_BYTES as u32 - 1)) as usize)
        } else {
            (&mut *wram_h, (addr & (SATURN_WRAM_H_BYTES as u32 - 1)) as usize)
        };
        let mask = target_ram.len().saturating_sub(1);
        for j in 0..p_filesz {
            target_ram[base_off.wrapping_add(j) & mask] = elf[p_offset + j];
        }
        for j in p_filesz..p_memsz {
            target_ram[base_off.wrapping_add(j) & mask] = 0;
        }
        loaded_any = true;
    }

    if !loaded_any {
        return Err(CoreError::InvalidMedia(String::from(
            "SH-2 ELF contains zero PT_LOAD segments",
        )));
    }
    Ok(if e_entry == 0 {
        SATURN_BOOT_ENTRY_PC
    } else {
        e_entry
    })
}

/// Loads a flat SH-2 homebrew binary into `1 MiB` Work RAM High at `0x0600_4000`.
pub fn load_flat_bin(bin: &[u8], wram_h: &mut [u8]) -> Result<u32, CoreError> {
    if bin.is_empty() {
        return Err(CoreError::InvalidMedia(String::from(
            "empty Sega Saturn SH-2 binary",
        )));
    }
    let max_len = SATURN_WRAM_H_BYTES.saturating_sub(SATURN_BOOT_WRAM_OFFSET);
    if bin.len() > max_len {
        return Err(CoreError::InvalidMedia(format!(
            "SH-2 binary ({} B) exceeds Saturn WRAM-H capacity ({max_len} B)",
            bin.len()
        )));
    }
    wram_h[SATURN_BOOT_WRAM_OFFSET..SATURN_BOOT_WRAM_OFFSET + bin.len()].copy_from_slice(bin);
    Ok(SATURN_BOOT_ENTRY_PC)
}

/// Returns `true` if `bytes` looks like an ASCII `.cue` sheet (`FILE ` + `TRACK ` directives)
/// so raw `.cue` text is rejected cleanly instead of being misexecuted as an SH-2 FlatBin.
pub fn looks_like_cue_sheet(bytes: &[u8]) -> bool {
    let trimmed = bytes.strip_prefix(&[0xEF, 0xBB, 0xBF]).unwrap_or(bytes);
    let Ok(text) = core::str::from_utf8(trimmed) else {
        return false;
    };
    let mut has_file = false;
    let mut has_track = false;
    for line in text.lines() {
        let t = line.trim_start().as_bytes();
        if t.len() >= 5
            && t[..4].eq_ignore_ascii_case(b"FILE")
            && (t[4] == b' ' || t[4] == b'\t')
        {
            has_file = true;
        } else if t.len() >= 6
            && t[..5].eq_ignore_ascii_case(b"TRACK")
            && (t[5] == b' ' || t[5] == b'\t')
        {
            has_track = true;
        }
        if has_file && has_track {
            return true;
        }
    }
    false
}

/// Auto-detects optical disc (`.chd` / `.iso` / `.bin` track), SH-2 `.elf`, or flat `.bin`.
pub fn open_auto_media(mut storage: Box<dyn BlockStorage>) -> Result<AutoDetectedMedia, CoreError> {
    let total_len = storage.len();
    if total_len == 0 {
        return Err(CoreError::InvalidMedia(String::from(
            "empty Sega Saturn media image",
        )));
    }

    if is_chd_storage(storage.as_mut()) {
        let disc = OpenedDisc::open_auto(storage)
            .map_err(|e| CoreError::InvalidMedia(format!("failed to open Saturn CHD: {e}")))?;
        return Ok(AutoDetectedMedia::Disc(Box::new(disc)));
    }

    // Peek header bytes to distinguish ELF32-MSB, raw .cue text, Saturn disc image, or SH-2 BIN.
    let peek_len = total_len.min(64 * 1024) as usize;
    let mut head = vec![0u8; peek_len];
    let _ = storage.read_at(0, &mut head)?;

    if is_sh2_elf(&head) {
        let bytes = storage.read_all()?;
        let fp = sha256(&bytes);
        return Ok(AutoDetectedMedia::Elf {
            bytes,
            fingerprint: fp,
        });
    }

    if looks_like_cue_sheet(&head) {
        return Err(CoreError::InvalidMedia(String::from(
            "raw Sega Saturn .cue sheet cannot be mounted without its companion track files (.bin/.iso/.wav); mount the .cue together with all referenced tracks via mount_cue_track + load_cue_manifest",
        )));
    }

    // Check for raw 2352-byte CD sync pattern, IP.BIN at LBA 0, or ISO9660 PVD at LBA 16.
    let has_cd_sync = head.len() >= 12
        && head[0..12] == [0x00, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0x00];
    let has_ip_2048 = head.len() >= 16 && &head[0..15] == b"SEGA SEGASATURN";
    let has_ip_2352 = head.len() >= 32 && &head[16..31] == b"SEGA SEGASATURN";
    let has_iso_pvd =
        head.len() >= 16 * 2048 + 6 && &head[16 * 2048 + 1..16 * 2048 + 6] == ISO9660_STANDARD_ID;
    let is_large_disc = total_len > SATURN_WRAM_H_BYTES as u64;

    if has_cd_sync || has_ip_2048 || has_ip_2352 || has_iso_pvd || is_large_disc {
        let disc = OpenedDisc::open_auto(storage)
            .map_err(|e| CoreError::InvalidMedia(format!("failed to open Saturn disc: {e}")))?;
        return Ok(AutoDetectedMedia::Disc(Box::new(disc)));
    }

    let bytes = storage.read_all()?;
    let fp = sha256(&bytes);
    Ok(AutoDetectedMedia::FlatBin {
        bytes,
        fingerprint: fp,
    })
}

/// Loads `IP.BIN` (LBA 0..16) and the first ISO9660 boot binary (`0.BIN` / first non-directory
/// file) from a Sega Saturn CD-ROM into `wram_h` / `wram_l` for Clean-Room HLE BIOS boot.
pub fn load_disc_boot_binary(
    disc: &mut dyn CdImage,
    wram_h: &mut [u8],
    wram_l: &mut [u8],
) -> Result<BootLoadResult, CoreError> {
    let fp = disc.disc_fingerprint();
    let mut sector0 = [0u8; USER_DATA_SIZE];
    disc.read_sector_data(0, &mut sector0)
        .map_err(|e| CoreError::InvalidMedia(format!("failed to read Saturn LBA 0: {e}")))?;

    let ip_bin = SaturnIpBinInfo::parse(&sector0);
    let load_addr = ip_bin
        .as_ref()
        .map(|i| i.first_read_addr)
        .unwrap_or(SATURN_BOOT_ENTRY_PC);
    let detected_region = ip_bin.as_ref().and_then(|i| i.detected_region);
    let cart_hint = ip_bin.as_ref().and_then(|i| i.cart_hint);

    // Copy IP.BIN (up to 16 sectors = 32 KiB) into WRAM-H at 0x0600_2000 for guest inspection.
    for s in 0..16u32 {
        let mut buf = [0u8; USER_DATA_SIZE];
        if disc.read_sector_data(s, &mut buf).is_err() {
            break;
        }
        let dst = 0x2000 + (s as usize) * USER_DATA_SIZE;
        if dst + USER_DATA_SIZE <= wram_h.len() {
            wram_h[dst..dst + USER_DATA_SIZE].copy_from_slice(&buf);
        }
    }

    // Locate boot executable from ISO9660 root directory (Saturn boot rule: first file in root dir).
    if let Some(boot_bytes) = read_first_iso9660_boot_file(disc) {
        if is_sh2_elf(&boot_bytes) {
            let entry = load_elf_sh2(&boot_bytes, wram_h, wram_l)?;
            return Ok(BootLoadResult {
                kind: LoadedMediaKind::Disc,
                entry_pc: entry,
                detected_region,
                cart_hint,
                fingerprint: fp,
                ip_bin,
            });
        }
        let target_off = (load_addr & (SATURN_WRAM_H_BYTES as u32 - 1)) as usize;
        let max_len = SATURN_WRAM_H_BYTES.saturating_sub(target_off);
        let copy_len = boot_bytes.len().min(max_len);
        if (0x0020_0000..=0x002F_FFFF).contains(&load_addr) {
            let lo_off = (load_addr & (SATURN_WRAM_L_BYTES as u32 - 1)) as usize;
            let n = boot_bytes
                .len()
                .min(SATURN_WRAM_L_BYTES.saturating_sub(lo_off));
            wram_l[lo_off..lo_off + n].copy_from_slice(&boot_bytes[..n]);
        } else {
            wram_h[target_off..target_off + copy_len].copy_from_slice(&boot_bytes[..copy_len]);
        }
        return Ok(BootLoadResult {
            kind: LoadedMediaKind::Disc,
            entry_pc: load_addr,
            detected_region,
            cart_hint,
            fingerprint: fp,
            ip_bin,
        });
    }

    // Fallback: if IP.BIN has executable code at offset 0x100 (synthetic raw disc), boot 0x0600_2100.
    Ok(BootLoadResult {
        kind: LoadedMediaKind::Disc,
        entry_pc: SATURN_IP_LOAD_ADDR + 0x100,
        detected_region,
        cart_hint,
        fingerprint: fp,
        ip_bin,
    })
}

/// Reads the first executable file from the disc's ISO9660 root directory (`0.BIN` / first file).
pub fn read_first_iso9660_boot_file(disc: &mut dyn CdImage) -> Option<Vec<u8>> {
    let pvd = Iso9660Fs::read_pvd(disc).ok()?;
    let entries = Iso9660Fs::list_directory(disc, &pvd.root_directory).ok()?;

    let mut chosen: Option<DirectoryRecord> = None;
    for rec in entries {
        if rec.is_file() && rec.size > 0 {
            let clean = strip_iso_version(&rec.name).to_ascii_uppercase();
            if clean == "0.BIN" || clean == "1ST_READ.BIN" || clean.ends_with(".ELF") {
                chosen = Some(rec);
                break;
            }
            if chosen.is_none() {
                chosen = Some(rec);
            }
        }
    }

    let rec = chosen?;
    let total = (rec.size as usize).min(SATURN_WRAM_H_BYTES);
    let mut out = Vec::with_capacity(total);
    let mut buf = [0u8; USER_DATA_SIZE];
    let file_secs = total.div_ceil(USER_DATA_SIZE);
    for s in 0..file_secs {
        if disc
            .read_sector_data(rec.lba.saturating_add(s as u32), &mut buf)
            .is_err()
        {
            break;
        }
        let rem = total.saturating_sub(out.len());
        let take = rem.min(USER_DATA_SIZE);
        out.extend_from_slice(&buf[..take]);
    }
    (!out.is_empty()).then_some(out)
}

fn ascii_trim(bytes: &[u8]) -> String {
    bytes
        .iter()
        .take_while(|&&b| b != 0)
        .map(|&b| if (0x20..=0x7E).contains(&b) { b as char } else { ' ' })
        .collect::<String>()
        .trim()
        .to_string()
}
