// SPDX-License-Identifier: MIT
//! Clean-room Sega Dreamcast Media Detector & Loader:
//! - Boots `.gdi` / `.chd` (including `CHGD` GD-ROM) / `.cdi` / `.iso` optical discs via
//!   `wasmulator-cdrom-drive` (`IP.BIN` + ISO9660 `1ST_READ.BIN` across both LBA 0 and GD-ROM
//!   high-density LBA 45000 sessions!).
//! - Boots standalone unencrypted SH-4 `.elf` (ELF32 little-endian, `e_machine == 42`) and
//!   flat `.bin` homebrew binaries directly into Main RAM (`0x8C01_0000`).
//! - Zero proprietary keys or BIOS dependencies.

use wasmulator_cdrom_drive::{
    is_cdi_storage, is_chd_storage, strip_iso_version, CdImage, DirectoryRecord, OpenedDisc,
    ISO9660_STANDARD_ID, USER_DATA_SIZE,
};
use wasmulator_core_api::{BlockStorage, CoreError};
use wasmulator_runtime::sha256;

use crate::hle_bios::DC_BOOT_ENTRY_PC;
use crate::profile::DC_MAIN_RAM_BYTES;

/// ELF32 magic bytes (`\x7FELF`).
pub const ELF_MAGIC: [u8; 4] = *b"\x7FELF";
/// ELF `e_machine` constant for Hitachi/Renesas SuperH (`EM_SH = 42`).
pub const ELF_MACHINE_SH: u16 = 42;
/// `PT_LOAD` program header type (`1`).
const PT_LOAD: u32 = 1;

/// Physical Main RAM offset where `IP.BIN` (boot sector `0x8000` bytes) is loaded (`0x8C00_8000`).
pub const DC_IP_BIN_RAM_OFFSET: usize = 0x0000_8000;
/// Physical Main RAM offset where flat `1ST_READ.BIN` / `.bin` is loaded (`0x8C01_0000`).
pub const DC_BOOT_BIN_RAM_OFFSET: usize = 0x0001_0000;
/// High-density GD-ROM session start LBA (`45000`).
pub const GDROM_HD_SESSION_LBA: u32 = 45_000;

/// Detected Dreamcast boot media class.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub enum LoadedMediaKind {
    #[default]
    BuiltInSmoke,
    Elf,
    FlatBin,
    Disc,
}

/// Parsed clean-room metadata from Dreamcast `IP.BIN` (first 256 bytes of session boot sector).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct IpBinInfo {
    pub hardware_id: String,
    pub area_symbols: String,
    pub boot_filename: String,
    pub title: String,
    pub detected_pal: bool,
}

impl IpBinInfo {
    /// Parses Dreamcast `IP.BIN` header bytes (`>= 256` bytes).
    pub fn parse(raw: &[u8]) -> Option<Self> {
        if raw.len() < 256 {
            return None;
        }
        let hw = ascii_trim(&raw[0x00..0x10]);
        if !hw.starts_with("SEGA SEGAKATANA") && !hw.starts_with("SEGA DREAMCAST") {
            return None;
        }
        let area = ascii_trim(&raw[0x30..0x38]);
        let boot = ascii_trim(&raw[0x60..0x70]);
        let title = ascii_trim(&raw[0x80..0x100]);
        let detected_pal =
            area.contains('E') && !area.contains('U') && !area.contains('J');
        Some(Self {
            hardware_id: hw,
            area_symbols: area,
            boot_filename: if boot.is_empty() {
                String::from("1ST_READ.BIN")
            } else {
                boot
            },
            title,
            detected_pal,
        })
    }
}

/// Result of loading a disc, `.elf`, or `.bin` into Dreamcast Main RAM.
#[derive(Clone, Debug)]
pub struct BootLoadResult {
    pub kind: LoadedMediaKind,
    pub entry_pc: u32,
    pub detected_pal: bool,
    pub fingerprint: [u8; 32],
    pub ip_bin: Option<IpBinInfo>,
}

/// Returns `true` if `bytes` begins with a valid little-endian 32-bit SuperH ELF header.
#[inline]
pub fn is_sh4_elf(bytes: &[u8]) -> bool {
    if bytes.len() < 52 || bytes[0..4] != ELF_MAGIC {
        return false;
    }
    let ei_class = bytes[4]; // 1 = ELFCLASS32
    let ei_data = bytes[5]; // 1 = ELFDATA2LSB
    let e_machine = u16::from_le_bytes([bytes[18], bytes[19]]);
    ei_class == 1 && ei_data == 1 && e_machine == ELF_MACHINE_SH
}

/// Loads a little-endian 32-bit SH-4 ELF executable into `16 MiB` Main RAM and returns its
/// entry point `PC`.
pub fn load_elf_sh4(elf: &[u8], main_ram: &mut [u8]) -> Result<u32, CoreError> {
    if !is_sh4_elf(elf) {
        return Err(CoreError::InvalidMedia(String::from(
            "expected little-endian 32-bit SuperH (SH-4) ELF executable",
        )));
    }
    let e_entry = u32::from_le_bytes([elf[24], elf[25], elf[26], elf[27]]);
    let e_phoff = u32::from_le_bytes([elf[28], elf[29], elf[30], elf[31]]) as usize;
    let e_phentsize = u16::from_le_bytes([elf[42], elf[43]]) as usize;
    let e_phnum = u16::from_le_bytes([elf[44], elf[45]]) as usize;

    if e_phnum == 0 || e_phentsize < 32 {
        return Err(CoreError::InvalidMedia(String::from(
            "SH-4 ELF has no valid program headers",
        )));
    }

    let ram_mask = main_ram.len().saturating_sub(1);
    let mut loaded_any = false;

    for i in 0..e_phnum {
        let off = e_phoff.saturating_add(i.saturating_mul(e_phentsize));
        if off + 32 > elf.len() {
            return Err(CoreError::InvalidMedia(String::from(
                "truncated SH-4 ELF program header table",
            )));
        }
        let p_type = u32::from_le_bytes([elf[off], elf[off + 1], elf[off + 2], elf[off + 3]]);
        if p_type != PT_LOAD {
            continue;
        }
        let p_offset =
            u32::from_le_bytes([elf[off + 4], elf[off + 5], elf[off + 6], elf[off + 7]]) as usize;
        let p_vaddr =
            u32::from_le_bytes([elf[off + 8], elf[off + 9], elf[off + 10], elf[off + 11]]);
        let p_paddr =
            u32::from_le_bytes([elf[off + 12], elf[off + 13], elf[off + 14], elf[off + 15]]);
        let p_filesz =
            u32::from_le_bytes([elf[off + 16], elf[off + 17], elf[off + 18], elf[off + 19]])
                as usize;
        let p_memsz =
            u32::from_le_bytes([elf[off + 20], elf[off + 21], elf[off + 22], elf[off + 23]])
                as usize;

        if p_offset.saturating_add(p_filesz) > elf.len() || p_memsz > DC_MAIN_RAM_BYTES {
            return Err(CoreError::InvalidMedia(String::from(
                "SH-4 ELF PT_LOAD segment exceeds file or 16 MiB RAM bounds",
            )));
        }
        let target_addr = if (p_paddr & 0x1C00_0000) == 0x0C00_0000 {
            p_paddr
        } else {
            p_vaddr
        };
        let ram_off = (target_addr & 0x00FF_FFFF) as usize;
        for j in 0..p_filesz {
            main_ram[ram_off.wrapping_add(j) & ram_mask] = elf[p_offset + j];
        }
        for j in p_filesz..p_memsz {
            main_ram[ram_off.wrapping_add(j) & ram_mask] = 0;
        }
        loaded_any = true;
    }

    if !loaded_any {
        return Err(CoreError::InvalidMedia(String::from(
            "SH-4 ELF contains zero PT_LOAD segments",
        )));
    }
    Ok(if e_entry == 0 {
        DC_BOOT_ENTRY_PC
    } else {
        e_entry
    })
}

/// Loads an unencrypted flat SH-4 binary (`1ST_READ.BIN` / homebrew `.bin`) into Main RAM
/// at `0x8C01_0000`.
pub fn load_flat_bin(bin: &[u8], main_ram: &mut [u8]) -> Result<u32, CoreError> {
    if bin.is_empty() {
        return Err(CoreError::InvalidMedia(String::from(
            "empty Dreamcast SH-4 binary",
        )));
    }
    let max_len = DC_MAIN_RAM_BYTES.saturating_sub(DC_BOOT_BIN_RAM_OFFSET);
    if bin.len() > max_len {
        return Err(CoreError::InvalidMedia(format!(
            "SH-4 binary ({} B) exceeds Dreamcast 16 MiB Main RAM",
            bin.len()
        )));
    }
    main_ram[DC_BOOT_BIN_RAM_OFFSET..DC_BOOT_BIN_RAM_OFFSET + bin.len()].copy_from_slice(bin);
    Ok(DC_BOOT_ENTRY_PC)
}

/// Reads an ISO9660 file starting from the Primary Volume Descriptor at `session_lba + 16`.
///
/// Works seamlessly for both single-session ISO9660 (`session_lba = 0`) and Dreamcast GD-ROM
/// high-density sessions (`session_lba = 45_000`).
pub fn read_iso9660_file_at_session<I: CdImage + ?Sized>(
    disc: &mut I,
    session_lba: u32,
    filename: &str,
) -> Option<Vec<u8>> {
    let mut sector = [0u8; USER_DATA_SIZE];
    let mut root_rec: Option<DirectoryRecord> = None;

    for step in 0..16u32 {
        let lba = session_lba.saturating_add(16 + step);
        if disc.read_sector_data(lba, &mut sector).is_err() {
            return None;
        }
        if &sector[1..6] != ISO9660_STANDARD_ID {
            return None;
        }
        if sector[0] == 0xFF {
            break;
        }
        if sector[0] == 0x01 {
            let rec_slice = &sector[156..190];
            if rec_slice[0] >= 34 {
                let lba_val = u32::from_le_bytes([
                    rec_slice[2],
                    rec_slice[3],
                    rec_slice[4],
                    rec_slice[5],
                ]);
                let size_val = u32::from_le_bytes([
                    rec_slice[10],
                    rec_slice[11],
                    rec_slice[12],
                    rec_slice[13],
                ]);
                root_rec = Some(DirectoryRecord {
                    name: String::from("/"),
                    lba: lba_val,
                    size: size_val,
                    flags: rec_slice[25],
                });
            }
            break;
        }
    }

    let root = root_rec?;
    let target = strip_iso_version(filename.trim());
    let dir_sectors = root.size.div_ceil(USER_DATA_SIZE as u32).min(64);

    let mut found: Option<(u32, u32)> = None;
    'outer: for s in 0..dir_sectors {
        if disc.read_sector_data(root.lba + s, &mut sector).is_err() {
            break;
        }
        let mut pos = 0usize;
        while pos < USER_DATA_SIZE {
            let rec_len = sector[pos] as usize;
            if rec_len == 0 || rec_len < 34 || pos + rec_len > USER_DATA_SIZE {
                break;
            }
            let name_len = sector[pos + 32] as usize;
            if 33 + name_len <= rec_len {
                let raw_name = &sector[pos + 33..pos + 33 + name_len];
                if raw_name != [0] && raw_name != [1] {
                    let name: String = raw_name
                        .iter()
                        .map(|&b| if b.is_ascii() { b as char } else { '_' })
                        .collect();
                    if strip_iso_version(&name).eq_ignore_ascii_case(target) {
                        let file_lba = u32::from_le_bytes([
                            sector[pos + 2],
                            sector[pos + 3],
                            sector[pos + 4],
                            sector[pos + 5],
                        ]);
                        let file_size = u32::from_le_bytes([
                            sector[pos + 10],
                            sector[pos + 11],
                            sector[pos + 12],
                            sector[pos + 13],
                        ]);
                        found = Some((file_lba, file_size));
                        break 'outer;
                    }
                }
            }
            pos += rec_len;
        }
    }

    let (file_lba, file_size) = found?;
    if file_size == 0 || file_size as usize > DC_MAIN_RAM_BYTES {
        return None;
    }
    let total = file_size as usize;
    let mut out = vec![0u8; total];
    let mut copied = 0usize;
    let mut sec_idx = 0u32;
    while copied < total {
        if disc
            .read_sector_data(file_lba.wrapping_add(sec_idx), &mut sector)
            .is_err()
        {
            return None;
        }
        let take = (total - copied).min(USER_DATA_SIZE);
        out[copied..copied + take].copy_from_slice(&sector[..take]);
        copied += take;
        sec_idx += 1;
    }
    Some(out)
}

/// Clean-room Dreamcast MIL-CD `1ST_READ.BIN` descrambler implementing the public Marcus Comstedt
/// block-shuffle permutation (`2 MiB` down by powers of two to `32 B` slices, trailing `< 32 B`
/// copied verbatim).
pub fn descramble_milcd_binary(scrambled: &[u8]) -> Vec<u8> {
    let size = scrambled.len();
    let mut out = vec![0u8; size];
    let mut seed: u32 = (size & 0xFFFF) as u32;
    let mut next_rand = || -> u32 {
        seed = (seed.wrapping_mul(2109).wrapping_add(9273)) & 0x7FFF;
        (seed.wrapping_add(0xC000)) & 0xFFFF
    };

    let mut src_pos = 0usize;
    let mut dst_pos = 0usize;
    let mut rem = size;
    let mut chunk_sz = 2 * 1024 * 1024usize; // 2 MiB max chunk

    while chunk_sz >= 32 {
        while rem >= chunk_sz {
            let slices = chunk_sz / 32;
            let mut idx: Vec<usize> = (0..slices).collect();
            for i in (0..slices).rev() {
                let x = ((next_rand() as usize).wrapping_mul(i)) >> 16;
                idx.swap(i, x);
                let out_off = dst_pos + idx[i] * 32;
                out[out_off..out_off + 32].copy_from_slice(&scrambled[src_pos..src_pos + 32]);
                src_pos += 32;
            }
            dst_pos += chunk_sz;
            rem -= chunk_sz;
        }
        chunk_sz >>= 1;
    }

    if rem > 0 {
        out[dst_pos..dst_pos + rem].copy_from_slice(&scrambled[src_pos..src_pos + rem]);
    }
    out
}

/// Clean-room inverse of [`descramble_milcd_binary`] (scrambles an unscrambled SH-4 binary into
/// Dreamcast MIL-CD `1ST_READ.BIN` on-disc slice order, useful for synthetic MIL-CD disc tests).
pub fn scramble_milcd_binary(plain: &[u8]) -> Vec<u8> {
    let size = plain.len();
    let mut out = vec![0u8; size];
    let mut seed: u32 = (size & 0xFFFF) as u32;
    let mut next_rand = || -> u32 {
        seed = (seed.wrapping_mul(2109).wrapping_add(9273)) & 0x7FFF;
        (seed.wrapping_add(0xC000)) & 0xFFFF
    };

    let mut src_pos = 0usize;
    let mut dst_pos = 0usize;
    let mut rem = size;
    let mut chunk_sz = 2 * 1024 * 1024usize;

    while chunk_sz >= 32 {
        while rem >= chunk_sz {
            let slices = chunk_sz / 32;
            let mut idx: Vec<usize> = (0..slices).collect();
            for i in (0..slices).rev() {
                let x = ((next_rand() as usize).wrapping_mul(i)) >> 16;
                idx.swap(i, x);
                let in_off = src_pos + idx[i] * 32;
                out[dst_pos..dst_pos + 32].copy_from_slice(&plain[in_off..in_off + 32]);
                dst_pos += 32;
            }
            src_pos += chunk_sz;
            rem -= chunk_sz;
        }
        chunk_sz >>= 1;
    }

    if rem > 0 {
        out[dst_pos..dst_pos + rem].copy_from_slice(&plain[src_pos..src_pos + rem]);
    }
    out
}

/// Boots a Dreamcast optical disc (`CdImage`: `.gdi`, `.chd`, `.cdi`, `.iso`) into `main_ram`
/// by loading `IP.BIN` to `0x8C00_8000` and `1ST_READ.BIN` (ELF or flat bin, automatically
/// descrambling multi-session MIL-CD binaries) to `0x8C01_0000`.
pub fn load_disc_boot_binary(
    disc: &mut dyn CdImage,
    main_ram: &mut [u8],
) -> Result<BootLoadResult, CoreError> {
    let fingerprint = disc.disc_fingerprint();

    // Pick candidate boot sessions `(start_lba, session)`:
    // 1. GD-ROM high-density data tracks (`start_lba >= 45_000`) first (unscrambled).
    // 2. Non-HD data tracks in descending `start_lba` order so Session 2 MIL-CD boot tracks
    //    (e.g. LBA 11702 on Audio/Data and Data/Data `.cdi`s) precede Session 1 LBA 0.
    let mut candidate_sessions: Vec<(u32, u8)> = Vec::new();
    for tr in &disc.toc().tracks {
        if tr.mode.is_data()
            && tr.start_lba >= GDROM_HD_SESSION_LBA
            && !candidate_sessions.iter().any(|&(l, _)| l == tr.start_lba)
        {
            candidate_sessions.push((tr.start_lba, tr.session));
        }
    }
    let mut non_hd: Vec<(u32, u8)> = disc
        .toc()
        .tracks
        .iter()
        .filter(|tr| tr.mode.is_data() && tr.start_lba < GDROM_HD_SESSION_LBA)
        .map(|tr| (tr.start_lba, tr.session))
        .collect();
    non_hd.sort_by_key(|&(lba, _)| core::cmp::Reverse(lba));
    for (lba, sess) in non_hd {
        if !candidate_sessions.iter().any(|&(l, _)| l == lba) {
            candidate_sessions.push((lba, sess));
        }
    }
    if candidate_sessions.is_empty() {
        candidate_sessions.push((0, 1));
    }

    let mut ip_info: Option<IpBinInfo> = None;
    let (mut boot_session, mut boot_session_num) = candidate_sessions[0];

    for &(sess_lba, sess_num) in &candidate_sessions {
        let mut sec0 = [0u8; USER_DATA_SIZE];
        if disc.read_sector_data(sess_lba, &mut sec0).is_ok() {
            if let Some(parsed) = IpBinInfo::parse(&sec0) {
                ip_info = Some(parsed);
                boot_session = sess_lba;
                boot_session_num = sess_num;
                // Copy up to 16 sectors (32 KiB) of IP.BIN into 0x8C00_8000..0x8C00_FFFF.
                for s in 0..16u32 {
                    let mut buf = [0u8; USER_DATA_SIZE];
                    if disc.read_sector_data(sess_lba + s, &mut buf).is_ok() {
                        let dst = DC_IP_BIN_RAM_OFFSET + (s as usize) * USER_DATA_SIZE;
                        main_ram[dst..dst + USER_DATA_SIZE].copy_from_slice(&buf);
                    }
                }
                break;
            }
        }
    }

    let boot_name = ip_info
        .as_ref()
        .map(|i| i.boot_filename.as_str())
        .unwrap_or("1ST_READ.BIN");
    let detected_pal = ip_info.as_ref().is_some_and(|i| i.detected_pal);

    // Search for `1ST_READ.BIN` (or IP.BIN boot filename) on the selected session, then fallbacks.
    let mut boot_bytes = read_iso9660_file_at_session(disc, boot_session, boot_name);
    if boot_bytes.is_none() {
        for &(sess_lba, sess_num) in &candidate_sessions {
            if sess_lba != boot_session {
                if let Some(b) = read_iso9660_file_at_session(disc, sess_lba, boot_name) {
                    boot_bytes = Some(b);
                    boot_session = sess_lba;
                    boot_session_num = sess_num;
                    break;
                }
            }
        }
    }

    // Per Dreamcast MIL-CD boot specification, multi-session CD-ROM / CD-ROM XA boot tracks
    // (session >= 2 or start LBA > 0 below GD-ROM HD LBA 45000) store scrambled `1ST_READ.BIN`,
    // whereas GD-ROM HD area (LBA >= 45000) and flat single-session `.iso`/`.bin` do not.
    let is_milcd =
        boot_session < GDROM_HD_SESSION_LBA && (boot_session_num >= 2 || boot_session > 0);

    let entry_pc = if let Some(bin) = boot_bytes {
        if is_sh4_elf(&bin) {
            load_elf_sh4(&bin, main_ram)?
        } else if is_milcd {
            let descrambled = descramble_milcd_binary(&bin);
            if is_sh4_elf(&descrambled) {
                load_elf_sh4(&descrambled, main_ram)?
            } else {
                load_flat_bin(&descrambled, main_ram)?
            }
        } else {
            load_flat_bin(&bin, main_ram)?
        }
    } else {
        // Disc has no ISO9660 boot binary (e.g. pure audio disc): keep default entry PC.
        DC_BOOT_ENTRY_PC
    };

    Ok(BootLoadResult {
        kind: LoadedMediaKind::Disc,
        entry_pc,
        detected_pal,
        fingerprint,
        ip_bin: ip_info,
    })
}

/// Auto-detects a single-file `BlockStorage` image mounted in Slot 0:
/// - `.chd` (magic `MComprHD`, including `CHGD` GD-ROM!) -> `OpenedDisc::Chd`
/// - `.elf` (`\x7FELF` SH-4 ELF32) -> direct RAM ELF load
/// - ISO9660 / `IP.BIN` optical image (`.iso`/`.cdi`/raw `.bin` disc) -> `OpenedDisc::Raw`
/// - Raw unencrypted SH-4 `.bin` homebrew binary -> direct RAM load at `0x8C01_0000`
pub enum AutoDetectedMedia {
    Disc(Box<dyn CdImage>),
    Elf {
        bytes: Vec<u8>,
        fingerprint: [u8; 32],
    },
    FlatBin {
        bytes: Vec<u8>,
        fingerprint: [u8; 32],
    },
}

pub fn open_auto_media(mut storage: Box<dyn BlockStorage>) -> Result<AutoDetectedMedia, CoreError> {
    let total_len = storage.len();
    if total_len == 0 {
        return Err(CoreError::InvalidMedia(String::from(
            "Dreamcast media image is empty",
        )));
    }

    // 1. CHD container (`MComprHD`, streaming without copying into RAM!)
    if is_chd_storage(storage.as_mut()) {
        let disc = OpenedDisc::open_auto(storage)
            .map_err(|e| CoreError::InvalidMedia(format!("failed to open Dreamcast CHD: {e}")))?;
        return Ok(AutoDetectedMedia::Disc(Box::new(disc)));
    }

    // 2. DiscJuggler `.cdi` v2/v3/v3.5 container (sniff trailer BEFORE FlatBin fallback so
    //    both `< 16 MiB` homebrew `.cdi`s and `740+ MiB` discs stream cleanly!)
    if is_cdi_storage(storage.as_mut()) {
        let disc = OpenedDisc::open_auto(storage)
            .map_err(|e| CoreError::InvalidMedia(format!("failed to open Dreamcast CDI: {e}")))?;
        return Ok(AutoDetectedMedia::Disc(Box::new(disc)));
    }

    // Probe header without reading huge >64 MiB discs into memory.
    let probe_len = (total_len as usize).min(64 * 1024);
    let mut probe = vec![0u8; probe_len];
    let _ = storage.read_at(0, &mut probe)?;

    // 2. Unencrypted SH-4 ELF32 executable
    if is_sh4_elf(&probe) {
        let bytes = storage.read_all()?;
        let fingerprint = sha256(&bytes);
        return Ok(AutoDetectedMedia::Elf { bytes, fingerprint });
    }

    // 3. Optical disc detection:
    //    - > 16 MiB (exceeds Dreamcast Main RAM, so must be an optical disc image)
    //    - OR carries `SEGA SEGAKATANA` IP.BIN header (2048B or 2352B raw offset 16)
    //    - OR carries ISO9660 `CD001` signature at sector 16 (`16*2048 + 1` or `16*2352 + 17`)
    //    - OR starts with raw CD-ROM sync pattern `00 FF..FF 00`
    let has_cd_sync = probe.len() >= 12
        && probe[0] == 0x00
        && probe[1..11].iter().all(|&b| b == 0xFF)
        && probe[11] == 0x00;
    let has_ip_2048 = probe.len() >= 256 && IpBinInfo::parse(&probe[..256]).is_some();
    let has_ip_2352 = probe.len() >= 272 && IpBinInfo::parse(&probe[16..272]).is_some();
    let has_pvd_2048 = probe.len() >= 16 * 2048 + 6 && &probe[16 * 2048 + 1..16 * 2048 + 6] == ISO9660_STANDARD_ID;
    let has_pvd_2352 = probe.len() >= 16 * 2352 + 22 && &probe[16 * 2352 + 17..16 * 2352 + 22] == ISO9660_STANDARD_ID;

    if total_len > DC_MAIN_RAM_BYTES as u64
        || has_cd_sync
        || has_ip_2048
        || has_ip_2352
        || has_pvd_2048
        || has_pvd_2352
    {
        let disc = OpenedDisc::open_auto(storage).map_err(|e| {
            CoreError::InvalidMedia(format!("failed to open Dreamcast disc image: {e}"))
        })?;
        return Ok(AutoDetectedMedia::Disc(Box::new(disc)));
    }

    // 4. Flat unencrypted SH-4 homebrew binary (`1ST_READ.BIN` / `.bin`)
    let bytes = storage.read_all()?;
    let fingerprint = sha256(&bytes);
    Ok(AutoDetectedMedia::FlatBin { bytes, fingerprint })
}

fn ascii_trim(bytes: &[u8]) -> String {
    let s: String = bytes
        .iter()
        .take_while(|&&b| b != 0)
        .map(|&b| if b.is_ascii() { b as char } else { ' ' })
        .collect();
    s.trim().to_string()
}
