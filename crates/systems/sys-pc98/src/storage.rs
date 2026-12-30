// SPDX-License-Identifier: MIT
//! Complete clean-room NEC PC-9801 / PC-9821 storage subsystem:
//! - Dual FDD (`$90/$92/$94` 1 MB 2HD & `$C8/$CA/$CC` 640 KB 2DD) reusing `wasmulator-fdc-disk::Upd765`
//!   with clean-room `.fdi` (Anex86 4096 B header), `.hdm`/`.xdf`/`.flp`, `.nfd` (T98-Next r0/r1),
//!   and multi-disk `.d88` parsers + HLE `INT 1Bh` sector read/write/export.
//! - SASI/IDE HDD (`.hdi` Anex86, `.nhd` T98-Next, `.thd` T98) backed by sparse 4 KiB
//!   [`CowBlockStorage`] (`WCOV`) + IDE/ATA registers (`$640..=$64E`) + HLE `INT 1Bh`.
//! - PC-9821 IDE CD-ROM reusing `wasmulator-cdrom-drive::{DiscTray, OpenedDisc}`.

use serde::{Deserialize, Serialize};
use wasmulator_cdrom_drive::{DiscTray, OpenedDisc};
use wasmulator_core_api::{BlockStorage, CoreError, MemoryBlockStorage, StorageError};
use wasmulator_fdc_disk::{
    D88Disk, D88Image, D88MediaType, D88Sector, D88Track, DiskGeometry, Upd765, Upd765MediaKind,
    Upd765Snapshot, D88_DENSITY_MFM, GEOM_2HD_77X15, GEOM_2HD_80X15, GEOM_PC88_2DD_640K,
    GEOM_XDF_2HD_1250K,
};

use crate::cow::{CowBlockStorage, CowOverlayStats};

/// Standard PC-98 2HD 1.44 MB raw geometry (`80 × 2 × 18 × 512` = 1,474,560 B).
pub const GEOM_2HD_1440K: DiskGeometry = DiskGeometry {
    tracks: 80,
    sides: 2,
    sectors_per_track: 18,
    sector_size: 512,
};

/// Standard PC-98 2DD 720 KB raw geometry (`80 × 2 × 9 × 512` = 737,280 B).
pub const GEOM_2DD_720K: DiskGeometry = DiskGeometry {
    tracks: 80,
    sides: 2,
    sectors_per_track: 9,
    sector_size: 512,
};

/// Standard PC-98 2DD 640 KB 512-byte sector geometry (`80 × 2 × 8 × 512` = 655,360 B).
pub const GEOM_2DD_640K_512: DiskGeometry = DiskGeometry {
    tracks: 80,
    sides: 2,
    sectors_per_track: 8,
    sector_size: 512,
};

/// SASI/IDE Hard Disk CHS geometry + container header offset.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct HddGeometry {
    pub header_bytes: u64,
    pub data_bytes: u64,
    pub sector_size: u16,
    pub sectors_per_track: u16,
    pub heads: u16,
    pub cylinders: u16,
}

impl HddGeometry {
    #[inline]
    pub const fn total_sectors(&self) -> u64 {
        if self.sector_size == 0 {
            0
        } else {
            self.data_bytes / (self.sector_size as u64)
        }
    }

    #[inline]
    pub const fn chs_to_lba(&self, cyl: u16, head: u8, sector_zero_based: u8) -> Option<u64> {
        if self.heads == 0 || self.sectors_per_track == 0 {
            return None;
        }
        let lba = ((cyl as u64) * (self.heads as u64) + (head as u64))
            * (self.sectors_per_track as u64)
            + (sector_zero_based as u64);
        if lba < self.total_sectors() {
            Some(lba)
        } else {
            None
        }
    }
}

/// Parses `.hdi` (Anex86 4096 B), `.nhd` (T98-Next 512 B), `.thd` (T98 256 B), or raw HDD headers.
pub fn probe_hdd_geometry(storage: &mut dyn BlockStorage) -> Result<HddGeometry, CoreError> {
    let total = storage.len();
    if total < 512 {
        return Err(CoreError::InvalidMedia(format!(
            "HDD image too small ({total} bytes)"
        )));
    }

    let probe_len = (total.min(512)) as usize;
    let mut hdr = vec![0u8; probe_len];
    storage.read_exact_at(0, &mut hdr)?;

    // 1. T98-Next `.nhd` (`"T98HDDIMAGE.R0\0"` magic)
    if hdr.len() >= 512 && &hdr[0..15] == b"T98HDDIMAGE.R0\0" {
        let header_size = u32::from_le_bytes(hdr[0x110..0x114].try_into().unwrap()) as u64;
        let cylinders = u32::from_le_bytes(hdr[0x114..0x118].try_into().unwrap()) as u16;
        let heads = u16::from_le_bytes(hdr[0x118..0x11A].try_into().unwrap());
        let sectors = u16::from_le_bytes(hdr[0x11A..0x11C].try_into().unwrap());
        let sector_size = u16::from_le_bytes(hdr[0x11C..0x11E].try_into().unwrap());
        if header_size <= total
            && cylinders > 0
            && heads > 0
            && sectors > 0
            && (sector_size == 256 || sector_size == 512)
        {
            return Ok(HddGeometry {
                header_bytes: header_size,
                data_bytes: total - header_size,
                sector_size,
                sectors_per_track: sectors,
                heads,
                cylinders,
            });
        }
    }

    // 2. Anex86 `.hdi` (4096-byte header, LE u32 fields at 0x00..0x20)
    if total >= 4096 + 512 && hdr.len() >= 32 {
        let dummy = u32::from_le_bytes(hdr[0..4].try_into().unwrap());
        let header_size = u32::from_le_bytes(hdr[8..12].try_into().unwrap()) as u64;
        let hdd_size = u32::from_le_bytes(hdr[12..16].try_into().unwrap()) as u64;
        let sector_size = u32::from_le_bytes(hdr[16..20].try_into().unwrap()) as u16;
        let sectors = u32::from_le_bytes(hdr[20..24].try_into().unwrap()) as u16;
        let heads = u32::from_le_bytes(hdr[24..28].try_into().unwrap()) as u16;
        let cylinders = u32::from_le_bytes(hdr[28..32].try_into().unwrap()) as u16;
        if dummy == 0
            && header_size == 4096
            && (sector_size == 256 || sector_size == 512)
            && sectors > 0
            && heads > 0
            && cylinders > 0
            && header_size + hdd_size <= total
        {
            return Ok(HddGeometry {
                header_bytes: header_size,
                data_bytes: if hdd_size > 0 {
                    hdd_size
                } else {
                    total - header_size
                },
                sector_size,
                sectors_per_track: sectors,
                heads,
                cylinders,
            });
        }
    }

    // 3. T98 `.thd` (256-byte header, cylinders u16 at offset 0, 8 heads × 33 sectors × 256 B)
    if total > 256 && (total - 256).is_multiple_of(8 * 33 * 256) {
        let cylinders = u16::from_le_bytes([hdr[0], hdr[1]]);
        let expected = u64::from(cylinders) * 8 * 33 * 256;
        if cylinders > 0 && expected == total - 256 {
            return Ok(HddGeometry {
                header_bytes: 256,
                data_bytes: total - 256,
                sector_size: 256,
                sectors_per_track: 33,
                heads: 8,
                cylinders,
            });
        }
    }

    // 4. Raw headerless fallback (512 B sectors, 4 heads × 32 sectors)
    let total_sectors = total / 512;
    let heads = 4u16;
    let sectors = 32u16;
    let cyls = (total_sectors / u64::from(heads * sectors)).clamp(1, 65535) as u16;
    Ok(HddGeometry {
        header_bytes: 0,
        data_bytes: total_sectors * 512,
        sector_size: 512,
        sectors_per_track: sectors,
        heads,
        cylinders: cyls,
    })
}

/// Parses an `.nfd` (T98-Next r0 or r1) floppy image into a writable [`D88Image`].
fn parse_nfd_to_d88(bytes: &[u8]) -> Option<D88Image> {
    let is_r0 = bytes.len() >= 0x10 && &bytes[0..15] == b"T98FDDIMAGE.R0\0";
    let is_r1 = bytes.len() >= 0x10 && &bytes[0..15] == b"T98FDDIMAGE.R1\0";
    if !is_r0 && !is_r1 {
        return None;
    }

    let mut disk = D88Disk::new_unformatted(D88MediaType::TwoHd, "NFD Disk");
    if is_r0 {
        // NFD R0: header at 0x0000..0x0120, head_size LE u32 at 0x0110, 163 tracks × 26 entries × 16 bytes
        if bytes.len() < 0x120 {
            return None;
        }
        let head_size = u32::from_le_bytes(bytes[0x110..0x114].try_into().unwrap()) as usize;
        if head_size < 0x120 || head_size > bytes.len() {
            return None;
        }
        let mut data_cursor = head_size;
        for trk_idx in 0..163usize {
            let mut trk = D88Track::new();
            for sec_i in 0..26usize {
                let ent_off = 0x120 + (trk_idx * 26 + sec_i) * 16;
                if ent_off + 16 > head_size {
                    break;
                }
                let c = bytes[ent_off];
                let h = bytes[ent_off + 1];
                let r = bytes[ent_off + 2];
                let n = bytes[ent_off + 3];
                if c == 0xFF {
                    continue;
                }
                let sec_len = 128usize.checked_shl(u32::from(n.min(6)))?;
                if data_cursor + sec_len > bytes.len() {
                    break;
                }
                let sec = D88Sector {
                    c,
                    h,
                    r,
                    n,
                    density: D88_DENSITY_MFM,
                    deleted: bytes[ent_off + 5] != 0,
                    status: 0,
                    reserved: [0u8; 5],
                    data: bytes[data_cursor..data_cursor + sec_len].to_vec(),
                };
                trk.sectors.push(sec);
                data_cursor += sec_len;
            }
            if !trk.sectors.is_empty() {
                if let Some(dst) = disk.track_mut(trk_idx) {
                    *dst = trk;
                }
            }
        }
        return D88Image::from_disks(vec![disk]).ok();
    }

    // NFD R1: track offset table (164 × u32 LE) at 0x120
    if bytes.len() < 0x120 + 164 * 4 {
        return None;
    }
    for trk_idx in 0..164usize {
        let off_pos = 0x120 + trk_idx * 4;
        let trk_off = u32::from_le_bytes(bytes[off_pos..off_pos + 4].try_into().unwrap()) as usize;
        if trk_off == 0 || trk_off + 16 > bytes.len() {
            continue;
        }
        let sec_count = u16::from_le_bytes([bytes[trk_off], bytes[trk_off + 1]]) as usize;
        let mut hdr_cur = trk_off + 16;
        let mut data_cur = hdr_cur + sec_count * 16;
        let mut trk = D88Track::new();
        for _ in 0..sec_count {
            if hdr_cur + 16 > bytes.len() {
                break;
            }
            let c = bytes[hdr_cur];
            let h = bytes[hdr_cur + 1];
            let r = bytes[hdr_cur + 2];
            let n = bytes[hdr_cur + 3];
            let sec_len = 128usize.checked_shl(u32::from(n.min(6)))?;
            if data_cur + sec_len > bytes.len() {
                break;
            }
            trk.sectors.push(D88Sector {
                c,
                h,
                r,
                n,
                density: D88_DENSITY_MFM,
                deleted: bytes[hdr_cur + 5] != 0,
                status: 0,
                reserved: [0u8; 5],
                data: bytes[data_cur..data_cur + sec_len].to_vec(),
            });
            hdr_cur += 16;
            data_cur += sec_len;
        }
        if !trk.sectors.is_empty() {
            if let Some(dst) = disk.track_mut(trk_idx) {
                *dst = trk;
            }
        }
    }
    D88Image::from_disks(vec![disk]).ok()
}

/// Detects an Anex86 `.fdi` 4096-byte header, returning `(header_bytes, data_slice_len, DiskGeometry)`.
fn parse_fdi_header(bytes: &[u8]) -> Option<(usize, usize, DiskGeometry)> {
    if bytes.len() < 4096 + 512 {
        return None;
    }
    let dummy = u32::from_le_bytes(bytes[0..4].try_into().unwrap());
    let header_size = u32::from_le_bytes(bytes[8..12].try_into().unwrap()) as usize;
    let fdd_size = u32::from_le_bytes(bytes[12..16].try_into().unwrap()) as usize;
    let sector_size = u32::from_le_bytes(bytes[16..20].try_into().unwrap()) as u16;
    let sectors = u32::from_le_bytes(bytes[20..24].try_into().unwrap()) as u8;
    let surfaces = u32::from_le_bytes(bytes[24..28].try_into().unwrap()) as u8;
    let cylinders = u32::from_le_bytes(bytes[28..32].try_into().unwrap()) as u8;
    if dummy == 0
        && header_size == 4096
        && (sector_size == 256 || sector_size == 512 || sector_size == 1024)
        && sectors > 0
        && (surfaces == 1 || surfaces == 2)
        && cylinders > 0
        && header_size + fdd_size <= bytes.len()
    {
        let geom = DiskGeometry {
            tracks: cylinders,
            sides: surfaces,
            sectors_per_track: sectors,
            sector_size,
        };
        if geom.byte_len() as usize == fdd_size {
            return Some((header_size, fdd_size, geom));
        }
    }
    None
}

/// Detects standard PC-98 raw floppy geometries (`.hdm`, `.xdf`, `.flp`).
fn detect_pc98_raw_fdd_geometry(len: usize) -> Option<DiskGeometry> {
    match len {
        1_261_568 => Some(GEOM_XDF_2HD_1250K),
        1_474_560 => Some(GEOM_2HD_1440K),
        1_228_800 => Some(GEOM_2HD_80X15),
        1_182_720 => Some(GEOM_2HD_77X15),
        737_280 => Some(GEOM_2DD_720K),
        655_360 => Some(GEOM_2DD_640K_512),
        327_680 => Some(GEOM_PC88_2DD_640K),
        _ => None,
    }
}

/// Minimal IDE/ATA register state (`$640..=$64E`) for PC-9821 HDD0 + CD-ROM.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct IdeController {
    pub error: u8,
    pub features: u8,
    pub sector_count: u8,
    pub lba_lo: u8,
    pub lba_mid: u8,
    pub lba_hi: u8,
    pub drive_head: u8,
    pub status: u8,
    pub active_cmd: u8,
    pub data_buf: Vec<u8>,
    pub data_pos: usize,
    pub irq_pending: bool,
    pub bank_select: u8,
}

impl IdeController {
    pub fn new() -> Self {
        Self {
            status: 0x50, // DRDY | DSC
            ..Self::default()
        }
    }

    pub fn reset(&mut self) {
        *self = Self::new();
    }
}

/// Serializable SaveState metadata for [`Pc98Storage`] (excludes large disk/CD images).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Pc98StorageState {
    pub fdc: Upd765Snapshot,
    pub fdd_ctrl_94: u8,
    pub fdd_mode_be: u8,
    #[serde(default)]
    pub fdc_irq_prev: bool,
    #[serde(default)]
    pub read_id_rot: [u8; 2],
    pub ide: IdeController,
}

/// Unified PC-98 FDD + CoW HDD + IDE CD-ROM storage controller.
pub struct Pc98Storage {
    pub fdc: Upd765,
    pub fdd_ctrl_94: u8,
    pub fdd_mode_be: u8, // `$BE` bit 0: 1 = 1 MB 2HD mode, 0 = 640 KB 2DD mode
    /// Edge-detection latch for hardware uPD765A IRQ (`IRQ11` / `IRQ10`).
    pub fdc_irq_prev: bool,
    /// Rotational sector index per drive for `INT 1Bh` `Read ID` (`0x0A`).
    pub read_id_rot: [u8; 2],
    /// Preserved original Anex86 `.fdi` 4096-byte header per FDD slot for lossless export.
    fdi_headers: [Option<Vec<u8>>; 2],
    /// Sparse 4 KiB CoW HDD (`slot 2`: `.hdi`/`.nhd`/`.thd`).
    pub hdd0: Option<CowBlockStorage>,
    pub hdd0_geom: HddGeometry,
    /// PC-9821 IDE CD-ROM tray (`slot 3`: `.cue`/`.iso`/`.chd`).
    pub cdrom: DiscTray,
    pub ide: IdeController,
}

impl Default for Pc98Storage {
    fn default() -> Self {
        Self::new()
    }
}

impl Pc98Storage {
    pub fn new() -> Self {
        let mut fdc = Upd765::with_config(8_000_000, 2);
        fdc.set_motor_spinup_cycles(0);
        Self {
            fdc,
            fdd_ctrl_94: 0x00,
            fdd_mode_be: 0x01,
            fdc_irq_prev: false,
            read_id_rot: [0; 2],
            fdi_headers: [None, None],
            hdd0: None,
            hdd0_geom: HddGeometry::default(),
            cdrom: DiscTray::new(),
            ide: IdeController::new(),
        }
    }

    pub fn reset(&mut self) {
        self.fdc.reset();
        self.fdc.set_motor_spinup_cycles(0);
        self.fdd_ctrl_94 = 0x00;
        self.fdd_mode_be = 0x01;
        self.fdc_irq_prev = false;
        self.read_id_rot = [0; 2];
        self.ide.reset();
        for d in 0..2 {
            if self.fdc.is_disk_mounted(d) {
                self.fdc.set_motor(d, true);
            }
        }
    }

    // ---- FDD Mount / Eject / Multi-Disk / Export / Direct HLE Sector Access ----

    pub fn mount_fdd(
        &mut self,
        drive: usize,
        mut storage: Box<dyn BlockStorage>,
    ) -> Result<(), CoreError> {
        if drive >= 2 {
            return Err(CoreError::InvalidSlot(drive as u8));
        }
        let raw = storage.read_all()?;
        self.fdi_headers[drive] = None;

        // 1. Anex86 `.fdi`
        if let Some((hdr_len, data_len, geom)) = parse_fdi_header(&raw) {
            self.fdi_headers[drive] = Some(raw[..hdr_len].to_vec());
            let payload =
                MemoryBlockStorage::new_writable(raw[hdr_len..hdr_len + data_len].to_vec());
            self.fdc
                .mount_raw_with_geometry(drive, Box::new(payload), geom)
                .map_err(|e| CoreError::InvalidMedia(e.to_string()))?;
            self.fdc.set_motor(drive, true);
            return Ok(());
        }

        // 2. T98-Next `.nfd` (r0 / r1)
        if let Some(d88) = parse_nfd_to_d88(&raw) {
            self.fdc
                .mount_d88(drive, d88, None)
                .map_err(|e| CoreError::InvalidMedia(e.to_string()))?;
            self.fdc.set_motor(drive, true);
            return Ok(());
        }

        // 3. `.d88` multi-disk archive
        if D88Image::looks_like_d88(&raw) {
            if let Ok(d88) = D88Image::parse(&raw) {
                let backing = Box::new(MemoryBlockStorage::new_writable(raw));
                self.fdc
                    .mount_d88(drive, d88, Some(backing))
                    .map_err(|e| CoreError::InvalidMedia(e.to_string()))?;
                self.fdc.set_motor(drive, true);
                return Ok(());
            }
        }

        // 4. Raw `.hdm`/`.xdf`/`.flp`
        if let Some(geom) = detect_pc98_raw_fdd_geometry(raw.len()) {
            let payload = Box::new(MemoryBlockStorage::new_writable(raw));
            self.fdc
                .mount_raw_with_geometry(drive, payload, geom)
                .map_err(|e| CoreError::InvalidMedia(e.to_string()))?;
            self.fdc.set_motor(drive, true);
            return Ok(());
        }

        // 5. Fallback to `Upd765::mount_disk` auto-detection
        let payload = Box::new(MemoryBlockStorage::new_writable(raw));
        self.fdc
            .mount_disk(drive, payload)
            .map_err(|e| CoreError::InvalidMedia(e.to_string()))?;
        self.fdc.set_motor(drive, true);
        Ok(())
    }

    pub fn eject_fdd(&mut self, drive: usize) {
        if drive < 2 {
            let _ = self.fdc.flush_drive(drive);
            let _ = self.fdc.eject_disk(drive);
            self.fdi_headers[drive] = None;
        }
    }

    pub fn fdd_disk_count(&self, drive: usize) -> u32 {
        if let Some(n) = self.fdc.d88_disk_count(drive) {
            n as u32
        } else if self.fdc.is_disk_mounted(drive) {
            1
        } else {
            0
        }
    }

    pub fn fdd_current_disk(&self, drive: usize) -> u32 {
        self.fdc
            .d88_image(drive)
            .map_or(0, |img| img.selected_disk_index() as u32)
    }

    pub fn fdd_select_disk(&mut self, drive: usize, disk_index: usize) -> Result<(), CoreError> {
        if drive >= 2 {
            return Err(CoreError::InvalidSlot(drive as u8));
        }
        if self.fdc.d88_image(drive).is_some() {
            self.fdc
                .select_d88_disk(drive, disk_index)
                .map_err(|e| CoreError::InvalidMedia(e.to_string()))
        } else if self.fdc.is_disk_mounted(drive) && disk_index == 0 {
            Ok(())
        } else {
            Err(CoreError::InvalidState(format!(
                "drive {drive} does not contain a multi-disk archive"
            )))
        }
    }

    pub fn fdd_disk_names(&self, drive: usize) -> Vec<String> {
        if let Some(img) = self.fdc.d88_image(drive) {
            (0..img.disk_count())
                .map(|i| {
                    let raw = img.disk(i).map(|d| d.name_str().trim()).unwrap_or("");
                    if raw.is_empty() {
                        format!("Disk {}", i + 1)
                    } else {
                        raw.to_string()
                    }
                })
                .collect()
        } else if self.fdc.is_disk_mounted(drive) {
            vec![String::from("Disk 1")]
        } else {
            Vec::new()
        }
    }

    /// Returns `true` when mounted FDD `drive` holds 640 KB / 720 KB 2DD or 320 KB 2D media
    /// (`DA/UA = 0x70/0x71`), and `false` for 1 MB / 1.25 MB / 1.44 MB 2HD media (`0x90/0x91`).
    pub fn fdd_is_2dd(&self, drive: usize) -> bool {
        match self.fdc.media_kind(drive) {
            Some(Upd765MediaKind::D88(D88MediaType::TwoDd | D88MediaType::TwoD)) => true,
            Some(Upd765MediaKind::Raw(g)) => g.byte_len() <= 737_280,
            _ => false,
        }
    }

    fn fdd_track_max_sector(&self, drive: usize, cyl: u8, head: u8, mfm: bool) -> u8 {
        if let Some(img) = self.fdc.d88_image(drive) {
            let tidx = D88Disk::track_index(cyl, head & 1);
            if let Some(trk) = img.active_disk().track(tidx) {
                let mut max_r = 0u8;
                for sec in &trk.sectors {
                    if sec.is_mfm() == mfm {
                        max_r = max_r.max(sec.r);
                    }
                }
                if max_r == 0 {
                    for sec in &trk.sectors {
                        max_r = max_r.max(sec.r);
                    }
                }
                if max_r > 0 {
                    return max_r;
                }
            }
        }
        self.fdd_effective_geometry(drive).sectors_per_track.max(1)
    }

    /// Reads the next sector ID `(C, H, R, N)` rotating under the head on `(current_track, head)`
    /// matching `mfm`, advancing the per-drive rotational sector index.
    pub fn hle_fdd_read_id(
        &mut self,
        drive: usize,
        head: u8,
        mfm: bool,
    ) -> Result<(u8, u8, u8, u8), u8> {
        if drive >= 2 || !self.fdc.is_disk_mounted(drive) {
            return Err(0x60);
        }
        let cyl = self.fdc.physical_track(drive).unwrap_or(0);
        let h = head & 1;
        if let Some(img) = self.fdc.d88_image(drive) {
            let tidx = D88Disk::track_index(cyl, h);
            let Some(trk) = img.active_disk().track(tidx) else {
                return Err(0xC0);
            };
            let matching: Vec<(u8, u8, u8, u8)> = trk
                .sectors
                .iter()
                .filter(|s| s.is_mfm() == mfm)
                .map(|s| (s.c, s.h, s.r, s.n))
                .collect();
            if matching.is_empty() {
                return Err(0xC0);
            }
            let idx = usize::from(self.read_id_rot[drive]) % matching.len();
            self.read_id_rot[drive] = ((idx + 1) % matching.len()) as u8;
            return Ok(matching[idx]);
        }
        let geom = self.fdd_effective_geometry(drive);
        let n_code = match geom.sector_size {
            128 => 0,
            256 => 1,
            512 => 2,
            _ => 3,
        };
        let spt = geom.sectors_per_track.max(1);
        let idx = self.read_id_rot[drive] % spt;
        self.read_id_rot[drive] = (idx + 1) % spt;
        Ok((cyl, h, idx + 1, n_code))
    }

    /// Reads `out.len()` bytes starting at `(cyl, head, rec_1based, n_code)` from FDD `drive`
    /// in MFM mode using the real `Upd765` controller.
    pub fn hle_fdd_read(
        &mut self,
        drive: usize,
        cyl: u8,
        head: u8,
        rec: u8,
        n_code: u8,
        out: &mut [u8],
    ) -> Result<usize, u8> {
        self.hle_fdd_read_with_mfm(drive, cyl, head, rec, n_code, true, out)
    }

    /// Reads `out.len()` bytes starting at `(cyl, head, rec_1based, n_code)` from FDD `drive`
    /// with explicit `mfm` (`true` = MFM double-density `0x46`, `false` = FM single-density `0x06`).
    #[allow(clippy::too_many_arguments)]
    pub fn hle_fdd_read_with_mfm(
        &mut self,
        drive: usize,
        cyl: u8,
        head: u8,
        rec: u8,
        n_code: u8,
        mfm: bool,
        out: &mut [u8],
    ) -> Result<usize, u8> {
        if drive >= 2 || !self.fdc.is_disk_mounted(drive) {
            return Err(0x60); // Not ready
        }
        self.fdc.set_motor(drive, true);
        let sec_size = (128usize << u32::from(n_code.min(6))).max(128);
        let mut done = 0usize;
        let mut c = cyl;
        let mut h = head & 1;
        let mut r = rec.max(1);

        while done < out.len() {
            let chunk = (out.len() - done).min(sec_size);
            let mut sec_buf = vec![0u8; sec_size];
            let res = self.upd765_xfer_read(drive as u8, c, h, r, n_code, mfm, &mut sec_buf);
            self.fdc_irq_prev = self.fdc.irq_pending();
            res?;
            out[done..done + chunk].copy_from_slice(&sec_buf[..chunk]);
            done += chunk;

            let max_r = self.fdd_track_max_sector(drive, c, h, mfm);
            r = r.saturating_add(1);
            if r > max_r {
                r = 1;
                h ^= 1;
                if h == 0 {
                    c = c.saturating_add(1);
                }
            }
        }
        Ok(done)
    }

    /// Writes `data` starting at `(cyl, head, rec_1based, n_code)` to FDD `drive` in MFM mode.
    pub fn hle_fdd_write(
        &mut self,
        drive: usize,
        cyl: u8,
        head: u8,
        rec: u8,
        n_code: u8,
        data: &[u8],
    ) -> Result<usize, u8> {
        self.hle_fdd_write_with_mfm(drive, cyl, head, rec, n_code, true, data)
    }

    /// Writes `data` starting at `(cyl, head, rec_1based, n_code)` to FDD `drive` with explicit `mfm`.
    #[allow(clippy::too_many_arguments)]
    pub fn hle_fdd_write_with_mfm(
        &mut self,
        drive: usize,
        cyl: u8,
        head: u8,
        rec: u8,
        n_code: u8,
        mfm: bool,
        data: &[u8],
    ) -> Result<usize, u8> {
        if drive >= 2 || !self.fdc.is_disk_mounted(drive) {
            return Err(0x60);
        }
        if self.fdc.is_write_protected(drive) {
            return Err(0x70); // Write protected
        }
        self.fdc.set_motor(drive, true);
        let sec_size = (128usize << u32::from(n_code.min(6))).max(128);
        let mut done = 0usize;
        let mut c = cyl;
        let mut h = head & 1;
        let mut r = rec.max(1);

        while done < data.len() {
            let chunk = (data.len() - done).min(sec_size);
            let mut sec_buf = vec![0u8; sec_size];
            if chunk < sec_size {
                let _ = self.upd765_xfer_read(drive as u8, c, h, r, n_code, mfm, &mut sec_buf);
            }
            sec_buf[..chunk].copy_from_slice(&data[done..done + chunk]);
            let res = self.upd765_xfer_write(drive as u8, c, h, r, n_code, mfm, &sec_buf);
            self.fdc_irq_prev = self.fdc.irq_pending();
            res?;
            done += chunk;

            let max_r = self.fdd_track_max_sector(drive, c, h, mfm);
            r = r.saturating_add(1);
            if r > max_r {
                r = 1;
                h ^= 1;
                if h == 0 {
                    c = c.saturating_add(1);
                }
            }
        }
        Ok(done)
    }

    pub fn fdd_effective_geometry(&self, drive: usize) -> DiskGeometry {
        match self.fdc.media_kind(drive) {
            Some(Upd765MediaKind::Raw(g)) => g,
            Some(Upd765MediaKind::D88(mt)) => match mt {
                D88MediaType::TwoDd => GEOM_2DD_640K_512,
                D88MediaType::TwoD => GEOM_PC88_2DD_640K,
                _ => GEOM_XDF_2HD_1250K,
            },
            Some(Upd765MediaKind::Dim(mt)) => mt.geometry(),
            Some(Upd765MediaKind::Xdf) | None => GEOM_XDF_2HD_1250K,
        }
    }

    /// Seeks FDD `drive` to cylinder `cyl` via HLE BIOS (`INT 1Bh` Recalibrate / Seek / Read ID).
    pub fn hle_fdd_seek(&mut self, drive: usize, cyl: u8) {
        if drive < 2 && self.fdc.is_disk_mounted(drive) {
            self.fdc.set_motor(drive, true);
            self.upd765_seek(drive as u8, cyl);
            self.fdc_irq_prev = self.fdc.irq_pending();
        }
    }

    fn upd765_seek(&mut self, drive: u8, cyl: u8) {
        let unit = drive & 3;
        // Issue SPECIFY before Seek so SRT/HUT/HLT and DMA mode (ND=0) are active prior to stepping.
        self.fdc.write_data(0x03);
        self.fdc.write_data(0xDF);
        self.fdc.write_data(0x02);

        self.fdc.write_data(0x0F); // Seek
        self.fdc.write_data(unit);
        self.fdc.write_data(cyl);

        // Step until drive seek-busy bit clears (supports full 80-track 2DD/2HD seeks up to 1s).
        let busy_bit = 1u8 << unit;
        for _ in 0..1_000 {
            self.fdc.step_us(1_000);
            if (self.fdc.read_msr() & busy_bit) == 0 {
                break;
            }
        }
        // Drain Sense Interrupt Status
        self.fdc.write_data(0x08);
        let _ = self.fdc.read_data();
        let _ = self.fdc.read_data();
    }

    #[allow(clippy::too_many_arguments)]
    fn upd765_xfer_read(
        &mut self,
        drive: u8,
        c: u8,
        h: u8,
        r: u8,
        n: u8,
        mfm: bool,
        out: &mut [u8],
    ) -> Result<(), u8> {
        self.upd765_seek(drive, c);

        let hd_us = ((h & 1) << 2) | (drive & 3);
        self.fdc.write_data(if mfm { 0x46 } else { 0x06 }); // MFM or FM Read Data
        self.fdc.write_data(hd_us);
        self.fdc.write_data(c);
        self.fdc.write_data(h & 1);
        self.fdc.write_data(r);
        self.fdc.write_data(n);
        self.fdc.write_data(r);
        self.fdc.write_data(0x1B);
        self.fdc.write_data(0xFF);

        let mut pos = 0usize;
        for _ in 0..40_000 {
            if self.fdc.drq_pending() {
                if let Some(b) = self.fdc.dma_read_byte() {
                    if pos < out.len() {
                        out[pos] = b;
                        pos += 1;
                    }
                    if pos >= out.len() {
                        self.fdc.terminal_count();
                    }
                }
            } else {
                let msr = self.fdc.read_msr();
                if (msr & 0xD0) == 0xD0 || (msr & 0x10) == 0 {
                    break;
                }
                self.fdc.step_cycles(64);
            }
        }
        self.fdc.terminal_count();

        let mut res = [0u8; 7];
        for b in &mut res {
            if (self.fdc.read_msr() & 0xD0) == 0xD0 {
                *b = self.fdc.read_data();
            }
        }
        if (res[0] & 0xC0) == 0 || (res[1] & 0x80) != 0 {
            Ok(())
        } else {
            Err(0xC0) // Read error / sector not found
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn upd765_xfer_write(
        &mut self,
        drive: u8,
        c: u8,
        h: u8,
        r: u8,
        n: u8,
        mfm: bool,
        data: &[u8],
    ) -> Result<(), u8> {
        self.upd765_seek(drive, c);

        let hd_us = ((h & 1) << 2) | (drive & 3);
        self.fdc.write_data(if mfm { 0x45 } else { 0x05 }); // MFM or FM Write Data
        self.fdc.write_data(hd_us);
        self.fdc.write_data(c);
        self.fdc.write_data(h & 1);
        self.fdc.write_data(r);
        self.fdc.write_data(n);
        self.fdc.write_data(r);
        self.fdc.write_data(0x1B);
        self.fdc.write_data(0xFF);

        let mut pos = 0usize;
        for _ in 0..40_000 {
            if self.fdc.drq_pending() {
                let b = data.get(pos).copied().unwrap_or(0);
                if self.fdc.dma_write_byte(b) {
                    pos += 1;
                    if pos >= data.len() {
                        self.fdc.terminal_count();
                    }
                }
            } else {
                let msr = self.fdc.read_msr();
                if (msr & 0xD0) == 0xD0 || (msr & 0x10) == 0 {
                    break;
                }
                self.fdc.step_cycles(64);
            }
        }
        self.fdc.terminal_count();

        let mut res = [0u8; 7];
        for b in &mut res {
            if (self.fdc.read_msr() & 0xD0) == 0xD0 {
                *b = self.fdc.read_data();
            }
        }
        if (res[0] & 0xC0) == 0 || (res[1] & 0x80) != 0 {
            Ok(())
        } else {
            Err(0xC0)
        }
    }

    /// Exports raw bytes for FDD `drive` (`0`/`1`), restoring `.fdi` header if originally `.fdi`.
    pub fn export_fdd_bytes(&mut self, drive: usize) -> Vec<u8> {
        if drive >= 2 || !self.fdc.is_disk_mounted(drive) {
            return Vec::new();
        }
        let _ = self.fdc.flush_drive(drive);
        if let Some(d88) = self.fdc.d88_image(drive) {
            return d88.to_bytes();
        }
        if let Some(Upd765MediaKind::Raw(geom)) = self.fdc.media_kind(drive) {
            let mut out = Vec::new();
            if let Some(hdr) = &self.fdi_headers[drive] {
                out.extend_from_slice(hdr);
            }
            let sec_size = usize::from(geom.sector_size);
            let n_code = match sec_size {
                128 => 0,
                256 => 1,
                512 => 2,
                1024 => 3,
                _ => 2,
            };
            let mut sec_buf = vec![0u8; sec_size];
            for c in 0..geom.tracks {
                for h in 0..geom.sides {
                    for r in 1..=geom.sectors_per_track {
                        sec_buf.fill(0);
                        let _ =
                            self.upd765_xfer_read(drive as u8, c, h, r, n_code, true, &mut sec_buf);
                        out.extend_from_slice(&sec_buf);
                    }
                }
            }
            return out;
        }
        Vec::new()
    }

    // ---- SASI/IDE HDD0 (Slot 2, CoW WCOV Overlay) ----

    pub fn mount_hdd(&mut self, mut base: Box<dyn BlockStorage>) -> Result<(), CoreError> {
        let geom = probe_hdd_geometry(base.as_mut())?;
        self.hdd0 = Some(CowBlockStorage::new(base));
        self.hdd0_geom = geom;
        Ok(())
    }

    pub fn eject_hdd(&mut self) {
        self.hdd0 = None;
        self.hdd0_geom = HddGeometry::default();
    }

    pub fn hdd_cow_stats(&self) -> CowOverlayStats {
        match &self.hdd0 {
            Some(cow) => cow.stats(),
            None => CowOverlayStats::default(),
        }
    }

    pub fn export_hdd_overlay(&self) -> Vec<u8> {
        self.hdd0
            .as_ref()
            .map(CowBlockStorage::export_overlay_bytes)
            .unwrap_or_default()
    }

    pub fn import_hdd_overlay(&mut self, bytes: &[u8]) -> Result<(), StorageError> {
        match &mut self.hdd0 {
            Some(cow) => cow.import_overlay_bytes(bytes),
            None => Err(StorageError::NotFound(String::from("HDD0 not mounted"))),
        }
    }

    pub fn hdd_read_lba(&mut self, lba: u64, out: &mut [u8]) -> Result<(), StorageError> {
        let Some(cow) = &mut self.hdd0 else {
            return Err(StorageError::NotFound(String::from("HDD0 not mounted")));
        };
        let off = self
            .hdd0_geom
            .header_bytes
            .saturating_add(lba.saturating_mul(u64::from(self.hdd0_geom.sector_size)));
        cow.read_exact_at(off, out)
    }

    pub fn hdd_write_lba(&mut self, lba: u64, data: &[u8]) -> Result<(), StorageError> {
        let Some(cow) = &mut self.hdd0 else {
            return Err(StorageError::NotFound(String::from("HDD0 not mounted")));
        };
        let off = self
            .hdd0_geom
            .header_bytes
            .saturating_add(lba.saturating_mul(u64::from(self.hdd0_geom.sector_size)));
        cow.write_at(off, data)?;
        Ok(())
    }

    // ---- IDE CD-ROM (Slot 3) ----

    pub fn mount_cdrom(&mut self, storage: Box<dyn BlockStorage>) -> Result<(), CoreError> {
        let disc =
            OpenedDisc::open_auto(storage).map_err(|e| CoreError::InvalidMedia(e.to_string()))?;
        self.cdrom = DiscTray::with_disc(Box::new(disc));
        Ok(())
    }

    pub fn eject_cdrom(&mut self) {
        self.cdrom.eject();
    }

    // ---- Hardware FDD (`$90/$92/$94`, `$C8/$CA/$CC`, `$BE`) & IDE (`$640..$64E`) I/O ----

    pub fn read_fdd_port(&mut self, port: u16) -> u8 {
        match port {
            0x90 | 0xC8 => self.fdc.read_msr(),
            0x92 | 0xCA => self.fdc.read_data(),
            0x94 | 0xCC => 0x40 | (self.fdd_ctrl_94 & 0x3F),
            0xBE => self.fdd_mode_be,
            _ => 0xFF,
        }
    }

    pub fn write_fdd_port(&mut self, port: u16, val: u8) {
        match port {
            0x92 | 0xCA => self.fdc.write_data(val),
            0x94 | 0xCC => {
                if (val & 0x80) != 0 {
                    self.fdc.reset();
                }
                if (val & 0x08) != 0 {
                    self.fdc.set_motors(0x03);
                }
                self.fdd_ctrl_94 = val;
            }
            0xBE => self.fdd_mode_be = val,
            _ => {}
        }
    }

    pub fn read_ide_port8(&mut self, port: u16) -> u8 {
        match port {
            0x430 | 0x432 => self.ide.bank_select,
            0x640 => {
                if self.ide.data_pos < self.ide.data_buf.len() {
                    let b = self.ide.data_buf[self.ide.data_pos];
                    self.ide.data_pos += 1;
                    if self.ide.data_pos >= self.ide.data_buf.len() {
                        self.ide.status = 0x50; // DRDY | DSC
                    }
                    b
                } else {
                    0
                }
            }
            0x642 => self.ide.error,
            0x644 => self.ide.sector_count,
            0x646 => self.ide.lba_lo,
            0x648 => self.ide.lba_mid,
            0x64A => self.ide.lba_hi,
            0x64C => self.ide.drive_head,
            0x64E | 0x74C => {
                self.ide.irq_pending = false;
                if self.hdd0.is_some() || self.cdrom.has_disc() {
                    self.ide.status
                } else {
                    0x00
                }
            }
            _ => 0xFF,
        }
    }

    pub fn read_ide_port16(&mut self, port: u16) -> u16 {
        if port == 0x640 {
            let lo = self.read_ide_port8(0x640);
            let hi = self.read_ide_port8(0x640);
            u16::from_le_bytes([lo, hi])
        } else {
            u16::from(self.read_ide_port8(port))
        }
    }

    pub fn write_ide_port8(&mut self, port: u16, val: u8) {
        match port {
            0x430 | 0x432 => self.ide.bank_select = val,
            0x640 => {
                if self.ide.active_cmd == 0x30 && self.ide.data_pos < self.ide.data_buf.len() {
                    self.ide.data_buf[self.ide.data_pos] = val;
                    self.ide.data_pos += 1;
                    if self.ide.data_pos >= self.ide.data_buf.len() {
                        let lba = self.current_ide_lba();
                        let data = self.ide.data_buf.clone();
                        let _ = self.hdd_write_lba(lba, &data);
                        self.ide.status = 0x50;
                        self.ide.irq_pending = true;
                        self.ide.active_cmd = 0;
                    }
                }
            }
            0x642 => self.ide.features = val,
            0x644 => self.ide.sector_count = val,
            0x646 => self.ide.lba_lo = val,
            0x648 => self.ide.lba_mid = val,
            0x64A => self.ide.lba_hi = val,
            0x64C => self.ide.drive_head = val,
            0x64E => self.exec_ide_cmd(val),
            _ => {}
        }
    }

    pub fn write_ide_port16(&mut self, port: u16, val: u16) {
        if port == 0x640 {
            let [lo, hi] = val.to_le_bytes();
            self.write_ide_port8(0x640, lo);
            self.write_ide_port8(0x640, hi);
        } else {
            self.write_ide_port8(port, val as u8);
        }
    }

    fn current_ide_lba(&self) -> u64 {
        if (self.ide.drive_head & 0x40) != 0 {
            u64::from(self.ide.lba_lo)
                | (u64::from(self.ide.lba_mid) << 8)
                | (u64::from(self.ide.lba_hi) << 16)
                | (u64::from(self.ide.drive_head & 0x0F) << 24)
        } else {
            let cyl = u16::from(self.ide.lba_mid) | (u16::from(self.ide.lba_hi) << 8);
            let head = self.ide.drive_head & 0x0F;
            let sect = self.ide.lba_lo.saturating_sub(1);
            self.hdd0_geom.chs_to_lba(cyl, head, sect).unwrap_or(0)
        }
    }

    fn exec_ide_cmd(&mut self, cmd: u8) {
        self.ide.active_cmd = cmd;
        self.ide.error = 0;
        match cmd {
            0x20 | 0x21 => {
                // READ SECTORS
                let count = if self.ide.sector_count == 0 {
                    256usize
                } else {
                    usize::from(self.ide.sector_count)
                };
                let sec_sz = usize::from(self.hdd0_geom.sector_size.max(512));
                let lba = self.current_ide_lba();
                let mut buf = vec![0u8; count * sec_sz];
                if self.hdd_read_lba(lba, &mut buf).is_ok() {
                    self.ide.data_buf = buf;
                    self.ide.data_pos = 0;
                    self.ide.status = 0x58; // DRDY | DSC | DRQ
                    self.ide.irq_pending = true;
                } else {
                    self.ide.error = 0x10;
                    self.ide.status = 0x51;
                }
            }
            0x30 | 0x31 => {
                // WRITE SECTORS
                let count = if self.ide.sector_count == 0 {
                    256usize
                } else {
                    usize::from(self.ide.sector_count)
                };
                let sec_sz = usize::from(self.hdd0_geom.sector_size.max(512));
                self.ide.data_buf = vec![0u8; count * sec_sz];
                self.ide.data_pos = 0;
                self.ide.status = 0x58; // DRDY | DSC | DRQ
            }
            0xEC => {
                // IDENTIFY DEVICE (512-byte ATA identify block)
                let mut id = vec![0u8; 512];
                let set_u16 = |b: &mut [u8], word: usize, v: u16| {
                    let o = word * 2;
                    b[o..o + 2].copy_from_slice(&v.to_le_bytes());
                };
                set_u16(&mut id, 1, self.hdd0_geom.cylinders);
                set_u16(&mut id, 3, self.hdd0_geom.heads);
                set_u16(&mut id, 6, self.hdd0_geom.sectors_per_track);
                let total_lba = self.hdd0_geom.total_sectors().min(u64::from(u32::MAX)) as u32;
                set_u16(&mut id, 60, (total_lba & 0xFFFF) as u16);
                set_u16(&mut id, 61, (total_lba >> 16) as u16);
                self.ide.data_buf = id;
                self.ide.data_pos = 0;
                self.ide.status = 0x58;
                self.ide.irq_pending = true;
            }
            _ => {
                self.ide.status = 0x50;
            }
        }
    }

    pub fn is_slot_dirty(&self, slot_id: u8) -> bool {
        match slot_id {
            0 => self.fdc.is_drive_dirty(0),
            1 => self.fdc.is_drive_dirty(1),
            2 => self.hdd0.as_ref().is_some_and(BlockStorage::is_dirty),
            _ => false,
        }
    }

    pub fn any_dirty(&self) -> bool {
        self.fdc.is_dirty() || self.hdd0.as_ref().is_some_and(BlockStorage::is_dirty)
    }

    pub fn flush_all(&mut self) -> Result<(), CoreError> {
        if self.fdc.is_dirty() {
            self.fdc
                .flush()
                .map_err(|e| CoreError::InvalidState(e.to_string()))?;
        }
        if let Some(cow) = &mut self.hdd0 {
            if cow.is_dirty() {
                cow.flush()?;
            }
        }
        Ok(())
    }

    pub fn save_state(&self) -> Pc98StorageState {
        Pc98StorageState {
            fdc: self.fdc.save_snapshot(),
            fdd_ctrl_94: self.fdd_ctrl_94,
            fdd_mode_be: self.fdd_mode_be,
            fdc_irq_prev: self.fdc_irq_prev,
            read_id_rot: self.read_id_rot,
            ide: self.ide.clone(),
        }
    }

    pub fn load_state(&mut self, state: &Pc98StorageState) -> Result<(), CoreError> {
        self.fdc
            .load_snapshot(&state.fdc)
            .map_err(|e| CoreError::InvalidState(e.to_string()))?;
        self.fdd_ctrl_94 = state.fdd_ctrl_94;
        self.fdd_mode_be = state.fdd_mode_be;
        self.fdc_irq_prev = state.fdc_irq_prev;
        self.read_id_rot = state.read_id_rot;
        self.ide = state.ide.clone();
        Ok(())
    }
}
