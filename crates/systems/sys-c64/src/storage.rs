// SPDX-License-Identifier: MIT
//! Commodore 64 storage, IEC serial bus, and cycle-synced 1541 floppy drive subsystem:
//! - Writable `.d64` (35/40-track) and `.g64` (GCR raw tracks) disk images backed by live
//!   [`BlockStorage`] for `export_media_bytes` and `flush_persistent_storage()` persistence.
//! - Full HLE Fast IEC (`true_drive_1541 = false`): `LOAD`, `SAVE`, `$` directory listing,
//!   BAM allocation, scratch/rename/initialize, and command channel `15` (`U1`/`U2`/`B-R`/`B-W`).
//! - Cycle-synced **Commodore 1541** floppy drive (`true_drive_1541 = true`): dedicated
//!   [`Cpu6502`] @ `1.000 MHz`, 2 KiB Drive RAM, Dual MOS 6522 VIA (`VIA1` `$1800` IEC bus +
//!   `VIA2` `$1C00` stepper/GCR/SOE), GCR 5-bit track encoder/decoder, clean-room 1541 HLE ROM
//!   stub, and seamless BYO `"c64-1541"` (16 KiB) ROM override.
//! - `.t64` instant tape container, `.tap` pulse-accurate datasette, and instant `.prg` loader.

use serde::{Deserialize, Serialize};
use wasmulator_core_api::{BlockStorage, CoreError};
use wasmulator_cpu_6502::{flags as cpu_flags, Bus6502, Cpu6502};

/// Standard 35-track `.d64` image size (`683` sectors × `256` bytes = `174,848` bytes).
pub const D64_35_TRACK_BYTES: usize = 174_848;
/// 35-track `.d64` with 683-byte error info table (`175,531` bytes).
pub const D64_35_TRACK_ERR_BYTES: usize = 175_531;
/// 40-track extended `.d64` size (`768` sectors × `256` bytes = `196,608` bytes).
pub const D64_40_TRACK_BYTES: usize = 196_608;
/// 1541 nominal CPU clock frequency (`1.000 MHz`).
pub const DRIVE_1541_CLOCK_HZ: u32 = 1_000_000;
/// 1541 Drive ROM size (`16 KiB`, `$C000..=$FFFF`).
pub const DRIVE_1541_ROM_BYTES: usize = 16_384;

/// Standard 1541 4-bit -> 5-bit GCR encoding table.
const GCR_ENCODE_NIBBLE: [u8; 16] = [
    0x0A, 0x0B, 0x12, 0x13, 0x0E, 0x0F, 0x16, 0x17, 0x09, 0x19, 0x1A, 0x1B, 0x0D, 0x1D, 0x1E, 0x15,
];

/// Returns the number of 256-byte sectors on 1541 track `track` (`1..=40`).
#[inline]
pub const fn d64_sectors_per_track(track: u8) -> u8 {
    match track {
        1..=17 => 21,
        18..=24 => 19,
        25..=30 => 18,
        31..=40 => 17,
        _ => 0,
    }
}

/// Returns the speed zone (`3` fastest outer .. `0` inner) for 1541 track `track`.
#[inline]
pub const fn d64_speed_zone(track: u8) -> u8 {
    match track {
        1..=17 => 3,
        18..=24 => 2,
        25..=30 => 1,
        _ => 0,
    }
}

/// Computes the linear byte offset of `(track, sector)` in a `.d64` image.
pub fn d64_sector_offset(track: u8, sector: u8, max_tracks: u8) -> Option<usize> {
    if track == 0 || track > max_tracks {
        return None;
    }
    let spt = d64_sectors_per_track(track);
    if sector >= spt {
        return None;
    }
    let mut linear_sector = 0usize;
    for t in 1..track {
        linear_sector += usize::from(d64_sectors_per_track(t));
    }
    linear_sector += usize::from(sector);
    Some(linear_sector * 256)
}

/// Encodes 4 raw bytes into 5 GCR bytes.
fn encode_gcr_quad(src: [u8; 4]) -> [u8; 5] {
    let mut bits: u64 = 0;
    for b in src {
        let hi = u64::from(GCR_ENCODE_NIBBLE[usize::from(b >> 4)]);
        let lo = u64::from(GCR_ENCODE_NIBBLE[usize::from(b & 0x0F)]);
        bits = (bits << 10) | (hi << 5) | lo;
    }
    [
        ((bits >> 32) & 0xFF) as u8,
        ((bits >> 24) & 0xFF) as u8,
        ((bits >> 16) & 0xFF) as u8,
        ((bits >> 8) & 0xFF) as u8,
        (bits & 0xFF) as u8,
    ]
}

/// Mounted floppy disk image (`.d64` or `.g64`) with writable `BlockStorage` backing.
pub struct DiskImage {
    pub is_g64: bool,
    pub max_tracks: u8,
    pub data: Vec<u8>,
    pub g64_tracks: Vec<Vec<u8>>,
    pub dirty: bool,
    pub write_protected: bool,
    backing_storage: Option<Box<dyn BlockStorage>>,
}

impl Default for DiskImage {
    fn default() -> Self {
        Self::empty()
    }
}

impl DiskImage {
    pub fn empty() -> Self {
        Self {
            is_g64: false,
            max_tracks: 0,
            data: Vec::new(),
            g64_tracks: Vec::new(),
            dirty: false,
            write_protected: false,
            backing_storage: None,
        }
    }

    #[inline]
    pub fn is_mounted(&self) -> bool {
        !self.data.is_empty()
    }

    /// Creates a freshly formatted blank 35-track `.d64` disk image with valid BAM & directory.
    pub fn create_blank_d64(disk_name: &str, disk_id: [u8; 2]) -> Vec<u8> {
        let mut data = vec![0u8; D64_35_TRACK_BYTES];
        // BAM at Track 18, Sector 0
        let bam_off = d64_sector_offset(18, 0, 35).unwrap();
        let bam = &mut data[bam_off..bam_off + 256];
        bam[0] = 18; // First directory track
        bam[1] = 1; // First directory sector
        bam[2] = b'A'; // DOS version 'A' (0x41)
        bam[3] = 0x00;

        for track in 1u8..=35 {
            let spt = d64_sectors_per_track(track);
            let entry = 4 + usize::from(track - 1) * 4;
            let mut bitmap: u32 = (1u32 << spt) - 1;
            let mut free = spt;
            if track == 18 {
                // Allocate Sector 0 (BAM) and Sector 1 (first dir sector)
                bitmap &= !0x03;
                free = spt - 2;
            }
            bam[entry] = free;
            bam[entry + 1] = (bitmap & 0xFF) as u8;
            bam[entry + 2] = ((bitmap >> 8) & 0xFF) as u8;
            bam[entry + 3] = ((bitmap >> 16) & 0xFF) as u8;
        }

        // Disk name (16 bytes padded with 0xA0 at $90..$9F)
        bam[0x90..0xAA].fill(0xA0);
        for (i, &b) in disk_name.as_bytes().iter().take(16).enumerate() {
            bam[0x90 + i] = b.to_ascii_uppercase();
        }
        bam[0xA2] = disk_id[0];
        bam[0xA3] = disk_id[1];
        bam[0xA5] = b'2';
        bam[0xA6] = b'A';

        // Directory Track 18, Sector 1: empty end-of-chain
        let dir_off = d64_sector_offset(18, 1, 35).unwrap();
        data[dir_off] = 0x00;
        data[dir_off + 1] = 0xFF;

        data
    }

    /// Mounts a `.d64` or `.g64` image with optional writable [`BlockStorage`] backing.
    pub fn load(
        bytes: Vec<u8>,
        backing: Option<Box<dyn BlockStorage>>,
        write_protected: bool,
    ) -> Result<Self, CoreError> {
        if bytes.len() >= 12 && &bytes[0..8] == b"GCR-1541" {
            let num_tracks = usize::from(bytes[9]).min(84);
            let mut g64_tracks = Vec::with_capacity(num_tracks);
            for ht in 0..num_tracks {
                let off_pos = 12 + ht * 4;
                if off_pos + 4 > bytes.len() {
                    g64_tracks.push(Vec::new());
                    continue;
                }
                let trk_off = u32::from_le_bytes([
                    bytes[off_pos],
                    bytes[off_pos + 1],
                    bytes[off_pos + 2],
                    bytes[off_pos + 3],
                ]) as usize;
                if trk_off == 0 || trk_off + 2 > bytes.len() {
                    g64_tracks.push(Vec::new());
                } else {
                    let trk_len = u16::from_le_bytes([bytes[trk_off], bytes[trk_off + 1]]) as usize;
                    let end = (trk_off + 2 + trk_len).min(bytes.len());
                    g64_tracks.push(bytes[trk_off + 2..end].to_vec());
                }
            }
            return Ok(Self {
                is_g64: true,
                max_tracks: (num_tracks / 2).max(35) as u8,
                data: bytes,
                g64_tracks,
                dirty: false,
                write_protected,
                backing_storage: backing,
            });
        }

        let max_tracks = if bytes.len() >= D64_40_TRACK_BYTES {
            40
        } else if bytes.len() >= D64_35_TRACK_BYTES {
            35
        } else {
            return Err(CoreError::InvalidMedia(format!(
                "unsupported .d64/.g64 image size {} bytes (expected >= {D64_35_TRACK_BYTES} or GCR-1541)",
                bytes.len()
            )));
        };

        Ok(Self {
            is_g64: false,
            max_tracks,
            data: bytes,
            g64_tracks: Vec::new(),
            dirty: false,
            write_protected,
            backing_storage: backing,
        })
    }

    pub fn read_sector(&self, track: u8, sector: u8) -> Option<&[u8]> {
        if self.is_g64 || self.data.is_empty() {
            return None;
        }
        let off = d64_sector_offset(track, sector, self.max_tracks)?;
        self.data.get(off..off + 256)
    }

    pub fn write_sector(&mut self, track: u8, sector: u8, src: &[u8; 256]) -> bool {
        if self.is_g64 || self.write_protected || self.data.is_empty() {
            return false;
        }
        let Some(off) = d64_sector_offset(track, sector, self.max_tracks) else {
            return false;
        };
        if off + 256 > self.data.len() {
            return false;
        }
        self.data[off..off + 256].copy_from_slice(src);
        self.dirty = true;
        true
    }

    /// Generates raw GCR track bytes for `half_track` (`0..84`) for cycle-synced 1541 head reads.
    pub fn build_gcr_track(&self, half_track: u8) -> Vec<u8> {
        if self.is_g64 {
            return self
                .g64_tracks
                .get(usize::from(half_track))
                .cloned()
                .unwrap_or_else(|| vec![0x55; 7692]);
        }
        let track = (half_track / 2) + 1;
        let spt = d64_sectors_per_track(track);
        if spt == 0 || self.data.is_empty() {
            return vec![0x55; 7692];
        }
        let (id1, id2) = self
            .read_sector(18, 0)
            .map_or((b'0', b'0'), |bam| (bam[0xA2], bam[0xA3]));

        let mut gcr = Vec::with_capacity(7928);
        for sector in 0..spt {
            let Some(sec_bytes) = self.read_sector(track, sector) else {
                continue;
            };
            // Header sync (5 × 0xFF)
            gcr.extend_from_slice(&[0xFF; 5]);
            let hdr_csum = sector ^ track ^ id2 ^ id1;
            gcr.extend_from_slice(&encode_gcr_quad([0x08, hdr_csum, sector, track]));
            gcr.extend_from_slice(&encode_gcr_quad([id2, id1, 0x0F, 0x0F]));
            // Header gap
            gcr.extend_from_slice(&[0x55; 9]);
            // Data sync
            gcr.extend_from_slice(&[0xFF; 5]);
            let mut data_csum = 0u8;
            for &b in sec_bytes {
                data_csum ^= b;
            }
            // Data block: 0x07 + 256 bytes + checksum + 0x00 + 0x00 = 260 bytes = 65 quads
            let mut block = [0u8; 260];
            block[0] = 0x07;
            block[1..257].copy_from_slice(sec_bytes);
            block[257] = data_csum;
            block[258] = 0x00;
            block[259] = 0x00;
            for chunk in block.chunks_exact(4) {
                gcr.extend_from_slice(&encode_gcr_quad([chunk[0], chunk[1], chunk[2], chunk[3]]));
            }
            // Inter-sector tail gap
            gcr.extend_from_slice(&[0x55; 12]);
        }
        if gcr.is_empty() {
            gcr.resize(7692, 0x55);
        }
        gcr
    }

    /// Reads the CBM DOS BAM free-sector bitmap to allocate one free sector.
    fn allocate_free_sector(&mut self) -> Option<(u8, u8)> {
        let bam_off = d64_sector_offset(18, 0, self.max_tracks)?;
        // Search tracks outward from 17 down to 1, then 19..=max_tracks (skipping track 18 dir)
        let order: Vec<u8> = (1..=17u8)
            .rev()
            .chain(19..=self.max_tracks.min(35))
            .collect();
        for track in order {
            let entry = bam_off + 4 + usize::from(track - 1) * 4;
            if self.data[entry] == 0 {
                continue;
            }
            let spt = d64_sectors_per_track(track);
            let mut bitmap = u32::from(self.data[entry + 1])
                | (u32::from(self.data[entry + 2]) << 8)
                | (u32::from(self.data[entry + 3]) << 16);
            for sec in 0..spt {
                if (bitmap & (1u32 << sec)) != 0 {
                    bitmap &= !(1u32 << sec);
                    self.data[entry] = self.data[entry].saturating_sub(1);
                    self.data[entry + 1] = (bitmap & 0xFF) as u8;
                    self.data[entry + 2] = ((bitmap >> 8) & 0xFF) as u8;
                    self.data[entry + 3] = ((bitmap >> 16) & 0xFF) as u8;
                    self.dirty = true;
                    return Some((track, sec));
                }
            }
        }
        None
    }

    fn free_sector_in_bam(&mut self, track: u8, sector: u8) {
        if track == 0 || track > 35 || sector >= d64_sectors_per_track(track) {
            return;
        }
        let Some(bam_off) = d64_sector_offset(18, 0, self.max_tracks) else {
            return;
        };
        let entry = bam_off + 4 + usize::from(track - 1) * 4;
        let mut bitmap = u32::from(self.data[entry + 1])
            | (u32::from(self.data[entry + 2]) << 8)
            | (u32::from(self.data[entry + 3]) << 16);
        if (bitmap & (1u32 << sector)) == 0 {
            bitmap |= 1u32 << sector;
            self.data[entry] = self.data[entry].saturating_add(1);
            self.data[entry + 1] = (bitmap & 0xFF) as u8;
            self.data[entry + 2] = ((bitmap >> 8) & 0xFF) as u8;
            self.data[entry + 3] = ((bitmap >> 16) & 0xFF) as u8;
            self.dirty = true;
        }
    }

    /// Matches a CBM DOS filename pattern (supports `*` and `?` wildcards).
    fn match_cbm_name(entry_name: &[u8], pattern: &str) -> bool {
        let mut pat = pattern.trim();
        if let Some(rest) = pat.strip_prefix("0:") {
            pat = rest;
        }
        if pat.is_empty() || pat == "*" {
            return true;
        }
        let name_end = entry_name
            .iter()
            .position(|&b| b == 0xA0 || b == 0x00)
            .unwrap_or(entry_name.len());
        let name = &entry_name[..name_end];
        let pat_bytes = pat.as_bytes();
        let mut ni = 0usize;
        let mut pi = 0usize;
        while pi < pat_bytes.len() {
            match pat_bytes[pi] {
                b'*' => return true,
                b'?' => {
                    if ni >= name.len() {
                        return false;
                    }
                    ni += 1;
                    pi += 1;
                }
                c => {
                    if ni >= name.len() || !name[ni].eq_ignore_ascii_case(&c) {
                        return false;
                    }
                    ni += 1;
                    pi += 1;
                }
            }
        }
        ni == name.len()
    }

    /// Lists directory entries as `(name, file_type, start_track, start_sector, blocks)`.
    pub fn list_entries(&self) -> Vec<(String, u8, u8, u8, u16)> {
        let mut entries = Vec::new();
        if self.is_g64 || self.data.is_empty() {
            return entries;
        }
        let mut trk = 18u8;
        let mut sec = 1u8;
        let mut guard = 0u8;
        while trk != 0 && guard < 24 {
            guard += 1;
            let Some(sector) = self.read_sector(trk, sec) else {
                break;
            };
            let next_t = sector[0];
            let next_s = sector[1];
            for slot in 0..8 {
                let base = slot * 32;
                let ftype = sector[base + 2];
                if (ftype & 0x80) != 0 && (ftype & 0x07) != 0 {
                    let st = sector[base + 3];
                    let ss = sector[base + 4];
                    let raw_name = &sector[base + 5..base + 21];
                    let end = raw_name
                        .iter()
                        .position(|&b| b == 0xA0 || b == 0x00)
                        .unwrap_or(16);
                    let name = String::from_utf8_lossy(&raw_name[..end]).to_string();
                    let blocks = u16::from_le_bytes([sector[base + 30], sector[base + 31]]);
                    entries.push((name, ftype & 0x07, st, ss, blocks));
                }
            }
            trk = next_t;
            sec = next_s;
        }
        entries
    }

    /// Generates a C64 BASIC directory listing PRG (`LOAD "$",8`) starting at `$0801`.
    pub fn build_directory_prg(&self) -> Vec<u8> {
        let mut prg = Vec::with_capacity(512);
        prg.extend_from_slice(&0x0801u16.to_le_bytes()); // Load address $0801
        let mut addr: u16 = 0x0801;

        let disk_title = self
            .read_sector(18, 0)
            .map(|bam| {
                let end = bam[0x90..0xA0]
                    .iter()
                    .position(|&b| b == 0xA0 || b == 0x00)
                    .unwrap_or(16);
                String::from_utf8_lossy(&bam[0x90..0x90 + end]).to_string()
            })
            .unwrap_or_else(|| String::from("WASMULATOR"));

        let push_line = |out: &mut Vec<u8>, cur_addr: &mut u16, line_no: u16, text: &str| {
            let next_addr = cur_addr.wrapping_add(5 + text.len() as u16);
            out.extend_from_slice(&next_addr.to_le_bytes());
            out.extend_from_slice(&line_no.to_le_bytes());
            out.extend_from_slice(text.as_bytes());
            out.push(0x00);
            *cur_addr = next_addr;
        };

        push_line(&mut prg, &mut addr, 0, &format!("\"{disk_title}\" 00 2A"));
        for (name, ftype, _, _, blocks) in self.list_entries() {
            let kind = match ftype {
                1 => "SEQ",
                2 => "PRG",
                3 => "USR",
                4 => "REL",
                _ => "DEL",
            };
            push_line(&mut prg, &mut addr, blocks, &format!(" \"{name}\" {kind}"));
        }
        let free_blocks: u16 = self
            .read_sector(18, 0)
            .map(|bam| {
                (1u8..=35)
                    .filter(|&t| t != 18)
                    .map(|t| u16::from(bam[4 + usize::from(t - 1) * 4]))
                    .sum()
            })
            .unwrap_or(0);
        push_line(&mut prg, &mut addr, free_blocks, "BLOCKS FREE.");
        prg.extend_from_slice(&[0x00, 0x00]); // End of BASIC program
        prg
    }

    /// Loads a file matching `pattern` (or `$` directory) from the `.d64` image.
    pub fn load_file(&self, pattern: &str) -> Option<Vec<u8>> {
        if pattern.starts_with('$') {
            return Some(self.build_directory_prg());
        }
        if self.is_g64 || self.data.is_empty() {
            return None;
        }
        let mut trk = 18u8;
        let mut sec = 1u8;
        let mut guard = 0u8;
        let mut found: Option<(u8, u8)> = None;
        while trk != 0 && guard < 24 {
            guard += 1;
            let sector = self.read_sector(trk, sec)?;
            let next_t = sector[0];
            let next_s = sector[1];
            for slot in 0..8 {
                let base = slot * 32;
                let ftype = sector[base + 2];
                if (ftype & 0x80) != 0
                    && (ftype & 0x07) != 0
                    && Self::match_cbm_name(&sector[base + 5..base + 21], pattern)
                {
                    found = Some((sector[base + 3], sector[base + 4]));
                    break;
                }
            }
            if found.is_some() {
                break;
            }
            trk = next_t;
            sec = next_s;
        }

        let (mut ft, mut fs) = found?;
        let mut out = Vec::new();
        let mut sec_guard = 0u16;
        while ft != 0 && sec_guard < 768 {
            sec_guard += 1;
            let sector = self.read_sector(ft, fs)?;
            let nt = sector[0];
            let ns = sector[1];
            if nt == 0 {
                let last_idx = usize::from(ns).clamp(1, 255);
                out.extend_from_slice(&sector[2..=last_idx]);
                break;
            } else {
                out.extend_from_slice(&sector[2..256]);
                ft = nt;
                fs = ns;
            }
        }
        Some(out)
    }

    /// Saves a PRG file (`data` including 2-byte load address) into the `.d64` image and marks dirty.
    pub fn save_file(&mut self, raw_name: &str, data: &[u8]) -> Result<(), String> {
        if self.is_g64 || self.data.is_empty() {
            return Err(String::from("no writable .d64 disk mounted"));
        }
        if self.write_protected {
            return Err(String::from("disk is write protected"));
        }
        let mut name = raw_name.trim();
        let overwrite = if let Some(rest) = name.strip_prefix('@') {
            name = rest;
            true
        } else {
            false
        };
        if let Some(rest) = name.strip_prefix("0:") {
            name = rest;
        }
        if name.is_empty() {
            return Err(String::from("empty filename"));
        }
        if overwrite {
            let _ = self.scratch_file(name);
        }

        // Allocate sectors for payload (254 bytes per sector)
        let chunks: Vec<&[u8]> = if data.is_empty() {
            vec![&[]]
        } else {
            data.chunks(254).collect()
        };
        let mut chain = Vec::with_capacity(chunks.len());
        for _ in 0..chunks.len() {
            let Some(ts) = self.allocate_free_sector() else {
                // Roll back allocated sectors on disk-full
                for (t, s) in chain {
                    self.free_sector_in_bam(t, s);
                }
                return Err(String::from("72, DISK FULL,00,00"));
            };
            chain.push(ts);
        }

        for (i, chunk) in chunks.iter().enumerate() {
            let (t, s) = chain[i];
            let mut sec_buf = [0u8; 256];
            if i + 1 < chain.len() {
                sec_buf[0] = chain[i + 1].0;
                sec_buf[1] = chain[i + 1].1;
            } else {
                sec_buf[0] = 0x00;
                sec_buf[1] = (chunk.len() + 1).min(255) as u8;
            }
            sec_buf[2..2 + chunk.len()].copy_from_slice(chunk);
            self.write_sector(t, s, &sec_buf);
        }

        // Insert directory entry in Track 18 Sector 1+
        let mut dir_t = 18u8;
        let mut dir_s = 1u8;
        let mut placed = false;
        for _ in 0..18 {
            let Some(dir_off) = d64_sector_offset(dir_t, dir_s, self.max_tracks) else {
                break;
            };
            for slot in 0..8 {
                let base = dir_off + slot * 32;
                if self.data[base + 2] == 0x00 {
                    self.data[base + 2] = 0x82; // Closed PRG
                    self.data[base + 3] = chain[0].0;
                    self.data[base + 4] = chain[0].1;
                    self.data[base + 5..base + 21].fill(0xA0);
                    for (idx, &b) in name.as_bytes().iter().take(16).enumerate() {
                        self.data[base + 5 + idx] = b.to_ascii_uppercase();
                    }
                    let blocks = (chain.len() as u16).to_le_bytes();
                    self.data[base + 30] = blocks[0];
                    self.data[base + 31] = blocks[1];
                    self.dirty = true;
                    placed = true;
                    break;
                }
            }
            if placed {
                break;
            }
            let nt = self.data[dir_off];
            let ns = self.data[dir_off + 1];
            if nt == 0 {
                // Allocate next directory sector on Track 18
                if dir_s + 1 < d64_sectors_per_track(18) {
                    let next_s = dir_s + 1;
                    self.data[dir_off] = 18;
                    self.data[dir_off + 1] = next_s;
                    if let Some(next_off) = d64_sector_offset(18, next_s, self.max_tracks) {
                        self.data[next_off..next_off + 256].fill(0);
                        self.data[next_off + 1] = 0xFF;
                    }
                    dir_s = next_s;
                } else {
                    break;
                }
            } else {
                dir_t = nt;
                dir_s = ns;
            }
        }

        if !placed {
            return Err(String::from("72, DIRECTORY FULL,00,00"));
        }
        Ok(())
    }

    /// Scratches files matching `pattern` from the `.d64` image and frees their BAM sectors.
    pub fn scratch_file(&mut self, pattern: &str) -> u8 {
        if self.is_g64 || self.write_protected || self.data.is_empty() {
            return 0;
        }
        let mut scratched = 0u8;
        let mut dir_t = 18u8;
        let mut dir_s = 1u8;
        let mut to_free: Vec<(u8, u8)> = Vec::new();
        for _ in 0..18 {
            let Some(dir_off) = d64_sector_offset(dir_t, dir_s, self.max_tracks) else {
                break;
            };
            let nt = self.data[dir_off];
            let ns = self.data[dir_off + 1];
            for slot in 0..8 {
                let base = dir_off + slot * 32;
                let ftype = self.data[base + 2];
                if (ftype & 0x80) != 0
                    && Self::match_cbm_name(&self.data[base + 5..base + 21], pattern)
                {
                    let mut ft = self.data[base + 3];
                    let mut fs = self.data[base + 4];
                    self.data[base + 2] = 0x00;
                    self.dirty = true;
                    scratched = scratched.saturating_add(1);
                    let mut g = 0u16;
                    while ft != 0 && g < 768 {
                        g += 1;
                        to_free.push((ft, fs));
                        if let Some(off) = d64_sector_offset(ft, fs, self.max_tracks) {
                            ft = self.data[off];
                            fs = self.data[off + 1];
                        } else {
                            break;
                        }
                    }
                }
            }
            if nt == 0 {
                break;
            }
            dir_t = nt;
            dir_s = ns;
        }
        for (t, s) in to_free {
            self.free_sector_in_bam(t, s);
        }
        scratched
    }

    /// Exports the full live disk image bytes (`.d64` or `.g64`).
    pub fn export_bytes(&self) -> Vec<u8> {
        self.data.clone()
    }

    /// Flushes dirty disk writes back to the attached writable [`BlockStorage`].
    pub fn flush_persistent_storage(&mut self) -> Result<(), CoreError> {
        if !self.dirty {
            return Ok(());
        }
        if let Some(storage) = self.backing_storage.as_mut() {
            if storage.is_writable() {
                let len = (storage.len() as usize).min(self.data.len());
                if len > 0 {
                    storage.write_at(0, &self.data[..len])?;
                }
                storage.flush()?;
            }
        }
        self.dirty = false;
        Ok(())
    }
}

// =============================================================================
// MOS 6522 VIA (Dual VIA inside Commodore 1541 Floppy Drive)
// =============================================================================

/// Cycle-accurate MOS 6522 Versatile Interface Adapter (`VIA1` `$1800` & `VIA2` `$1C00` on 1541).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Via6522 {
    pub ora: u8,
    pub orb: u8,
    pub ddra: u8,
    pub ddrb: u8,
    pub t1c: u16,
    pub t1l: u16,
    pub t1_running: bool,
    pub t2c: u16,
    pub t2l_lo: u8,
    pub t2_running: bool,
    pub sr: u8,
    pub acr: u8,
    pub pcr: u8,
    pub ifr: u8,
    pub ier: u8,
    ca1_prev: bool,
}

impl Default for Via6522 {
    fn default() -> Self {
        Self::new()
    }
}

impl Via6522 {
    pub fn new() -> Self {
        Self {
            ora: 0,
            orb: 0,
            ddra: 0,
            ddrb: 0,
            t1c: 0xFFFF,
            t1l: 0xFFFF,
            t1_running: false,
            t2c: 0xFFFF,
            t2l_lo: 0xFF,
            t2_running: false,
            sr: 0,
            acr: 0,
            pcr: 0,
            ifr: 0,
            ier: 0,
            ca1_prev: false,
        }
    }

    pub fn reset(&mut self) {
        *self = Self::new();
    }

    #[inline]
    pub const fn irq_out(&self) -> bool {
        (self.ifr & self.ier & 0x7F) != 0
    }

    #[inline]
    pub const fn port_b_out(&self) -> u8 {
        self.orb | !self.ddrb
    }

    #[inline]
    pub fn set_ca1(&mut self, level: bool) {
        let positive_edge = (self.pcr & 0x01) != 0;
        let triggered = if positive_edge {
            !self.ca1_prev && level
        } else {
            self.ca1_prev && !level
        };
        if triggered {
            self.ifr |= 0x02;
        }
        self.ca1_prev = level;
    }

    pub fn peek(&self, reg: u8, ext_pa: u8, ext_pb: u8) -> u8 {
        match reg & 0x0F {
            0x00 => (self.orb & self.ddrb) | (ext_pb & !self.ddrb),
            0x01 | 0x0F => (self.ora & self.ddra) | (ext_pa & !self.ddra),
            0x02 => self.ddrb,
            0x03 => self.ddra,
            0x04 => (self.t1c & 0xFF) as u8,
            0x05 => (self.t1c >> 8) as u8,
            0x06 => (self.t1l & 0xFF) as u8,
            0x07 => (self.t1l >> 8) as u8,
            0x08 => (self.t2c & 0xFF) as u8,
            0x09 => (self.t2c >> 8) as u8,
            0x0A => self.sr,
            0x0B => self.acr,
            0x0C => self.pcr,
            0x0D => (self.ifr & 0x7F) | if self.irq_out() { 0x80 } else { 0x00 },
            0x0E => self.ier | 0x80,
            _ => 0xFF,
        }
    }

    pub fn read(&mut self, reg: u8, ext_pa: u8, ext_pb: u8) -> u8 {
        let r = reg & 0x0F;
        let val = self.peek(r, ext_pa, ext_pb);
        match r {
            0x00 => self.ifr &= !0x18, // Clear CB1/CB2
            0x01 => self.ifr &= !0x03, // Clear CA1/CA2
            0x04 => self.ifr &= !0x40, // Clear T1
            0x08 => self.ifr &= !0x20, // Clear T2
            0x0A => self.ifr &= !0x04, // Clear SR
            _ => {}
        }
        val
    }

    pub fn write(&mut self, reg: u8, val: u8) {
        match reg & 0x0F {
            0x00 => {
                self.orb = val;
                self.ifr &= !0x18;
            }
            0x01 => {
                self.ora = val;
                self.ifr &= !0x03;
            }
            0x02 => self.ddrb = val,
            0x03 => self.ddra = val,
            0x04 | 0x06 => {
                self.t1l = (self.t1l & 0xFF00) | u16::from(val);
            }
            0x05 => {
                self.t1l = (self.t1l & 0x00FF) | (u16::from(val) << 8);
                self.t1c = self.t1l;
                self.t1_running = true;
                self.ifr &= !0x40;
            }
            0x07 => {
                self.t1l = (self.t1l & 0x00FF) | (u16::from(val) << 8);
                self.ifr &= !0x40;
            }
            0x08 => self.t2l_lo = val,
            0x09 => {
                self.t2c = (u16::from(val) << 8) | u16::from(self.t2l_lo);
                self.t2_running = true;
                self.ifr &= !0x20;
            }
            0x0A => {
                self.sr = val;
                self.ifr &= !0x04;
            }
            0x0B => self.acr = val,
            0x0C => self.pcr = val,
            0x0D => self.ifr &= !(val & 0x7F),
            0x0E => {
                if (val & 0x80) != 0 {
                    self.ier |= val & 0x7F;
                } else {
                    self.ier &= !(val & 0x7F);
                }
            }
            0x0F => self.ora = val,
            _ => {}
        }
    }

    #[inline]
    pub fn step_cycle(&mut self) {
        if self.t1_running {
            if self.t1c == 0 {
                self.ifr |= 0x40;
                self.t1c = self.t1l;
                if (self.acr & 0x40) == 0 {
                    self.t1_running = false;
                }
            } else {
                self.t1c -= 1;
            }
        }
        if self.t2_running && (self.acr & 0x20) == 0 {
            if self.t2c == 0 {
                self.ifr |= 0x20;
                self.t2_running = false;
                self.t2c = 0xFFFF;
            } else {
                self.t2c -= 1;
            }
        }
    }
}

/// Builds a 100% clean-room 16 KiB Commodore 1541 HLE firmware stub (`$C000..=$FFFF`)
/// executed natively on the 1541's own `Cpu6502` when no BYO `"c64-1541"` ROM is mounted.
pub fn build_clean_room_1541_rom() -> Vec<u8> {
    let mut rom = vec![0xEAu8; DRIVE_1541_ROM_BYTES];
    // Reset entry at $E000 (offset $2000): configure VIA1/VIA2 IEC & drive ports and run IEC service loop
    let code: &[u8] = &[
        0x78, // SEI
        0xD8, // CLD
        0xA2, 0xFF, // LDX #$FF
        0x9A, // TXS
        // VIA1 DDRB ($1802) = $1A (PB1 DATA_OUT, PB3 CLK_OUT, PB4 ATN_ACK outputs)
        0xA9, 0x1A, 0x8D, 0x02, 0x18,
        // VIA1 ORB ($1800) = $00 (ATN_ACK=0 while idle so hardware XOR pulls DATA low on ATN!)
        0xA9, 0x00, 0x8D, 0x00, 0x18,
        // VIA2 DDRB ($1C02) = $6F (stepper, motor, LED, bitrate outputs)
        0xA9, 0x6F, 0x8D, 0x02, 0x1C, // VIA2 ORB ($1C00) = $00 (motor off, LED off)
        0xA9, 0x00, 0x8D, 0x00, 0x1C,
        // VIA1 Timer 1 heartbeat @ 10000 cycles ($2710) continuous
        0xA9, 0x40, 0x8D, 0x0B, 0x18, // ACR = continuous T1
        0xA9, 0x10, 0x8D, 0x04, 0x18, // T1C_L = $10
        0xA9, 0x27, 0x8D, 0x05, 0x18, // T1C_H = $27
        // Main IEC polling loop at $E028:
        0xAD, 0x00, 0x18, // LDA $1800 (poll VIA1 IEC bus)
        0x29, 0x80, // AND #$80 (ATN active?)
        0xF0, 0x05, // BEQ +5 (no ATN)
        0xEE, 0x00, 0x02, // INC $0200 (count ATN pulses seen in Drive RAM)
        0x18, 0x90, 0x03, // CLC; BCC +3
        0xEE, 0x01, 0x02, // INC $0201 (count idle ticks in Drive RAM)
        0x4C, 0x28, 0xE0, // JMP $E028
    ];
    let reset_off = 0x2000usize;
    rom[reset_off..reset_off + code.len()].copy_from_slice(code);

    // IRQ/NMI stub at $E100: RTI
    rom[0x2100] = 0x40;

    // 6502 Vectors at $FFFA..=$FFFF (offsets $3FFA..=$3FFF)
    rom[0x3FFA] = 0x00;
    rom[0x3FFB] = 0xE1; // NMI -> $E100
    rom[0x3FFC] = 0x00;
    rom[0x3FFD] = 0xE0; // RESET -> $E000
    rom[0x3FFE] = 0x00;
    rom[0x3FFF] = 0xE1; // IRQ -> $E100
    rom
}

/// Internal memory bus for the Commodore 1541's own `Cpu6502`.
struct Drive1541Bus<'a> {
    ram: &'a mut [u8; 2048],
    rom: &'a [u8],
    via1: &'a mut Via6522,
    via2: &'a mut Via6522,
    c64_atn_low: bool,
    c64_clk_low: bool,
    c64_data_low: bool,
    half_track: &'a mut u8,
    stepper_phase: &'a mut u8,
    gcr_track: &'a mut Vec<u8>,
    gcr_pos: &'a mut usize,
    gcr_byte: &'a mut u8,
    byte_ready: &'a mut bool,
    sync_found: &'a mut bool,
    gcr_bit_accum: &'a mut u16,
    disk: &'a DiskImage,
    cpu_set_v: &'a mut bool,
}

impl Drive1541Bus<'_> {
    #[inline]
    fn via1_ext_pb(&self) -> u8 {
        let drive_clk_low = (self.via1.orb & self.via1.ddrb & 0x08) != 0;
        let drive_data_out = (self.via1.orb & self.via1.ddrb & 0x02) != 0;
        let atn_ack = (self.via1.orb & self.via1.ddrb & 0x10) != 0;
        // Hardware 1541 XOR gate: if ATN != ATN_ACK, drive pulls DATA low automatically!
        let drive_data_low = drive_data_out || (self.c64_atn_low != atn_ack);
        let bus_clk_low = self.c64_clk_low || drive_clk_low;
        let bus_data_low = self.c64_data_low || drive_data_low;

        // Device #8 (`PB5=0, PB6=0`)
        let mut pb = 0x00u8;
        if bus_data_low {
            pb |= 0x01; // PB0: DATA IN (1 = bus low on 1541 inverted buffer)
        }
        if bus_clk_low {
            pb |= 0x04; // PB2: CLK IN (1 = bus low)
        }
        if self.c64_atn_low {
            pb |= 0x80; // PB7: ATN IN (1 = bus low)
        }
        pb
    }

    #[inline]
    fn via2_ext_pb(&self) -> u8 {
        let mut pb = 0x10u8; // Bit 4: write protect (1 = writable, 0 = protected)
        if self.disk.write_protected {
            pb &= !0x10;
        }
        if !*self.sync_found {
            pb |= 0x80; // Bit 7: SYNC (active-low: 0 = SYNC detected, 1 = no sync)
        }
        pb
    }

    fn step_hardware_cycle(&mut self) {
        self.via1.set_ca1(self.c64_atn_low);
        self.via1.step_cycle();
        self.via2.step_cycle();

        // Advance spindle rotation if VIA2 PB2 (motor) is on and a disk is mounted
        let motor_on = (self.via2.orb & self.via2.ddrb & 0x04) != 0;
        if motor_on && self.disk.is_mounted() {
            if self.gcr_track.is_empty() {
                *self.gcr_track = self.disk.build_gcr_track(*self.half_track);
                *self.gcr_pos = 0;
            }
            let zone = (self.via2.orb >> 5) & 0x03;
            let cycles_per_byte: u16 = match zone {
                3 => 26,
                2 => 28,
                1 => 30,
                _ => 32,
            };
            *self.gcr_bit_accum = self.gcr_bit_accum.wrapping_add(1);
            if *self.gcr_bit_accum >= cycles_per_byte {
                *self.gcr_bit_accum = 0;
                if !self.gcr_track.is_empty() {
                    let b = self.gcr_track[*self.gcr_pos % self.gcr_track.len()];
                    *self.gcr_pos = (*self.gcr_pos + 1) % self.gcr_track.len();
                    *self.gcr_byte = b;
                    *self.sync_found = b == 0xFF;
                    *self.byte_ready = true;
                    // SOE (VIA2 CA2 output high: PCR bits 3..1 == 111) sets 6502 Overflow flag V
                    if (self.via2.pcr & 0x0E) == 0x0E {
                        *self.cpu_set_v = true;
                    }
                }
            }
        }
    }
}

impl Bus6502 for Drive1541Bus<'_> {
    fn on_cycle(&mut self) {
        self.step_hardware_cycle();
    }

    fn read(&mut self, addr: u16) -> u8 {
        match addr {
            0x0000..=0x17FF => self.ram[usize::from(addr & 0x07FF)],
            0x1800..=0x1BFF => {
                let pb = self.via1_ext_pb();
                self.via1.read((addr & 0x0F) as u8, 0xFF, pb)
            }
            0x1C00..=0x1FFF => {
                let pb = self.via2_ext_pb();
                if (addr & 0x0F) == 0x01 || (addr & 0x0F) == 0x0F {
                    *self.byte_ready = false;
                }
                self.via2.read((addr & 0x0F) as u8, *self.gcr_byte, pb)
            }
            0x8000..=0xFFFF => {
                let off = usize::from(addr & 0x3FFF);
                self.rom.get(off).copied().unwrap_or(0xFF)
            }
            _ => 0xFF,
        }
    }

    fn write(&mut self, addr: u16, val: u8) {
        match addr {
            0x0000..=0x17FF => self.ram[usize::from(addr & 0x07FF)] = val,
            0x1800..=0x1BFF => self.via1.write((addr & 0x0F) as u8, val),
            0x1C00..=0x1FFF => {
                let r = (addr & 0x0F) as u8;
                self.via2.write(r, val);
                if r == 0x00 {
                    // Check stepper motor phase change (`PB0..1`)
                    let new_phase = val & 0x03;
                    let diff = new_phase.wrapping_sub(*self.stepper_phase) & 0x03;
                    if diff == 1 && *self.half_track < 83 {
                        *self.half_track += 1;
                        self.gcr_track.clear();
                    } else if diff == 3 && *self.half_track > 0 {
                        *self.half_track -= 1;
                        self.gcr_track.clear();
                    }
                    *self.stepper_phase = new_phase;
                }
            }
            _ => {}
        }
    }

    fn peek(&self, addr: u16) -> u8 {
        match addr {
            0x0000..=0x17FF => self.ram[usize::from(addr & 0x07FF)],
            0x1800..=0x1BFF => self
                .via1
                .peek((addr & 0x0F) as u8, 0xFF, self.via1_ext_pb()),
            0x1C00..=0x1FFF => {
                self.via2
                    .peek((addr & 0x0F) as u8, *self.gcr_byte, self.via2_ext_pb())
            }
            0x8000..=0xFFFF => self
                .rom
                .get(usize::from(addr & 0x3FFF))
                .copied()
                .unwrap_or(0xFF),
            _ => 0xFF,
        }
    }
}

/// Serializable state of the cycle-synced Commodore 1541 drive.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Drive1541State {
    pub enabled: bool,
    pub cpu_bytes: [u8; 20],
    pub ram: Vec<u8>,
    pub via1: Via6522,
    pub via2: Via6522,
    pub half_track: u8,
    pub stepper_phase: u8,
    pub gcr_pos: usize,
    pub gcr_byte: u8,
    pub byte_ready: bool,
    pub sync_found: bool,
    pub gcr_bit_accum: u16,
    pub clock_accum: u64,
}

/// Cycle-synced Commodore 1541 floppy drive (dedicated `Cpu6502` + Dual VIA 6522 + GCR head).
pub struct Drive1541 {
    pub enabled: bool,
    pub cpu: Cpu6502,
    pub ram: [u8; 2048],
    pub via1: Via6522,
    pub via2: Via6522,
    pub rom: Vec<u8>,
    pub has_byo_rom: bool,
    pub half_track: u8,
    pub stepper_phase: u8,
    pub gcr_track: Vec<u8>,
    pub gcr_pos: usize,
    pub gcr_byte: u8,
    pub byte_ready: bool,
    pub sync_found: bool,
    pub gcr_bit_accum: u16,
    pub clock_accum: u64,
    pub iec_atn_low: bool,
    pub iec_clk_low: bool,
    pub iec_data_low: bool,
}

impl Default for Drive1541 {
    fn default() -> Self {
        Self::new()
    }
}

impl Drive1541 {
    pub fn new() -> Self {
        let mut drv = Self {
            enabled: false,
            cpu: Cpu6502::new_6502(),
            ram: [0u8; 2048],
            via1: Via6522::new(),
            via2: Via6522::new(),
            rom: build_clean_room_1541_rom(),
            has_byo_rom: false,
            half_track: 34, // Track 18 (directory track)
            stepper_phase: 0,
            gcr_track: Vec::new(),
            gcr_pos: 0,
            gcr_byte: 0,
            byte_ready: false,
            sync_found: false,
            gcr_bit_accum: 0,
            clock_accum: 0,
            iec_atn_low: false,
            iec_clk_low: false,
            iec_data_low: false,
        };
        drv.reset(&DiskImage::empty());
        drv
    }

    pub fn set_byo_rom(&mut self, rom: Option<Vec<u8>>, disk: &DiskImage) {
        match rom {
            Some(bytes) if bytes.len() == DRIVE_1541_ROM_BYTES => {
                self.rom = bytes;
                self.has_byo_rom = true;
            }
            _ => {
                self.rom = build_clean_room_1541_rom();
                self.has_byo_rom = false;
            }
        }
        self.reset(disk);
    }

    pub fn reset(&mut self, disk: &DiskImage) {
        self.ram.fill(0);
        self.via1.reset();
        self.via2.reset();
        self.half_track = 34;
        self.stepper_phase = 0;
        self.gcr_track.clear();
        self.gcr_pos = 0;
        self.gcr_byte = 0;
        self.byte_ready = false;
        self.sync_found = false;
        self.gcr_bit_accum = 0;
        self.clock_accum = 0;
        let mut set_v = false;
        let mut bus = Drive1541Bus {
            ram: &mut self.ram,
            rom: &self.rom,
            via1: &mut self.via1,
            via2: &mut self.via2,
            c64_atn_low: false,
            c64_clk_low: false,
            c64_data_low: false,
            half_track: &mut self.half_track,
            stepper_phase: &mut self.stepper_phase,
            gcr_track: &mut self.gcr_track,
            gcr_pos: &mut self.gcr_pos,
            gcr_byte: &mut self.gcr_byte,
            byte_ready: &mut self.byte_ready,
            sync_found: &mut self.sync_found,
            gcr_bit_accum: &mut self.gcr_bit_accum,
            disk,
            cpu_set_v: &mut set_v,
        };
        self.cpu.power_on(&mut bus);
    }

    /// Returns `(drive_clk_low, drive_data_low)` currently asserted onto the IEC bus by 1541 VIA1.
    #[inline]
    pub fn iec_outputs(&self, c64_atn_low: bool) -> (bool, bool) {
        if !self.enabled {
            return (false, false);
        }
        let clk_low = (self.via1.orb & self.via1.ddrb & 0x08) != 0;
        let data_out = (self.via1.orb & self.via1.ddrb & 0x02) != 0;
        let atn_ack = (self.via1.orb & self.via1.ddrb & 0x10) != 0;
        let data_low = data_out || (c64_atn_low != atn_ack);
        (clk_low, data_low)
    }

    /// Steps the 1541 drive in exact integer Bresenham lockstep with one C64 Φ2 clock cycle.
    #[inline]
    pub fn step_for_c64_cycle(
        &mut self,
        c64_clock_hz: u32,
        c64_atn_low: bool,
        c64_clk_low: bool,
        c64_data_low: bool,
        disk: &DiskImage,
    ) {
        if !self.enabled {
            return;
        }
        self.iec_atn_low = c64_atn_low;
        self.iec_clk_low = c64_clk_low;
        self.iec_data_low = c64_data_low;

        self.clock_accum = self
            .clock_accum
            .wrapping_add(u64::from(DRIVE_1541_CLOCK_HZ));
        let denom = u64::from(c64_clock_hz.max(1));
        if self.clock_accum < denom {
            return;
        }

        let mut cycles_due = 0u32;
        while self.clock_accum >= denom {
            self.clock_accum -= denom;
            cycles_due += 1;
        }

        let mut set_v = false;
        let mut bus = Drive1541Bus {
            ram: &mut self.ram,
            rom: &self.rom,
            via1: &mut self.via1,
            via2: &mut self.via2,
            c64_atn_low,
            c64_clk_low,
            c64_data_low,
            half_track: &mut self.half_track,
            stepper_phase: &mut self.stepper_phase,
            gcr_track: &mut self.gcr_track,
            gcr_pos: &mut self.gcr_pos,
            gcr_byte: &mut self.gcr_byte,
            byte_ready: &mut self.byte_ready,
            sync_found: &mut self.sync_found,
            gcr_bit_accum: &mut self.gcr_bit_accum,
            disk,
            cpu_set_v: &mut set_v,
        };

        let mut ran = 0u32;
        while ran < cycles_due {
            let irq = bus.via1.irq_out() || bus.via2.irq_out();
            self.cpu.set_irq_line(irq);
            let step = self.cpu.step_exact(&mut bus);
            if *bus.cpu_set_v {
                self.cpu.set_flag(cpu_flags::V, true);
                *bus.cpu_set_v = false;
            }
            ran = ran.saturating_add(step.max(1));
        }
    }

    /// Side-effect-free peek into the 1541 6502 address space (for `DebugInspector`).
    pub fn peek_bus(&self, addr: u16) -> u8 {
        match addr {
            0x0000..=0x17FF => self.ram[usize::from(addr & 0x07FF)],
            0x1800..=0x1BFF => self.via1.peek((addr & 0x0F) as u8, 0xFF, 0xFF),
            0x1C00..=0x1FFF => self.via2.peek((addr & 0x0F) as u8, self.gcr_byte, 0x90),
            0x8000..=0xFFFF => self
                .rom
                .get(usize::from(addr & 0x3FFF))
                .copied()
                .unwrap_or(0xFF),
            _ => 0xFF,
        }
    }

    pub fn save_state(&self) -> Drive1541State {
        Drive1541State {
            enabled: self.enabled,
            cpu_bytes: self.cpu.to_bytes(),
            ram: self.ram.to_vec(),
            via1: self.via1.clone(),
            via2: self.via2.clone(),
            half_track: self.half_track,
            stepper_phase: self.stepper_phase,
            gcr_pos: self.gcr_pos,
            gcr_byte: self.gcr_byte,
            byte_ready: self.byte_ready,
            sync_found: self.sync_found,
            gcr_bit_accum: self.gcr_bit_accum,
            clock_accum: self.clock_accum,
        }
    }

    pub fn load_state(&mut self, s: &Drive1541State) {
        self.enabled = s.enabled;
        self.cpu = Cpu6502::from_bytes(&s.cpu_bytes);
        if s.ram.len() == self.ram.len() {
            self.ram.copy_from_slice(&s.ram);
        }
        self.via1 = s.via1.clone();
        self.via2 = s.via2.clone();
        self.half_track = s.half_track;
        self.stepper_phase = s.stepper_phase;
        self.gcr_track.clear();
        self.gcr_pos = s.gcr_pos;
        self.gcr_byte = s.gcr_byte;
        self.byte_ready = s.byte_ready;
        self.sync_found = s.sync_found;
        self.gcr_bit_accum = s.gcr_bit_accum;
        self.clock_accum = s.clock_accum;
    }
}

// =============================================================================
// Tape (`.t64` instant + `.tap` pulse-accurate datasette) & `.prg` Loader
// =============================================================================

/// Single parsed entry inside a `.t64` tape container.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct T64Entry {
    pub name: String,
    pub start_addr: u16,
    pub data: Vec<u8>,
}

/// Serializable datasette state.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct TapeState {
    pub playing: bool,
    pub tap_pos: usize,
    pub tap_cycles_remaining: u32,
}

/// Datasette tape deck supporting `.t64` instant loading & `.tap` pulse-accurate playback.
#[derive(Clone, Debug, Default)]
pub struct TapeDeck {
    pub t64_entries: Vec<T64Entry>,
    pub tap_version: u8,
    pub tap_data: Vec<u8>,
    pub playing: bool,
    pub tap_pos: usize,
    pub tap_cycles_remaining: u32,
}

impl TapeDeck {
    pub fn eject(&mut self) {
        *self = Self::default();
    }

    pub fn is_mounted(&self) -> bool {
        !self.t64_entries.is_empty() || !self.tap_data.is_empty()
    }

    /// Loads either a `.tap` (`C64-TAPE-RAW`) or `.t64` (`C64 tape image file`) image.
    pub fn load(&mut self, bytes: &[u8]) -> Result<(), CoreError> {
        self.eject();
        if bytes.len() >= 20 && &bytes[0..12] == b"C64-TAPE-RAW" {
            self.tap_version = bytes[12];
            self.tap_data = bytes[20..].to_vec();
            self.playing = !self.tap_data.is_empty();
            self.tap_pos = 0;
            self.tap_cycles_remaining = 0;
            return Ok(());
        }

        if bytes.len() >= 64
            && (bytes[0..19].eq_ignore_ascii_case(b"C64 tape image file")
                || bytes[0..20].eq_ignore_ascii_case(b"C64S tape image file")
                || bytes[0..10].eq_ignore_ascii_case(b"C64S tape "))
        {
            let max_entries = u16::from_le_bytes([bytes[34], bytes[35]]) as usize;
            let used_entries = u16::from_le_bytes([bytes[36], bytes[37]]) as usize;
            let count = used_entries.max(1).min(max_entries.max(1));
            for i in 0..count {
                let off = 64 + i * 32;
                if off + 32 > bytes.len() {
                    break;
                }
                let entry_type = bytes[off];
                if entry_type == 0 {
                    continue;
                }
                let start_addr = u16::from_le_bytes([bytes[off + 2], bytes[off + 3]]);
                let end_addr = u16::from_le_bytes([bytes[off + 4], bytes[off + 5]]);
                let data_off = u32::from_le_bytes([
                    bytes[off + 8],
                    bytes[off + 9],
                    bytes[off + 10],
                    bytes[off + 11],
                ]) as usize;
                let data_len = end_addr.wrapping_sub(start_addr) as usize;
                if data_off < bytes.len() {
                    let avail = bytes.len() - data_off;
                    let len = if data_len > 0 && data_len <= avail {
                        data_len
                    } else {
                        avail
                    };
                    let raw_name = &bytes[off + 16..off + 32];
                    let name = String::from_utf8_lossy(raw_name).trim().to_string();
                    self.t64_entries.push(T64Entry {
                        name,
                        start_addr,
                        data: bytes[data_off..data_off + len].to_vec(),
                    });
                }
            }
            if self.t64_entries.is_empty() {
                return Err(CoreError::InvalidMedia(String::from(
                    ".t64 archive contains zero loadable entries",
                )));
            }
            return Ok(());
        }

        Err(CoreError::InvalidMedia(String::from(
            "unrecognized tape header (expected C64-TAPE-RAW .tap or C64 tape image file .t64)",
        )))
    }

    /// Advances `.tap` pulse stream by 1 Φ2 cycle while datasette motor is on; returns `true`
    /// on every falling-edge pulse that should clock CIA1 `FLAG`.
    #[inline]
    pub fn step_tap_cycle(&mut self, motor_on: bool) -> bool {
        if !self.playing || !motor_on || self.tap_data.is_empty() {
            return false;
        }
        if self.tap_cycles_remaining > 1 {
            self.tap_cycles_remaining -= 1;
            return false;
        }
        if self.tap_pos >= self.tap_data.len() {
            self.playing = false;
            return false;
        }
        let b = self.tap_data[self.tap_pos];
        self.tap_pos += 1;
        let pulse = if b == 0 {
            if self.tap_version >= 1 && self.tap_pos + 3 <= self.tap_data.len() {
                let p = u32::from_le_bytes([
                    self.tap_data[self.tap_pos],
                    self.tap_data[self.tap_pos + 1],
                    self.tap_data[self.tap_pos + 2],
                    0,
                ]);
                self.tap_pos += 3;
                p.max(8)
            } else {
                256 * 8
            }
        } else {
            u32::from(b) * 8
        };
        self.tap_cycles_remaining = pulse;
        true
    }

    pub fn save_state(&self) -> TapeState {
        TapeState {
            playing: self.playing,
            tap_pos: self.tap_pos,
            tap_cycles_remaining: self.tap_cycles_remaining,
        }
    }

    pub fn load_state(&mut self, s: &TapeState) {
        self.playing = s.playing;
        self.tap_pos = s.tap_pos.min(self.tap_data.len());
        self.tap_cycles_remaining = s.tap_cycles_remaining;
    }
}

/// Parsed `.prg` standalone binary (`2-byte LE load address + payload`).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct PrgImage {
    pub load_addr: u16,
    pub payload: Vec<u8>,
}

impl PrgImage {
    pub fn parse(bytes: &[u8]) -> Result<Self, CoreError> {
        if bytes.len() < 3 {
            return Err(CoreError::InvalidMedia(String::from(
                ".prg file too short (expected 2-byte load address + payload)",
            )));
        }
        let load_addr = u16::from_le_bytes([bytes[0], bytes[1]]);
        Ok(Self {
            load_addr,
            payload: bytes[2..].to_vec(),
        })
    }

    /// Detects a BASIC `10 SYS <dec_addr>` stub at `$0801` and returns the machine-code entry PC.
    pub fn detect_basic_sys_entry(&self) -> Option<u16> {
        if self.load_addr != 0x0801 || self.payload.len() < 6 {
            return None;
        }
        // Scan first BASIC line (after 4-byte link + line number) for SYS token `0x9E`
        let line_slice = &self.payload[4..self.payload.len().min(64)];
        let sys_pos = line_slice.iter().position(|&b| b == 0x9E)?;
        let mut digits = 0u32;
        let mut found_digit = false;
        for &b in &line_slice[sys_pos + 1..] {
            if b == b' ' && !found_digit {
                continue;
            }
            if b.is_ascii_digit() {
                found_digit = true;
                digits = digits
                    .saturating_mul(10)
                    .saturating_add(u32::from(b - b'0'));
            } else {
                break;
            }
        }
        if found_digit && digits <= 0xFFFF {
            Some(digits as u16)
        } else {
            None
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn d64_format_save_load_directory_and_scratch_round_trip() {
        let blank = DiskImage::create_blank_d64("WASM64", *b"W1");
        assert_eq!(blank.len(), D64_35_TRACK_BYTES);
        let mut disk = DiskImage::load(blank, None, false).unwrap();
        assert!(!disk.dirty);

        // Save a PRG file (`$0801` + payload)
        let mut prg = vec![0x01, 0x08];
        prg.extend_from_slice(&[0xAA; 600]); // Spans 3 sectors
        disk.save_file("HELLO", &prg).unwrap();
        assert!(disk.dirty);

        let loaded = disk.load_file("HELLO").unwrap();
        assert_eq!(loaded, prg);
        let wildcard = disk.load_file("HEL*").unwrap();
        assert_eq!(wildcard, prg);

        // Directory listing PRG (`LOAD "$",8`) includes HELLO
        let dir_prg = disk.load_file("$").unwrap();
        assert_eq!(&dir_prg[0..2], &[0x01, 0x08]);
        assert!(dir_prg.windows(5).any(|w| w == b"HELLO"));

        // Scratch removes file cleanly
        assert_eq!(disk.scratch_file("HELLO"), 1);
        assert!(disk.load_file("HELLO").is_none());
    }

    #[test]
    fn drive_1541_executes_clean_room_rom_and_responds_to_atn() {
        let blank = DiskImage::create_blank_d64("DRV1541", *b"41");
        let disk = DiskImage::load(blank, None, false).unwrap();
        let mut drv = Drive1541::new();
        drv.enabled = true;
        drv.reset(&disk);

        // Step 200 cycles without ATN -> initializes VIA1/VIA2 and runs polling loop
        for _ in 0..200 {
            drv.step_for_c64_cycle(985_248, false, false, false, &disk);
        }
        assert!(drv.cpu.cycles > 50);
        // Assert ATN -> 1541 hardware XOR pulls DATA low automatically and polls ATN!
        let (_clk, data_low) = drv.iec_outputs(true);
        assert!(data_low, "1541 VIA1 ATN-ACK must pull IEC DATA low on ATN");
        for _ in 0..200 {
            drv.step_for_c64_cycle(985_248, true, false, false, &disk);
        }
        assert!(
            drv.ram[0x0200] > 0,
            "1541 CPU must observe ATN via VIA1 PB7"
        );
    }

    #[test]
    fn prg_basic_sys_detection() {
        // 10 SYS 2064
        let prg_bytes = [
            0x01, 0x08, // load addr $0801
            0x0C, 0x08, // next line $080C
            0x0A, 0x00, // line 10
            0x9E, b' ', b'2', b'0', b'6', b'4', 0x00, 0x00, 0x00,
        ];
        let prg = PrgImage::parse(&prg_bytes).unwrap();
        assert_eq!(prg.detect_basic_sys_entry(), Some(2064));
    }
}
