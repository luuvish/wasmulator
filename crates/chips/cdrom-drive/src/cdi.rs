// SPDX-License-Identifier: MIT
//! Clean-room DiscJuggler `.cdi` v2 / v3 / v3.5 optical disc container parser and [`CdImage`]
//! backend (`no_std` + `alloc`, `#![forbid(unsafe_code)]`, synchronous [`BlockStorage`] streaming).
//!
//! Supports:
//! - Footer magic detection for DiscJuggler v2 (`0x8000_0004`), v3 (`0x8000_0005`), and
//!   v3.5 (`0x8000_0006`).
//! - Multi-session track tables (e.g. Dreamcast MIL-CD Session 1 Audio + Session 2 Data at
//!   LBA `11702`, Data+Data multi-session, and multi-track sessions).
//! - Sector layouts: Mode 1 (`2048` / `2352`), Mode 2 (`2048` / `2336` / `2352`), Audio (`2352`),
//!   and optional `96`-byte subchannel (`2448`).

use alloc::format;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;
use serde::{Deserialize, Serialize};
use wasmulator_core_api::BlockStorage;

use crate::cue::{read_track_sector_from_storage, DiscToc, TrackDescriptor, TrackMode};
use crate::error::CdError;
use crate::hash::Sha256;
use crate::msf::{RAW_SECTOR_SIZE, SUBCHANNEL_SIZE};
use crate::CdImage;

/// DiscJuggler `.cdi` v2.0 footer magic (`header_value` is absolute file offset).
pub const CDI_V2_VERSION: u32 = 0x8000_0004;
/// DiscJuggler `.cdi` v3.0 footer magic (`header_value` is absolute file offset).
pub const CDI_V3_VERSION: u32 = 0x8000_0005;
/// DiscJuggler `.cdi` v3.5 footer magic (`header_value` is distance backwards from EOF).
pub const CDI_V35_VERSION: u32 = 0x8000_0006;

/// 10-byte DiscJuggler per-track synchronization signature (stored twice per track entry).
pub const CDI_TRACK_START_MARK: [u8; 10] =
    [0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0xFF, 0xFF, 0xFF, 0xFF];

/// Maximum safety cap for CDI trailing metadata table size (`4 MiB`).
const MAX_CDI_METADATA_BYTES: u64 = 4 * 1024 * 1024;

/// DiscJuggler `.cdi` format version identified from the 8-byte file trailer.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum CdiVersion {
    /// DiscJuggler v2.0 (`0x8000_0004`).
    V2,
    /// DiscJuggler v3.0 (`0x8000_0005`).
    V3,
    /// DiscJuggler v3.5 (`0x8000_0006`).
    V35,
}

impl CdiVersion {
    /// Parses a raw 32-bit version word from the `.cdi` trailer.
    #[inline]
    pub const fn from_u32(val: u32) -> Option<Self> {
        match val {
            CDI_V2_VERSION => Some(Self::V2),
            CDI_V3_VERSION => Some(Self::V3),
            CDI_V35_VERSION => Some(Self::V35),
            _ => None,
        }
    }

    /// Returns the raw 32-bit footer version magic.
    #[inline]
    pub const fn to_u32(self) -> u32 {
        match self {
            Self::V2 => CDI_V2_VERSION,
            Self::V3 => CDI_V3_VERSION,
            Self::V35 => CDI_V35_VERSION,
        }
    }
}

/// Parsed DiscJuggler `.cdi` metadata summary (version, session count, header offset, and TOC).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CdiHeader {
    pub version: CdiVersion,
    pub header_offset: u64,
    pub session_count: u16,
    pub toc: DiscToc,
}

/// Reads and validates the 8-byte `.cdi` footer, returning `(version, header_offset)`.
fn read_cdi_footer(storage: &mut dyn BlockStorage) -> Option<(CdiVersion, u64)> {
    let file_len = storage.len();
    if file_len < 32 {
        return None;
    }
    let mut trailer = [0u8; 8];
    storage.read_exact_at(file_len - 8, &mut trailer).ok()?;
    let ver_word = u32::from_le_bytes([trailer[0], trailer[1], trailer[2], trailer[3]]);
    let header_val = u32::from_le_bytes([trailer[4], trailer[5], trailer[6], trailer[7]]) as u64;
    let version = CdiVersion::from_u32(ver_word)?;

    let header_offset = match version {
        CdiVersion::V2 | CdiVersion::V3 => {
            if header_val >= file_len.saturating_sub(8) {
                return None;
            }
            header_val
        }
        CdiVersion::V35 => {
            if header_val < 16 || header_val > file_len {
                return None;
            }
            file_len - header_val
        }
    };

    let meta_len = (file_len - 8).checked_sub(header_offset)?;
    if !(32..=MAX_CDI_METADATA_BYTES).contains(&meta_len) {
        return None;
    }
    Some((version, header_offset))
}

/// Returns `true` if `storage` carries a valid DiscJuggler `.cdi` v2 / v3 / v3.5 trailer AND
/// matching track-table synchronization signature (O(1) probe; never reads disc payload).
pub fn is_cdi_storage(storage: &mut dyn BlockStorage) -> bool {
    let Some((_ver, header_offset)) = read_cdi_footer(storage) else {
        return false;
    };
    let file_len = storage.len();
    // Probe up to 36 bytes at `header_offset` to verify session/track counts & dual start marks.
    let probe_len = ((file_len - 8).saturating_sub(header_offset) as usize).min(36);
    if probe_len < 28 {
        return false;
    }
    let mut probe = [0u8; 36];
    if storage
        .read_exact_at(header_offset, &mut probe[..probe_len])
        .is_err()
    {
        return false;
    }
    let sessions = u16::from_le_bytes([probe[0], probe[1]]);
    let tracks_s1 = u16::from_le_bytes([probe[2], probe[3]]);
    if sessions == 0 || sessions > 99 || tracks_s1 == 0 || tracks_s1 > 99 {
        return false;
    }
    let extra_flag = u32::from_le_bytes([probe[4], probe[5], probe[6], probe[7]]);
    let mark_off = if extra_flag != 0 { 16 } else { 8 };
    if mark_off + 20 > probe_len {
        return false;
    }
    probe[mark_off..mark_off + 10] == CDI_TRACK_START_MARK
        && probe[mark_off + 10..mark_off + 20] == CDI_TRACK_START_MARK
}

/// Minimal bounds-checked little-endian slice cursor for parsing `.cdi` metadata.
struct MetaCursor<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> MetaCursor<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }

    fn remaining(&self) -> usize {
        self.data.len().saturating_sub(self.pos)
    }

    fn skip(&mut self, n: usize) -> Result<(), CdError> {
        let next = self
            .pos
            .checked_add(n)
            .ok_or_else(|| CdError::InvalidFormat(String::from("CDI metadata offset overflow")))?;
        if next > self.data.len() {
            return Err(CdError::InvalidFormat(format!(
                "truncated CDI metadata (needed {n} bytes at {}, remaining {})",
                self.pos,
                self.remaining()
            )));
        }
        self.pos = next;
        Ok(())
    }

    fn read_bytes(&mut self, n: usize) -> Result<&'a [u8], CdError> {
        let start = self.pos;
        self.skip(n)?;
        Ok(&self.data[start..self.pos])
    }

    fn read_u8(&mut self) -> Result<u8, CdError> {
        Ok(self.read_bytes(1)?[0])
    }

    fn read_u16(&mut self) -> Result<u16, CdError> {
        let b = self.read_bytes(2)?;
        Ok(u16::from_le_bytes([b[0], b[1]]))
    }

    fn read_u32(&mut self) -> Result<u32, CdError> {
        let b = self.read_bytes(4)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }
}

fn decode_cdi_track_mode(
    mode_code: u32,
    sector_size_code: u32,
    control: u8,
) -> Result<(TrackMode, usize), CdError> {
    let (base_size, sub_size) = match sector_size_code {
        0 => (2048usize, 0usize),
        1 => (2336usize, 0usize),
        2 => (2352usize, 0usize),
        3 => (2352usize, 16usize),
        4 => (2352usize, SUBCHANNEL_SIZE),
        other => {
            return Err(CdError::InvalidFormat(format!(
                "unsupported CDI sector size code {other}"
            )));
        }
    };

    let track_mode = match (mode_code, base_size) {
        (0, 2352) => {
            if (control & 0x04) != 0 {
                TrackMode::Mode1_2352
            } else {
                TrackMode::Audio
            }
        }
        (1, 2048) => TrackMode::Mode1_2048,
        (1, 2352) => TrackMode::Mode1_2352,
        (2, 2048) => TrackMode::Mode2_2048,
        (2, 2336) => TrackMode::Mode2_2336,
        (2, 2352) => TrackMode::Mode2_2352,
        (_, 2048) => TrackMode::Mode1_2048,
        (_, 2336) => TrackMode::Mode2_2336,
        (_, 2352) => {
            if (control & 0x04) != 0 {
                TrackMode::Mode2_2352
            } else {
                TrackMode::Audio
            }
        }
        _ => {
            return Err(CdError::InvalidFormat(format!(
                "unsupported CDI track mode={mode_code} size={base_size}"
            )));
        }
    };
    Ok((track_mode, sub_size))
}

/// Parses the DiscJuggler `.cdi` v2 / v3 / v3.5 footer and multi-session track table from `storage`.
pub fn parse_cdi_header(storage: &mut dyn BlockStorage) -> Result<CdiHeader, CdError> {
    let (version, header_offset) = read_cdi_footer(storage).ok_or_else(|| {
        CdError::InvalidFormat(String::from(
            "not a valid DiscJuggler .cdi v2/v3/v3.5 container",
        ))
    })?;
    let file_len = storage.len();
    let meta_len = (file_len - 8 - header_offset) as usize;
    let mut meta = vec![0u8; meta_len];
    storage.read_exact_at(header_offset, &mut meta)?;

    let mut cur = MetaCursor::new(&meta);
    let session_count = cur.read_u16()?;
    if session_count == 0 || session_count > 99 {
        return Err(CdError::InvalidFormat(format!(
            "invalid CDI session count {session_count}"
        )));
    }

    let mut tracks_out: Vec<TrackDescriptor> = Vec::new();
    let mut running_file_offset = 0u64;
    let mut track_number = 0u8;
    let mut max_end_lba = 0u32;

    for sess_idx in 0..session_count {
        let session_num = (sess_idx + 1) as u8;
        let track_count = cur.read_u16()?;
        if track_count > 99 {
            return Err(CdError::InvalidFormat(format!(
                "invalid CDI track count {track_count} in session {session_num}"
            )));
        }

        for _ in 0..track_count {
            track_number = track_number.checked_add(1).ok_or_else(|| {
                CdError::InvalidFormat(String::from("CDI track count exceeds 99"))
            })?;
            if track_number > 99 {
                return Err(CdError::InvalidFormat(String::from(
                    "CDI track count exceeds 99",
                )));
            }

            // Optional 8-byte extra data block when leading u32 != 0.
            let extra_flag = cur.read_u32()?;
            if extra_flag != 0 {
                cur.skip(8)?;
            }

            // Two consecutive 10-byte DiscJuggler track synchronization signatures.
            let mark1 = cur.read_bytes(10)?;
            let mark2 = cur.read_bytes(10)?;
            if mark1 != CDI_TRACK_START_MARK || mark2 != CDI_TRACK_START_MARK {
                return Err(CdError::InvalidFormat(format!(
                    "missing CDI track start mark on track {track_number}"
                )));
            }

            cur.skip(4)?; // unknown flags / padding
            let filename_len = usize::from(cur.read_u8()?);
            cur.skip(filename_len)?;
            cur.skip(11)?;
            cur.skip(4)?;
            cur.skip(4)?;

            let ext_flag = cur.read_u32()?;
            if ext_flag == 0x8000_0000 {
                cur.skip(8)?;
            }

            cur.skip(2)?; // index count / header marker
            let pregap = cur.read_u32()?;
            let length = cur.read_u32()?;
            cur.skip(6)?;
            let mode_code = cur.read_u32()?;
            cur.skip(12)?;
            let start_lba = cur.read_u32()?;
            let total_length = cur.read_u32()?;
            cur.skip(16)?;
            let sector_size_code = cur.read_u32()?;
            let control_word = cur.read_u32()?;
            let control = (control_word & 0x0F) as u8;
            // Remainder of the 29-byte post-sector-size block (4 bytes control + 25 bytes).
            cur.skip(25)?;

            if version != CdiVersion::V2 {
                cur.skip(5)?;
                let sentinel = cur.read_u32()?;
                if sentinel == 0xFFFF_FFFF {
                    cur.skip(78)?;
                }
            }

            let (track_mode, sub_size) =
                decode_cdi_track_mode(mode_code, sector_size_code, control)?;
            let sector_stride = track_mode.sector_size() + sub_size;
            let stored_sectors = if total_length > 0 {
                total_length
            } else {
                pregap.saturating_add(length)
            };
            let track_bytes = (stored_sectors as u64)
                .checked_mul(sector_stride as u64)
                .ok_or_else(|| CdError::InvalidFormat(String::from("CDI track size overflow")))?;
            let track_end_off = running_file_offset
                .checked_add(track_bytes)
                .ok_or_else(|| CdError::InvalidFormat(String::from("CDI file offset overflow")))?;
            if track_end_off > header_offset {
                return Err(CdError::InvalidFormat(format!(
                    "CDI track {track_number} data (end={track_end_off}) exceeds metadata offset ({header_offset})"
                )));
            }

            let effective_pregap = pregap.min(stored_sectors);
            let backed_sectors =
                if length > 0 && effective_pregap.saturating_add(length) <= stored_sectors {
                    length
                } else {
                    stored_sectors.saturating_sub(effective_pregap)
                };
            let data_file_offset =
                running_file_offset + (effective_pregap as u64) * (sector_stride as u64);
            let end_lba = start_lba.saturating_add(backed_sectors);
            if end_lba > max_end_lba {
                max_end_lba = end_lba;
            }

            let resolved_ctrl = if control != 0 {
                control
            } else {
                track_mode.default_control()
            };

            tracks_out.push(TrackDescriptor {
                number: track_number,
                session: session_num,
                mode: track_mode,
                start_lba,
                index1_lba: start_lba,
                end_lba,
                virtual_pregap: 0,
                file_pregap: effective_pregap,
                backed_sectors,
                file_index: 0,
                file_byte_offset: data_file_offset,
                subchannel_size: sub_size,
                sector_stride,
                swap_audio_bytes: false,
                control: resolved_ctrl,
            });

            running_file_offset = track_end_off;
        }

        // Session trailer: 12 bytes in v2, 13 bytes in v3 / v3.5.
        cur.skip(4)?;
        cur.skip(8)?;
        if version != CdiVersion::V2 {
            cur.skip(1)?;
        }
    }

    if tracks_out.is_empty() {
        return Err(CdError::InvalidFormat(String::from(
            "CDI container contains zero tracks",
        )));
    }

    tracks_out.sort_by_key(|t| (t.start_lba, t.number));
    Ok(CdiHeader {
        version,
        header_offset,
        session_count,
        toc: DiscToc {
            tracks: tracks_out,
            total_sectors: max_end_lba,
        },
    })
}

/// DiscJuggler `.cdi` v2 / v3 / v3.5 optical disc image backed by synchronous [`BlockStorage`].
pub struct CdiImage<S: BlockStorage> {
    storage: S,
    version: CdiVersion,
    session_count: u16,
    toc: DiscToc,
    fingerprint: [u8; 32],
}

impl<S: BlockStorage> CdiImage<S> {
    /// Opens and validates a DiscJuggler `.cdi` v2 / v3 / v3.5 image without copying track data.
    pub fn open(mut storage: S) -> Result<Self, CdError> {
        let header = parse_cdi_header(&mut storage)?;
        let mut img = Self {
            storage,
            version: header.version,
            session_count: header.session_count,
            toc: header.toc,
            fingerprint: [0u8; 32],
        };
        img.fingerprint = compute_cdi_fingerprint(&mut img);
        Ok(img)
    }

    /// Returns the detected DiscJuggler format version (`V2`, `V3`, or `V35`).
    #[inline]
    pub const fn version(&self) -> CdiVersion {
        self.version
    }

    /// Returns the number of sessions declared in the `.cdi` header.
    #[inline]
    pub const fn session_count(&self) -> u16 {
        self.session_count
    }

    /// Returns a reference to the underlying storage.
    #[inline]
    pub fn storage(&self) -> &S {
        &self.storage
    }

    /// Consumes this image and returns its underlying storage.
    #[inline]
    pub fn into_inner(self) -> S {
        self.storage
    }
}

/// Deterministic SHA-256 fingerprint over CDI TOC + boot/PVD sectors of every session's data track
/// (distinguishes images with identical TOC geometry such as versioned homebrew releases).
fn compute_cdi_fingerprint<S: BlockStorage>(disc: &mut CdiImage<S>) -> [u8; 32] {
    let mut hasher = Sha256::new();
    hasher.update(b"WASMULATOR-CDI-FP-V1");
    hasher.update(&disc.version.to_u32().to_le_bytes());
    let toc = disc.toc.clone();
    hasher.update(&toc.total_sectors.to_le_bytes());
    hasher.update(&(toc.tracks.len() as u32).to_le_bytes());
    let mut probe_lbas: Vec<u32> = alloc::vec![0, 16, 17];
    for t in &toc.tracks {
        hasher.update(&[t.number, t.session, t.control, t.mode as u8]);
        hasher.update(&t.start_lba.to_le_bytes());
        hasher.update(&t.index1_lba.to_le_bytes());
        hasher.update(&t.end_lba.to_le_bytes());
        if t.mode.is_data() {
            for delta in [0u32, 16, 17] {
                let lba = t.start_lba.saturating_add(delta);
                if lba < t.end_lba && !probe_lbas.contains(&lba) {
                    probe_lbas.push(lba);
                }
            }
        }
    }
    let mut sec = [0u8; RAW_SECTOR_SIZE];
    for lba in probe_lbas {
        if lba < toc.total_sectors && disc.read_sector_2352(lba, &mut sec).is_ok() {
            hasher.update(&lba.to_le_bytes());
            hasher.update(&sec);
        }
    }
    hasher.finalize()
}

impl<S: BlockStorage> CdImage for CdiImage<S> {
    fn read_sector_2352(
        &mut self,
        lba: u32,
        out: &mut [u8; RAW_SECTOR_SIZE],
    ) -> Result<(), CdError> {
        if lba >= self.toc.total_sectors {
            return Err(CdError::OutOfBounds {
                lba,
                total_sectors: self.toc.total_sectors,
            });
        }
        let Some(track) = self.toc.track_at_lba(lba).cloned() else {
            // Unbacked inter-session gap (e.g. between Session 1 lead-out and Session 2 LBA 11702).
            out.fill(0);
            return Ok(());
        };
        read_track_sector_from_storage(&mut self.storage, &track, lba, out)
    }

    fn read_sector_subchannel(
        &mut self,
        lba: u32,
        out: &mut [u8; SUBCHANNEL_SIZE],
    ) -> Result<(), CdError> {
        let Some(track) = self.toc.track_at_lba(lba).cloned() else {
            out.fill(0);
            return Ok(());
        };
        if track.subchannel_size == SUBCHANNEL_SIZE {
            let rel = lba.saturating_sub(track.start_lba);
            if rel >= track.virtual_pregap && (rel - track.virtual_pregap) < track.backed_sectors {
                let backed_idx = rel - track.virtual_pregap;
                let off = track.file_byte_offset
                    + backed_idx as u64 * track.sector_stride as u64
                    + track.mode.sector_size() as u64;
                self.storage.read_exact_at(off, out)?;
                return Ok(());
            }
        }
        out.fill(0);
        Ok(())
    }

    #[inline]
    fn toc(&self) -> &DiscToc {
        &self.toc
    }

    #[inline]
    fn disc_fingerprint(&self) -> [u8; 32] {
        self.fingerprint
    }
}
