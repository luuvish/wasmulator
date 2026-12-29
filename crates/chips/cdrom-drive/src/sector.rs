// SPDX-License-Identifier: MIT
//! Raw 2352-byte CD-ROM sector parser, XA subheader decoder, and Yellow Book EDC/ECC generator.

use alloc::string::String;
use serde::{Deserialize, Serialize};

use crate::cue::TrackMode;
use crate::error::CdError;
use crate::msf::{Msf, MODE2_FORM2_DATA_SIZE, MODE2_RAW_SIZE, RAW_SECTOR_SIZE, USER_DATA_SIZE};

/// Standard 12-byte CD-ROM data sector synchronization pattern.
pub const CD_SYNC_PATTERN: [u8; 12] = [
    0x00, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0x00,
];

/// Classified CD-ROM sector format.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum SectorMode {
    /// Mode 0 (all-zero blank sector).
    Mode0,
    /// Yellow Book Mode 1 (2048 bytes user data + EDC + P/Q ECC).
    Mode1,
    /// CD-ROM XA Mode 2 Form 1 (8-byte subheader + 2048 bytes user data + EDC + P/Q ECC).
    Mode2Form1,
    /// CD-ROM XA Mode 2 Form 2 (8-byte subheader + 2324 bytes XA audio/video data + optional EDC).
    Mode2Form2,
    /// Raw form-less Mode 2 (2336 bytes data).
    Mode2Formless,
    /// Red Book CD-DA audio (2352 bytes of 16-bit LE stereo PCM).
    Audio,
}

/// 4-byte CD-ROM sector header located at raw byte offsets `12..16`.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SectorHeader {
    /// Sector absolute MSF address decoded from BCD bytes `12..15`.
    pub msf: Msf,
    /// Mode byte (`0`, `1`, or `2`) at offset `15`.
    pub mode: u8,
}

/// CD-ROM XA 4-byte subheader (stored twice at raw byte offsets `16..20` and `20..24`).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct XaSubheader {
    /// File number (for interleaved XA streams).
    pub file: u8,
    /// Channel number (`0..=31`, bits `0..=4` used by hardware XA filter).
    pub channel: u8,
    /// Submode bitmask (EOR, Video, Audio, Data, Trigger, Form, Realtime, EOF).
    pub submode: u8,
    /// Codinginfo bitmask (Mono/Stereo, 37.8/18.9 kHz, 4-bit/8-bit, Emphasis).
    pub codinginfo: u8,
}

/// Submode flag bits inside [`XaSubheader::submode`].
pub mod xa_submode {
    pub const EOR: u8 = 1 << 0;
    pub const VIDEO: u8 = 1 << 1;
    pub const AUDIO: u8 = 1 << 2;
    pub const DATA: u8 = 1 << 3;
    pub const TRIGGER: u8 = 1 << 4;
    pub const FORM2: u8 = 1 << 5;
    pub const REALTIME: u8 = 1 << 6;
    pub const EOF: u8 = 1 << 7;
}

impl XaSubheader {
    /// Parses the 4-byte XA subheader from raw bytes.
    #[inline]
    pub const fn from_bytes(bytes: [u8; 4]) -> Self {
        Self {
            file: bytes[0],
            channel: bytes[1],
            submode: bytes[2],
            codinginfo: bytes[3],
        }
    }

    /// Serializes this subheader into its 4-byte wire representation.
    #[inline]
    pub const fn to_bytes(self) -> [u8; 4] {
        [self.file, self.channel, self.submode, self.codinginfo]
    }

    #[inline]
    pub const fn is_eor(self) -> bool {
        (self.submode & xa_submode::EOR) != 0
    }

    #[inline]
    pub const fn is_video(self) -> bool {
        (self.submode & xa_submode::VIDEO) != 0
    }

    #[inline]
    pub const fn is_audio(self) -> bool {
        (self.submode & xa_submode::AUDIO) != 0
    }

    #[inline]
    pub const fn is_data(self) -> bool {
        (self.submode & xa_submode::DATA) != 0
    }

    #[inline]
    pub const fn is_trigger(self) -> bool {
        (self.submode & xa_submode::TRIGGER) != 0
    }

    #[inline]
    pub const fn is_form2(self) -> bool {
        (self.submode & xa_submode::FORM2) != 0
    }

    #[inline]
    pub const fn is_form1(self) -> bool {
        !self.is_form2()
    }

    #[inline]
    pub const fn is_realtime(self) -> bool {
        (self.submode & xa_submode::REALTIME) != 0
    }

    #[inline]
    pub const fn is_eof(self) -> bool {
        (self.submode & xa_submode::EOF) != 0
    }

    /// Returns `true` when this sector carries realtime Form 2 XA-ADPCM audio.
    #[inline]
    pub const fn is_xa_adpcm(self) -> bool {
        self.is_realtime() && self.is_audio() && self.is_form2()
    }

    /// Returns `true` for stereo XA-ADPCM (`codinginfo & 0x03 == 1`), `false` for mono.
    #[inline]
    pub const fn is_stereo(self) -> bool {
        (self.codinginfo & 0x01) != 0
    }

    /// Returns the XA-ADPCM nominal sampling rate in Hz (`37800` or `18900`).
    #[inline]
    pub const fn sample_rate_hz(self) -> u32 {
        if ((self.codinginfo >> 2) & 0x01) != 0 {
            18_900
        } else {
            37_800
        }
    }

    /// Returns the XA-ADPCM sample bit width (`4` or `8`).
    #[inline]
    pub const fn bits_per_sample(self) -> u8 {
        if ((self.codinginfo >> 4) & 0x01) != 0 {
            8
        } else {
            4
        }
    }

    /// Returns `true` when XA-ADPCM emphasis bit is set.
    #[inline]
    pub const fn emphasis(self) -> bool {
        (self.codinginfo & 0x40) != 0
    }

    /// Matches PSX hardware XA file/channel filter (`file` exact, `channel` lower 5 bits).
    #[inline]
    pub const fn matches_filter(self, filter_file: u8, filter_channel: u8) -> bool {
        self.file == filter_file && (self.channel & 0x1F) == (filter_channel & 0x1F)
    }
}

/// Returns `true` if `sector[0..12]` matches [`CD_SYNC_PATTERN`].
#[inline]
pub fn has_sync(sector: &[u8; RAW_SECTOR_SIZE]) -> bool {
    sector[0..12] == CD_SYNC_PATTERN
}

/// Parses the 4-byte sector header (`MSF` + `mode`) from a raw 2352-byte data sector.
pub fn parse_header(sector: &[u8; RAW_SECTOR_SIZE]) -> Result<SectorHeader, CdError> {
    if !has_sync(sector) {
        return Err(CdError::CorruptedData(String::from(
            "missing 12-byte CD-ROM sync pattern",
        )));
    }
    let msf = Msf::from_bcd(sector[12], sector[13], sector[14])
        .map_err(|_| CdError::CorruptedData(String::from("invalid BCD MSF in sector header")))?;
    Ok(SectorHeader {
        msf,
        mode: sector[15],
    })
}

/// Parses the CD-ROM XA subheader at bytes `16..20` of a Mode 2 raw 2352-byte sector.
#[inline]
pub fn parse_xa_subheader(sector: &[u8; RAW_SECTOR_SIZE]) -> XaSubheader {
    XaSubheader::from_bytes([sector[16], sector[17], sector[18], sector[19]])
}

/// Classifies a raw 2352-byte sector using its track mode and embedded header/subheader.
pub fn classify_sector(sector: &[u8; RAW_SECTOR_SIZE], track_mode: TrackMode) -> SectorMode {
    if track_mode == TrackMode::Audio {
        return SectorMode::Audio;
    }
    if !has_sync(sector) {
        return match track_mode {
            TrackMode::Mode1_2048 | TrackMode::Mode1_2352 => SectorMode::Mode1,
            TrackMode::Mode2_2324 => SectorMode::Mode2Form2,
            TrackMode::Mode2_2048 | TrackMode::Mode2_2336 | TrackMode::Mode2_2352 => {
                SectorMode::Mode2Form1
            }
            TrackMode::Audio => SectorMode::Audio,
        };
    }
    match sector[15] {
        0 => SectorMode::Mode0,
        1 => SectorMode::Mode1,
        2 => {
            let sub = parse_xa_subheader(sector);
            if sub.is_form2() {
                SectorMode::Mode2Form2
            } else {
                SectorMode::Mode2Form1
            }
        }
        _ => SectorMode::Mode2Formless,
    }
}

/// Extracts 2048 bytes of user data from a raw 2352-byte Mode 1 or Mode 2 Form 1 sector.
pub fn extract_user_data_2048(
    sector: &[u8; RAW_SECTOR_SIZE],
    track_mode: TrackMode,
    out: &mut [u8; USER_DATA_SIZE],
) -> Result<(), CdError> {
    if track_mode == TrackMode::Audio {
        return Err(CdError::NotDataSector { lba: 0 });
    }
    match classify_sector(sector, track_mode) {
        SectorMode::Mode1 => {
            out.copy_from_slice(&sector[16..16 + USER_DATA_SIZE]);
            Ok(())
        }
        SectorMode::Mode2Form1 => {
            out.copy_from_slice(&sector[24..24 + USER_DATA_SIZE]);
            Ok(())
        }
        SectorMode::Mode0 => {
            out.fill(0);
            Ok(())
        }
        SectorMode::Mode2Form2 | SectorMode::Mode2Formless | SectorMode::Audio => {
            Err(CdError::NotDataSector { lba: 0 })
        }
    }
}

/// Returns a slice referencing the 2324-byte Form 2 XA payload (`sector[24..2348]`).
#[inline]
pub fn extract_form2_data_2324(sector: &[u8; RAW_SECTOR_SIZE]) -> &[u8; MODE2_FORM2_DATA_SIZE] {
    sector[24..24 + MODE2_FORM2_DATA_SIZE]
        .try_into()
        .expect("2324-byte Form 2 slice")
}

// ============================================================================
// Yellow Book CD-ROM EDC (CRC-32 poly 0xD801_8001) & GF(2^8) Reed-Solomon ECC
// ============================================================================

/// Precomputed Yellow Book CD-ROM EDC table (reflected polynomial `0xD801_8001`).
const EDC_TABLE: [u32; 256] = {
    let mut table = [0u32; 256];
    let mut i = 0usize;
    while i < 256 {
        let mut edc = i as u32;
        let mut bit = 0;
        while bit < 8 {
            if (edc & 1) != 0 {
                edc = (edc >> 1) ^ 0xD801_8001;
            } else {
                edc >>= 1;
            }
            bit += 1;
        }
        table[i] = edc;
        i += 1;
    }
    table
};

/// Computes the 32-bit Yellow Book CD-ROM EDC checksum (init 0, no final XOR).
pub fn edc_compute(data: &[u8]) -> u32 {
    let mut edc = 0u32;
    for &b in data {
        edc = (edc >> 8) ^ EDC_TABLE[((edc ^ b as u32) & 0xFF) as usize];
    }
    edc
}

/// GF(2^8) antilog table for primitive polynomial `x^8 + x^4 + x^3 + x^2 + 1` (`0x11D`).
const GF_EXP: [u8; 512] = {
    let mut exp = [0u8; 512];
    let mut val = 1u16;
    let mut i = 0usize;
    while i < 255 {
        exp[i] = val as u8;
        exp[i + 255] = val as u8;
        val <<= 1;
        if (val & 0x100) != 0 {
            val ^= 0x11D;
        }
        i += 1;
    }
    exp[510] = exp[0];
    exp[511] = exp[1];
    exp
};

/// GF(2^8) discrete logarithm table (`GF_LOG[GF_EXP[i]] == i`).
const GF_LOG: [u8; 256] = {
    let mut log = [0u8; 256];
    let mut i = 0usize;
    while i < 255 {
        log[GF_EXP[i] as usize] = i as u8;
        i += 1;
    }
    log
};

/// Log of `(alpha ^ 1) = 3` in GF(2^8) (`0x11D`), used to solve the 2-byte RS parity system.
const LOG_ALPHA_PLUS_1: usize = GF_LOG[3] as usize;

#[inline]
const fn gf_mul_alpha_pow(val: u8, pow: usize) -> u8 {
    if val == 0 {
        0
    } else {
        GF_EXP[GF_LOG[val as usize] as usize + pow]
    }
}

#[inline]
const fn gf_div_alpha_plus_1(val: u8) -> u8 {
    if val == 0 {
        0
    } else {
        let log_v = GF_LOG[val as usize] as usize;
        GF_EXP[log_v + 255 - LOG_ALPHA_PLUS_1]
    }
}

/// Computes ECMA-130 Reed-Solomon P-parity (172 bytes at `sector[2076..2248]`) and
/// Q-parity (104 bytes at `sector[2248..2352]`) in-place.
///
/// For Mode 1 sectors set `zero_header = false` (header bytes `12..16` participate in ECC).
/// For Mode 2 Form 1 sectors set `zero_header = true` (bytes `12..16` are treated as zero).
pub fn ecc_generate(sector: &mut [u8; RAW_SECTOR_SIZE], zero_header: bool) {
    let saved_hdr = [sector[12], sector[13], sector[14], sector[15]];
    if zero_header {
        sector[12..16].fill(0);
    }

    // P-parity: 86 columns (43 word columns x 2 byte planes), 24 rows per column, stride 86.
    for major in 0..86usize {
        let mut s0 = 0u8;
        let mut s1 = 0u8;
        let mut idx = 12 + major;
        for minor in 0..24usize {
            let d = sector[idx];
            s0 ^= d;
            s1 ^= gf_mul_alpha_pow(d, 25 - minor);
            idx += 86;
        }
        let p0 = gf_div_alpha_plus_1(s0 ^ s1);
        let p1 = p0 ^ s0;
        sector[2076 + major] = p0;
        sector[2076 + 86 + major] = p1;
    }

    // Q-parity: 26 diagonals x 2 byte planes, 43 bytes per diagonal over bytes 12..2248 (2236 B).
    for major in 0..26usize {
        for plane in 0..2usize {
            let mut s0 = 0u8;
            let mut s1 = 0u8;
            let mut rel = major * 86 + plane;
            for minor in 0..43usize {
                let d = sector[12 + rel];
                s0 ^= d;
                s1 ^= gf_mul_alpha_pow(d, 44 - minor);
                rel += 88;
                if rel >= 2236 {
                    rel -= 2236;
                }
            }
            let q0 = gf_div_alpha_plus_1(s0 ^ s1);
            let q1 = q0 ^ s0;
            sector[2248 + major * 2 + plane] = q0;
            sector[2248 + 52 + major * 2 + plane] = q1;
        }
    }

    if zero_header {
        sector[12..16].copy_from_slice(&saved_hdr);
    }
}

/// Verifies ECMA-130 Reed-Solomon P- and Q-parity syndromes on a 2352-byte sector.
pub fn ecc_verify(sector: &[u8; RAW_SECTOR_SIZE], zero_header: bool) -> bool {
    let get_byte = |pos: usize| -> u8 {
        if zero_header && (12..16).contains(&pos) {
            0
        } else {
            sector[pos]
        }
    };

    // Check P syndromes across all 86 columns.
    for major in 0..86usize {
        let mut s0 = 0u8;
        let mut s1 = 0u8;
        let mut idx = 12 + major;
        for minor in 0..24usize {
            let d = get_byte(idx);
            s0 ^= d;
            s1 ^= gf_mul_alpha_pow(d, 25 - minor);
            idx += 86;
        }
        let p0 = sector[2076 + major];
        let p1 = sector[2076 + 86 + major];
        if (s0 ^ p0 ^ p1) != 0 || (s1 ^ gf_mul_alpha_pow(p0, 1) ^ p1) != 0 {
            return false;
        }
    }

    // Check Q syndromes across all 52 diagonals.
    for major in 0..26usize {
        for plane in 0..2usize {
            let mut s0 = 0u8;
            let mut s1 = 0u8;
            let mut rel = major * 86 + plane;
            for minor in 0..43usize {
                let d = get_byte(12 + rel);
                s0 ^= d;
                s1 ^= gf_mul_alpha_pow(d, 44 - minor);
                rel += 88;
                if rel >= 2236 {
                    rel -= 2236;
                }
            }
            let q0 = sector[2248 + major * 2 + plane];
            let q1 = sector[2248 + 52 + major * 2 + plane];
            if (s0 ^ q0 ^ q1) != 0 || (s1 ^ gf_mul_alpha_pow(q0, 1) ^ q1) != 0 {
                return false;
            }
        }
    }
    true
}

/// Restores CHD stripped Mode 1 sync pattern (`0..12`) and P/Q ECC (`2076..2352`).
#[inline]
pub fn chd_restore_ecc(sector: &mut [u8; RAW_SECTOR_SIZE]) {
    sector[0..12].copy_from_slice(&CD_SYNC_PATTERN);
    ecc_generate(sector, false);
}

/// Writes the 12-byte sync pattern and 4-byte BCD MSF + mode header into `out[0..16]`.
fn write_sync_and_header(lba: u32, mode_byte: u8, out: &mut [u8; RAW_SECTOR_SIZE]) {
    out[0..12].copy_from_slice(&CD_SYNC_PATTERN);
    let msf = Msf::from_lba(lba);
    let bcd = msf.to_bcd().unwrap_or([0x99, 0x59, 0x74]);
    out[12] = bcd[0];
    out[13] = bcd[1];
    out[14] = bcd[2];
    out[15] = mode_byte;
}

/// Builds a complete 2352-byte Yellow Book Mode 1 sector with valid EDC and P/Q ECC.
pub fn build_mode1_sector(
    lba: u32,
    user_data: &[u8; USER_DATA_SIZE],
    out: &mut [u8; RAW_SECTOR_SIZE],
) {
    write_sync_and_header(lba, 1, out);
    out[16..2064].copy_from_slice(user_data);
    let edc = edc_compute(&out[0..2064]);
    out[2064..2068].copy_from_slice(&edc.to_le_bytes());
    out[2068..2076].fill(0);
    ecc_generate(out, false);
}

/// Builds a complete 2352-byte Mode 2 Form 1 sector with subheader, EDC, and P/Q ECC.
pub fn build_mode2_form1_sector(
    lba: u32,
    mut subheader: XaSubheader,
    user_data: &[u8; USER_DATA_SIZE],
    out: &mut [u8; RAW_SECTOR_SIZE],
) {
    subheader.submode &= !xa_submode::FORM2;
    write_sync_and_header(lba, 2, out);
    let sh = subheader.to_bytes();
    out[16..20].copy_from_slice(&sh);
    out[20..24].copy_from_slice(&sh);
    out[24..2072].copy_from_slice(user_data);
    let edc = edc_compute(&out[16..2072]);
    out[2072..2076].copy_from_slice(&edc.to_le_bytes());
    ecc_generate(out, true);
}

/// Builds a complete 2352-byte Mode 2 Form 2 sector (2324B XA payload + EDC).
pub fn build_mode2_form2_sector(
    lba: u32,
    mut subheader: XaSubheader,
    data: &[u8; MODE2_FORM2_DATA_SIZE],
    out: &mut [u8; RAW_SECTOR_SIZE],
) {
    subheader.submode |= xa_submode::FORM2;
    write_sync_and_header(lba, 2, out);
    let sh = subheader.to_bytes();
    out[16..20].copy_from_slice(&sh);
    out[20..24].copy_from_slice(&sh);
    out[24..2348].copy_from_slice(data);
    let edc = edc_compute(&out[16..2348]);
    out[2348..2352].copy_from_slice(&edc.to_le_bytes());
}

/// Wraps a 2048-byte user data sector into a full 2352-byte raw sector according to `mode`.
pub fn synthesize_sector_from_2048(
    lba: u32,
    user_data: &[u8; USER_DATA_SIZE],
    mode: TrackMode,
    out: &mut [u8; RAW_SECTOR_SIZE],
) {
    match mode {
        TrackMode::Mode2_2048 | TrackMode::Mode2_2336 | TrackMode::Mode2_2352 => {
            let sub = XaSubheader {
                file: 0,
                channel: 0,
                submode: xa_submode::DATA,
                codinginfo: 0,
            };
            build_mode2_form1_sector(lba, sub, user_data, out);
        }
        _ => build_mode1_sector(lba, user_data, out),
    }
}

/// Wraps a 2336-byte headerless Mode 2 sector into a full 2352-byte raw sector.
pub fn synthesize_sector_from_2336(
    lba: u32,
    mode2_data: &[u8; MODE2_RAW_SIZE],
    out: &mut [u8; RAW_SECTOR_SIZE],
) {
    write_sync_and_header(lba, 2, out);
    out[16..RAW_SECTOR_SIZE].copy_from_slice(mode2_data);
}

/// Wraps a 2324-byte Mode 2 Form 2 payload into a full 2352-byte raw sector.
pub fn synthesize_sector_from_2324(
    lba: u32,
    data: &[u8; MODE2_FORM2_DATA_SIZE],
    out: &mut [u8; RAW_SECTOR_SIZE],
) {
    let sub = XaSubheader {
        file: 0,
        channel: 0,
        submode: xa_submode::FORM2,
        codinginfo: 0,
    };
    build_mode2_form2_sector(lba, sub, data, out);
}

/// Synthesizes an empty / silent pregap sector for `lba` in the given `mode`.
pub fn synthesize_pregap_sector(lba: u32, mode: TrackMode, out: &mut [u8; RAW_SECTOR_SIZE]) {
    match mode {
        TrackMode::Audio => out.fill(0),
        TrackMode::Mode1_2048 | TrackMode::Mode1_2352 => {
            let zeros = [0u8; USER_DATA_SIZE];
            build_mode1_sector(lba, &zeros, out);
        }
        TrackMode::Mode2_2048
        | TrackMode::Mode2_2324
        | TrackMode::Mode2_2336
        | TrackMode::Mode2_2352 => {
            let zeros = [0u8; USER_DATA_SIZE];
            let sub = XaSubheader {
                file: 0,
                channel: 0,
                submode: xa_submode::DATA,
                codinginfo: 0,
            };
            build_mode2_form1_sector(lba, sub, &zeros, out);
        }
    }
}
