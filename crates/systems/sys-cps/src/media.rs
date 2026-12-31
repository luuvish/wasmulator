// SPDX-License-Identifier: MIT
//! Strict clean-room unencrypted Capcom CPS-1 / CPS-2 ROM loader, container parser,
//! PKZIP STORE bundle extractor, authentic 4bpp planar GFX pre-decoder, and Copy-on-Write
//! 4 KiB ROM cheat overlay.
//!
//! **STRICT CLEAN-ROOM POLICY**:
//! - ZERO Kabuki Z80 decryption keys.
//! - ZERO CPS-2 XOR / Phoenix encryption keys.
//! - ZERO proprietary QSound DSP ROMs.
//! - Rejects any explicitly encrypted header, encrypted ZIP entry, or key/XOR/DSP ROM bundle
//!   cleanly with [`CoreError::EncryptedMediaUnsupported`].

use alloc::collections::BTreeMap;
use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;
use wasmulator_core_api::{CheatEntry, CheatKind, CoreError};
use wasmulator_runtime::{sha256, PAGE_MASK, PAGE_SHIFT, PAGE_SIZE};

use crate::profile::CpsEffectiveBoard;

/// Clean-room unencrypted container magic bytes.
pub const MAGIC_CPS1: [u8; 4] = *b"CPS1";
pub const MAGIC_CPS2: [u8; 4] = *b"CPS2";
pub const MAGIC_CPSQ: [u8; 4] = *b"CPSQ";

/// Header size of the fixed clean-room `.cps` v1 container (`32` bytes).
pub const CPS_CONTAINER_HEADER_LEN: usize = 32;

/// Container header flag bit 0: indicates encrypted media (strictly rejected!).
pub const CPS_FLAG_ENCRYPTED: u16 = 0x0001;
/// Container header flag bit 1: GFX ROM is already packed 4bpp nibbles (otherwise CPS 4bpp planar).
pub const CPS_FLAG_GFX_PREPACKED: u16 = 0x0002;

/// Clean-room `.cps` container header metadata.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct CpsRomMetadata {
    pub detected_board: CpsEffectiveBoard,
    pub cpsb_id: u16,
    pub is_synthetic_smoke: bool,
    pub source_kind: CpsMediaSourceKind,
}

/// Source format recognized by [`CpsRomSet::from_bytes`].
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum CpsMediaSourceKind {
    SyntheticSmoke,
    CpsContainer,
    ZipStoreBundle,
    RawM68kRom,
}

/// Decoded unencrypted CPS-1 / CPS-2 ROM set ready for zero-overhead execution.
///
/// Never stored in SaveState snapshots (`WMLT` contains strictly guest RAM/registers).
#[derive(Clone, Debug)]
pub struct CpsRomSet {
    /// Raw original mounted bytes (kept for `export_media(0)` and deterministic fingerprinting).
    pub raw_container: Vec<u8>,
    /// Unencrypted 68000 Main Program ROM (`$000000..$3FFFFF`).
    pub prog_rom: Vec<u8>,
    /// Pre-decoded packed 4bpp GFX tile ROM (2 pixels/byte, zero extra RAM vs raw planar ROM).
    pub gfx_rom: Vec<u8>,
    /// Unencrypted Z80 Sound Program ROM (`$0000..$7FFF` fixed + `$8000..$BFFF` banked).
    pub z80_rom: Vec<u8>,
    /// Unencrypted OKI MSM6295 ADPCM / QSound PCM+ADPCM Sample ROM.
    pub sample_rom: Vec<u8>,
    /// Optional initial 93C46 EEPROM contents embedded inside a container or bundle.
    pub initial_eeprom: Option<Vec<u8>>,
    /// Hardware metadata inferred from unencrypted header / bundle layout.
    pub meta: CpsRomMetadata,
    /// SHA-256 fingerprint of the mounted media image.
    pub fingerprint: [u8; 32],
    /// Copy-on-Write patched 4 KiB P-ROM pages for active `RomCompareReplace` cheats.
    cow_prog_pages: BTreeMap<usize, [u8; PAGE_SIZE]>,
}

/// Encodes a clean-room v1 unencrypted `.cps` container (`CPS1` / `CPSQ` / `CPS2` 32-byte header).
pub fn build_cps_container(
    board: CpsEffectiveBoard,
    prog_rom: &[u8],
    gfx_rom: &[u8],
    z80_rom: &[u8],
    sample_rom: &[u8],
    cpsb_id: u16,
    gfx_prepacked: bool,
) -> Vec<u8> {
    let magic = match board {
        CpsEffectiveBoard::Cps1 => MAGIC_CPS1,
        CpsEffectiveBoard::Cps1Qsound => MAGIC_CPSQ,
        CpsEffectiveBoard::Cps2 => MAGIC_CPS2,
    };
    let flags = if gfx_prepacked {
        CPS_FLAG_GFX_PREPACKED
    } else {
        0u16
    };
    let total = CPS_CONTAINER_HEADER_LEN
        + prog_rom.len()
        + gfx_rom.len()
        + z80_rom.len()
        + sample_rom.len();
    let mut out = Vec::with_capacity(total);
    out.extend_from_slice(&magic);
    out.extend_from_slice(&1u16.to_le_bytes()); // version 1
    out.extend_from_slice(&flags.to_le_bytes());
    out.extend_from_slice(&(prog_rom.len() as u32).to_le_bytes());
    out.extend_from_slice(&(gfx_rom.len() as u32).to_le_bytes());
    out.extend_from_slice(&(z80_rom.len() as u32).to_le_bytes());
    out.extend_from_slice(&(sample_rom.len() as u32).to_le_bytes());
    out.extend_from_slice(&cpsb_id.to_le_bytes());
    out.push(board as u8);
    out.push(0); // reserved
    out.extend_from_slice(&0u32.to_le_bytes()); // reserved
    debug_assert_eq!(out.len(), CPS_CONTAINER_HEADER_LEN);
    out.extend_from_slice(prog_rom);
    out.extend_from_slice(gfx_rom);
    out.extend_from_slice(z80_rom);
    out.extend_from_slice(sample_rom);
    out
}

/// Converts authentic Capcom CPS 4bpp interleaved bitplane GFX ROM bytes in-place into packed
/// 4bpp nibble pixels (`[p0<<4|p1, p2<<4|p3, p4<<4|p5, p6<<4|p7]`) with zero extra memory.
///
/// Every 4-byte planar span `[bp0, bp1, bp2, bp3]` encodes 8 pixels (MSB `bit 7` = pixel 0).
pub fn decode_cps_gfx_planar_in_place(gfx: &mut [u8]) {
    for chunk in gfx.chunks_exact_mut(4) {
        let bp0 = chunk[0];
        let bp1 = chunk[1];
        let bp2 = chunk[2];
        let bp3 = chunk[3];
        let mut px = [0u8; 8];
        for (x, slot) in px.iter_mut().enumerate() {
            let shift = 7 - x;
            let p0 = (bp0 >> shift) & 1;
            let p1 = (bp1 >> shift) & 1;
            let p2 = (bp2 >> shift) & 1;
            let p3 = (bp3 >> shift) & 1;
            *slot = p0 | (p1 << 1) | (p2 << 2) | (p3 << 3);
        }
        chunk[0] = (px[0] << 4) | px[1];
        chunk[1] = (px[2] << 4) | px[3];
        chunk[2] = (px[4] << 4) | px[5];
        chunk[3] = (px[6] << 4) | px[7];
    }
}

/// Inverse helper encoding 8 pixel indices (`0..=15`) into 4 authentic CPS 4bpp bitplane bytes.
#[inline]
pub const fn encode_cps_planar_span(pixels: [u8; 8]) -> [u8; 4] {
    let mut bp0 = 0u8;
    let mut bp1 = 0u8;
    let mut bp2 = 0u8;
    let mut bp3 = 0u8;
    let mut x = 0usize;
    while x < 8 {
        let p = pixels[x] & 0x0F;
        let bit = 1u8 << (7 - x);
        if (p & 1) != 0 {
            bp0 |= bit;
        }
        if (p & 2) != 0 {
            bp1 |= bit;
        }
        if (p & 4) != 0 {
            bp2 |= bit;
        }
        if (p & 8) != 0 {
            bp3 |= bit;
        }
        x += 1;
    }
    [bp0, bp1, bp2, bp3]
}

/// Part category classified from filenames inside an unencrypted PKZIP STORE ROM bundle.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum CpsBundlePartKind {
    Prog68k,
    GfxTile,
    Z80Sound,
    SampleOkiQsound,
    Eeprom,
    EncryptedForbidden,
    Other,
}

/// Classifies a filename inside an unencrypted CPS PKZIP STORE bundle.
///
/// Strictly flags `.key` / `.xor` / `.enc` decryption key files and proprietary QSound DSP ROMs
/// (`dl-1425`, `qsound.bin`) as [`CpsBundlePartKind::EncryptedForbidden`].
pub fn classify_cps_bundle_entry(name: &str) -> CpsBundlePartKind {
    let base = name
        .trim()
        .rsplit(['/', '\\'])
        .next()
        .unwrap_or("")
        .to_ascii_lowercase();
    if base.is_empty() {
        return CpsBundlePartKind::Other;
    }

    // Strict clean-room policy: reject explicit encryption keys, XOR tables, and proprietary QSound DSP ROMs.
    if base.ends_with(".key")
        || base.ends_with(".xor")
        || base.ends_with(".enc")
        || base.contains("kabuki")
        || base.contains("dl-1425")
        || base == "qsound.bin"
        || base.contains("qsound_dsp")
    {
        return CpsBundlePartKind::EncryptedForbidden;
    }

    if base.ends_with(".eep")
        || base.ends_with(".nv")
        || base.ends_with(".nvram")
        || base.contains("eeprom")
    {
        return CpsBundlePartKind::Eeprom;
    }

    // Z80 Sound Program ROM
    if base.contains("z80")
        || base.contains("audiocpu")
        || base.contains("soundcpu")
        || base.contains("snd")
        || has_part_tag(&base, b'z')
        || has_part_tag(&base, b'm')
    {
        return CpsBundlePartKind::Z80Sound;
    }

    // OKI MSM6295 / QSound Sample ROM
    if base.contains("oki")
        || base.contains("adpcm")
        || base.contains("qsound")
        || base.contains("qsnd")
        || base.contains("sample")
        || base.contains("pcm")
        || has_part_tag(&base, b'q')
        || has_part_tag(&base, b'o')
        || has_part_tag(&base, b'v')
    {
        return CpsBundlePartKind::SampleOkiQsound;
    }

    // GFX Tile ROM
    if base.contains("gfx")
        || base.contains("tile")
        || base.contains("chr")
        || base.contains("obj")
        || base.contains("spr")
        || has_part_tag(&base, b'g')
        || has_part_tag(&base, b'c')
    {
        return CpsBundlePartKind::GfxTile;
    }

    // 68000 Main Program ROM
    if base.contains("prog")
        || base.contains("main")
        || base.contains("68k")
        || base.contains("m68k")
        || has_part_tag(&base, b'p')
        || base.ends_with(".cps")
        || base.ends_with(".cps1")
        || base.ends_with(".cps2")
        || base.ends_with(".bin")
        || base.ends_with(".rom")
    {
        return CpsBundlePartKind::Prog68k;
    }

    CpsBundlePartKind::Other
}

/// Checks arcade part-tag naming conventions such as `*.p1`, `*-p01.bin`, `foo_g2.rom`, `*.prom`.
fn has_part_tag(lower_base: &str, letter: u8) -> bool {
    let bytes = lower_base.as_bytes();
    // Extension form: `.p1`, `.p01`, `.g2`, `.prom`, `.grom`, etc.
    if let Some(dot) = lower_base.rfind('.') {
        let ext = &bytes[dot + 1..];
        if ext.len() >= 2 && ext[0] == letter {
            if ext[1..].iter().all(u8::is_ascii_digit) {
                return true;
            }
            if ext.len() == 4 && &ext[1..4] == b"rom" {
                return true;
            }
        }
        // Stem suffix form: `*-p1.bin`, `*_g02.rom`, `p1.bin`
        let stem = &bytes[..dot];
        let ext_is_rom = ext == b"bin" || ext == b"rom";
        if ext_is_rom {
            if let Some(pos) = stem
                .iter()
                .rposition(|&b| b == b'-' || b == b'_' || b == b'.')
            {
                let tail = &stem[pos + 1..];
                if tail.len() >= 2 && tail[0] == letter && tail[1..].iter().all(u8::is_ascii_digit)
                {
                    return true;
                }
            } else if stem.len() >= 2
                && stem[0] == letter
                && stem[1..].iter().all(u8::is_ascii_digit)
            {
                return true;
            }
        }
    }
    false
}

/// Checks explicit encrypted header magic tags rejected under the strict clean-room policy.
fn check_explicitly_encrypted_magic(bytes: &[u8]) -> Result<(), CoreError> {
    if bytes.len() >= 4 {
        let magic = &bytes[0..4];
        if magic == b"CPSX" || magic == b"CPSK" || magic == b"CPSE" {
            return Err(CoreError::EncryptedMediaUnsupported(
                "encrypted CPS ROM container is not supported (strictly unencrypted ROM sets only)",
            ));
        }
        if magic == b"XORS" || magic == b"KABK" || magic == b"QDSP" {
            return Err(CoreError::EncryptedMediaUnsupported(
                "proprietary CPS XOR/Kabuki keys and QSound DSP ROMs are strictly forbidden",
            ));
        }
    }
    Ok(())
}

impl CpsRomSet {
    /// Parses an unencrypted CPS container (`.cps`/`.cps1`/`.cps2`/`CPSQ`), an uncompressed
    /// PKZIP STORE ROM bundle, or a raw unencrypted 68000 ROM.
    ///
    /// Empty input loads the built-in clean-room synthetic smoke ROM automatically.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, CoreError> {
        if bytes.is_empty() {
            return Ok(Self::synthetic_smoke());
        }

        check_explicitly_encrypted_magic(bytes)?;

        // 1. Clean-room `.cps` / `.cps1` / `.cps2` / `CPSQ` container
        if bytes.len() >= 4
            && (bytes[0..4] == MAGIC_CPS1 || bytes[0..4] == MAGIC_CPS2 || bytes[0..4] == MAGIC_CPSQ)
        {
            return Self::parse_cps_container(bytes, false);
        }

        // 2. Uncompressed PKZIP STORE bundle (`PK\x03\x04`)
        if bytes.len() >= 4 && &bytes[0..4] == b"PK\x03\x04" {
            return Self::parse_zip_store_bundle(bytes);
        }

        // 3. Raw unencrypted 68000 ROM binary
        if bytes.len() < 8 {
            return Err(CoreError::InvalidMedia(String::from(
                "CPS ROM image too small (minimum 8 bytes for 68000 reset vector)",
            )));
        }
        let fingerprint = sha256(bytes);
        Ok(Self {
            raw_container: bytes.to_vec(),
            prog_rom: bytes.to_vec(),
            gfx_rom: Vec::new(),
            z80_rom: Vec::new(),
            sample_rom: Vec::new(),
            initial_eeprom: None,
            meta: CpsRomMetadata {
                detected_board: CpsEffectiveBoard::Cps1,
                cpsb_id: 0x0000,
                is_synthetic_smoke: false,
                source_kind: CpsMediaSourceKind::RawM68kRom,
            },
            fingerprint,
            cow_prog_pages: BTreeMap::new(),
        })
    }

    /// Constructs the built-in clean-room synthetic smoke ROM set.
    pub fn synthetic_smoke() -> Self {
        let raw = crate::smoke_rom::build_synthetic_smoke_rom();
        let mut rom = Self::parse_cps_container(&raw, true)
            .expect("built-in clean-room synthetic smoke ROM must always parse cleanly");
        rom.meta.is_synthetic_smoke = true;
        rom.meta.source_kind = CpsMediaSourceKind::SyntheticSmoke;
        rom
    }

    fn parse_cps_container(bytes: &[u8], is_smoke: bool) -> Result<Self, CoreError> {
        if bytes.len() < CPS_CONTAINER_HEADER_LEN {
            return Err(CoreError::InvalidMedia(String::from(
                "truncated CPS container header (expected at least 32 bytes)",
            )));
        }
        let magic = &bytes[0..4];
        let version = u16::from_le_bytes([bytes[4], bytes[5]]);
        let flags = u16::from_le_bytes([bytes[6], bytes[7]]);

        if (flags & CPS_FLAG_ENCRYPTED) != 0 {
            return Err(CoreError::EncryptedMediaUnsupported(
                "CPS container sets encrypted flag; only unencrypted / decrypted ROM sets are supported",
            ));
        }

        let default_board = if magic == MAGIC_CPS2 {
            CpsEffectiveBoard::Cps2
        } else if magic == MAGIC_CPSQ {
            CpsEffectiveBoard::Cps1Qsound
        } else {
            CpsEffectiveBoard::Cps1
        };

        if version == 2 {
            // Tagged chunk container: header [0..16] followed by [tag:4][len:u32 LE][payload:len]
            return Self::parse_tagged_container(bytes, default_board, flags, is_smoke);
        }
        if version != 1 {
            return Err(CoreError::UnsupportedFormat(format!(
                "unsupported CPS container version {version}"
            )));
        }

        let prog_len = u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]) as usize;
        let gfx_len = u32::from_le_bytes([bytes[12], bytes[13], bytes[14], bytes[15]]) as usize;
        let z80_len = u32::from_le_bytes([bytes[16], bytes[17], bytes[18], bytes[19]]) as usize;
        let sample_len = u32::from_le_bytes([bytes[20], bytes[21], bytes[22], bytes[23]]) as usize;
        let cpsb_id = u16::from_le_bytes([bytes[24], bytes[25]]);
        let board_hint = bytes[26];

        let needed = CPS_CONTAINER_HEADER_LEN
            .checked_add(prog_len)
            .and_then(|v| v.checked_add(gfx_len))
            .and_then(|v| v.checked_add(z80_len))
            .and_then(|v| v.checked_add(sample_len))
            .ok_or_else(|| CoreError::InvalidMedia(String::from("CPS container size overflow")))?;
        if bytes.len() < needed {
            return Err(CoreError::InvalidMedia(format!(
                "truncated CPS container: expected {needed} bytes, got {}",
                bytes.len()
            )));
        }

        let mut cursor = CPS_CONTAINER_HEADER_LEN;
        let prog_rom = bytes[cursor..cursor + prog_len].to_vec();
        cursor += prog_len;
        let mut gfx_rom = bytes[cursor..cursor + gfx_len].to_vec();
        cursor += gfx_len;
        let z80_rom = bytes[cursor..cursor + z80_len].to_vec();
        cursor += z80_len;
        let sample_rom = bytes[cursor..cursor + sample_len].to_vec();

        if (flags & CPS_FLAG_GFX_PREPACKED) == 0 && !gfx_rom.is_empty() {
            decode_cps_gfx_planar_in_place(&mut gfx_rom);
        }

        let detected_board = match board_hint {
            1 => CpsEffectiveBoard::Cps1,
            2 => CpsEffectiveBoard::Cps1Qsound,
            3 => CpsEffectiveBoard::Cps2,
            _ => default_board,
        };

        let fingerprint = sha256(bytes);
        Ok(Self {
            raw_container: bytes.to_vec(),
            prog_rom,
            gfx_rom,
            z80_rom,
            sample_rom,
            initial_eeprom: None,
            meta: CpsRomMetadata {
                detected_board,
                cpsb_id,
                is_synthetic_smoke: is_smoke,
                source_kind: CpsMediaSourceKind::CpsContainer,
            },
            fingerprint,
            cow_prog_pages: BTreeMap::new(),
        })
    }

    fn parse_tagged_container(
        bytes: &[u8],
        default_board: CpsEffectiveBoard,
        flags: u16,
        is_smoke: bool,
    ) -> Result<Self, CoreError> {
        let mut prog_rom = Vec::new();
        let mut gfx_rom = Vec::new();
        let mut z80_rom = Vec::new();
        let mut sample_rom = Vec::new();
        let mut initial_eeprom = None;
        let mut cpsb_id = 0u16;
        let mut detected_board = default_board;

        let mut cursor = 16usize;
        while cursor + 8 <= bytes.len() {
            let tag = &bytes[cursor..cursor + 4];
            let len = u32::from_le_bytes([
                bytes[cursor + 4],
                bytes[cursor + 5],
                bytes[cursor + 6],
                bytes[cursor + 7],
            ]) as usize;
            cursor += 8;
            let end = cursor
                .checked_add(len)
                .ok_or_else(|| CoreError::InvalidMedia(String::from("tagged chunk overflow")))?;
            if end > bytes.len() {
                return Err(CoreError::InvalidMedia(String::from(
                    "truncated tagged chunk in CPS v2 container",
                )));
            }
            let payload = &bytes[cursor..end];
            cursor = end;

            match tag {
                b"PROG" | b"68K " => prog_rom.extend_from_slice(payload),
                b"GFX " | b"TILE" => gfx_rom.extend_from_slice(payload),
                b"Z80 " | b"SND " => z80_rom.extend_from_slice(payload),
                b"OKI " | b"SMPL" => sample_rom.extend_from_slice(payload),
                b"QSND" => {
                    sample_rom.extend_from_slice(payload);
                    if detected_board == CpsEffectiveBoard::Cps1 {
                        detected_board = CpsEffectiveBoard::Cps1Qsound;
                    }
                }
                b"EEPR" => initial_eeprom = Some(payload.to_vec()),
                b"CONF" | b"META" => {
                    if payload.len() >= 2 {
                        cpsb_id = u16::from_le_bytes([payload[0], payload[1]]);
                    }
                    if payload.len() >= 3 {
                        detected_board = match payload[2] {
                            1 => CpsEffectiveBoard::Cps1,
                            2 => CpsEffectiveBoard::Cps1Qsound,
                            3 => CpsEffectiveBoard::Cps2,
                            _ => detected_board,
                        };
                    }
                }
                b"KEY " | b"XOR " | b"KABK" | b"QDSP" => {
                    return Err(CoreError::EncryptedMediaUnsupported(
                        "proprietary key/XOR/QSound DSP chunk rejected under clean-room policy",
                    ));
                }
                _ => {}
            }
        }

        if prog_rom.is_empty() {
            return Err(CoreError::InvalidMedia(String::from(
                "CPS v2 tagged container missing PROG 68000 ROM chunk",
            )));
        }
        if (flags & CPS_FLAG_GFX_PREPACKED) == 0 && !gfx_rom.is_empty() {
            decode_cps_gfx_planar_in_place(&mut gfx_rom);
        }

        let fingerprint = sha256(bytes);
        Ok(Self {
            raw_container: bytes.to_vec(),
            prog_rom,
            gfx_rom,
            z80_rom,
            sample_rom,
            initial_eeprom,
            meta: CpsRomMetadata {
                detected_board,
                cpsb_id,
                is_synthetic_smoke: is_smoke,
                source_kind: CpsMediaSourceKind::CpsContainer,
            },
            fingerprint,
            cow_prog_pages: BTreeMap::new(),
        })
    }

    /// Parses an uncompressed PKZIP STORE (`method = 0`) bundle matching
    /// `apps/web/src/worker/cps-control.ts::packUncompressedRomBundleZip`.
    fn parse_zip_store_bundle(bytes: &[u8]) -> Result<Self, CoreError> {
        let mut entries: Vec<(String, &[u8])> = Vec::new();
        let mut offset = 0usize;

        while offset + 30 <= bytes.len() && &bytes[offset..offset + 4] == b"PK\x03\x04" {
            let gp_flags = u16::from_le_bytes([bytes[offset + 6], bytes[offset + 7]]);
            if (gp_flags & 0x0001) != 0 {
                return Err(CoreError::EncryptedMediaUnsupported(
                    "encrypted PKZIP archive entries are not supported",
                ));
            }
            let method = u16::from_le_bytes([bytes[offset + 8], bytes[offset + 9]]);
            if method != 0 {
                return Err(CoreError::UnsupportedFormat(format!(
                    "CPS ZIP bundle uses compression method {method}; only uncompressed STORE (method 0) bundles are supported"
                )));
            }
            let comp_size = u32::from_le_bytes([
                bytes[offset + 18],
                bytes[offset + 19],
                bytes[offset + 20],
                bytes[offset + 21],
            ]) as usize;
            let name_len = u16::from_le_bytes([bytes[offset + 26], bytes[offset + 27]]) as usize;
            let extra_len = u16::from_le_bytes([bytes[offset + 28], bytes[offset + 29]]) as usize;

            let name_start = offset + 30;
            let data_start = name_start
                .checked_add(name_len)
                .and_then(|v| v.checked_add(extra_len))
                .ok_or_else(|| CoreError::InvalidMedia(String::from("ZIP header overflow")))?;
            let data_end = data_start
                .checked_add(comp_size)
                .ok_or_else(|| CoreError::InvalidMedia(String::from("ZIP entry size overflow")))?;
            if data_end > bytes.len() {
                return Err(CoreError::InvalidMedia(String::from(
                    "truncated PKZIP STORE bundle entry",
                )));
            }

            let name = core::str::from_utf8(&bytes[name_start..name_start + name_len])
                .unwrap_or("rom.bin");
            let data = &bytes[data_start..data_end];
            if !name.ends_with('/') {
                entries.push((String::from(name), data));
            }
            offset = data_end;
        }

        if entries.is_empty() {
            return Err(CoreError::InvalidMedia(String::from(
                "PKZIP STORE bundle contains no ROM files",
            )));
        }

        // If the ZIP contains a single `.cps`/`.cps1`/`.cps2` container, unwrap directly!
        if entries.len() == 1 {
            let (_, payload) = entries[0];
            if payload.len() >= 4
                && (payload[0..4] == MAGIC_CPS1
                    || payload[0..4] == MAGIC_CPS2
                    || payload[0..4] == MAGIC_CPSQ)
            {
                return Self::parse_cps_container(payload, false);
            }
        }

        // Sort deterministically by lowercase filename so part concatenation order is stable.
        entries.sort_by_key(|a| a.0.to_ascii_lowercase());

        let mut prog_rom = Vec::new();
        let mut gfx_rom = Vec::new();
        let mut z80_rom = Vec::new();
        let mut sample_rom = Vec::new();
        let mut initial_eeprom = None;
        let mut hint_cps2 = false;
        let mut hint_qsound = false;

        for (name, data) in &entries {
            check_explicitly_encrypted_magic(data)?;
            let lower = name.to_ascii_lowercase();
            if lower.contains("cps2") {
                hint_cps2 = true;
            }
            if lower.contains("qsound") || lower.contains("qsnd") || has_part_tag(&lower, b'q') {
                hint_qsound = true;
            }
            match classify_cps_bundle_entry(name) {
                CpsBundlePartKind::EncryptedForbidden => {
                    return Err(CoreError::EncryptedMediaUnsupported(
                        "bundle contains forbidden Kabuki/CPS-2 key, XOR table, or proprietary QSound DSP ROM",
                    ));
                }
                CpsBundlePartKind::Prog68k => prog_rom.extend_from_slice(data),
                CpsBundlePartKind::GfxTile => gfx_rom.extend_from_slice(data),
                CpsBundlePartKind::Z80Sound => z80_rom.extend_from_slice(data),
                CpsBundlePartKind::SampleOkiQsound => sample_rom.extend_from_slice(data),
                CpsBundlePartKind::Eeprom => initial_eeprom = Some((*data).to_vec()),
                CpsBundlePartKind::Other => {}
            }
        }

        if prog_rom.is_empty() {
            return Err(CoreError::InvalidMedia(String::from(
                "CPS ZIP bundle contains no 68000 P-ROM entries",
            )));
        }
        if !gfx_rom.is_empty() {
            decode_cps_gfx_planar_in_place(&mut gfx_rom);
        }

        let detected_board = if hint_cps2 {
            CpsEffectiveBoard::Cps2
        } else if hint_qsound {
            CpsEffectiveBoard::Cps1Qsound
        } else {
            CpsEffectiveBoard::Cps1
        };

        let fingerprint = sha256(bytes);
        Ok(Self {
            raw_container: bytes.to_vec(),
            prog_rom,
            gfx_rom,
            z80_rom,
            sample_rom,
            initial_eeprom,
            meta: CpsRomMetadata {
                detected_board,
                cpsb_id: 0x0000,
                is_synthetic_smoke: false,
                source_kind: CpsMediaSourceKind::ZipStoreBundle,
            },
            fingerprint,
            cow_prog_pages: BTreeMap::new(),
        })
    }

    /// Reads one byte from 68000 P-ROM (`0x000000..=0x3FFFFF`), applying CoW cheat pages when active.
    #[inline(always)]
    pub fn read_prog_u8(&self, addr: u32) -> u8 {
        if self.prog_rom.is_empty() {
            return 0xFF;
        }
        let mapped = (addr as usize) % self.prog_rom.len();
        if !self.cow_prog_pages.is_empty() {
            let page = mapped >> PAGE_SHIFT;
            if let Some(cow) = self.cow_prog_pages.get(&page) {
                return cow[mapped & PAGE_MASK];
            }
        }
        self.prog_rom[mapped]
    }

    /// Reads one big-endian 16-bit word from 68000 P-ROM (`addr` even).
    #[inline(always)]
    pub fn read_prog_u16(&self, addr: u32) -> u16 {
        let len = self.prog_rom.len();
        if len < 2 {
            return 0xFFFF;
        }
        let mapped = (addr as usize) % len;
        if self.cow_prog_pages.is_empty() && mapped + 1 < len {
            return u16::from_be_bytes([self.prog_rom[mapped], self.prog_rom[mapped + 1]]);
        }
        let hi = self.read_prog_u8(addr);
        let lo = self.read_prog_u8(addr.wrapping_add(1));
        u16::from_be_bytes([hi, lo])
    }

    /// Refreshes Copy-on-Write 4 KiB P-ROM cheat overlay pages from active ROM cheats.
    pub fn sync_rom_cheats(&mut self, cheats: &[CheatEntry]) {
        self.cow_prog_pages.clear();
        if self.prog_rom.is_empty() {
            return;
        }
        for entry in cheats {
            if !entry.enabled {
                continue;
            }
            let CheatKind::RomCompareReplace {
                addr,
                value,
                compare,
            } = entry.kind
            else {
                continue;
            };
            let mapped = (addr as usize) % self.prog_rom.len();
            if let Some(expected) = compare {
                if self.prog_rom[mapped] != expected {
                    continue;
                }
            }
            let page_idx = mapped >> PAGE_SHIFT;
            let page_off = mapped & PAGE_MASK;
            let cow = self.cow_prog_pages.entry(page_idx).or_insert_with(|| {
                let mut page = [0xFFu8; PAGE_SIZE];
                let base = page_idx << PAGE_SHIFT;
                let avail = self.prog_rom.len().saturating_sub(base).min(PAGE_SIZE);
                page[..avail].copy_from_slice(&self.prog_rom[base..base + avail]);
                page
            });
            cow[page_off] = value;
        }
    }

    /// Number of currently allocated CoW ROM cheat patch pages.
    #[inline]
    pub fn cow_page_count(&self) -> usize {
        self.cow_prog_pages.len()
    }
}
