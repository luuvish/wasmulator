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

use alloc::borrow::Cow;
use alloc::collections::BTreeMap;
use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;
use core::cmp::Ordering;
use wasmulator_core_api::{CheatEntry, CheatKind, CoreError};
use wasmulator_runtime::{sha256, PAGE_MASK, PAGE_SHIFT, PAGE_SIZE};

use crate::profile::CpsEffectiveBoard;

/// Maximum uncompressed size of any single ZIP bundle entry (`64 MiB`, zip-bomb guard).
const MAX_ZIP_ENTRY_BYTES: usize = 64 * 1024 * 1024;

/// Standard Capcom CPS-2 PCB GFX unshuffle bank size (`2 MiB = 0x20_0000` bytes).
pub const CPS2_GFX_UNSHUFFLE_BANK_BYTES: usize = 0x20_0000;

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
/// Container header flag bit 2: disables automatic 68000 reset-vector 16-bit word-swap detection.
pub const CPS_FLAG_NO_BYTESWAP: u16 = 0x0004;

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

/// Checks whether a candidate `(ssp, pc)` pair looks like a valid CPS 68000 reset vector pair.
#[inline]
fn is_valid_cps_m68k_vectors(ssp: u32, pc: u32, rom_len: usize) -> bool {
    let ssp_ok = (ssp & 1) == 0
        && ((0x00FF_0000..=0x0100_0000).contains(&ssp)
            || (0x0090_0000..=0x0093_0000).contains(&ssp));
    let pc_limit = rom_len.clamp(0x0000_0100, 0x0040_0000) as u32;
    let pc_ok = (pc & 1) == 0 && pc >= 0x0000_0008 && pc < pc_limit;
    ssp_ok && pc_ok
}

/// Auto-detects 16-bit word-swapped (`ROM_LOAD16_WORD_SWAP`) 68000 program ROMs via the initial
/// SSP/PC reset vectors at `$000000..$000007` and byte-swaps in-place to big-endian 68000 order.
///
/// Returns `true` if the ROM was swapped. Pure endianness normalization — zero decryption.
pub fn normalize_cps_m68k_endianness(prog: &mut [u8]) -> bool {
    if prog.len() < 8 || (prog.len() & 1) != 0 {
        return false;
    }
    let ssp_be = u32::from_be_bytes([prog[0], prog[1], prog[2], prog[3]]);
    let pc_be = u32::from_be_bytes([prog[4], prog[5], prog[6], prog[7]]);
    if is_valid_cps_m68k_vectors(ssp_be, pc_be, prog.len()) {
        return false;
    }
    let ssp_sw = u32::from_be_bytes([prog[1], prog[0], prog[3], prog[2]]);
    let pc_sw = u32::from_be_bytes([prog[5], prog[4], prog[7], prog[6]]);
    if is_valid_cps_m68k_vectors(ssp_sw, pc_sw, prog.len()) {
        for pair in prog.chunks_exact_mut(2) {
            pair.swap(0, 1);
        }
        return true;
    }
    false
}

/// Interleaves paired even (high byte) and odd (low byte) 68000 program ROM chips into
/// big-endian 16-bit words (`[even[i], odd[i]]`).
pub fn interleave_m68k_even_odd(even: &[u8], odd: &[u8]) -> Vec<u8> {
    let n = even.len().min(odd.len());
    let mut out = Vec::with_capacity(n * 2);
    for i in 0..n {
        out.push(even[i]);
        out.push(odd[i]);
    }
    out
}

/// Interleaves 4 equal-sized 16-bit CPS GFX ROM chips (`ROM_LOAD64_WORD`) into a 64-bit bus
/// stream (`[p0[w], p1[w], p2[w], p3[w]]`, 2 bytes per chip per 8-byte 64-bit group).
pub fn interleave_gfx_64_word(parts: [&[u8]; 4]) -> Vec<u8> {
    let words = parts.iter().map(|p| p.len() / 2).min().unwrap_or(0);
    let mut out = Vec::with_capacity(words * 8);
    for w in 0..words {
        let off = w * 2;
        for part in &parts {
            out.push(part[off]);
            out.push(part[off + 1]);
        }
    }
    out
}

/// Interleaves 8 equal-sized 8-bit CPS-1 GFX ROM chips (`ROM_LOAD64_BYTE`) into a 64-bit bus
/// stream (`[p0[i], p1[i], ..., p7[i]]`, 1 byte per chip per 8-byte 64-bit group).
pub fn interleave_gfx_64_byte(parts: [&[u8]; 8]) -> Vec<u8> {
    let len = parts.iter().map(|p| p.len()).min().unwrap_or(0);
    let mut out = Vec::with_capacity(len * 8);
    for i in 0..len {
        for part in &parts {
            out.push(part[i]);
        }
    }
    out
}

/// In-place recursive 64-bit perfect-unshuffle over a power-of-two slice of 8-byte (`u64`) blocks
/// matching Capcom CPS-2 PCB GFX address line routing (zero allocations, `#![forbid(unsafe_code)]`).
pub fn unshuffle_u64_slice(buf: &mut [u8]) {
    if (buf.len() & 7) != 0 {
        return;
    }
    let len_u64 = buf.len() / 8;
    if len_u64 < 4 || !len_u64.is_power_of_two() {
        return;
    }
    let half_u64 = len_u64 / 2;
    let half_bytes = half_u64 * 8;
    let (left, right) = buf.split_at_mut(half_bytes);
    unshuffle_u64_slice(left);
    unshuffle_u64_slice(right);
    let quarter_bytes = (half_u64 / 2) * 8;
    left[quarter_bytes..half_bytes].swap_with_slice(&mut right[0..quarter_bytes]);
}

/// Unshuffles authentic Capcom CPS-2 64-bit GFX ROM banks (`0x20_0000`-byte = `2 MiB` banks,
/// or a smaller power-of-two `>= 32`-byte buffer) in-place before 4bpp planar decoding.
pub fn unshuffle_cps2_gfx(gfx: &mut [u8]) {
    if gfx.len() >= CPS2_GFX_UNSHUFFLE_BANK_BYTES {
        for bank in gfx.chunks_exact_mut(CPS2_GFX_UNSHUFFLE_BANK_BYTES) {
            unshuffle_u64_slice(bank);
        }
    } else if gfx.len() >= 32 && (gfx.len() & 7) == 0 && (gfx.len() / 8).is_power_of_two() {
        unshuffle_u64_slice(gfx);
    }
}

/// Parses standard MAME CPS-2 PCB numeric socket extensions (`*.01`, `*.03a`, `*.11m`, `*.13m`..`*.20m`).
fn parse_cps_pcb_socket_num(lower_base: &str) -> Option<(u8, bool)> {
    let (_, ext) = lower_base.rsplit_once('.')?;
    let bytes = ext.as_bytes();
    if bytes.len() < 2 || bytes.len() > 3 {
        return None;
    }
    if !bytes[0].is_ascii_digit() || !bytes[1].is_ascii_digit() {
        return None;
    }
    let mut has_m_suffix = false;
    if bytes.len() == 3 {
        if !bytes[2].is_ascii_alphabetic() {
            return None;
        }
        has_m_suffix = bytes[2] == b'm';
    }
    let num = (bytes[0] - b'0') * 10 + (bytes[1] - b'0');
    if (1..=20).contains(&num) {
        Some((num, has_m_suffix))
    } else {
        None
    }
}

/// Natural numeric filename comparator (`g2` before `g10`, case-insensitive).
fn natural_cmp_ascii(a: &str, b: &str) -> Ordering {
    let ab = a.as_bytes();
    let bb = b.as_bytes();
    let mut i = 0usize;
    let mut j = 0usize;
    while i < ab.len() && j < bb.len() {
        if ab[i].is_ascii_digit() && bb[j].is_ascii_digit() {
            let i0 = i;
            let j0 = j;
            while i < ab.len() && ab[i].is_ascii_digit() {
                i += 1;
            }
            while j < bb.len() && bb[j].is_ascii_digit() {
                j += 1;
            }
            let mut na = 0u64;
            for &d in &ab[i0..i] {
                na = na.saturating_mul(10).saturating_add(u64::from(d - b'0'));
            }
            let mut nb = 0u64;
            for &d in &bb[j0..j] {
                nb = nb.saturating_mul(10).saturating_add(u64::from(d - b'0'));
            }
            match na.cmp(&nb) {
                Ordering::Equal => match (i - i0).cmp(&(j - j0)) {
                    Ordering::Equal => {}
                    ord => return ord,
                },
                ord => return ord,
            }
        } else {
            let ca = ab[i].to_ascii_lowercase();
            let cb = bb[j].to_ascii_lowercase();
            if ca != cb {
                return ca.cmp(&cb);
            }
            i += 1;
            j += 1;
        }
    }
    ab.len().cmp(&bb.len())
}

/// Extracts lowercase basename from a ZIP path (`dir/sub/file.bin` -> `file.bin`).
#[inline]
fn basename_lower(name: &str) -> String {
    name.trim()
        .rsplit(['/', '\\'])
        .next()
        .unwrap_or("")
        .to_ascii_lowercase()
}

/// Part category classified from filenames inside an unencrypted PKZIP ROM bundle.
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

/// Classifies a filename inside an unencrypted CPS PKZIP bundle.
///
/// Strictly flags `.key` / `.xor` / `.enc` decryption key files and proprietary QSound DSP ROMs
/// (`dl-1425`, `qsound.bin`) as [`CpsBundlePartKind::EncryptedForbidden`].
pub fn classify_cps_bundle_entry(name: &str) -> CpsBundlePartKind {
    let base = basename_lower(name);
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

    // Explicit Z80 audio CPU tokens (checked before generic `"qsound"` so `qsound_z80.bin` -> Z80)
    if base.contains("z80")
        || base.contains("audiocpu")
        || base.contains("soundcpu")
        || has_part_tag(&base, b'z')
        || has_part_tag(&base, b'm')
    {
        return CpsBundlePartKind::Z80Sound;
    }

    // Explicit 68000 program tokens (checked before generic `"qsound"` so `cps2_qsound_prog.bin` -> Prog68k)
    if base.contains("prog")
        || base.contains("main")
        || base.contains("68k")
        || base.contains("m68k")
        || has_part_tag(&base, b'p')
    {
        return CpsBundlePartKind::Prog68k;
    }

    // Explicit GFX tile tokens (checked before `"qsound"` / `"snd"`)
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

    // Explicit OKI MSM6295 / QSound sample tokens (checked BEFORE generic `"snd"` so `snd_oki.bin` -> Sample!)
    if base.contains("oki")
        || base.contains("adpcm")
        || base.contains("sample")
        || base.contains("pcm")
        || base.contains("qsnd")
        || base.contains("qsound")
        || has_part_tag(&base, b'q')
        || has_part_tag(&base, b'o')
        || has_part_tag(&base, b'v')
    {
        return CpsBundlePartKind::SampleOkiQsound;
    }

    // Generic sound CPU token (after OKI/sample checks)
    if base.contains("snd") || base.contains("sound") {
        return CpsBundlePartKind::Z80Sound;
    }

    // Standard Capcom CPS-2 PCB socket extensions (`*.01..02` Z80, `*.03..10` 68k, `*.11..12` QSound, `*.13..20` GFX)
    if let Some((sock, _)) = parse_cps_pcb_socket_num(&base) {
        return match sock {
            1..=2 => CpsBundlePartKind::Z80Sound,
            3..=10 => CpsBundlePartKind::Prog68k,
            11..=12 => CpsBundlePartKind::SampleOkiQsound,
            13..=20 => CpsBundlePartKind::GfxTile,
            _ => CpsBundlePartKind::Other,
        };
    }

    // Generic 68k ROM / container fallback extensions
    if base.ends_with(".cps")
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

        // 2. PKZIP bundle (STORE method 0 or DEFLATE method 8, parsed via Central Directory)
        if bytes.len() >= 4 && (&bytes[0..4] == b"PK\x03\x04" || &bytes[0..4] == b"PK\x05\x06") {
            return Self::parse_zip_bundle(bytes);
        }

        // 3. Raw unencrypted 68000 ROM binary (auto-normalizes 16-bit byte-swapped reset vectors)
        if bytes.len() < 8 {
            return Err(CoreError::InvalidMedia(String::from(
                "CPS ROM image too small (minimum 8 bytes for 68000 reset vector)",
            )));
        }
        let fingerprint = sha256(bytes);
        let mut prog_rom = bytes.to_vec();
        let _ = normalize_cps_m68k_endianness(&mut prog_rom);
        Ok(Self {
            raw_container: bytes.to_vec(),
            prog_rom,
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
        let mut prog_rom = bytes[cursor..cursor + prog_len].to_vec();
        cursor += prog_len;
        let mut gfx_rom = bytes[cursor..cursor + gfx_len].to_vec();
        cursor += gfx_len;
        let z80_rom = bytes[cursor..cursor + z80_len].to_vec();
        cursor += z80_len;
        let sample_rom = bytes[cursor..cursor + sample_len].to_vec();

        if (flags & CPS_FLAG_NO_BYTESWAP) == 0 && !prog_rom.is_empty() {
            let _ = normalize_cps_m68k_endianness(&mut prog_rom);
        }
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
        if (flags & CPS_FLAG_NO_BYTESWAP) == 0 {
            let _ = normalize_cps_m68k_endianness(&mut prog_rom);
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

    /// Parses an unencrypted PKZIP bundle (STORE `method = 0` or DEFLATE `method = 8`) via the
    /// End-of-Central-Directory (`PK\x05\x06`) and Central Directory (`PK\x01\x02`), properly
    /// supporting Data Descriptor Bit 3 (`gp_flags & 0x0008`), natural numeric sorting, 68000
    /// odd/even byte interleaving & word-swap normalization, 4-way/8-way 64-bit GFX interleaving,
    /// and CPS-2 64-bit GFX bank unshuffling.
    fn parse_zip_bundle(bytes: &[u8]) -> Result<Self, CoreError> {
        let entries = extract_zip_central_directory_entries(bytes)?;

        if entries.is_empty() {
            return Err(CoreError::InvalidMedia(String::from(
                "PKZIP bundle contains no ROM files",
            )));
        }

        // If the ZIP contains a single `.cps`/`.cps1`/`.cps2`/`CPSQ` container, unwrap directly!
        if entries.len() == 1 {
            let payload = entries[0].1.as_ref();
            if payload.len() >= 4
                && (payload[0..4] == MAGIC_CPS1
                    || payload[0..4] == MAGIC_CPS2
                    || payload[0..4] == MAGIC_CPSQ)
            {
                return Self::parse_cps_container(payload, false);
            }
        }

        // Sort deterministically in natural numeric order (`g2` before `g10`).
        let mut entries = entries;
        entries.sort_by(|a, b| natural_cmp_ascii(&a.0, &b.0));

        let mut prog_parts: Vec<(String, Cow<'_, [u8]>)> = Vec::new();
        let mut gfx_parts: Vec<(String, Cow<'_, [u8]>)> = Vec::new();
        let mut z80_rom = Vec::new();
        let mut sample_rom = Vec::new();
        let mut initial_eeprom = None;
        let mut hint_cps2 = false;
        let mut hint_qsound = false;
        let mut has_cps2_m_gfx = false;

        for (name, data) in entries {
            check_explicitly_encrypted_magic(&data)?;
            let lower_path = name.to_ascii_lowercase();
            let base = basename_lower(&name);
            if lower_path.contains("cps2") {
                hint_cps2 = true;
            }
            if base.contains("qsound") || base.contains("qsnd") || has_part_tag(&base, b'q') {
                hint_qsound = true;
            }
            if let Some((sock, has_m)) = parse_cps_pcb_socket_num(&base) {
                if (11..=12).contains(&sock) {
                    hint_qsound = true;
                    if has_m {
                        hint_cps2 = true;
                    }
                } else if (13..=20).contains(&sock) && has_m {
                    has_cps2_m_gfx = true;
                }
            }
            match classify_cps_bundle_entry(&name) {
                CpsBundlePartKind::EncryptedForbidden => {
                    return Err(CoreError::EncryptedMediaUnsupported(
                        "bundle contains forbidden Kabuki/CPS-2 key, XOR table, or proprietary QSound DSP ROM",
                    ));
                }
                CpsBundlePartKind::Prog68k => prog_parts.push((base, data)),
                CpsBundlePartKind::GfxTile => gfx_parts.push((base, data)),
                CpsBundlePartKind::Z80Sound => z80_rom.extend_from_slice(&data),
                CpsBundlePartKind::SampleOkiQsound => sample_rom.extend_from_slice(&data),
                CpsBundlePartKind::Eeprom => initial_eeprom = Some(data.into_owned()),
                CpsBundlePartKind::Other => {}
            }
        }
        if has_cps2_m_gfx && hint_qsound {
            hint_cps2 = true;
        }

        let mut prog_rom = assemble_bundle_prog_rom(&prog_parts);
        if prog_rom.is_empty() {
            return Err(CoreError::InvalidMedia(String::from(
                "CPS ZIP bundle contains no 68000 P-ROM entries",
            )));
        }
        let _ = normalize_cps_m68k_endianness(&mut prog_rom);

        let mut gfx_rom = assemble_bundle_gfx_rom(&gfx_parts, hint_cps2);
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

/// Extracted `(path, payload)` entry from a PKZIP Central Directory.
type ZipEntry<'a> = (String, Cow<'a, [u8]>);

/// Locates the PKZIP End-of-Central-Directory (`PK\x05\x06`) and extracts every non-directory
/// entry using Central Directory sizes (handling Data Descriptor Bit 3) and inflating DEFLATE
/// (`method = 8`) via `miniz_oxide`.
fn extract_zip_central_directory_entries<'a>(
    bytes: &'a [u8],
) -> Result<Vec<ZipEntry<'a>>, CoreError> {
    if bytes.len() < 22 {
        return Err(CoreError::InvalidMedia(String::from(
            "truncated PKZIP archive (smaller than EOCD header)",
        )));
    }
    let min_eocd = bytes.len().saturating_sub(22 + 65_535);
    let mut eocd_pos = None;
    let mut pos = bytes.len() - 22;
    loop {
        if &bytes[pos..pos + 4] == b"PK\x05\x06" {
            let comment_len = u16::from_le_bytes([bytes[pos + 20], bytes[pos + 21]]) as usize;
            if pos + 22 + comment_len == bytes.len() {
                eocd_pos = Some(pos);
                break;
            }
        }
        if pos == min_eocd {
            break;
        }
        pos -= 1;
    }

    let eocd = eocd_pos.ok_or_else(|| {
        CoreError::InvalidMedia(String::from(
            "PKZIP archive missing End-of-Central-Directory (PK\\x05\\x06)",
        ))
    })?;

    let entry_count = u16::from_le_bytes([bytes[eocd + 10], bytes[eocd + 11]]) as usize;
    let cd_size = u32::from_le_bytes([
        bytes[eocd + 12],
        bytes[eocd + 13],
        bytes[eocd + 14],
        bytes[eocd + 15],
    ]) as usize;
    let cd_offset = u32::from_le_bytes([
        bytes[eocd + 16],
        bytes[eocd + 17],
        bytes[eocd + 18],
        bytes[eocd + 19],
    ]) as usize;

    let cd_end = cd_offset
        .checked_add(cd_size)
        .ok_or_else(|| CoreError::InvalidMedia(String::from("ZIP Central Directory overflow")))?;
    if cd_end > bytes.len() {
        return Err(CoreError::InvalidMedia(String::from(
            "truncated PKZIP Central Directory",
        )));
    }

    let mut entries = Vec::with_capacity(entry_count.min(256));
    let mut cursor = cd_offset;
    for _ in 0..entry_count {
        if cursor + 46 > cd_end || &bytes[cursor..cursor + 4] != b"PK\x01\x02" {
            return Err(CoreError::InvalidMedia(String::from(
                "invalid PKZIP Central Directory file header",
            )));
        }
        let gp_flags = u16::from_le_bytes([bytes[cursor + 8], bytes[cursor + 9]]);
        let method = u16::from_le_bytes([bytes[cursor + 10], bytes[cursor + 11]]);
        if (gp_flags & 0x0001) != 0 || method == 99 {
            return Err(CoreError::EncryptedMediaUnsupported(
                "encrypted PKZIP archive entries are not supported",
            ));
        }
        let comp_size = u32::from_le_bytes([
            bytes[cursor + 20],
            bytes[cursor + 21],
            bytes[cursor + 22],
            bytes[cursor + 23],
        ]) as usize;
        let uncomp_size = u32::from_le_bytes([
            bytes[cursor + 24],
            bytes[cursor + 25],
            bytes[cursor + 26],
            bytes[cursor + 27],
        ]) as usize;
        let name_len = u16::from_le_bytes([bytes[cursor + 28], bytes[cursor + 29]]) as usize;
        let extra_len = u16::from_le_bytes([bytes[cursor + 30], bytes[cursor + 31]]) as usize;
        let comment_len = u16::from_le_bytes([bytes[cursor + 32], bytes[cursor + 33]]) as usize;
        let lfh_off = u32::from_le_bytes([
            bytes[cursor + 42],
            bytes[cursor + 43],
            bytes[cursor + 44],
            bytes[cursor + 45],
        ]) as usize;

        let name_start = cursor + 46;
        let next_cursor = name_start
            .checked_add(name_len)
            .and_then(|v| v.checked_add(extra_len))
            .and_then(|v| v.checked_add(comment_len))
            .ok_or_else(|| {
                CoreError::InvalidMedia(String::from("ZIP Central Directory entry overflow"))
            })?;
        if next_cursor > cd_end {
            return Err(CoreError::InvalidMedia(String::from(
                "truncated PKZIP Central Directory entry",
            )));
        }
        let name =
            core::str::from_utf8(&bytes[name_start..name_start + name_len]).unwrap_or("rom.bin");
        cursor = next_cursor;

        if name.ends_with('/') {
            continue;
        }

        if lfh_off + 30 > bytes.len() || &bytes[lfh_off..lfh_off + 4] != b"PK\x03\x04" {
            return Err(CoreError::InvalidMedia(String::from(
                "invalid PKZIP Local File Header referenced by Central Directory",
            )));
        }
        let lfh_flags = u16::from_le_bytes([bytes[lfh_off + 6], bytes[lfh_off + 7]]);
        if (lfh_flags & 0x0001) != 0 {
            return Err(CoreError::EncryptedMediaUnsupported(
                "encrypted PKZIP archive entries are not supported",
            ));
        }
        let lfh_name_len = u16::from_le_bytes([bytes[lfh_off + 26], bytes[lfh_off + 27]]) as usize;
        let lfh_extra_len = u16::from_le_bytes([bytes[lfh_off + 28], bytes[lfh_off + 29]]) as usize;
        let data_start = lfh_off
            .checked_add(30)
            .and_then(|v| v.checked_add(lfh_name_len))
            .and_then(|v| v.checked_add(lfh_extra_len))
            .ok_or_else(|| CoreError::InvalidMedia(String::from("ZIP LFH offset overflow")))?;
        let data_end = data_start
            .checked_add(comp_size)
            .ok_or_else(|| CoreError::InvalidMedia(String::from("ZIP payload size overflow")))?;
        if data_end > bytes.len() {
            return Err(CoreError::InvalidMedia(String::from(
                "truncated PKZIP entry payload",
            )));
        }

        let raw_payload = &bytes[data_start..data_end];
        let decoded: Cow<'a, [u8]> = match method {
            0 => Cow::Borrowed(raw_payload),
            8 => {
                if uncomp_size > MAX_ZIP_ENTRY_BYTES {
                    return Err(CoreError::InvalidMedia(format!(
                        "ZIP entry '{name}' exceeds 64 MiB uncompressed limit ({uncomp_size} B)"
                    )));
                }
                let inflated = miniz_oxide::inflate::decompress_to_vec_with_limit(
                    raw_payload,
                    MAX_ZIP_ENTRY_BYTES,
                )
                .map_err(|_| {
                    CoreError::InvalidMedia(format!("failed to inflate DEFLATE ZIP entry '{name}'"))
                })?;
                Cow::Owned(inflated)
            }
            other => {
                return Err(CoreError::UnsupportedFormat(format!(
                    "CPS ZIP bundle uses unsupported compression method {other} (only STORE 0 and DEFLATE 8 are supported)"
                )));
            }
        };
        entries.push((String::from(name), decoded));
    }

    Ok(entries)
}

/// Checks if a lowercase filename denotes an even/high or odd/low 8-bit 68000 ROM chip.
fn classify_even_odd_token(base: &str) -> Option<bool> {
    let stem = base.rsplit_once('.').map(|(s, _)| s).unwrap_or(base);
    let tail = stem.rsplit(['-', '_', '.']).next().unwrap_or(stem);
    if tail == "even" || tail == "hi" || tail == "high" || tail == "u" {
        Some(true)
    } else if tail == "odd" || tail == "lo" || tail == "low" || tail == "l" {
        Some(false)
    } else {
        None
    }
}

/// Assembles 68000 P-ROM entries, interleaving paired even/odd 8-bit chips when present.
fn assemble_bundle_prog_rom(parts: &[(String, Cow<'_, [u8]>)]) -> Vec<u8> {
    let mut evens: Vec<&[u8]> = Vec::new();
    let mut odds: Vec<&[u8]> = Vec::new();
    let mut all_tagged = !parts.is_empty() && (parts.len() & 1) == 0;
    for (base, data) in parts {
        match classify_even_odd_token(base) {
            Some(true) => evens.push(data.as_ref()),
            Some(false) => odds.push(data.as_ref()),
            None => {
                all_tagged = false;
                break;
            }
        }
    }
    if all_tagged && evens.len() == odds.len() {
        let mut out = Vec::new();
        for (e, o) in evens.iter().zip(odds.iter()) {
            out.extend_from_slice(&interleave_m68k_even_odd(e, o));
        }
        return out;
    }
    let total: usize = parts.iter().map(|(_, d)| d.len()).sum();
    let mut out = Vec::with_capacity(total);
    for (_, data) in parts {
        out.extend_from_slice(data.as_ref());
    }
    out
}

/// Assembles CPS-1 / CPS-2 GFX ROM parts, performing 4-way 64-bit word interleaving
/// (`ROM_LOAD64_WORD`) across 4-chip banks (grouping CPS-2 odd/even socket banks `[13,15,17,19]`
/// and `[14,16,18,20]` cleanly) and CPS-2 64-bit bank unshuffling when appropriate.
fn assemble_bundle_gfx_rom(parts: &[(String, Cow<'_, [u8]>)], is_cps2: bool) -> Vec<u8> {
    if parts.is_empty() {
        return Vec::new();
    }
    if parts.len() == 1 {
        return parts[0].1.as_ref().to_vec();
    }

    // Check if parts follow CPS-2 PCB socket numbering (`13m..20m`): separate odd (13,15,17,19)
    // and even (14,16,18,20) 4-chip 64-bit banks!
    let mut odd_bank: Vec<&[u8]> = Vec::new();
    let mut even_bank: Vec<&[u8]> = Vec::new();
    let mut all_pcb_gfx = true;
    for (base, data) in parts {
        if let Some((sock, _)) = parse_cps_pcb_socket_num(base) {
            if (13..=20).contains(&sock) {
                if (sock & 1) == 1 {
                    odd_bank.push(data.as_ref());
                } else {
                    even_bank.push(data.as_ref());
                }
                continue;
            }
        }
        all_pcb_gfx = false;
        break;
    }

    if all_pcb_gfx && (odd_bank.len() == 4 || even_bank.len() == 4) {
        let mut out = Vec::new();
        if odd_bank.len() == 4 {
            out.extend_from_slice(&interleave_gfx_64_word([
                odd_bank[0],
                odd_bank[1],
                odd_bank[2],
                odd_bank[3],
            ]));
        }
        if even_bank.len() == 4 {
            out.extend_from_slice(&interleave_gfx_64_word([
                even_bank[0],
                even_bank[1],
                even_bank[2],
                even_bank[3],
            ]));
        }
        if is_cps2 {
            unshuffle_cps2_gfx(&mut out);
        }
        return out;
    }

    // Generic 4-way (or N × 4-way) equal-sized 16-bit GFX ROM banks (`ROM_LOAD64_WORD`).
    let first_len = parts[0].1.len();
    let all_equal_even =
        first_len >= 2 && (first_len & 1) == 0 && parts.iter().all(|(_, d)| d.len() == first_len);
    if all_equal_even && parts.len().is_multiple_of(4) {
        let mut out = Vec::with_capacity(first_len * parts.len());
        for group in parts.chunks_exact(4) {
            out.extend_from_slice(&interleave_gfx_64_word([
                group[0].1.as_ref(),
                group[1].1.as_ref(),
                group[2].1.as_ref(),
                group[3].1.as_ref(),
            ]));
        }
        if is_cps2 {
            unshuffle_cps2_gfx(&mut out);
        }
        return out;
    }

    // Fallback: direct concatenation for pre-merged / uneven test fixtures.
    let total: usize = parts.iter().map(|(_, d)| d.len()).sum();
    let mut out = Vec::with_capacity(total);
    for (_, data) in parts {
        out.extend_from_slice(data.as_ref());
    }
    out
}
