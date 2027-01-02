// SPDX-License-Identifier: MIT
//! Clean-room Universal Cheat Engine: NES/SNES/GB/MD/SMS Game Genie, GB/GBC GameShark,
//! Pro Action Replay (Generic, Mega Drive `MdParDecoder`, SMS/GG `SmsParDecoder`),
//! Action Replay DS (`ArdsCheatDecoder`), GBA GameShark / Action Replay v1/v3 (`GbaCheatDecoder`),
//! PS1 GameShark / Action Replay (`PsxGameSharkDecoder`), N64 GameShark / Pro Action Replay
//! (`N64GameSharkDecoder`), Dreamcast CodeBreaker / Action Replay (`DcCodeBreakerDecoder`),
//! Sega Saturn Action Replay (`SaturnActionReplayDecoder`), Sega 32X Action Replay
//! (`Sega32xActionReplayDecoder`), SNK Neo Geo (`NeoGeoCheatDecoder`), Capcom CPS-1 / CPS-2
//! (`CpsCheatDecoder`), Bandai WonderSwan / Color (`WsCheatDecoder`), SNK Neo Geo Pocket / Color
//! (`NgpCheatDecoder`), Nintendo Virtual Boy (`VbCheatDecoder`), IBM PC / MS-DOS
//! (`DosCheatDecoder`), Fujitsu FM Towns (`FmTownsCheatDecoder`), Sega Mega-CD / Sega CD
//! (`McdActionReplayDecoder`), Commodore 64 (`C64CheatDecoder`), Commodore Amiga
//! (`AmigaCheatDecoder`), ColecoVision (`ColecoCheatDecoder`), Atari 2600 / 7800
//! (`AtariCheatDecoder`), Atari Lynx (`LynxCheatDecoder`), PSP CWCheat (`CwCheatDecoder`), Raw
//! RAM/ROM memory cheats, CoW Fastmem ROM patch coordinator, per-frame RAM applicator, and
//! interactive RAM Searcher.

use wasmulator_core_api::{
    CheatCodeDecoder, CheatDecodeError, CheatEntry, CheatKind, CheatTable, CheatWidth,
    DebugInspector, SystemId,
};

use crate::fastmem::FastmemPageTable;
use crate::hash::Sha256;

/// Decodes raw memory cheat syntax:
/// - `ADDR:VAL` (defaults to region `0`, 8-bit RAM write)
/// - `ADDR:SIZE:VAL` (`SIZE` in `8`/`1`, `16`/`2`, `32`/`4`)
/// - `REGION:ADDR:SIZE:VAL`
/// - `ROM:ADDR:VAL` (8-bit CoW ROM compare-and-replace patch)
/// - Optional compare suffix `=COMP` (e.g. `075A:8:03=01` writes `03` only if current value is `01`,
///   or `ROM:14BC:00=03` patches ROM byte at `0x14BC` from `0x03` to `0x00`).
#[derive(Copy, Clone, Debug, Default)]
pub struct RawCheatDecoder;

impl RawCheatDecoder {
    fn parse_hex(s: &str) -> Result<u32, CheatDecodeError> {
        let trimmed = s
            .trim()
            .trim_start_matches('$')
            .trim_start_matches("0x")
            .trim_start_matches("0X");
        u32::from_str_radix(trimmed, 16)
            .map_err(|_| CheatDecodeError::InvalidSyntax(format!("invalid hex '{s}'")))
    }

    fn parse_width(s: &str) -> Result<CheatWidth, CheatDecodeError> {
        match s.trim() {
            "1" | "8" | "u8" | "U8" => Ok(CheatWidth::U8),
            "2" | "16" | "u16" | "U16" => Ok(CheatWidth::U16),
            "4" | "32" | "u32" | "U32" => Ok(CheatWidth::U32),
            other => Err(CheatDecodeError::InvalidSyntax(format!(
                "invalid width '{other}' (expected 8/16/32 or 1/2/4)"
            ))),
        }
    }
}

impl CheatCodeDecoder for RawCheatDecoder {
    fn format_name(&self) -> &'static str {
        "Raw"
    }

    fn decode(&self, code: &str) -> Result<CheatKind, CheatDecodeError> {
        let cleaned = code.trim();
        if cleaned.is_empty() {
            return Err(CheatDecodeError::EmptyCode);
        }
        let (main_part, compare) = if let Some((lhs, rhs)) = cleaned.split_once('=') {
            (lhs, Some(Self::parse_hex(rhs)?))
        } else {
            (cleaned, None)
        };

        let parts: Vec<&str> = main_part.split(':').collect();
        if let Some((a, v)) = match parts.as_slice() {
            [tag, a, v] if tag.trim().eq_ignore_ascii_case("rom") => Some((*a, *v)),
            [tag, a, sz, v] if tag.trim().eq_ignore_ascii_case("rom") => {
                if Self::parse_width(sz)? != CheatWidth::U8 {
                    return Err(CheatDecodeError::InvalidSyntax(String::from(
                        "ROM compare-and-replace cheat width must be 8-bit (1/8/u8)",
                    )));
                }
                Some((*a, *v))
            }
            _ => None,
        } {
            let addr = Self::parse_hex(a)?;
            let value = u8::try_from(Self::parse_hex(v)?).map_err(|_| {
                CheatDecodeError::InvalidSyntax(String::from(
                    "ROM cheat replacement value must fit in u8 (00..=FF)",
                ))
            })?;
            let compare = match compare {
                Some(c) => Some(u8::try_from(c).map_err(|_| {
                    CheatDecodeError::InvalidSyntax(String::from(
                        "ROM cheat compare value must fit in u8 (00..=FF)",
                    ))
                })?),
                None => None,
            };
            return Ok(CheatKind::RomCompareReplace {
                addr,
                value,
                compare,
            });
        }
        let (region_id, addr, width, value) = match parts.as_slice() {
            [a, v] => (
                0u8,
                Self::parse_hex(a)?,
                CheatWidth::U8,
                Self::parse_hex(v)?,
            ),
            [a, sz, v] => (
                0u8,
                Self::parse_hex(a)?,
                Self::parse_width(sz)?,
                Self::parse_hex(v)?,
            ),
            [r, a, sz, v] => {
                let reg = u8::try_from(Self::parse_hex(r)?).map_err(|_| {
                    CheatDecodeError::InvalidSyntax(String::from("region_id must fit in u8"))
                })?;
                (
                    reg,
                    Self::parse_hex(a)?,
                    Self::parse_width(sz)?,
                    Self::parse_hex(v)?,
                )
            }
            _ => {
                return Err(CheatDecodeError::InvalidSyntax(String::from(
                    "expected ADDR:VAL, ADDR:SIZE:VAL, REGION:ADDR:SIZE:VAL, or ROM:ADDR:VAL",
                )));
            }
        };

        Ok(CheatKind::RamWrite {
            region_id,
            addr,
            value,
            width,
            compare,
        })
    }
}

/// Clean-room 6-character and 8-character NES Game Genie decoder (`APZLGITYEOXUKSVN` alphabet).
#[derive(Copy, Clone, Debug, Default)]
pub struct NesGameGenieDecoder;

impl NesGameGenieDecoder {
    fn decode_char(c: char) -> Result<u8, CheatDecodeError> {
        match c.to_ascii_uppercase() {
            'A' => Ok(0x0),
            'P' => Ok(0x1),
            'Z' => Ok(0x2),
            'L' => Ok(0x3),
            'G' => Ok(0x4),
            'I' => Ok(0x5),
            'T' => Ok(0x6),
            'Y' => Ok(0x7),
            'E' => Ok(0x8),
            'O' => Ok(0x9),
            'X' => Ok(0xA),
            'U' => Ok(0xB),
            'K' => Ok(0xC),
            'S' => Ok(0xD),
            'V' => Ok(0xE),
            'N' => Ok(0xF),
            other => Err(CheatDecodeError::InvalidCharacter(other)),
        }
    }
}

impl CheatCodeDecoder for NesGameGenieDecoder {
    fn format_name(&self) -> &'static str {
        "NES Game Genie"
    }

    fn decode(&self, code: &str) -> Result<CheatKind, CheatDecodeError> {
        let chars: Vec<char> = code
            .trim()
            .chars()
            .filter(|&c| c != '-' && !c.is_ascii_whitespace())
            .collect();
        if chars.is_empty() {
            return Err(CheatDecodeError::EmptyCode);
        }
        if chars.len() != 6 && chars.len() != 8 {
            return Err(CheatDecodeError::InvalidLength {
                expected: "6 or 8",
                actual: chars.len(),
            });
        }

        let mut n = [0u16; 8];
        for (i, &ch) in chars.iter().enumerate() {
            n[i] = Self::decode_char(ch)? as u16;
        }

        let address = 0x8000u16
            | ((n[3] & 7) << 12)
            | ((n[5] & 7) << 8)
            | ((n[4] & 8) << 8)
            | ((n[2] & 7) << 4)
            | ((n[1] & 8) << 4)
            | (n[4] & 7)
            | (n[3] & 8);

        if chars.len() == 6 {
            let value = (((n[1] & 7) << 4) | ((n[0] & 8) << 4) | (n[0] & 7) | (n[5] & 8)) as u8;
            Ok(CheatKind::RomCompareReplace {
                addr: address as u32,
                value,
                compare: None,
            })
        } else {
            let value = (((n[1] & 7) << 4) | ((n[0] & 8) << 4) | (n[0] & 7) | (n[7] & 8)) as u8;
            let compare = (((n[7] & 7) << 4) | ((n[6] & 8) << 4) | (n[6] & 7) | (n[5] & 8)) as u8;
            Ok(CheatKind::RomCompareReplace {
                addr: address as u32,
                value,
                compare: Some(compare),
            })
        }
    }
}

/// Clean-room 8-character SNES Game Genie decoder (`XXXX-XXXX`, `DF4709156BC8A23E` alphabet).
#[derive(Copy, Clone, Debug, Default)]
pub struct SnesGameGenieDecoder;

impl SnesGameGenieDecoder {
    fn decode_char(c: char) -> Result<u32, CheatDecodeError> {
        match c.to_ascii_uppercase() {
            'D' => Ok(0x0),
            'F' => Ok(0x1),
            '4' => Ok(0x2),
            '7' => Ok(0x3),
            '0' => Ok(0x4),
            '9' => Ok(0x5),
            '1' => Ok(0x6),
            '5' => Ok(0x7),
            '6' => Ok(0x8),
            'B' => Ok(0x9),
            'C' => Ok(0xA),
            '8' => Ok(0xB),
            'A' => Ok(0xC),
            '2' => Ok(0xD),
            '3' => Ok(0xE),
            'E' => Ok(0xF),
            other => Err(CheatDecodeError::InvalidCharacter(other)),
        }
    }
}

impl CheatCodeDecoder for SnesGameGenieDecoder {
    fn format_name(&self) -> &'static str {
        "SNES Game Genie"
    }

    fn decode(&self, code: &str) -> Result<CheatKind, CheatDecodeError> {
        let chars: Vec<char> = code
            .trim()
            .chars()
            .filter(|&c| c != '-' && !c.is_ascii_whitespace())
            .collect();
        if chars.is_empty() {
            return Err(CheatDecodeError::EmptyCode);
        }
        if chars.len() != 8 {
            return Err(CheatDecodeError::InvalidLength {
                expected: "8",
                actual: chars.len(),
            });
        }

        let mut n = [0u32; 8];
        for (i, &ch) in chars.iter().enumerate() {
            n[i] = Self::decode_char(ch)?;
        }

        let value = ((n[0] << 4) | n[1]) as u8;
        let x = (n[2] << 20) | (n[3] << 16) | (n[4] << 12) | (n[5] << 8) | (n[6] << 4) | n[7];
        let addr = ((x & 0x003C00) << 10)
            | ((x & 0x00003C) << 14)
            | ((x & 0xF00000) >> 8)
            | ((x & 0x000003) << 10)
            | ((x & 0x00C000) >> 6)
            | ((x & 0x0F0000) >> 12)
            | ((x & 0x0003C0) >> 6);

        Ok(CheatKind::RomCompareReplace {
            addr,
            value,
            compare: None,
        })
    }
}

/// Default GB/GBC RAM cheat memory region (`0`: CPU RAM / WRAM).
///
/// For standard `01VVLLHH` GameShark codes and Raw RAM cheats, `addr` holds the 16-bit CPU
/// address (`0x0000_8000..=0x0000_FFFF`, upper 16 bits zero). For GBC WRAM bank-selected
/// `90..=97` GameShark codes targeting `0xD000..=0xDFFF`, bits `16..=18` carry the target CGB
/// WRAM bank (`1..=7`) while bits `0..=15` carry the 16-bit CPU address (`0xD000..=0xDFFF`).
pub const GB_CHEAT_REGION_RAM: u8 = 0;

/// GB/GBC Cartridge External SRAM cheat memory region (`1`: MBC SRAM at `0xA000..=0xBFFF`).
///
/// For `80..=8F` GameShark codes, bits `16..=19` carry the external SRAM bank (`0..=15`) while
/// bits `0..=15` carry the 16-bit CPU address (`0xA000..=0xBFFF`).
pub const GB_CHEAT_REGION_SRAM: u8 = 1;

/// Clean-room 6-character (`XXX-XXX`) and 9-character (`XXX-XXX-XXX`) Game Boy / Game Boy Color
/// Game Genie decoder producing Copy-on-Write ROM compare-and-replace cheat entries.
///
/// Wire layout (hexadecimal nibbles `n[0..6]` or `n[0..9]`):
/// - `value = (n[0] << 4) | n[1]`
/// - `addr = (((n[5] ^ 0xF) << 12) | (n[2] << 8) | (n[3] << 4) | n[4])` (must be `0x0000..=0x7FFF`)
/// - For 9-char codes: `raw_cmp = (n[6] << 4) | n[8]`; `compare = raw_cmp.rotate_right(2) ^ 0xBA`
///   (equivalently `(!raw_cmp).rotate_right(2) ^ 0x45`; `n[7]` is validated as hex and ignored).
#[derive(Copy, Clone, Debug, Default)]
pub struct GbGameGenieDecoder;

impl GbGameGenieDecoder {
    fn decode_hex_nibble(c: char) -> Result<u8, CheatDecodeError> {
        match c {
            '0'..='9' => Ok((c as u8) - b'0'),
            'a'..='f' => Ok((c as u8) - b'a' + 10),
            'A'..='F' => Ok((c as u8) - b'A' + 10),
            other => Err(CheatDecodeError::InvalidCharacter(other)),
        }
    }
}

impl CheatCodeDecoder for GbGameGenieDecoder {
    fn format_name(&self) -> &'static str {
        "GB Game Genie"
    }

    fn decode(&self, code: &str) -> Result<CheatKind, CheatDecodeError> {
        let chars: Vec<char> = code
            .trim()
            .chars()
            .filter(|&c| c != '-' && !c.is_ascii_whitespace())
            .collect();
        if chars.is_empty() {
            return Err(CheatDecodeError::EmptyCode);
        }
        if chars.len() != 6 && chars.len() != 9 {
            return Err(CheatDecodeError::InvalidLength {
                expected: "6 or 9",
                actual: chars.len(),
            });
        }

        let mut n = [0u8; 9];
        for (i, &ch) in chars.iter().enumerate() {
            n[i] = Self::decode_hex_nibble(ch)?;
        }

        let value = (n[0] << 4) | n[1];
        let raw_addr =
            ((n[5] as u16) << 12) | ((n[2] as u16) << 8) | ((n[3] as u16) << 4) | (n[4] as u16);
        let addr = raw_addr ^ 0xF000;
        if addr >= 0x8000 {
            return Err(CheatDecodeError::InvalidSyntax(format!(
                "GB Game Genie ROM address 0x{addr:04X} out of cartridge ROM range (0x0000..=0x7FFF)"
            )));
        }

        let compare = if chars.len() == 9 {
            let raw_cmp = (n[6] << 4) | n[8];
            Some(raw_cmp.rotate_right(2) ^ 0xBA)
        } else {
            None
        };

        Ok(CheatKind::RomCompareReplace {
            addr: addr as u32,
            value,
            compare,
        })
    }
}

/// Clean-room 8-hex-digit Game Boy / Game Boy Color GameShark decoder (`BBVVLLHH`).
///
/// Format:
/// - `BB` = bank/type byte:
///   - `0x01`: standard DMG/GBC 8-bit RAM write (`region_id = 0`, `addr = 0x0000_HHLL`)
///   - `0x90..=0x97`: GBC internal WRAM bank selection (`SVBK` bank `0..=7`; for switchable WRAM
///     `0xD000..=0xDFFF` and its Echo mirror `0xF000..=0xFDFF`, `0` aliases to bank `1` per CGB
///     hardware and is packed into `addr = (wram_bank << 16) | addr16` under `region_id = 0`)
///   - `0x80..=0x8F`: Cartridge external SRAM bank selection (`0..=15` at `0xA000..=0xBFFF`,
///     packed into `addr = (sram_bank << 16) | addr16` under `region_id = 1`)
/// - `VV` = 8-bit value to write
/// - `LLHH` = little-endian 16-bit target CPU address (`(HH << 8) | LL`, must be `>= 0x8000`)
#[derive(Copy, Clone, Debug, Default)]
pub struct GbGameSharkDecoder;

impl GbGameSharkDecoder {
    /// Extracts the 16-bit GB/GBC CPU address from a decoded GameShark `CheatKind::RamWrite::addr`.
    #[inline]
    pub const fn cpu_addr(addr: u32) -> u16 {
        (addr & 0xFFFF) as u16
    }

    /// Extracts the explicit GBC WRAM bank (`1..=7`) from a decoded `GB_CHEAT_REGION_RAM` address,
    /// or `None` when targeting the unbanked / currently active bank.
    #[inline]
    pub const fn wram_bank(addr: u32) -> Option<u8> {
        let bank = (addr >> 16) as u8;
        if bank == 0 {
            None
        } else {
            Some(bank)
        }
    }

    /// Extracts the external cartridge SRAM bank (`0..=15`) from a decoded `GB_CHEAT_REGION_SRAM`
    /// address.
    #[inline]
    pub const fn sram_bank(addr: u32) -> u8 {
        ((addr >> 16) & 0x0F) as u8
    }
}

impl CheatCodeDecoder for GbGameSharkDecoder {
    fn format_name(&self) -> &'static str {
        "GB/GBC GameShark"
    }

    fn decode(&self, code: &str) -> Result<CheatKind, CheatDecodeError> {
        let hex: String = code
            .trim()
            .chars()
            .filter(|&c| c != '-' && !c.is_ascii_whitespace())
            .collect();
        if hex.is_empty() {
            return Err(CheatDecodeError::EmptyCode);
        }
        if let Some(bad) = hex.chars().find(|c| !c.is_ascii_hexdigit()) {
            return Err(CheatDecodeError::InvalidCharacter(bad));
        }
        if hex.len() != 8 {
            return Err(CheatDecodeError::InvalidLength {
                expected: "8 hex digits",
                actual: hex.len(),
            });
        }

        let raw = u32::from_str_radix(&hex, 16).map_err(|_| {
            CheatDecodeError::InvalidSyntax(format!("invalid GB/GBC GameShark hex '{code}'"))
        })?;
        let bank_type = ((raw >> 24) & 0xFF) as u8;
        let value = ((raw >> 16) & 0xFF) as u8;
        let addr_lo = ((raw >> 8) & 0xFF) as u16;
        let addr_hi = (raw & 0xFF) as u16;
        let addr16 = (addr_hi << 8) | addr_lo;

        if addr16 < 0x8000 {
            return Err(CheatDecodeError::InvalidSyntax(format!(
                "GB/GBC GameShark target 0x{addr16:04X} must address RAM (0x8000..=0xFFFF)"
            )));
        }

        match bank_type {
            0x01 => Ok(CheatKind::RamWrite {
                region_id: GB_CHEAT_REGION_RAM,
                addr: addr16 as u32,
                value: value as u32,
                width: CheatWidth::U8,
                compare: None,
            }),
            0x90..=0x97 => {
                // CGB SVBK hardware maps bank 0 -> bank 1 inside the switchable 0xD000..=0xDFFF
                // window (and its Echo mirror 0xF000..=0xFDFF). Fixed WRAM0 (0xC000..=0xCFFF) and
                // other non-banked addresses ignore SVBK.
                let wram_bank = match bank_type & 0x07 {
                    0 => 1u32,
                    b => b as u32,
                };
                let encoded_addr = if (0xD000..=0xDFFF).contains(&addr16) {
                    (wram_bank << 16) | (addr16 as u32)
                } else if (0xF000..=0xFDFF).contains(&addr16) {
                    (wram_bank << 16) | ((addr16 - 0x2000) as u32)
                } else {
                    addr16 as u32
                };
                Ok(CheatKind::RamWrite {
                    region_id: GB_CHEAT_REGION_RAM,
                    addr: encoded_addr,
                    value: value as u32,
                    width: CheatWidth::U8,
                    compare: None,
                })
            }
            0x80..=0x8F => {
                if !(0xA000..=0xBFFF).contains(&addr16) {
                    return Err(CheatDecodeError::InvalidSyntax(format!(
                        "GB/GBC GameShark SRAM bank code 0x{bank_type:02X} requires address in 0xA000..=0xBFFF (got 0x{addr16:04X})"
                    )));
                }
                let sram_bank = (bank_type & 0x0F) as u32;
                Ok(CheatKind::RamWrite {
                    region_id: GB_CHEAT_REGION_SRAM,
                    addr: (sram_bank << 16) | (addr16 as u32),
                    value: value as u32,
                    width: CheatWidth::U8,
                    compare: None,
                })
            }
            other => Err(CheatDecodeError::UnsupportedFormat(format!(
                "unsupported GB/GBC GameShark bank/type byte 0x{other:02X}"
            ))),
        }
    }
}

/// Clean-room 8-hex-digit Pro Action Replay decoder (`AAAAAAVV` or `AAAAAA:VV`).
#[derive(Copy, Clone, Debug, Default)]
pub struct ProActionReplayDecoder;

impl CheatCodeDecoder for ProActionReplayDecoder {
    fn format_name(&self) -> &'static str {
        "Pro Action Replay"
    }

    fn decode(&self, code: &str) -> Result<CheatKind, CheatDecodeError> {
        let hex: String = code
            .trim()
            .chars()
            .filter(|&c| c != ':' && c != '-' && !c.is_ascii_whitespace())
            .collect();
        if hex.is_empty() {
            return Err(CheatDecodeError::EmptyCode);
        }
        if hex.len() != 8 {
            return Err(CheatDecodeError::InvalidLength {
                expected: "8 hex digits",
                actual: hex.len(),
            });
        }
        let raw = u32::from_str_radix(&hex, 16)
            .map_err(|_| CheatDecodeError::InvalidSyntax(format!("non-hex PAR code '{code}'")))?;
        let addr = (raw >> 8) & 0x00FF_FFFF;
        let value = raw & 0xFF;
        Ok(CheatKind::RamWrite {
            region_id: 0,
            addr,
            value,
            width: CheatWidth::U8,
            compare: None,
        })
    }
}

/// Clean-room Action Replay DS (ARDS) cheat decoder supporting standard 8+8 hex lines
/// (`XXXXXXXX YYYYYYYY` — single-line or multi-line separated by `;`, newlines, or whitespace).
///
/// Supported ARDS opcodes:
/// - `0x0`: 32-bit RAM write (`[addr + offset] = YYYYYYYY`)
/// - `0x1`: 16-bit RAM write (`[addr + offset] = YYYY`)
/// - `0x2`: 8-bit RAM write (`[addr + offset] = YY`)
/// - `0x3..=0xA`: 32-bit and 16-bit masked conditionals (exact `0x5` / unmasked `0x9` equality
///   guards targeting the same address and width map directly to `CheatKind::RamWrite { compare }`)
/// - `0xD0000000 00000000`: End-if block terminator
/// - `0xD1000000 00000000`: End-repeat terminator
/// - `0xD2000000 00000000`: Full terminator (resets offset register and active conditional stack)
/// - `0xD3000000 YYYYYYYY`: Set offset register (`offset = YYYYYYYY`)
/// - `0xDC000000 YYYYYYYY`: Add to offset register (`offset += YYYYYYYY`)
/// - `0xE`: Multi-byte patch block (`EXXXXXXX NNNNNNNN` followed by `ceil(N / 8)` 8-byte data lines)
#[derive(Copy, Clone, Debug, Default)]
pub struct ArdsCheatDecoder;

#[derive(Copy, Clone, Debug)]
enum ArdsCondition {
    Equal {
        addr: u32,
        width: CheatWidth,
        expected: u32,
    },
    Other,
}

impl ArdsCheatDecoder {
    /// Parses a single-line or multi-line Action Replay DS script into zero or more clean
    /// [`CheatKind::RamWrite`] entries.
    pub fn decode_script(code: &str) -> Result<Vec<CheatKind>, CheatDecodeError> {
        let tokens: Vec<&str> = code
            .split(|c: char| c.is_ascii_whitespace() || c == ';')
            .filter(|tok| !tok.is_empty())
            .collect();
        if tokens.is_empty() {
            return Err(CheatDecodeError::EmptyCode);
        }

        let mut words = Vec::with_capacity(tokens.len());
        for tok in tokens {
            if let Some(bad) = tok.chars().find(|c| !c.is_ascii_hexdigit()) {
                return Err(CheatDecodeError::InvalidCharacter(bad));
            }
            if tok.len() != 8 {
                return Err(CheatDecodeError::InvalidLength {
                    expected: "8 hex digits per ARDS word",
                    actual: tok.len(),
                });
            }
            let val = u32::from_str_radix(tok, 16).map_err(|_| {
                CheatDecodeError::InvalidSyntax(format!("invalid ARDS hex '{tok}'"))
            })?;
            words.push(val);
        }

        if words.len() % 2 != 0 {
            return Err(CheatDecodeError::InvalidLength {
                expected: "pairs of 8-hex ARDS words (XXXXXXXX YYYYYYYY)",
                actual: words.len(),
            });
        }

        let lines: Vec<(u32, u32)> = words
            .chunks_exact(2)
            .map(|pair| (pair[0], pair[1]))
            .collect();

        let mut writes = Vec::new();
        let mut offset = 0u32;
        let mut cond_stack: Vec<ArdsCondition> = Vec::new();
        let mut idx = 0usize;

        while idx < lines.len() {
            let (w0, w1) = lines[idx];
            idx += 1;
            let op = (w0 >> 28) & 0xF;
            let addr_28 = w0 & 0x0FFF_FFFF;

            match op {
                0x0 => {
                    let addr = offset.wrapping_add(addr_28);
                    let compare = match cond_stack.last().copied() {
                        Some(ArdsCondition::Equal {
                            addr: ca,
                            width: CheatWidth::U32,
                            expected,
                        }) if ca == addr => Some(expected),
                        _ => None,
                    };
                    writes.push(CheatKind::RamWrite {
                        region_id: 0,
                        addr,
                        value: w1,
                        width: CheatWidth::U32,
                        compare,
                    });
                }
                0x1 => {
                    let addr = offset.wrapping_add(addr_28);
                    let compare = match cond_stack.last().copied() {
                        Some(ArdsCondition::Equal {
                            addr: ca,
                            width: CheatWidth::U16,
                            expected,
                        }) if ca == addr => Some(expected),
                        _ => None,
                    };
                    writes.push(CheatKind::RamWrite {
                        region_id: 0,
                        addr,
                        value: w1 & 0xFFFF,
                        width: CheatWidth::U16,
                        compare,
                    });
                }
                0x2 => {
                    let addr = offset.wrapping_add(addr_28);
                    writes.push(CheatKind::RamWrite {
                        region_id: 0,
                        addr,
                        value: w1 & 0xFF,
                        width: CheatWidth::U8,
                        compare: None,
                    });
                }
                0x3..=0xA => {
                    let check_addr = if addr_28 == 0 { offset } else { addr_28 };
                    let cond = match op {
                        0x5 => ArdsCondition::Equal {
                            addr: check_addr,
                            width: CheatWidth::U32,
                            expected: w1,
                        },
                        0x9 if (w1 >> 16) == 0 => ArdsCondition::Equal {
                            addr: check_addr,
                            width: CheatWidth::U16,
                            expected: w1 & 0xFFFF,
                        },
                        _ => ArdsCondition::Other,
                    };
                    cond_stack.push(cond);
                }
                0xD => {
                    let sub = (w0 >> 24) & 0xFF;
                    let low24 = w0 & 0x00FF_FFFF;
                    match sub {
                        0xD0 if low24 == 0 && w1 == 0 => {
                            let _ = cond_stack.pop();
                        }
                        0xD1 if low24 == 0 && w1 == 0 => {}
                        0xD2 if low24 == 0 && w1 == 0 => {
                            offset = 0;
                            cond_stack.clear();
                        }
                        0xD3 if low24 == 0 => {
                            offset = w1;
                        }
                        0xDC if low24 == 0 => {
                            offset = offset.wrapping_add(w1);
                        }
                        _ => {
                            return Err(CheatDecodeError::UnsupportedFormat(format!(
                                "unsupported ARDS control code {w0:08X} {w1:08X}"
                            )));
                        }
                    }
                }
                0xE => {
                    let base_addr = offset.wrapping_add(addr_28);
                    let byte_len = w1 as u64;
                    let data_lines_u64 = byte_len.div_ceil(8);
                    let remaining_lines = (lines.len() - idx) as u64;
                    if data_lines_u64 > remaining_lines {
                        return Err(CheatDecodeError::InvalidSyntax(format!(
                            "truncated ARDS 0xE patch block: needs {data_lines_u64} data lines for {byte_len} bytes, only {remaining_lines} available"
                        )));
                    }
                    let data_lines = data_lines_u64 as usize;
                    let mut patch = Vec::with_capacity(data_lines * 8);
                    for &(d0, d1) in &lines[idx..idx + data_lines] {
                        patch.extend_from_slice(&d0.to_le_bytes());
                        patch.extend_from_slice(&d1.to_le_bytes());
                    }
                    idx += data_lines;
                    patch.truncate(byte_len as usize);

                    let mut pos = 0usize;
                    while pos + 4 <= patch.len() {
                        let val = u32::from_le_bytes([
                            patch[pos],
                            patch[pos + 1],
                            patch[pos + 2],
                            patch[pos + 3],
                        ]);
                        writes.push(CheatKind::RamWrite {
                            region_id: 0,
                            addr: base_addr.wrapping_add(pos as u32),
                            value: val,
                            width: CheatWidth::U32,
                            compare: None,
                        });
                        pos += 4;
                    }
                    if pos + 2 <= patch.len() {
                        let val = u16::from_le_bytes([patch[pos], patch[pos + 1]]) as u32;
                        writes.push(CheatKind::RamWrite {
                            region_id: 0,
                            addr: base_addr.wrapping_add(pos as u32),
                            value: val,
                            width: CheatWidth::U16,
                            compare: None,
                        });
                        pos += 2;
                    }
                    if pos < patch.len() {
                        writes.push(CheatKind::RamWrite {
                            region_id: 0,
                            addr: base_addr.wrapping_add(pos as u32),
                            value: patch[pos] as u32,
                            width: CheatWidth::U8,
                            compare: None,
                        });
                    }
                }
                _ => {
                    return Err(CheatDecodeError::UnsupportedFormat(format!(
                        "unsupported ARDS opcode 0x{op:X} in '{w0:08X} {w1:08X}'"
                    )));
                }
            }
        }

        Ok(writes)
    }
}

impl CheatCodeDecoder for ArdsCheatDecoder {
    fn format_name(&self) -> &'static str {
        "Action Replay DS"
    }

    fn decode(&self, code: &str) -> Result<CheatKind, CheatDecodeError> {
        let writes = Self::decode_script(code)?;
        match writes.as_slice() {
            [single] => Ok(*single),
            [] => Err(CheatDecodeError::InvalidSyntax(String::from(
                "ARDS script produced no RAM write operations",
            ))),
            many => Err(CheatDecodeError::InvalidSyntax(format!(
                "ARDS script produced {} writes; use ArdsCheatDecoder::decode_script",
                many.len()
            ))),
        }
    }
}

/// Maximum serial expansion count allowed for GBA GameShark / Action Replay `0x4` slide codes.
const GBA_CHEAT_MAX_SLIDE_COUNT: usize = 4096;

/// Clean-room GBA GameShark / Action Replay v1/v3 raw decrypted cheat decoder supporting standard
/// 8-hex + 8-hex pairs (`XXXXXXXX YYYYYYYY` — single-line or multi-line separated by whitespace,
/// newlines, or `;`).
///
/// Supported raw GBA GameShark / Action Replay v1/v3 opcodes:
/// - `0x0`: 8-bit RAM write (`0BAAAAAA 000000VV` -> `[0x0BAAAAAA] = VV`)
/// - `0x1`: 16-bit RAM write (`1BAAAAAA 0000VVVV` -> `[0x0BAAAAAA] = VVVV`)
/// - `0x2`: 32-bit RAM write (`2BAAAAAA VVVVVVVV` -> `[0x0BAAAAAA] = VVVVVVVV`)
/// - `0x4`: Slide / serial write (`4BAAAAAA VVVVVVVV` + `CCCCSSSS IIIIIIII`: writes `CCCC`
///   elements starting at `0x0BAAAAAA` with byte step `SSSS`, initial value `VVVVVVVV`, and
///   per-step value increment `IIIIIIII`; width `U8`/`U16`/`U32` selected cleanly from step/value)
/// - `0x6`: 16-bit ROM patch (`6BAAAAAA 0000VVVV` -> two `RomCompareReplace` bytes)
/// - `0x7` / `0x9` / `0xD`: 16-bit equality conditional (`if u16 [0x0BAAAAAA] == VVVV`, sets
///   `compare` on matching subsequent 16-bit RAM write; `D0000000 00000000` pops / `D2000000
///   00000000` clears active conditionals)
/// - `0x8`: 8-bit equality conditional (`if u8 [0x0BAAAAAA] == VV`)
/// - `0xA`: 32-bit equality conditional (`if u32 [0x0BAAAAAA] == VVVVVVVV`)
/// - `0xE`: Multi-byte patch block (`EBAAAAAA NNNNNNNN` followed by `ceil(N / 8)` 8-byte data
///   lines in little-endian order)
#[derive(Copy, Clone, Debug, Default)]
pub struct GbaCheatDecoder;

#[derive(Copy, Clone, Debug)]
struct GbaCondition {
    addr: u32,
    width: CheatWidth,
    expected: u32,
}

impl GbaCheatDecoder {
    /// Parses a single-line or multi-line raw GBA GameShark / Action Replay v1/v3 script into
    /// clean [`CheatKind`] entries.
    pub fn decode_script(code: &str) -> Result<Vec<CheatKind>, CheatDecodeError> {
        let tokens: Vec<&str> = code
            .split(|c: char| c.is_ascii_whitespace() || c == ';')
            .filter(|tok| !tok.is_empty())
            .collect();
        if tokens.is_empty() {
            return Err(CheatDecodeError::EmptyCode);
        }

        let mut words = Vec::with_capacity(tokens.len());
        for tok in tokens {
            let hex = tok
                .strip_prefix("0x")
                .or_else(|| tok.strip_prefix("0X"))
                .unwrap_or(tok);
            if let Some(bad) = hex.chars().find(|c| !c.is_ascii_hexdigit()) {
                return Err(CheatDecodeError::InvalidCharacter(bad));
            }
            if hex.len() != 8 {
                return Err(CheatDecodeError::InvalidLength {
                    expected: "8 hex digits per GBA GameShark/AR word",
                    actual: hex.len(),
                });
            }
            let val = u32::from_str_radix(hex, 16).map_err(|_| {
                CheatDecodeError::InvalidSyntax(format!("invalid GBA cheat hex '{tok}'"))
            })?;
            words.push(val);
        }

        if words.len() % 2 != 0 {
            return Err(CheatDecodeError::InvalidLength {
                expected: "pairs of 8-hex GBA GameShark/AR words (XXXXXXXX YYYYYYYY)",
                actual: words.len(),
            });
        }

        let lines: Vec<(u32, u32)> = words
            .chunks_exact(2)
            .map(|pair| (pair[0], pair[1]))
            .collect();

        let mut out = Vec::new();
        let mut cond_stack: Vec<GbaCondition> = Vec::new();
        let mut idx = 0usize;

        while idx < lines.len() {
            let (w0, w1) = lines[idx];
            idx += 1;
            let op = (w0 >> 28) & 0xF;
            let addr = w0 & 0x0FFF_FFFF;

            match op {
                // 0x0: 8-bit RAM write
                0x0 => {
                    let compare = match cond_stack.last().copied() {
                        Some(GbaCondition {
                            addr: ca,
                            width: CheatWidth::U8,
                            expected,
                        }) if ca == addr => Some(expected),
                        _ => None,
                    };
                    out.push(CheatKind::RamWrite {
                        region_id: 0,
                        addr,
                        value: w1 & 0xFF,
                        width: CheatWidth::U8,
                        compare,
                    });
                }
                // 0x1: 16-bit RAM write
                0x1 => {
                    let compare = match cond_stack.last().copied() {
                        Some(GbaCondition {
                            addr: ca,
                            width: CheatWidth::U16,
                            expected,
                        }) if ca == addr => Some(expected),
                        _ => None,
                    };
                    out.push(CheatKind::RamWrite {
                        region_id: 0,
                        addr,
                        value: w1 & 0xFFFF,
                        width: CheatWidth::U16,
                        compare,
                    });
                }
                // 0x2: 32-bit RAM write
                0x2 => {
                    let compare = match cond_stack.last().copied() {
                        Some(GbaCondition {
                            addr: ca,
                            width: CheatWidth::U32,
                            expected,
                        }) if ca == addr => Some(expected),
                        _ => None,
                    };
                    out.push(CheatKind::RamWrite {
                        region_id: 0,
                        addr,
                        value: w1,
                        width: CheatWidth::U32,
                        compare,
                    });
                }
                // 0x4: 2-line slide / serial write (`4BAAAAAA VVVVVVVV` + `CCCCSSSS IIIIIIII`)
                0x4 => {
                    if idx >= lines.len() {
                        return Err(CheatDecodeError::InvalidSyntax(String::from(
                            "truncated GBA 0x4 slide code (expected 2nd line CCCCSSSS IIIIIIII)",
                        )));
                    }
                    let (w2, val_step) = lines[idx];
                    idx += 1;
                    let count = ((w2 >> 16) & 0xFFFF) as usize;
                    let addr_step = w2 & 0xFFFF;
                    if count == 0 || count > GBA_CHEAT_MAX_SLIDE_COUNT {
                        return Err(CheatDecodeError::InvalidSyntax(format!(
                            "GBA 0x4 slide count {count} out of range 1..={GBA_CHEAT_MAX_SLIDE_COUNT}"
                        )));
                    }
                    let width = if w1 > 0xFFFF || val_step > 0xFFFF {
                        CheatWidth::U32
                    } else if addr_step == 1 || (addr_step % 2) != 0 {
                        CheatWidth::U8
                    } else if addr_step == 4
                        || (addr_step >= 4 && (addr_step % 4) == 0 && w1 > 0xFF)
                    {
                        CheatWidth::U32
                    } else {
                        CheatWidth::U16
                    };
                    let mask = match width {
                        CheatWidth::U8 => 0xFF,
                        CheatWidth::U16 => 0xFFFF,
                        CheatWidth::U32 => u32::MAX,
                    };
                    for step in 0..count as u32 {
                        out.push(CheatKind::RamWrite {
                            region_id: 0,
                            addr: addr.wrapping_add(step.wrapping_mul(addr_step)),
                            value: w1.wrapping_add(step.wrapping_mul(val_step)) & mask,
                            width,
                            compare: None,
                        });
                    }
                }
                // 0x6: 16-bit ROM patch (`6BAAAAAA 0000VVVV`)
                0x6 => {
                    let lo = (w1 & 0xFF) as u8;
                    let hi = ((w1 >> 8) & 0xFF) as u8;
                    out.push(CheatKind::RomCompareReplace {
                        addr,
                        value: lo,
                        compare: None,
                    });
                    out.push(CheatKind::RomCompareReplace {
                        addr: addr.wrapping_add(1),
                        value: hi,
                        compare: None,
                    });
                }
                // 0x7 / 0x9: 16-bit equality conditional
                0x7 | 0x9 => {
                    cond_stack.push(GbaCondition {
                        addr,
                        width: CheatWidth::U16,
                        expected: w1 & 0xFFFF,
                    });
                }
                // 0x8: 8-bit equality conditional
                0x8 => {
                    cond_stack.push(GbaCondition {
                        addr,
                        width: CheatWidth::U8,
                        expected: w1 & 0xFF,
                    });
                }
                // 0xA: 32-bit equality conditional
                0xA => {
                    cond_stack.push(GbaCondition {
                        addr,
                        width: CheatWidth::U32,
                        expected: w1,
                    });
                }
                // 0xD: terminator (`D0000000 00000000`, `D2000000 00000000`) or 16-bit equality conditional
                0xD => {
                    if w0 == 0xD000_0000 && w1 == 0 {
                        let _ = cond_stack.pop();
                    } else if w0 == 0xD200_0000 && w1 == 0 {
                        cond_stack.clear();
                    } else {
                        cond_stack.push(GbaCondition {
                            addr,
                            width: CheatWidth::U16,
                            expected: w1 & 0xFFFF,
                        });
                    }
                }
                // 0xE: Multi-byte patch block (`EBAAAAAA NNNNNNNN` + ceil(N / 8) data lines)
                0xE => {
                    let byte_len = w1 as u64;
                    let data_lines_u64 = byte_len.div_ceil(8);
                    let remaining_lines = (lines.len() - idx) as u64;
                    if data_lines_u64 > remaining_lines {
                        return Err(CheatDecodeError::InvalidSyntax(format!(
                            "truncated GBA 0xE patch block: needs {data_lines_u64} data lines for {byte_len} bytes, only {remaining_lines} available"
                        )));
                    }
                    let data_lines = data_lines_u64 as usize;
                    let mut patch = Vec::with_capacity(data_lines * 8);
                    for &(d0, d1) in &lines[idx..idx + data_lines] {
                        patch.extend_from_slice(&d0.to_le_bytes());
                        patch.extend_from_slice(&d1.to_le_bytes());
                    }
                    idx += data_lines;
                    patch.truncate(byte_len as usize);

                    let mut pos = 0usize;
                    while pos + 4 <= patch.len() {
                        let val = u32::from_le_bytes([
                            patch[pos],
                            patch[pos + 1],
                            patch[pos + 2],
                            patch[pos + 3],
                        ]);
                        out.push(CheatKind::RamWrite {
                            region_id: 0,
                            addr: addr.wrapping_add(pos as u32),
                            value: val,
                            width: CheatWidth::U32,
                            compare: None,
                        });
                        pos += 4;
                    }
                    if pos + 2 <= patch.len() {
                        let val = u16::from_le_bytes([patch[pos], patch[pos + 1]]) as u32;
                        out.push(CheatKind::RamWrite {
                            region_id: 0,
                            addr: addr.wrapping_add(pos as u32),
                            value: val,
                            width: CheatWidth::U16,
                            compare: None,
                        });
                        pos += 2;
                    }
                    if pos < patch.len() {
                        out.push(CheatKind::RamWrite {
                            region_id: 0,
                            addr: addr.wrapping_add(pos as u32),
                            value: patch[pos] as u32,
                            width: CheatWidth::U8,
                            compare: None,
                        });
                    }
                }
                _ => {
                    return Err(CheatDecodeError::UnsupportedFormat(format!(
                        "unsupported GBA GameShark/AR opcode 0x{op:X} in '{w0:08X} {w1:08X}'"
                    )));
                }
            }
        }

        Ok(out)
    }
}

impl CheatCodeDecoder for GbaCheatDecoder {
    fn format_name(&self) -> &'static str {
        "GBA GameShark/AR"
    }

    fn decode(&self, code: &str) -> Result<CheatKind, CheatDecodeError> {
        let entries = Self::decode_script(code)?;
        match entries.as_slice() {
            [single] => Ok(*single),
            [] => Err(CheatDecodeError::InvalidSyntax(String::from(
                "GBA GameShark/AR script produced no write operations",
            ))),
            many => Err(CheatDecodeError::InvalidSyntax(format!(
                "GBA GameShark/AR script produced {} operations; use GbaCheatDecoder::decode_script",
                many.len()
            ))),
        }
    }
}

/// PSP user-space main RAM base address (`0x0880_0000`) added to 28-bit CWCheat address offsets.
pub const PSP_USER_RAM_BASE: u32 = 0x0880_0000;

/// Maximum serial expansion count allowed for CWCheat `0x4` / `0x8` multi-write codes.
const CWCHEAT_MAX_MULTI_WRITE: usize = 4096;

/// Sentinel `region_id` stored on `CheatTable` placeholder entries backed by a dynamic
/// [`CwCheatProgram`] (pointer writes, cross-address/inequality conditionals, inc/dec).
const DYNAMIC_CWCHEAT_REGION_ID: u8 = u8::MAX;

/// PS1 / PSX 2 MiB Main RAM address mask (`0x0000_0000..=0x001F_FFFF`, physical / KUSEG offset).
pub const PSX_MAIN_RAM_MASK: u32 = 0x001F_FFFF;

/// Sentinel `region_id` stored on `CheatTable` placeholder entries backed by a dynamic
/// [`PsxGameSharkProgram`] (inc/dec `10`/`11`/`20`/`21`, general `D0..D3`/`E0..E3` conditionals).
const DYNAMIC_PSX_GS_REGION_ID: u8 = u8::MAX - 1;

/// Nintendo 64 8 MiB Expansion Pak RDRAM address mask (`0x0000_0000..=0x007F_FFFF`).
pub const N64_RDRAM_MASK: u32 = 0x007F_FFFF;

/// Sentinel `region_id` stored on `CheatTable` placeholder entries backed by a dynamic
/// [`N64GameSharkProgram`] (big-endian 16-bit `81`/`A1`, `D0..D3` conditionals, `50` repeaters).
const DYNAMIC_N64_GS_REGION_ID: u8 = u8::MAX - 2;

/// Sega Dreamcast 16 MiB SH-4 Main RAM address mask (`0x0C00_0000` / `0x8C00_0000` -> `0x00FF_FFFF`).
pub const DC_MAIN_RAM_MASK: u32 = 0x00FF_FFFF;

/// Maximum serial expansion count allowed for Dreamcast CodeBreaker `04` slide codes.
const DC_MAX_SLIDE_COUNT: u32 = 256;

/// Sentinel `region_id` stored on `CheatTable` placeholder entries backed by a dynamic
/// [`DcCodeBreakerProgram`] (`03` inc/dec, `04` slide, `05`/`06`/`0C`/`0D`/`0E` conditionals).
const DYNAMIC_DC_CB_REGION_ID: u8 = u8::MAX - 3;

/// Sega Saturn 1 MiB Work RAM High (`0x0600_0000..=0x060F_FFFF`) cheat region (`region_id = 0`).
pub const SATURN_CHEAT_REGION_WRAM_H: u8 = 0;

/// Sega Saturn 1 MiB Work RAM Low (`0x0020_0000..=0x002F_FFFF`) cheat region (`region_id = 1`).
pub const SATURN_CHEAT_REGION_WRAM_L: u8 = 1;

/// Base SH-2 bus address of Sega Saturn 1 MiB Work RAM High (`0x0600_0000..=0x060F_FFFF`).
pub const SATURN_WORK_RAM_H_BASE: u32 = 0x0600_0000;

/// Base SH-2 bus address of Sega Saturn 1 MiB Work RAM Low (`0x0020_0000..=0x002F_FFFF`).
pub const SATURN_WORK_RAM_L_BASE: u32 = 0x0020_0000;

/// Mask converting Sega Saturn Work RAM High / Low addresses into 1 MiB offsets (`0x000F_FFFF`).
pub const SATURN_WORK_RAM_MASK: u32 = 0x000F_FFFF;

/// Sentinel `region_id` stored on `CheatTable` placeholder entries backed by a dynamic
/// [`SaturnActionReplayProgram`] (big-endian 16/32-bit WRAM-H/WRAM-L writes & conditionals).
const DYNAMIC_SATURN_AR_REGION_ID: u8 = u8::MAX - 4;

/// Sega 32X 64 KiB 68000 Work RAM (`0xFF0000..=0xFFFFFF`) cheat region (`region_id = 0`).
pub const SEGA32X_CHEAT_REGION_M68K_WRAM: u8 = 0;

/// Sega 32X 256 KiB SH-2 SDRAM (`0x0600_0000..=0x0603_FFFF`) cheat region (`region_id = 1`).
pub const SEGA32X_CHEAT_REGION_SDRAM: u8 = 1;

/// Base SH-2 bus address of Sega 32X 256 KiB SDRAM (`0x0600_0000..=0x0603_FFFF`).
pub const SEGA32X_SDRAM_BASE: u32 = 0x0600_0000;

/// Upper inclusive SH-2 bus address of Sega 32X 256 KiB SDRAM (`0x0603_FFFF`).
pub const SEGA32X_SDRAM_END: u32 = 0x0603_FFFF;

/// Mask converting Sega 32X SH-2 SDRAM addresses into 256 KiB offsets (`0x0003_FFFF`).
pub const SEGA32X_SDRAM_MASK: u32 = 0x0003_FFFF;

/// Sentinel `region_id` stored on `CheatTable` placeholder entries backed by a dynamic
/// [`Sega32xActionReplayProgram`] (big-endian 16/32-bit 68k WRAM / SH-2 SDRAM writes & conditionals).
const DYNAMIC_SEGA32X_AR_REGION_ID: u8 = u8::MAX - 5;

/// Sega Mega-CD / Sega CD 64 KiB Main 68000 Work RAM (`0xFF0000..=0xFFFFFF`) cheat region
/// (`region_id = 0`).
pub const MCD_CHEAT_REGION_MAIN_WRAM: u8 = 0;

/// Sega Mega-CD / Sega CD 512 KiB Sub 68000 PRG-RAM (`0x000000..=0x07FFFF`) cheat region
/// (`region_id = 1`).
pub const MCD_CHEAT_REGION_PRG_RAM: u8 = 1;

/// Sega Mega-CD / Sega CD 256 KiB Shared Word RAM (`0x200000..=0x23FFFF` Main 68k /
/// `0x080000..=0x0BFFFF` Sub 68k 2M / `0x0C0000..=0x0DFFFF` Sub 68k 1M) cheat region
/// (`region_id = 2`).
pub const MCD_CHEAT_REGION_WORD_RAM: u8 = 2;

/// Base 24-bit Sub 68000 bus address of Mega-CD 512 KiB PRG-RAM (`0x000000..=0x07FFFF`).
pub const MCD_PRG_RAM_BASE: u32 = 0x0000_0000;

/// Upper inclusive 24-bit Sub 68000 bus address of Mega-CD 512 KiB PRG-RAM (`0x07FFFF`).
pub const MCD_PRG_RAM_END: u32 = 0x0007_FFFF;

/// Mask converting Mega-CD PRG-RAM addresses into 512 KiB offsets (`0x00000..=0x7FFFF`).
pub const MCD_PRG_RAM_MASK: u32 = 0x0007_FFFF;

/// Base 24-bit Main 68000 bus address of Mega-CD 256 KiB Word RAM (`0x200000..=0x23FFFF`).
pub const MCD_WORD_RAM_MAIN_BASE: u32 = 0x0020_0000;

/// Upper inclusive 24-bit Main 68000 bus address of Mega-CD 256 KiB Word RAM (`0x23FFFF`).
pub const MCD_WORD_RAM_MAIN_END: u32 = 0x0023_FFFF;

/// Base 24-bit Sub 68000 bus address of Mega-CD 2M Word RAM (`0x080000..=0x0BFFFF`).
pub const MCD_WORD_RAM_SUB_BASE: u32 = 0x0008_0000;

/// Upper inclusive 24-bit Sub 68000 bus address of Mega-CD 2M Word RAM (`0x0BFFFF`).
pub const MCD_WORD_RAM_SUB_END: u32 = 0x000B_FFFF;

/// Base 24-bit Sub 68000 bus address of Mega-CD 1M Word RAM window (`0x0C0000..=0x0DFFFF`).
pub const MCD_WORD_RAM_SUB_1M_BASE: u32 = 0x000C_0000;

/// Upper inclusive 24-bit Sub 68000 bus address of Mega-CD 1M Word RAM window (`0x0DFFFF`).
pub const MCD_WORD_RAM_SUB_1M_END: u32 = 0x000D_FFFF;

/// Mask converting Mega-CD Word RAM addresses into 256 KiB offsets (`0x00000..=0x3FFFF`).
pub const MCD_WORD_RAM_MASK: u32 = 0x0003_FFFF;

/// Sentinel `region_id` stored on `CheatTable` placeholder entries backed by a dynamic
/// [`McdActionReplayProgram`] (big-endian 16/32-bit Main/PRG/Word RAM writes & conditionals).
const DYNAMIC_MCD_AR_REGION_ID: u8 = u8::MAX - 6;

/// IBM PC / MS-DOS linear Main RAM (`0x0000_0000..=0x03FF_FFFF`, up to 64 MiB) cheat region
/// (`region_id = 0`).
pub const DOS_CHEAT_REGION_RAM: u8 = 0;

/// Upper inclusive physical linear RAM address for IBM PC / MS-DOS cheats (`64 MiB - 1`).
pub const DOS_RAM_MAX_ADDR: u32 = 0x03FF_FFFF;

/// Fujitsu FM Towns linear Main RAM (`0x0000_0000..=0x01FF_FFFF`, up to 32 MiB) cheat region
/// (`region_id = 0`).
pub const FMTOWNS_CHEAT_REGION_RAM: u8 = 0;

/// Upper inclusive physical linear RAM address for Fujitsu FM Towns cheats (`32 MiB - 1`).
pub const FMTOWNS_RAM_MAX_ADDR: u32 = 0x01FF_FFFF;

/// Comparison predicate used by CWCheat `0xD` / `0xE` conditional opcodes.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum CwCheatCmp {
    Equal,
    NotEqual,
    LessThan,
    GreaterThan,
}

impl CwCheatCmp {
    #[inline]
    fn from_nibble(n: u32) -> Option<Self> {
        match n {
            0 => Some(Self::Equal),
            1 => Some(Self::NotEqual),
            2 => Some(Self::LessThan),
            3 => Some(Self::GreaterThan),
            _ => None,
        }
    }

    #[inline]
    fn eval(self, actual: u32, expected: u32) -> bool {
        match self {
            Self::Equal => actual == expected,
            Self::NotEqual => actual != expected,
            Self::LessThan => actual < expected,
            Self::GreaterThan => actual > expected,
        }
    }
}

/// Compiled operation inside a [`CwCheatProgram`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CwCheatOp {
    /// Constant 8/16/32-bit RAM write (`0x0`, `0x1`, `0x2`).
    Write {
        addr: u32,
        value: u32,
        width: CheatWidth,
    },
    /// Increment or decrement RAM value (`0x3`).
    AddSub {
        addr: u32,
        delta: u32,
        width: CheatWidth,
        subtract: bool,
    },
    /// Multi-write / serial slide write (`0x4` 32-bit, `0x8` 8/16-bit).
    MultiWrite {
        addr: u32,
        count: u16,
        addr_step: u32,
        value: u32,
        value_step: u32,
        width: CheatWidth,
    },
    /// Single- or multi-level pointer dereference write (`0x6`).
    PointerWrite {
        base_ptr_addr: u32,
        value: u32,
        width: CheatWidth,
        final_offset: u32,
        final_negative: bool,
        chain_offsets: Vec<(u32, bool)>,
    },
    /// Address comparison conditional (`0xD` single-line or `0xE` multi-line).
    /// When the comparison fails, execution jumps directly to `skip_to_op`.
    Conditional {
        addr: u32,
        width: CheatWidth,
        cmp: CwCheatCmp,
        expected: u32,
        skip_to_op: usize,
    },
    /// Controller/joker button conditional (`0xD00000NN 0x1000XXXX` / `0x3000XXXX`).
    ButtonCond {
        mask: u16,
        invert: bool,
        skip_to_op: usize,
    },
    /// End-if / NOP terminator (`0xD0000000 0x00000000`).
    Nop,
}

/// Compiled CWCheat script evaluated once per frame with zero allocations during execution.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct CwCheatProgram {
    ops: Vec<CwCheatOp>,
}

impl CwCheatProgram {
    /// Inspect compiled CWCheat operations.
    #[inline]
    pub fn ops(&self) -> &[CwCheatOp] {
        &self.ops
    }

    /// Lower this program into static [`CheatKind::RamWrite`] entries when lossless (constant
    /// writes, `0x4`/`0x8` multi-writes, NOPs, and same-address equality `0xD`/`0xE` guards).
    /// Returns `None` if runtime dynamic evaluation is required (e.g. `0x6` pointer writes,
    /// cross-address/multi-line/inequality conditionals, `0x3` inc/dec, or button jokers).
    pub fn to_static_ram_writes(&self) -> Option<Vec<CheatKind>> {
        let mut out = Vec::new();
        let mut i = 0usize;
        while i < self.ops.len() {
            match &self.ops[i] {
                CwCheatOp::Write { addr, value, width } => {
                    out.push(CheatKind::RamWrite {
                        region_id: 0,
                        addr: *addr,
                        value: *value,
                        width: *width,
                        compare: None,
                    });
                    i += 1;
                }
                CwCheatOp::MultiWrite {
                    addr,
                    count,
                    addr_step,
                    value,
                    value_step,
                    width,
                } => {
                    let mask = match width {
                        CheatWidth::U8 => 0xFF,
                        CheatWidth::U16 => 0xFFFF,
                        CheatWidth::U32 => u32::MAX,
                    };
                    for step in 0..u32::from(*count) {
                        out.push(CheatKind::RamWrite {
                            region_id: 0,
                            addr: addr.wrapping_add(step.wrapping_mul(*addr_step)),
                            value: value.wrapping_add(step.wrapping_mul(*value_step)) & mask,
                            width: *width,
                            compare: None,
                        });
                    }
                    i += 1;
                }
                CwCheatOp::Conditional {
                    addr,
                    width,
                    cmp: CwCheatCmp::Equal,
                    expected,
                    skip_to_op,
                } if *skip_to_op == i + 2 => {
                    if let Some(CwCheatOp::Write {
                        addr: w_addr,
                        value: w_val,
                        width: w_width,
                    }) = self.ops.get(i + 1)
                    {
                        if w_addr == addr && w_width == width {
                            out.push(CheatKind::RamWrite {
                                region_id: 0,
                                addr: *w_addr,
                                value: *w_val,
                                width: *w_width,
                                compare: Some(*expected),
                            });
                            i += 2;
                            continue;
                        }
                    }
                    return None;
                }
                CwCheatOp::Nop => {
                    i += 1;
                }
                _ => return None,
            }
        }
        Some(out)
    }

    /// Execute this compiled CWCheat program once per frame against `target` via `(read, write)`
    /// callbacks (with `buttons = 0`). Returns the number of memory writes performed.
    pub fn apply<T: ?Sized, R, W>(&self, target: &mut T, read: R, write: W) -> usize
    where
        R: FnMut(&T, u8, u32, CheatWidth) -> Option<u32>,
        W: FnMut(&mut T, u8, u32, u32, CheatWidth),
    {
        self.apply_with_buttons(0, target, read, write)
    }

    /// Execute this compiled CWCheat program once per frame with active PSP controller `buttons`
    /// bitmask for joker (`0xD00000NN 0x1000XXXX`) conditionals. Zero heap allocations.
    pub fn apply_with_buttons<T: ?Sized, R, W>(
        &self,
        buttons: u32,
        target: &mut T,
        mut read: R,
        mut write: W,
    ) -> usize
    where
        R: FnMut(&T, u8, u32, CheatWidth) -> Option<u32>,
        W: FnMut(&mut T, u8, u32, u32, CheatWidth),
    {
        let mut applied = 0usize;
        let mut idx = 0usize;
        while idx < self.ops.len() {
            match &self.ops[idx] {
                CwCheatOp::Write { addr, value, width } => {
                    write(target, 0, *addr, *value, *width);
                    applied += 1;
                    idx += 1;
                }
                CwCheatOp::AddSub {
                    addr,
                    delta,
                    width,
                    subtract,
                } => {
                    if let Some(cur) = read(target, 0, *addr, *width) {
                        let mask = match width {
                            CheatWidth::U8 => 0xFF,
                            CheatWidth::U16 => 0xFFFF,
                            CheatWidth::U32 => u32::MAX,
                        };
                        let next = if *subtract {
                            cur.wrapping_sub(*delta) & mask
                        } else {
                            cur.wrapping_add(*delta) & mask
                        };
                        write(target, 0, *addr, next, *width);
                        applied += 1;
                    }
                    idx += 1;
                }
                CwCheatOp::MultiWrite {
                    addr,
                    count,
                    addr_step,
                    value,
                    value_step,
                    width,
                } => {
                    let mask = match width {
                        CheatWidth::U8 => 0xFF,
                        CheatWidth::U16 => 0xFFFF,
                        CheatWidth::U32 => u32::MAX,
                    };
                    for step in 0..u32::from(*count) {
                        let a = addr.wrapping_add(step.wrapping_mul(*addr_step));
                        let v = value.wrapping_add(step.wrapping_mul(*value_step)) & mask;
                        write(target, 0, a, v, *width);
                        applied += 1;
                    }
                    idx += 1;
                }
                CwCheatOp::PointerWrite {
                    base_ptr_addr,
                    value,
                    width,
                    final_offset,
                    final_negative,
                    chain_offsets,
                } => {
                    if let Some(mut ptr) = read(target, 0, *base_ptr_addr, CheatWidth::U32) {
                        let mut valid = ptr != 0;
                        for &(off, neg) in chain_offsets {
                            if !valid {
                                break;
                            }
                            let next_ptr_addr = if neg {
                                ptr.wrapping_sub(off)
                            } else {
                                ptr.wrapping_add(off)
                            };
                            match read(target, 0, next_ptr_addr, CheatWidth::U32) {
                                Some(next) if next != 0 => ptr = next,
                                _ => valid = false,
                            }
                        }
                        if valid {
                            let final_addr = if *final_negative {
                                ptr.wrapping_sub(*final_offset)
                            } else {
                                ptr.wrapping_add(*final_offset)
                            };
                            write(target, 0, final_addr, *value, *width);
                            applied += 1;
                        }
                    }
                    idx += 1;
                }
                CwCheatOp::Conditional {
                    addr,
                    width,
                    cmp,
                    expected,
                    skip_to_op,
                } => {
                    let passed = read(target, 0, *addr, *width)
                        .is_some_and(|actual| cmp.eval(actual, *expected));
                    if passed {
                        idx += 1;
                    } else {
                        idx = (*skip_to_op).max(idx + 1);
                    }
                }
                CwCheatOp::ButtonCond {
                    mask,
                    invert,
                    skip_to_op,
                } => {
                    let matched = ((buttons as u16) & *mask) == *mask;
                    let passed = if *invert { !matched } else { matched };
                    if passed {
                        idx += 1;
                    } else {
                        idx = (*skip_to_op).max(idx + 1);
                    }
                }
                CwCheatOp::Nop => {
                    idx += 1;
                }
            }
        }
        applied
    }

    /// Representative base address for diagnostics/tracking entries.
    fn primary_addr(&self) -> u32 {
        for op in &self.ops {
            match *op {
                CwCheatOp::Write { addr, .. }
                | CwCheatOp::AddSub { addr, .. }
                | CwCheatOp::MultiWrite { addr, .. }
                | CwCheatOp::Conditional { addr, .. } => return addr,
                CwCheatOp::PointerWrite { base_ptr_addr, .. } => return base_ptr_addr,
                CwCheatOp::ButtonCond { .. } | CwCheatOp::Nop => {}
            }
        }
        PSP_USER_RAM_BASE
    }
}

/// Clean-room Sony PSP CWCheat decoder supporting standard `_L 0xXXXXXXXX 0xYYYYYYYY` (and bare
/// hex pair) scripts relative to PSP user RAM base [`PSP_USER_RAM_BASE`] (`0x0880_0000`).
///
/// Supported opcodes:
/// - `0x0`: 8-bit constant RAM write (`_L 0x0AAAAAAA 0x000000VV`)
/// - `0x1`: 16-bit constant RAM write (`_L 0x1AAAAAAA 0x0000VVVV`)
/// - `0x2`: 32-bit constant RAM write (`_L 0x2AAAAAAA 0xVVVVVVVV`)
/// - `0x3`: 8/16/32-bit increment / decrement
/// - `0x4`: 32-bit multi-write / serial slide write
/// - `0x6`: single- and multi-level pointer dereference write (8/16/32-bit, +/- offsets)
/// - `0x8`: 8-bit and 16-bit multi-write / serial slide write
/// - `0xD`: `0xD0000000 0x00000000` end-if/NOP, `0xD00000NN 0x1000XXXX`/`0x3000XXXX` button joker,
///   and `0xDAAAAAAA 0x00SOVVVV` 16/8-bit address conditional
/// - `0xE`: `0xE0NNVVVV 0xTAAAAAAA` / `0xE1NN00VV 0xTAAAAAAA` multi-line 16/8-bit conditional
#[derive(Copy, Clone, Debug, Default)]
pub struct CwCheatDecoder;

impl CwCheatDecoder {
    /// Returns `true` if `code` looks like CWCheat syntax rather than colon-delimited Raw syntax.
    pub(crate) fn looks_like_cwcheat(code: &str) -> bool {
        let trimmed = code.trim();
        for raw_line in trimmed.split(['\n', ';']) {
            let line = raw_line.trim();
            if line.is_empty() || line.starts_with('#') || line.starts_with("//") {
                continue;
            }
            let bytes = line.as_bytes();
            if bytes.len() >= 2
                && bytes[0] == b'_'
                && matches!(
                    bytes[1],
                    b'L' | b'l' | b'C' | b'c' | b'S' | b's' | b'G' | b'g' | b'N' | b'n'
                )
            {
                return true;
            }
            let mut parts = line.split_whitespace();
            if let (Some(a), Some(b), None) = (parts.next(), parts.next(), parts.next()) {
                if !a.contains(':') && !b.contains(':') {
                    let a_hex = a
                        .strip_prefix("0x")
                        .or_else(|| a.strip_prefix("0X"))
                        .unwrap_or(a);
                    let b_hex = b
                        .strip_prefix("0x")
                        .or_else(|| b.strip_prefix("0X"))
                        .unwrap_or(b);
                    if a_hex.len() == 8
                        && !b_hex.is_empty()
                        && b_hex.len() <= 8
                        && a_hex.chars().all(|c| c.is_ascii_hexdigit())
                        && b_hex.chars().all(|c| c.is_ascii_hexdigit())
                    {
                        return true;
                    }
                }
            }
        }
        false
    }

    fn parse_word(tok: &str, require_8_digits: bool) -> Result<u32, CheatDecodeError> {
        let (has_prefix, hex) =
            if let Some(rest) = tok.strip_prefix("0x").or_else(|| tok.strip_prefix("0X")) {
                (true, rest)
            } else {
                (false, tok)
            };
        if hex.is_empty() {
            return Err(CheatDecodeError::InvalidSyntax(format!(
                "empty CWCheat hex token '{tok}'"
            )));
        }
        if let Some(bad) = hex.chars().find(|c| !c.is_ascii_hexdigit()) {
            return Err(CheatDecodeError::InvalidCharacter(bad));
        }
        if require_8_digits || !has_prefix {
            if hex.len() != 8 {
                return Err(CheatDecodeError::InvalidLength {
                    expected: "8 hex digits per CWCheat word",
                    actual: hex.len(),
                });
            }
        } else if hex.len() > 8 {
            return Err(CheatDecodeError::InvalidLength {
                expected: "1..=8 hex digits per CWCheat value",
                actual: hex.len(),
            });
        }
        u32::from_str_radix(hex, 16)
            .map_err(|_| CheatDecodeError::InvalidSyntax(format!("invalid CWCheat hex '{tok}'")))
    }

    fn parse_lines(code: &str) -> Result<Vec<(u32, u32)>, CheatDecodeError> {
        let mut lines = Vec::new();
        for segment in code.split(['\n', ';']) {
            // Strip inline `#` or `//` comments.
            let no_comment = segment
                .split("//")
                .next()
                .unwrap_or("")
                .split('#')
                .next()
                .unwrap_or("")
                .trim();
            if no_comment.is_empty() {
                continue;
            }
            // Ignore standard CWCheat file metadata header lines (_S, _G, _C0/_C1, _N).
            let bytes = no_comment.as_bytes();
            if bytes.len() >= 2
                && bytes[0] == b'_'
                && matches!(
                    bytes[1],
                    b'S' | b's' | b'G' | b'g' | b'C' | b'c' | b'N' | b'n'
                )
            {
                continue;
            }

            let tokens: Vec<&str> = no_comment.split_whitespace().collect();
            let pair_tokens: &[&str] = match tokens.first().copied() {
                Some("_L" | "_l") => &tokens[1..],
                _ => &tokens[..],
            };
            if pair_tokens.len() != 2 {
                return Err(CheatDecodeError::InvalidLength {
                    expected: "2 hex words per CWCheat line (_L 0xXXXXXXXX 0xYYYYYYYY)",
                    actual: pair_tokens.len(),
                });
            }
            let w0 = Self::parse_word(pair_tokens[0], true)?;
            let w1 = Self::parse_word(pair_tokens[1], false)?;
            lines.push((w0, w1));
        }

        if lines.is_empty() {
            return Err(CheatDecodeError::EmptyCode);
        }
        Ok(lines)
    }

    /// Parse a single- or multi-line CWCheat script into an executable [`CwCheatProgram`].
    pub fn parse_program(code: &str) -> Result<CwCheatProgram, CheatDecodeError> {
        let lines = Self::parse_lines(code)?;
        let mut compiled: Vec<(usize, CwCheatOp)> = Vec::with_capacity(lines.len());
        // Record `(op_index, target_end_line_inclusive)` for conditionals so skip targets resolve
        // accurately across multi-line opcodes (`0x4`, `0x6`, `0x8`).
        let mut pending_skips: Vec<(usize, usize)> = Vec::new();

        let mut idx = 0usize;
        while idx < lines.len() {
            let line_idx = idx;
            let (w0, w1) = lines[idx];
            idx += 1;

            let op = (w0 >> 28) & 0xF;
            let offset_28 = w0 & 0x0FFF_FFFF;
            let addr = PSP_USER_RAM_BASE.wrapping_add(offset_28);

            match op {
                0x0 => compiled.push((
                    line_idx,
                    CwCheatOp::Write {
                        addr,
                        value: w1 & 0xFF,
                        width: CheatWidth::U8,
                    },
                )),
                0x1 => compiled.push((
                    line_idx,
                    CwCheatOp::Write {
                        addr,
                        value: w1 & 0xFFFF,
                        width: CheatWidth::U16,
                    },
                )),
                0x2 => compiled.push((
                    line_idx,
                    CwCheatOp::Write {
                        addr,
                        value: w1,
                        width: CheatWidth::U32,
                    },
                )),
                0x3 => {
                    let sub = (w0 >> 20) & 0xFF;
                    let target_addr = PSP_USER_RAM_BASE.wrapping_add(w1 & 0x0FFF_FFFF);
                    match sub {
                        0x01 => compiled.push((
                            line_idx,
                            CwCheatOp::AddSub {
                                addr: target_addr,
                                delta: w0 & 0xFF,
                                width: CheatWidth::U8,
                                subtract: false,
                            },
                        )),
                        0x02 => compiled.push((
                            line_idx,
                            CwCheatOp::AddSub {
                                addr: target_addr,
                                delta: w0 & 0xFF,
                                width: CheatWidth::U8,
                                subtract: true,
                            },
                        )),
                        0x03 => compiled.push((
                            line_idx,
                            CwCheatOp::AddSub {
                                addr: target_addr,
                                delta: w0 & 0xFFFF,
                                width: CheatWidth::U16,
                                subtract: false,
                            },
                        )),
                        0x04 => compiled.push((
                            line_idx,
                            CwCheatOp::AddSub {
                                addr: target_addr,
                                delta: w0 & 0xFFFF,
                                width: CheatWidth::U16,
                                subtract: true,
                            },
                        )),
                        0x05 | 0x06 => {
                            if idx >= lines.len() {
                                return Err(CheatDecodeError::InvalidSyntax(String::from(
                                    "truncated CWCheat 0x3 32-bit inc/dec code",
                                )));
                            }
                            let (delta, _) = lines[idx];
                            idx += 1;
                            compiled.push((
                                line_idx,
                                CwCheatOp::AddSub {
                                    addr: target_addr,
                                    delta,
                                    width: CheatWidth::U32,
                                    subtract: sub == 0x06,
                                },
                            ));
                        }
                        _ => {
                            return Err(CheatDecodeError::UnsupportedFormat(format!(
                                "unsupported CWCheat 0x3 sub-opcode 0x{sub:02X}"
                            )));
                        }
                    }
                }
                0x4 => {
                    if idx >= lines.len() {
                        return Err(CheatDecodeError::InvalidSyntax(String::from(
                            "truncated CWCheat 0x4 32-bit multi-write code",
                        )));
                    }
                    let (val, val_step) = lines[idx];
                    idx += 1;
                    let count = ((w1 >> 16) & 0xFFFF) as u16;
                    if usize::from(count) > CWCHEAT_MAX_MULTI_WRITE {
                        return Err(CheatDecodeError::InvalidSyntax(format!(
                            "CWCheat 0x4 multi-write count {count} exceeds limit {CWCHEAT_MAX_MULTI_WRITE}"
                        )));
                    }
                    let addr_step = (w1 & 0xFFFF).wrapping_mul(4);
                    compiled.push((
                        line_idx,
                        CwCheatOp::MultiWrite {
                            addr,
                            count,
                            addr_step,
                            value: val,
                            value_step: val_step,
                            width: CheatWidth::U32,
                        },
                    ));
                }
                0x6 => {
                    if idx >= lines.len() {
                        return Err(CheatDecodeError::InvalidSyntax(String::from(
                            "truncated CWCheat 0x6 pointer-write code",
                        )));
                    }
                    let (w2, w3) = lines[idx];
                    idx += 1;
                    let data_type = (w2 >> 16) & 0x0F;
                    let (width, final_negative) = match data_type {
                        0 => (CheatWidth::U8, false),
                        1 => (CheatWidth::U16, false),
                        2 => (CheatWidth::U32, false),
                        3 => (CheatWidth::U8, true),
                        4 => (CheatWidth::U16, true),
                        5 => (CheatWidth::U32, true),
                        _ => {
                            return Err(CheatDecodeError::UnsupportedFormat(format!(
                                "unsupported CWCheat 0x6 pointer data type {data_type}"
                            )));
                        }
                    };
                    let chain_levels = (w2 & 0xFFFF) as usize;
                    if chain_levels == 0 || chain_levels > 16 {
                        return Err(CheatDecodeError::InvalidSyntax(format!(
                            "invalid CWCheat 0x6 pointer chain depth {chain_levels}"
                        )));
                    }
                    let extra_steps = chain_levels - 1;
                    let extra_lines = extra_steps.div_ceil(2);
                    if idx + extra_lines > lines.len() {
                        return Err(CheatDecodeError::InvalidSyntax(format!(
                            "truncated CWCheat 0x6 multi-level pointer chain: needs {extra_lines} extra line(s)"
                        )));
                    }
                    let mut chain_offsets = Vec::with_capacity(extra_steps);
                    for step_line in &lines[idx..idx + extra_lines] {
                        let words = [step_line.0, step_line.1];
                        for &ew in &words {
                            if chain_offsets.len() == extra_steps {
                                break;
                            }
                            let tag = (ew >> 28) & 0xF;
                            let neg = tag == 0x3;
                            chain_offsets.push((ew & 0x0FFF_FFFF, neg));
                        }
                    }
                    idx += extra_lines;
                    let masked_val = match width {
                        CheatWidth::U8 => w1 & 0xFF,
                        CheatWidth::U16 => w1 & 0xFFFF,
                        CheatWidth::U32 => w1,
                    };
                    compiled.push((
                        line_idx,
                        CwCheatOp::PointerWrite {
                            base_ptr_addr: addr,
                            value: masked_val,
                            width,
                            final_offset: w3,
                            final_negative,
                            chain_offsets,
                        },
                    ));
                }
                0x8 => {
                    if idx >= lines.len() {
                        return Err(CheatDecodeError::InvalidSyntax(String::from(
                            "truncated CWCheat 0x8 multi-write code",
                        )));
                    }
                    let (w2, w3) = lines[idx];
                    idx += 1;
                    let count = ((w1 >> 16) & 0xFFFF) as u16;
                    if usize::from(count) > CWCHEAT_MAX_MULTI_WRITE {
                        return Err(CheatDecodeError::InvalidSyntax(format!(
                            "CWCheat 0x8 multi-write count {count} exceeds limit {CWCHEAT_MAX_MULTI_WRITE}"
                        )));
                    }
                    let step_units = w1 & 0xFFFF;
                    let kind_nibble = (w2 >> 28) & 0xF;
                    let (width, addr_step, value, value_step) = match kind_nibble {
                        0 => (CheatWidth::U8, step_units, w2 & 0xFF, w3 & 0xFF),
                        1 => (
                            CheatWidth::U16,
                            step_units.wrapping_mul(2),
                            w2 & 0xFFFF,
                            w3 & 0xFFFF,
                        ),
                        _ => {
                            return Err(CheatDecodeError::UnsupportedFormat(format!(
                                "unsupported CWCheat 0x8 width selector 0x{kind_nibble:X}"
                            )));
                        }
                    };
                    compiled.push((
                        line_idx,
                        CwCheatOp::MultiWrite {
                            addr,
                            count,
                            addr_step,
                            value,
                            value_step,
                            width,
                        },
                    ));
                }
                0xD => {
                    if w0 == 0xD000_0000 && w1 == 0 {
                        compiled.push((line_idx, CwCheatOp::Nop));
                    } else if (w0 & 0x0FFF_FF00) == 0 && matches!(w1 >> 24, 0x10 | 0x30) {
                        // Controller/joker button conditional (`0xD00000NN 0x1000XXXX` / `0x3000XXXX`).
                        let lines_to_guard = (w0 & 0xFF) as usize + 1;
                        let op_idx = compiled.len();
                        compiled.push((
                            line_idx,
                            CwCheatOp::ButtonCond {
                                mask: (w1 & 0xFFFF) as u16,
                                invert: (w1 >> 24) == 0x30,
                                skip_to_op: 0,
                            },
                        ));
                        pending_skips.push((op_idx, line_idx + lines_to_guard));
                    } else if (w1 >> 24) == 0 {
                        let size_nibble = (w1 >> 16) & 0xF;
                        let cmp_nibble = (w1 >> 20) & 0xF;
                        let width = match size_nibble {
                            0 => CheatWidth::U16,
                            1 => CheatWidth::U8,
                            _ => {
                                return Err(CheatDecodeError::UnsupportedFormat(format!(
                                    "unsupported CWCheat 0xD size selector 0x{size_nibble:X}"
                                )));
                            }
                        };
                        let cmp = CwCheatCmp::from_nibble(cmp_nibble).ok_or_else(|| {
                            CheatDecodeError::UnsupportedFormat(format!(
                                "unsupported CWCheat 0xD comparison 0x{cmp_nibble:X}"
                            ))
                        })?;
                        let expected = if width == CheatWidth::U8 {
                            w1 & 0xFF
                        } else {
                            w1 & 0xFFFF
                        };
                        let op_idx = compiled.len();
                        compiled.push((
                            line_idx,
                            CwCheatOp::Conditional {
                                addr,
                                width,
                                cmp,
                                expected,
                                skip_to_op: 0,
                            },
                        ));
                        pending_skips.push((op_idx, line_idx + 1));
                    } else {
                        return Err(CheatDecodeError::UnsupportedFormat(format!(
                            "unsupported CWCheat 0xD code {w0:08X} {w1:08X}"
                        )));
                    }
                }
                0xE => {
                    let size_nibble = (w0 >> 24) & 0xF;
                    let width = match size_nibble {
                        0 => CheatWidth::U16,
                        1 => CheatWidth::U8,
                        _ => {
                            return Err(CheatDecodeError::UnsupportedFormat(format!(
                                "unsupported CWCheat 0xE size selector 0x{size_nibble:X}"
                            )));
                        }
                    };
                    let lines_to_guard = ((w0 >> 16) & 0xFF) as usize;
                    let expected = if width == CheatWidth::U8 {
                        w0 & 0xFF
                    } else {
                        w0 & 0xFFFF
                    };
                    let cmp_nibble = (w1 >> 28) & 0xF;
                    let cmp = CwCheatCmp::from_nibble(cmp_nibble).ok_or_else(|| {
                        CheatDecodeError::UnsupportedFormat(format!(
                            "unsupported CWCheat 0xE comparison 0x{cmp_nibble:X}"
                        ))
                    })?;
                    let check_addr = PSP_USER_RAM_BASE.wrapping_add(w1 & 0x0FFF_FFFF);
                    let op_idx = compiled.len();
                    compiled.push((
                        line_idx,
                        CwCheatOp::Conditional {
                            addr: check_addr,
                            width,
                            cmp,
                            expected,
                            skip_to_op: 0,
                        },
                    ));
                    pending_skips.push((op_idx, line_idx + lines_to_guard));
                }
                _ => {
                    return Err(CheatDecodeError::UnsupportedFormat(format!(
                        "unsupported CWCheat opcode 0x{op:X} in '{w0:08X} {w1:08X}'"
                    )));
                }
            }
        }

        // Resolve conditional skip targets by source line index.
        for (op_idx, last_skipped_line) in pending_skips {
            let target_op = compiled
                .iter()
                .position(|(src_line, _)| *src_line > last_skipped_line)
                .unwrap_or(compiled.len());
            match &mut compiled[op_idx].1 {
                CwCheatOp::Conditional { skip_to_op, .. }
                | CwCheatOp::ButtonCond { skip_to_op, .. } => *skip_to_op = target_op,
                _ => {}
            }
        }

        Ok(CwCheatProgram {
            ops: compiled.into_iter().map(|(_, op)| op).collect(),
        })
    }

    /// Parses a CWCheat script into static [`CheatKind::RamWrite`] entries when possible.
    ///
    /// For dynamic scripts (`0x6` pointer writes, cross-address/inequality conditionals, `0x3`
    /// inc/dec), use [`Self::parse_program`] or [`CheatEngine::parse_and_add`].
    pub fn decode_script(code: &str) -> Result<Vec<CheatKind>, CheatDecodeError> {
        let program = Self::parse_program(code)?;
        program.to_static_ram_writes().ok_or_else(|| {
            CheatDecodeError::UnsupportedFormat(String::from(
                "CWCheat script requires dynamic evaluation; use CwCheatDecoder::parse_program or CheatEngine::parse_and_add",
            ))
        })
    }
}

impl CheatCodeDecoder for CwCheatDecoder {
    fn format_name(&self) -> &'static str {
        "CWCheat"
    }

    fn decode(&self, code: &str) -> Result<CheatKind, CheatDecodeError> {
        let writes = Self::decode_script(code)?;
        match writes.as_slice() {
            [single] => Ok(*single),
            [] => Err(CheatDecodeError::InvalidSyntax(String::from(
                "CWCheat script produced no RAM write operations",
            ))),
            many => Err(CheatDecodeError::InvalidSyntax(format!(
                "CWCheat script produced {} writes; use CwCheatDecoder::decode_script",
                many.len()
            ))),
        }
    }
}

/// Comparison predicate used by PS1 GameShark / Action Replay `D0..D3` and `E0..E3` opcodes.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum PsxGameSharkCmp {
    Equal,
    NotEqual,
    LessThan,
    GreaterThan,
}

impl PsxGameSharkCmp {
    #[inline]
    fn from_low_nibble(n: u32) -> Option<Self> {
        match n {
            0 => Some(Self::Equal),
            1 => Some(Self::NotEqual),
            2 => Some(Self::LessThan),
            3 => Some(Self::GreaterThan),
            _ => None,
        }
    }

    #[inline]
    fn eval(self, actual: u32, expected: u32) -> bool {
        match self {
            Self::Equal => actual == expected,
            Self::NotEqual => actual != expected,
            Self::LessThan => actual < expected,
            Self::GreaterThan => actual > expected,
        }
    }
}

/// Compiled operation inside a [`PsxGameSharkProgram`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PsxGameSharkOp {
    /// Constant 8-bit (`30`) or 16-bit (`80`) RAM write.
    Write {
        addr: u32,
        value: u32,
        width: CheatWidth,
    },
    /// Wrapping 16-bit (`10`/`11`) or 8-bit (`20`/`21`) RAM increment/decrement.
    AddSub {
        addr: u32,
        delta: u32,
        width: CheatWidth,
        subtract: bool,
    },
    /// Multi-write slide / serial repeater (`5000NNSS VVVV` + `80`/`30` base line).
    SlideWrite {
        addr: u32,
        count: u8,
        addr_step: u32,
        value: u32,
        value_step: u32,
        width: CheatWidth,
    },
    /// 16-bit (`D0..D3`) or 8-bit (`E0..E3`) unsigned comparison guarding the next logical op.
    /// When false, execution jumps directly to `skip_to_op`.
    Conditional {
        addr: u32,
        width: CheatWidth,
        cmp: PsxGameSharkCmp,
        expected: u32,
        skip_to_op: usize,
    },
}

/// Compiled PS1 GameShark / Action Replay script evaluated once per frame with zero allocations.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct PsxGameSharkProgram {
    ops: Vec<PsxGameSharkOp>,
}

impl PsxGameSharkProgram {
    /// Inspect compiled PS1 GameShark operations.
    #[inline]
    pub fn ops(&self) -> &[PsxGameSharkOp] {
        &self.ops
    }

    /// Lowers this program into static [`CheatKind::RamWrite`] entries when lossless:
    /// constant writes (`30`/`80`), slide writes (`50` + `80`/`30`), and single same-address
    /// equality conditionals (`D0` + `80` / `E0` + `30`). Returns `None` when dynamic evaluation
    /// is required (`10`/`11`/`20`/`21` inc/dec or general/chained `D0..D3`/`E0..E3` conditionals).
    pub fn to_static_ram_writes(&self) -> Option<Vec<CheatKind>> {
        let mut out = Vec::new();
        let mut i = 0usize;
        while i < self.ops.len() {
            match &self.ops[i] {
                PsxGameSharkOp::Write { addr, value, width } => {
                    out.push(CheatKind::RamWrite {
                        region_id: 0,
                        addr: *addr,
                        value: *value,
                        width: *width,
                        compare: None,
                    });
                    i += 1;
                }
                PsxGameSharkOp::SlideWrite {
                    addr,
                    count,
                    addr_step,
                    value,
                    value_step,
                    width,
                } => {
                    let mask = match width {
                        CheatWidth::U8 => 0xFF,
                        CheatWidth::U16 => 0xFFFF,
                        CheatWidth::U32 => u32::MAX,
                    };
                    for step in 0..u32::from(*count) {
                        out.push(CheatKind::RamWrite {
                            region_id: 0,
                            addr: addr.wrapping_add(step.wrapping_mul(*addr_step))
                                & PSX_MAIN_RAM_MASK,
                            value: value.wrapping_add(step.wrapping_mul(*value_step)) & mask,
                            width: *width,
                            compare: None,
                        });
                    }
                    i += 1;
                }
                PsxGameSharkOp::Conditional {
                    addr,
                    width,
                    cmp: PsxGameSharkCmp::Equal,
                    expected,
                    skip_to_op,
                } if *skip_to_op == i + 2 => {
                    if let Some(PsxGameSharkOp::Write {
                        addr: w_addr,
                        value: w_val,
                        width: w_width,
                    }) = self.ops.get(i + 1)
                    {
                        if w_addr == addr && w_width == width {
                            out.push(CheatKind::RamWrite {
                                region_id: 0,
                                addr: *w_addr,
                                value: *w_val,
                                width: *w_width,
                                compare: Some(*expected),
                            });
                            i += 2;
                            continue;
                        }
                    }
                    return None;
                }
                _ => return None,
            }
        }
        Some(out)
    }

    /// Executes this compiled PS1 GameShark program once per frame against `target` via `(read, write)`
    /// callbacks with zero heap allocations. Returns the number of memory writes performed.
    pub fn apply<T: ?Sized, R, W>(&self, target: &mut T, mut read: R, mut write: W) -> usize
    where
        R: FnMut(&T, u8, u32, CheatWidth) -> Option<u32>,
        W: FnMut(&mut T, u8, u32, u32, CheatWidth),
    {
        let mut applied = 0usize;
        let mut idx = 0usize;
        while idx < self.ops.len() {
            match &self.ops[idx] {
                PsxGameSharkOp::Write { addr, value, width } => {
                    write(target, 0, *addr, *value, *width);
                    applied += 1;
                    idx += 1;
                }
                PsxGameSharkOp::AddSub {
                    addr,
                    delta,
                    width,
                    subtract,
                } => {
                    if let Some(cur) = read(target, 0, *addr, *width) {
                        let mask = match width {
                            CheatWidth::U8 => 0xFF,
                            CheatWidth::U16 => 0xFFFF,
                            CheatWidth::U32 => u32::MAX,
                        };
                        let next = if *subtract {
                            cur.wrapping_sub(*delta) & mask
                        } else {
                            cur.wrapping_add(*delta) & mask
                        };
                        write(target, 0, *addr, next, *width);
                        applied += 1;
                    }
                    idx += 1;
                }
                PsxGameSharkOp::SlideWrite {
                    addr,
                    count,
                    addr_step,
                    value,
                    value_step,
                    width,
                } => {
                    let mask = match width {
                        CheatWidth::U8 => 0xFF,
                        CheatWidth::U16 => 0xFFFF,
                        CheatWidth::U32 => u32::MAX,
                    };
                    for step in 0..u32::from(*count) {
                        let a =
                            addr.wrapping_add(step.wrapping_mul(*addr_step)) & PSX_MAIN_RAM_MASK;
                        let v = value.wrapping_add(step.wrapping_mul(*value_step)) & mask;
                        write(target, 0, a, v, *width);
                        applied += 1;
                    }
                    idx += 1;
                }
                PsxGameSharkOp::Conditional {
                    addr,
                    width,
                    cmp,
                    expected,
                    skip_to_op,
                } => {
                    let mask = match width {
                        CheatWidth::U8 => 0xFF,
                        CheatWidth::U16 => 0xFFFF,
                        CheatWidth::U32 => u32::MAX,
                    };
                    let passed = read(target, 0, *addr, *width)
                        .is_some_and(|actual| cmp.eval(actual & mask, *expected));
                    if passed {
                        idx += 1;
                    } else {
                        idx = (*skip_to_op).max(idx + 1);
                    }
                }
            }
        }
        applied
    }

    fn primary_addr(&self) -> u32 {
        match self.ops.first() {
            Some(
                PsxGameSharkOp::Write { addr, .. }
                | PsxGameSharkOp::AddSub { addr, .. }
                | PsxGameSharkOp::SlideWrite { addr, .. }
                | PsxGameSharkOp::Conditional { addr, .. },
            ) => *addr,
            None => 0,
        }
    }
}

/// Clean-room PlayStation 1 (PSX) GameShark / Action Replay cheat decoder supporting standard
/// 12-hex lines (`TTAAAAAA VVVV`, `TTAAAAAA-VVVV`, or contiguous `TTAAAAAAVVVV`, single-line or
/// multi-line separated by newlines, `;`, or whitespace).
///
/// Target addresses are masked with [`PSX_MAIN_RAM_MASK`] (`0x001F_FFFF`, 2 MiB Main RAM
/// physical / KUSEG offset) with `region_id = 0` and no silent bit-0 alignment mutation.
///
/// Supported opcodes:
/// - `30`: 8-bit constant RAM write (`30AAAAAA 00VV`)
/// - `80`: 16-bit constant RAM write (`80AAAAAA VVVV`)
/// - `10` / `11`: 16-bit wrapping RAM increment / decrement
/// - `20` / `21`: 8-bit wrapping RAM increment / decrement
/// - `D0`/`D1`/`D2`/`D3`: 16-bit unsigned conditional (`==`, `!=`, `<`, `>`) guarding the next op
///   (consecutive conditionals AND together)
/// - `E0`/`E1`/`E2`/`E3`: 8-bit unsigned conditional (`==`, `!=`, `<`, `>`) guarding the next op
/// - `50`: multi-write slide (`5000NNSS VVVV` + `80`/`30` base line; `NN` in `1..=255`, byte step
///   `SS`, value increment `VVVV`, requiring byte 2 == `0x00`)
#[derive(Copy, Clone, Debug, Default)]
pub struct PsxGameSharkDecoder;

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum GameShark12HexSystem {
    Ps1,
    N64,
    Saturn,
    Sega32x,
    Mcd,
}

impl GameShark12HexSystem {
    const fn label(self) -> &'static str {
        match self {
            Self::Ps1 => "PS1 GameShark",
            Self::N64 => "N64 GameShark",
            Self::Saturn => "Saturn Action Replay",
            Self::Sega32x => "Sega 32X Action Replay",
            Self::Mcd => "Mega-CD Action Replay",
        }
    }

    const fn expected_u32(self) -> &'static str {
        match self {
            Self::Ps1 => "8 hex digits for PS1 GameShark command+address word",
            Self::N64 => "8 hex digits for N64 GameShark command+address word",
            Self::Saturn => "8 hex digits for Saturn Action Replay command+address word",
            Self::Sega32x => "8 hex digits for Sega 32X Action Replay command+address word",
            Self::Mcd => "8 hex digits for Mega-CD Action Replay command+address word",
        }
    }

    const fn expected_u16(self) -> &'static str {
        match self {
            Self::Ps1 => "4 hex digits for PS1 GameShark value word",
            Self::N64 => "4 hex digits for N64 GameShark value word",
            Self::Saturn => "4 hex digits for Saturn Action Replay value word",
            Self::Sega32x => "4 hex digits for Sega 32X Action Replay value word",
            Self::Mcd => "4 hex digits for Mega-CD Action Replay value word",
        }
    }

    const fn expected_line(self) -> &'static str {
        match self {
            Self::Ps1 => "8-hex + 4-hex or 12-hex PS1 GameShark code",
            Self::N64 => "8-hex + 4-hex or 12-hex N64 GameShark code",
            Self::Saturn => "8-hex + 4-hex or 12-hex Saturn Action Replay code",
            Self::Sega32x => "8-hex + 4-hex or 12-hex Sega 32X Action Replay code",
            Self::Mcd => "8-hex + 4-hex or 12-hex Mega-CD Action Replay code",
        }
    }
}

impl PsxGameSharkDecoder {
    fn strip_hex_prefix(tok: &str) -> &str {
        tok.strip_prefix("0x")
            .or_else(|| tok.strip_prefix("0X"))
            .unwrap_or(tok)
    }

    fn validate_hex(hex: &str) -> Result<(), CheatDecodeError> {
        if let Some(bad) = hex.chars().find(|c| !c.is_ascii_hexdigit()) {
            return Err(CheatDecodeError::InvalidCharacter(bad));
        }
        Ok(())
    }

    fn parse_word_u32(tok: &str, sys: GameShark12HexSystem) -> Result<u32, CheatDecodeError> {
        let hex = Self::strip_hex_prefix(tok);
        Self::validate_hex(hex)?;
        if hex.len() != 8 {
            return Err(CheatDecodeError::InvalidLength {
                expected: sys.expected_u32(),
                actual: hex.len(),
            });
        }
        u32::from_str_radix(hex, 16).map_err(|_| {
            CheatDecodeError::InvalidSyntax(format!("invalid {} hex '{tok}'", sys.label()))
        })
    }

    fn parse_word_u16(tok: &str, sys: GameShark12HexSystem) -> Result<u16, CheatDecodeError> {
        let hex = Self::strip_hex_prefix(tok);
        Self::validate_hex(hex)?;
        if hex.len() != 4 {
            return Err(CheatDecodeError::InvalidLength {
                expected: sys.expected_u16(),
                actual: hex.len(),
            });
        }
        u16::from_str_radix(hex, 16).map_err(|_| {
            CheatDecodeError::InvalidSyntax(format!("invalid {} hex '{tok}'", sys.label()))
        })
    }

    fn parse_lines(
        code: &str,
        sys: GameShark12HexSystem,
    ) -> Result<Vec<(u32, u16)>, CheatDecodeError> {
        let mut lines = Vec::new();
        for segment in code.split(['\n', ';']) {
            let no_comment = segment
                .split("//")
                .next()
                .unwrap_or("")
                .split('#')
                .next()
                .unwrap_or("")
                .trim();
            if no_comment.is_empty() {
                continue;
            }
            let tokens: Vec<&str> = no_comment.split_whitespace().collect();
            let mut i = 0usize;
            while i < tokens.len() {
                let tok = tokens[i];
                if let Some((lhs, rhs)) = tok.split_once('-') {
                    if rhs.contains('-') {
                        return Err(CheatDecodeError::InvalidSyntax(format!(
                            "unexpected multiple '-' in {} code '{tok}'",
                            sys.label()
                        )));
                    }
                    let w0 = Self::parse_word_u32(lhs, sys)?;
                    let w1 = Self::parse_word_u16(rhs, sys)?;
                    lines.push((w0, w1));
                    i += 1;
                    continue;
                }

                let hex = Self::strip_hex_prefix(tok);
                Self::validate_hex(hex)?;
                if hex.len() == 12 {
                    let w0 = u32::from_str_radix(&hex[0..8], 16).map_err(|_| {
                        CheatDecodeError::InvalidSyntax(format!(
                            "invalid {} hex '{tok}'",
                            sys.label()
                        ))
                    })?;
                    let w1 = u16::from_str_radix(&hex[8..12], 16).map_err(|_| {
                        CheatDecodeError::InvalidSyntax(format!(
                            "invalid {} hex '{tok}'",
                            sys.label()
                        ))
                    })?;
                    lines.push((w0, w1));
                    i += 1;
                } else if hex.len() == 8 {
                    let Some(&tok1) = tokens.get(i + 1) else {
                        return Err(CheatDecodeError::InvalidLength {
                            expected: sys.expected_u16(),
                            actual: 0,
                        });
                    };
                    let w0 = u32::from_str_radix(hex, 16).map_err(|_| {
                        CheatDecodeError::InvalidSyntax(format!(
                            "invalid {} hex '{tok}'",
                            sys.label()
                        ))
                    })?;
                    let w1 = Self::parse_word_u16(tok1, sys)?;
                    lines.push((w0, w1));
                    i += 2;
                } else {
                    return Err(CheatDecodeError::InvalidLength {
                        expected: sys.expected_line(),
                        actual: hex.len(),
                    });
                }
            }
        }

        if lines.is_empty() {
            return Err(CheatDecodeError::EmptyCode);
        }
        Ok(lines)
    }

    /// Parses a single-line or multi-line PS1 GameShark / Action Replay script into an
    /// executable [`PsxGameSharkProgram`].
    pub fn parse_program(code: &str) -> Result<PsxGameSharkProgram, CheatDecodeError> {
        let lines = Self::parse_lines(code, GameShark12HexSystem::Ps1)?;
        let mut ops: Vec<PsxGameSharkOp> = Vec::with_capacity(lines.len());
        let mut pending_conds: Vec<usize> = Vec::new();

        let mut idx = 0usize;
        while idx < lines.len() {
            let (w0, w1) = lines[idx];
            idx += 1;

            let op = (w0 >> 24) & 0xFF;
            let addr = w0 & PSX_MAIN_RAM_MASK;

            match op {
                0x30 => {
                    let action_idx = ops.len();
                    ops.push(PsxGameSharkOp::Write {
                        addr,
                        value: u32::from(w1 & 0xFF),
                        width: CheatWidth::U8,
                    });
                    for c_idx in pending_conds.drain(..) {
                        if let PsxGameSharkOp::Conditional { skip_to_op, .. } = &mut ops[c_idx] {
                            *skip_to_op = action_idx + 1;
                        }
                    }
                }
                0x80 => {
                    let action_idx = ops.len();
                    ops.push(PsxGameSharkOp::Write {
                        addr,
                        value: u32::from(w1),
                        width: CheatWidth::U16,
                    });
                    for c_idx in pending_conds.drain(..) {
                        if let PsxGameSharkOp::Conditional { skip_to_op, .. } = &mut ops[c_idx] {
                            *skip_to_op = action_idx + 1;
                        }
                    }
                }
                0x10 | 0x11 => {
                    let action_idx = ops.len();
                    ops.push(PsxGameSharkOp::AddSub {
                        addr,
                        delta: u32::from(w1),
                        width: CheatWidth::U16,
                        subtract: op == 0x11,
                    });
                    for c_idx in pending_conds.drain(..) {
                        if let PsxGameSharkOp::Conditional { skip_to_op, .. } = &mut ops[c_idx] {
                            *skip_to_op = action_idx + 1;
                        }
                    }
                }
                0x20 | 0x21 => {
                    let action_idx = ops.len();
                    ops.push(PsxGameSharkOp::AddSub {
                        addr,
                        delta: u32::from(w1 & 0xFF),
                        width: CheatWidth::U8,
                        subtract: op == 0x21,
                    });
                    for c_idx in pending_conds.drain(..) {
                        if let PsxGameSharkOp::Conditional { skip_to_op, .. } = &mut ops[c_idx] {
                            *skip_to_op = action_idx + 1;
                        }
                    }
                }
                0xD0..=0xD3 => {
                    let cmp = PsxGameSharkCmp::from_low_nibble(op & 0x0F).unwrap();
                    let cond_idx = ops.len();
                    ops.push(PsxGameSharkOp::Conditional {
                        addr,
                        width: CheatWidth::U16,
                        cmp,
                        expected: u32::from(w1),
                        skip_to_op: 0,
                    });
                    pending_conds.push(cond_idx);
                }
                0xE0..=0xE3 => {
                    let cmp = PsxGameSharkCmp::from_low_nibble(op & 0x0F).unwrap();
                    let cond_idx = ops.len();
                    ops.push(PsxGameSharkOp::Conditional {
                        addr,
                        width: CheatWidth::U8,
                        cmp,
                        expected: u32::from(w1 & 0xFF),
                        skip_to_op: 0,
                    });
                    pending_conds.push(cond_idx);
                }
                0x50 => {
                    if ((w0 >> 16) & 0xFF) != 0 {
                        return Err(CheatDecodeError::InvalidSyntax(format!(
                            "PS1 GameShark 0x50 slide code '{w0:08X} {w1:04X}' requires header 5000NNSS"
                        )));
                    }
                    let count = ((w0 >> 8) & 0xFF) as u8;
                    if count == 0 {
                        return Err(CheatDecodeError::InvalidSyntax(String::from(
                            "PS1 GameShark 0x50 slide repeat count NN must be in 1..=255",
                        )));
                    }
                    let addr_step = w0 & 0xFF;
                    if idx >= lines.len() {
                        return Err(CheatDecodeError::InvalidSyntax(String::from(
                            "truncated PS1 GameShark 0x50 slide code (missing 80/30 base line)",
                        )));
                    }
                    let (b0, b1) = lines[idx];
                    idx += 1;
                    let base_op = (b0 >> 24) & 0xFF;
                    let base_addr = b0 & PSX_MAIN_RAM_MASK;
                    let (width, value, value_step) = match base_op {
                        0x80 => (CheatWidth::U16, u32::from(b1), u32::from(w1)),
                        0x30 => (CheatWidth::U8, u32::from(b1 & 0xFF), u32::from(w1 & 0xFF)),
                        other => {
                            return Err(CheatDecodeError::InvalidSyntax(format!(
                                "PS1 GameShark 0x50 slide base opcode must be 0x80 or 0x30 (got 0x{other:02X})"
                            )));
                        }
                    };
                    let action_idx = ops.len();
                    ops.push(PsxGameSharkOp::SlideWrite {
                        addr: base_addr,
                        count,
                        addr_step,
                        value,
                        value_step,
                        width,
                    });
                    for c_idx in pending_conds.drain(..) {
                        if let PsxGameSharkOp::Conditional { skip_to_op, .. } = &mut ops[c_idx] {
                            *skip_to_op = action_idx + 1;
                        }
                    }
                }
                other => {
                    return Err(CheatDecodeError::UnsupportedFormat(format!(
                        "unsupported PS1 GameShark opcode 0x{other:02X} in '{w0:08X} {w1:04X}'"
                    )));
                }
            }
        }

        if !pending_conds.is_empty() {
            return Err(CheatDecodeError::InvalidSyntax(String::from(
                "PS1 GameShark conditional code (D0..D3 / E0..E3) has no following code to guard",
            )));
        }

        Ok(PsxGameSharkProgram { ops })
    }

    /// Parses a PS1 GameShark script into static [`CheatKind::RamWrite`] entries when lossless.
    ///
    /// For dynamic scripts (`10`/`11`/`20`/`21` inc/dec or general/chained `D0..D3`/`E0..E3`
    /// conditionals), use [`Self::parse_program`] or [`CheatEngine::parse_and_add`].
    pub fn decode_script(code: &str) -> Result<Vec<CheatKind>, CheatDecodeError> {
        let program = Self::parse_program(code)?;
        program.to_static_ram_writes().ok_or_else(|| {
            CheatDecodeError::UnsupportedFormat(String::from(
                "PS1 GameShark script requires dynamic evaluation; use PsxGameSharkDecoder::parse_program or CheatEngine::parse_and_add",
            ))
        })
    }
}

impl CheatCodeDecoder for PsxGameSharkDecoder {
    fn format_name(&self) -> &'static str {
        "PS1 GameShark/AR"
    }

    fn decode(&self, code: &str) -> Result<CheatKind, CheatDecodeError> {
        let writes = Self::decode_script(code)?;
        match writes.as_slice() {
            [single] => Ok(*single),
            [] => Err(CheatDecodeError::InvalidSyntax(String::from(
                "PS1 GameShark script produced no RAM write operations",
            ))),
            many => Err(CheatDecodeError::InvalidSyntax(format!(
                "PS1 GameShark script produced {} writes; use PsxGameSharkDecoder::decode_script",
                many.len()
            ))),
        }
    }
}

/// Comparison predicate used by N64 GameShark `D0`/`D1`/`D2`/`D3` conditionals.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum N64GameSharkCondOp {
    Equal,
    NotEqual,
}

/// One compiled Nintendo 64 GameShark / Pro Action Replay operation.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum N64GameSharkOp {
    /// Constant 8-bit (`80`/`A0`) or 16-bit big-endian (`81`/`A1`) RDRAM write.
    Write {
        addr: u32,
        value: u32,
        width: CheatWidth,
        uncached: bool,
    },
    /// Serial repeater (`5000NNSS VVVV` + `80`/`81`/`A0`/`A1` base write).
    SlideWrite {
        addr: u32,
        count: u8,
        addr_step: u32,
        value: u32,
        value_step: u32,
        width: CheatWidth,
        uncached: bool,
    },
    /// Conditional guard (`D0`/`D1` ==, `D2`/`D3` !=) skipping to `skip_to_op` if false.
    Conditional {
        addr: u32,
        width: CheatWidth,
        op: N64GameSharkCondOp,
        expected: u32,
        skip_to_op: usize,
    },
}

/// Compiled Nintendo 64 GameShark / Pro Action Replay script evaluated once per frame with
/// zero heap allocations, matching `apps/web/src/abi/cheats.ts::N64GameSharkDecoder` 100%.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct N64GameSharkProgram {
    ops: Vec<N64GameSharkOp>,
}

impl N64GameSharkProgram {
    /// Inspect compiled N64 GameShark operations.
    #[inline]
    pub fn ops(&self) -> &[N64GameSharkOp] {
        &self.ops
    }

    /// Builds a single-entry Big-Endian N64 program from a multi-byte Raw RAM cheat
    /// (`ADDR:2:VAL[=CMP]` / `ADDR:4:VAL[=CMP]`) so `CheatEngine::apply_frame_to_inspector`
    /// evaluates and writes it strictly in Big-Endian byte order.
    pub fn from_raw_ram_write(
        addr: u32,
        value: u32,
        width: CheatWidth,
        compare: Option<u32>,
    ) -> Self {
        let masked_addr = addr & N64_RDRAM_MASK;
        let mut ops = Vec::with_capacity(if compare.is_some() { 2 } else { 1 });
        if let Some(expected) = compare {
            ops.push(N64GameSharkOp::Conditional {
                addr: masked_addr,
                width,
                op: N64GameSharkCondOp::Equal,
                expected,
                skip_to_op: 2,
            });
        }
        ops.push(N64GameSharkOp::Write {
            addr: masked_addr,
            value,
            width,
            uncached: false,
        });
        Self { ops }
    }

    /// Lowers this program into static [`CheatKind::RamWrite`] entries when lossless:
    /// constant writes (`80`/`81`/`A0`/`A1`), unguarded repeaters (`50` + base write), and
    /// single same-address equality conditionals (`D0` + `80`/`A0`, `D1` + `81`/`A1`).
    pub fn to_static_ram_writes(&self) -> Option<Vec<CheatKind>> {
        let mut out = Vec::new();
        let mut i = 0usize;
        while i < self.ops.len() {
            match &self.ops[i] {
                N64GameSharkOp::Write {
                    addr, value, width, ..
                } => {
                    out.push(CheatKind::RamWrite {
                        region_id: 0,
                        addr: *addr,
                        value: *value,
                        width: *width,
                        compare: None,
                    });
                    i += 1;
                }
                N64GameSharkOp::SlideWrite {
                    addr,
                    count,
                    addr_step,
                    value,
                    value_step,
                    width,
                    ..
                } => {
                    let mask = match width {
                        CheatWidth::U8 => 0xFF,
                        CheatWidth::U16 => 0xFFFF,
                        CheatWidth::U32 => u32::MAX,
                    };
                    for step in 0..u32::from(*count) {
                        out.push(CheatKind::RamWrite {
                            region_id: 0,
                            addr: addr.wrapping_add(step.wrapping_mul(*addr_step)) & N64_RDRAM_MASK,
                            value: value.wrapping_add(step.wrapping_mul(*value_step)) & mask,
                            width: *width,
                            compare: None,
                        });
                    }
                    i += 1;
                }
                N64GameSharkOp::Conditional {
                    addr,
                    width,
                    op: N64GameSharkCondOp::Equal,
                    expected,
                    skip_to_op,
                } if *skip_to_op == i + 2 => {
                    if let Some(N64GameSharkOp::Write {
                        addr: w_addr,
                        value: w_val,
                        width: w_width,
                        ..
                    }) = self.ops.get(i + 1)
                    {
                        if w_addr == addr && w_width == width {
                            out.push(CheatKind::RamWrite {
                                region_id: 0,
                                addr: *w_addr,
                                value: *w_val,
                                width: *w_width,
                                compare: Some(*expected),
                            });
                            i += 2;
                            continue;
                        }
                    }
                    return None;
                }
                _ => return None,
            }
        }
        Some(out)
    }

    /// Returns `true` when every operation is an unconditional 8-bit write (endian-neutral).
    fn is_pure_unconditional_u8(&self) -> bool {
        !self.ops.is_empty()
            && self.ops.iter().all(|op| {
                matches!(
                    op,
                    N64GameSharkOp::Write {
                        width: CheatWidth::U8,
                        ..
                    }
                )
            })
    }

    /// Executes this compiled N64 GameShark program once per frame via `(read, write)` callbacks.
    ///
    /// Callers supplying `read`/`write` against N64 RDRAM must interpret `CheatWidth::U16` in
    /// **Big-Endian** byte order (matching N64 MIPS III RDRAM layout).
    pub fn apply<T: ?Sized, R, W>(&self, target: &mut T, mut read: R, mut write: W) -> usize
    where
        R: FnMut(&T, u8, u32, CheatWidth) -> Option<u32>,
        W: FnMut(&mut T, u8, u32, u32, CheatWidth),
    {
        let mut applied = 0usize;
        let mut idx = 0usize;
        while idx < self.ops.len() {
            match &self.ops[idx] {
                N64GameSharkOp::Write {
                    addr, value, width, ..
                } => {
                    write(target, 0, *addr, *value, *width);
                    applied += 1;
                    idx += 1;
                }
                N64GameSharkOp::SlideWrite {
                    addr,
                    count,
                    addr_step,
                    value,
                    value_step,
                    width,
                    ..
                } => {
                    let mask = match width {
                        CheatWidth::U8 => 0xFF,
                        CheatWidth::U16 => 0xFFFF,
                        CheatWidth::U32 => u32::MAX,
                    };
                    for step in 0..u32::from(*count) {
                        let a = addr.wrapping_add(step.wrapping_mul(*addr_step)) & N64_RDRAM_MASK;
                        let v = value.wrapping_add(step.wrapping_mul(*value_step)) & mask;
                        write(target, 0, a, v, *width);
                        applied += 1;
                    }
                    idx += 1;
                }
                N64GameSharkOp::Conditional {
                    addr,
                    width,
                    op,
                    expected,
                    skip_to_op,
                } => {
                    let mask = match width {
                        CheatWidth::U8 => 0xFF,
                        CheatWidth::U16 => 0xFFFF,
                        CheatWidth::U32 => u32::MAX,
                    };
                    let passed = read(target, 0, *addr, *width).is_some_and(|actual| match op {
                        N64GameSharkCondOp::Equal => (actual & mask) == *expected,
                        N64GameSharkCondOp::NotEqual => (actual & mask) != *expected,
                    });
                    if passed {
                        idx += 1;
                    } else {
                        idx = (*skip_to_op).max(idx + 1);
                    }
                }
            }
        }
        applied
    }

    /// Executes this compiled N64 GameShark program directly against Big-Endian N64 RDRAM bytes,
    /// matching `apps/web/src/abi/cheats.ts::N64GameSharkDecoder.applyToRam`.
    pub fn apply_to_ram(&self, ram: &mut [u8]) -> usize {
        let len = ram.len();
        if len == 0 {
            return 0;
        }
        self.apply(
            ram,
            |buf, _, addr, width| match width {
                CheatWidth::U8 => Some(u32::from(buf[(addr as usize) % len])),
                CheatWidth::U16 => {
                    let hi = buf[(addr as usize) % len];
                    let lo = buf[(addr.wrapping_add(1) as usize) % len];
                    Some(u32::from(u16::from_be_bytes([hi, lo])))
                }
                CheatWidth::U32 => {
                    let b0 = buf[(addr as usize) % len];
                    let b1 = buf[(addr.wrapping_add(1) as usize) % len];
                    let b2 = buf[(addr.wrapping_add(2) as usize) % len];
                    let b3 = buf[(addr.wrapping_add(3) as usize) % len];
                    Some(u32::from_be_bytes([b0, b1, b2, b3]))
                }
            },
            |buf, _, addr, val, width| match width {
                CheatWidth::U8 => {
                    buf[(addr as usize) % len] = val as u8;
                }
                CheatWidth::U16 => {
                    let b = (val as u16).to_be_bytes();
                    buf[(addr as usize) % len] = b[0];
                    buf[(addr.wrapping_add(1) as usize) % len] = b[1];
                }
                CheatWidth::U32 => {
                    let b = val.to_be_bytes();
                    buf[(addr as usize) % len] = b[0];
                    buf[(addr.wrapping_add(1) as usize) % len] = b[1];
                    buf[(addr.wrapping_add(2) as usize) % len] = b[2];
                    buf[(addr.wrapping_add(3) as usize) % len] = b[3];
                }
            },
        )
    }

    fn primary_addr(&self) -> u32 {
        match self.ops.first() {
            Some(
                N64GameSharkOp::Write { addr, .. }
                | N64GameSharkOp::SlideWrite { addr, .. }
                | N64GameSharkOp::Conditional { addr, .. },
            ) => *addr,
            None => 0,
        }
    }
}

/// Clean-room Nintendo 64 GameShark / Pro Action Replay cheat decoder matching
/// `apps/web/src/abi/cheats.ts::N64GameSharkDecoder`:
/// - `80AAAAAA 00VV`: 8-bit continuous RDRAM write (KSEG0 cached)
/// - `81AAAAAA VVVV`: 16-bit big-endian continuous RDRAM write (KSEG0 cached, aligned `addr & !1`)
/// - `A0AAAAAA 00VV`: 8-bit uncached RDRAM write (KSEG1)
/// - `A1AAAAAA VVVV`: 16-bit big-endian uncached RDRAM write (KSEG1, aligned `addr & !1`)
/// - `D0AAAAAA 00VV`: 8-bit equal conditional (`RAM[addr] == VV`)
/// - `D1AAAAAA VVVV`: 16-bit big-endian equal conditional (`RAM16_BE[addr & !1] == VVVV`)
/// - `D2AAAAAA 00VV`: 8-bit not-equal conditional (`RAM[addr] != VV`)
/// - `D3AAAAAA VVVV`: 16-bit big-endian not-equal conditional (`RAM16_BE[addr & !1] != VVVV`)
/// - `5000NNSS VVVV` + `80`/`81`/`A0`/`A1` base write: serial repeater (`NN` in `1..=255`)
#[derive(Copy, Clone, Debug, Default)]
pub struct N64GameSharkDecoder;

impl N64GameSharkDecoder {
    /// Parses a single-line or multi-line N64 GameShark / PAR script into an executable
    /// [`N64GameSharkProgram`].
    pub fn parse_program(code: &str) -> Result<N64GameSharkProgram, CheatDecodeError> {
        let lines = PsxGameSharkDecoder::parse_lines(code, GameShark12HexSystem::N64)?;
        let mut ops: Vec<N64GameSharkOp> = Vec::with_capacity(lines.len());
        let mut pending_conds: Vec<usize> = Vec::new();

        let mut idx = 0usize;
        while idx < lines.len() {
            let (w0, w1) = lines[idx];
            idx += 1;

            let tt = (w0 >> 24) & 0xFF;
            let addr = w0 & N64_RDRAM_MASK;

            match tt {
                0x80 | 0xA0 => {
                    let action_idx = ops.len();
                    ops.push(N64GameSharkOp::Write {
                        addr,
                        value: u32::from(w1 & 0xFF),
                        width: CheatWidth::U8,
                        uncached: tt == 0xA0,
                    });
                    for c_idx in pending_conds.drain(..) {
                        if let N64GameSharkOp::Conditional { skip_to_op, .. } = &mut ops[c_idx] {
                            *skip_to_op = action_idx + 1;
                        }
                    }
                }
                0x81 | 0xA1 => {
                    let action_idx = ops.len();
                    ops.push(N64GameSharkOp::Write {
                        addr: addr & !1,
                        value: u32::from(w1),
                        width: CheatWidth::U16,
                        uncached: tt == 0xA1,
                    });
                    for c_idx in pending_conds.drain(..) {
                        if let N64GameSharkOp::Conditional { skip_to_op, .. } = &mut ops[c_idx] {
                            *skip_to_op = action_idx + 1;
                        }
                    }
                }
                0xD0 => {
                    let cond_idx = ops.len();
                    ops.push(N64GameSharkOp::Conditional {
                        addr,
                        width: CheatWidth::U8,
                        op: N64GameSharkCondOp::Equal,
                        expected: u32::from(w1 & 0xFF),
                        skip_to_op: 0,
                    });
                    pending_conds.push(cond_idx);
                }
                0xD1 => {
                    let cond_idx = ops.len();
                    ops.push(N64GameSharkOp::Conditional {
                        addr: addr & !1,
                        width: CheatWidth::U16,
                        op: N64GameSharkCondOp::Equal,
                        expected: u32::from(w1),
                        skip_to_op: 0,
                    });
                    pending_conds.push(cond_idx);
                }
                0xD2 => {
                    let cond_idx = ops.len();
                    ops.push(N64GameSharkOp::Conditional {
                        addr,
                        width: CheatWidth::U8,
                        op: N64GameSharkCondOp::NotEqual,
                        expected: u32::from(w1 & 0xFF),
                        skip_to_op: 0,
                    });
                    pending_conds.push(cond_idx);
                }
                0xD3 => {
                    let cond_idx = ops.len();
                    ops.push(N64GameSharkOp::Conditional {
                        addr: addr & !1,
                        width: CheatWidth::U16,
                        op: N64GameSharkCondOp::NotEqual,
                        expected: u32::from(w1),
                        skip_to_op: 0,
                    });
                    pending_conds.push(cond_idx);
                }
                0x50 => {
                    if ((w0 >> 16) & 0xFF) != 0 {
                        return Err(CheatDecodeError::InvalidSyntax(format!(
                            "N64 GameShark 0x50 repeater '{w0:08X} {w1:04X}' requires header 5000NNSS"
                        )));
                    }
                    let count = ((w0 >> 8) & 0xFF) as u8;
                    if count == 0 {
                        return Err(CheatDecodeError::InvalidSyntax(String::from(
                            "N64 GameShark 0x50 repeater count NN must be in 1..=255",
                        )));
                    }
                    let addr_step = w0 & 0xFF;
                    if idx >= lines.len() {
                        return Err(CheatDecodeError::InvalidSyntax(String::from(
                            "truncated N64 GameShark 0x50 repeater (missing 80/81/A0/A1 base line)",
                        )));
                    }
                    let (b0, b1) = lines[idx];
                    idx += 1;
                    let base_op = (b0 >> 24) & 0xFF;
                    let base_addr = b0 & N64_RDRAM_MASK;
                    let (width, aligned_addr, value, value_step, uncached) = match base_op {
                        0x80 => (
                            CheatWidth::U8,
                            base_addr,
                            u32::from(b1 & 0xFF),
                            u32::from(w1 & 0xFF),
                            false,
                        ),
                        0xA0 => (
                            CheatWidth::U8,
                            base_addr,
                            u32::from(b1 & 0xFF),
                            u32::from(w1 & 0xFF),
                            true,
                        ),
                        0x81 => (
                            CheatWidth::U16,
                            base_addr & !1,
                            u32::from(b1),
                            u32::from(w1),
                            false,
                        ),
                        0xA1 => (
                            CheatWidth::U16,
                            base_addr & !1,
                            u32::from(b1),
                            u32::from(w1),
                            true,
                        ),
                        other => {
                            return Err(CheatDecodeError::InvalidSyntax(format!(
                                "N64 GameShark 0x50 repeater base opcode must be 80, 81, A0, or A1 (got 0x{other:02X})"
                            )));
                        }
                    };
                    let action_idx = ops.len();
                    ops.push(N64GameSharkOp::SlideWrite {
                        addr: aligned_addr,
                        count,
                        addr_step,
                        value,
                        value_step,
                        width,
                        uncached,
                    });
                    for c_idx in pending_conds.drain(..) {
                        if let N64GameSharkOp::Conditional { skip_to_op, .. } = &mut ops[c_idx] {
                            *skip_to_op = action_idx + 1;
                        }
                    }
                }
                other => {
                    return Err(CheatDecodeError::UnsupportedFormat(format!(
                        "unsupported N64 GameShark opcode 0x{other:02X} in '{w0:08X} {w1:04X}'"
                    )));
                }
            }
        }

        if !pending_conds.is_empty() {
            return Err(CheatDecodeError::InvalidSyntax(String::from(
                "N64 GameShark conditional code (D0..D3) has no following write operation",
            )));
        }
        if ops.is_empty() {
            return Err(CheatDecodeError::InvalidSyntax(String::from(
                "N64 GameShark script produced no write operations",
            )));
        }

        Ok(N64GameSharkProgram { ops })
    }

    /// Parses an N64 GameShark script into static [`CheatKind::RamWrite`] entries when lossless.
    pub fn decode_script(code: &str) -> Result<Vec<CheatKind>, CheatDecodeError> {
        let program = Self::parse_program(code)?;
        program.to_static_ram_writes().ok_or_else(|| {
            CheatDecodeError::UnsupportedFormat(String::from(
                "N64 GameShark script requires dynamic evaluation; use N64GameSharkDecoder::parse_program or CheatEngine::parse_and_add",
            ))
        })
    }
}

impl CheatCodeDecoder for N64GameSharkDecoder {
    fn format_name(&self) -> &'static str {
        "N64 GameShark/PAR"
    }

    fn decode(&self, code: &str) -> Result<CheatKind, CheatDecodeError> {
        let writes = Self::decode_script(code)?;
        match writes.as_slice() {
            [single] => Ok(*single),
            [] => Err(CheatDecodeError::InvalidSyntax(String::from(
                "N64 GameShark script produced no RAM write operations",
            ))),
            many => Err(CheatDecodeError::InvalidSyntax(format!(
                "N64 GameShark script produced {} writes; use N64GameSharkDecoder::decode_script",
                many.len()
            ))),
        }
    }
}

/// Comparison predicate used by Dreamcast CodeBreaker / Action Replay conditionals
/// (`05`/`06`/`0C`/`0D`/`0E`).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum DcCodeBreakerCondOp {
    Equal,
    NotEqual,
    LessThan,
    GreaterThan,
}

/// One compiled Sega Dreamcast CodeBreaker / Action Replay operation targeting SH-4 16 MiB
/// little-endian Main RAM (`0x0C00_0000` / `0x8C00_0000` -> `0x00FF_FFFF` offset).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum DcCodeBreakerOp {
    /// Constant 8-bit (`00`), 16-bit LE (`01`), or 32-bit LE (`02`) Main RAM write.
    Write {
        addr: u32,
        value: u32,
        width: CheatWidth,
    },
    /// Wrapping 8-bit (`030000VV`) or 16-bit LE (`0302VVVV`) Main RAM increment.
    Inc {
        addr: u32,
        delta: u32,
        width: CheatWidth,
    },
    /// Wrapping 8-bit (`030100VV`) or 16-bit LE (`0303VVVV`) Main RAM decrement.
    Dec {
        addr: u32,
        delta: u32,
        width: CheatWidth,
    },
    /// 32-bit LE serial slide/repeater (`04AAAAAA VVVVVVVV` + `CCCCSSSS DDDDDDDD`).
    SlideWrite {
        addr: u32,
        count: u32,
        addr_step_bytes: u32,
        value: u32,
        value_step: u32,
    },
    /// Conditional guard (`05`/`0C` 32-bit ==, `06` 32-bit !=, `0D` 16-bit eq/ne/lt/gt,
    /// `0E` 16-bit !=) skipping to `skip_to_op` if false.
    Conditional {
        addr: u32,
        width: CheatWidth,
        op: DcCodeBreakerCondOp,
        expected: u32,
        skip_to_op: usize,
    },
}

/// Compiled Sega Dreamcast CodeBreaker / Action Replay program evaluated once per frame with
/// zero heap allocations, 100% aligned with `apps/web/src/abi/cheats.ts::DcCodeBreakerDecoder`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct DcCodeBreakerProgram {
    ops: Vec<DcCodeBreakerOp>,
}

impl DcCodeBreakerProgram {
    /// Inspect compiled Dreamcast CodeBreaker operations.
    #[inline]
    pub fn ops(&self) -> &[DcCodeBreakerOp] {
        &self.ops
    }

    /// Lowers this program into static little-endian [`CheatKind::RamWrite`] entries when
    /// lossless (`00`/`01`/`02` writes, unguarded `04` slides, and single same-address
    /// equality conditionals).
    pub fn to_static_ram_writes(&self) -> Option<Vec<CheatKind>> {
        let mut out = Vec::new();
        let mut i = 0usize;
        while i < self.ops.len() {
            match &self.ops[i] {
                DcCodeBreakerOp::Write { addr, value, width } => {
                    out.push(CheatKind::RamWrite {
                        region_id: 0,
                        addr: *addr,
                        value: *value,
                        width: *width,
                        compare: None,
                    });
                    i += 1;
                }
                DcCodeBreakerOp::SlideWrite {
                    addr,
                    count,
                    addr_step_bytes,
                    value,
                    value_step,
                } => {
                    for step in 0..*count {
                        out.push(CheatKind::RamWrite {
                            region_id: 0,
                            addr: addr.wrapping_add(step.wrapping_mul(*addr_step_bytes))
                                & DC_MAIN_RAM_MASK,
                            value: value.wrapping_add(step.wrapping_mul(*value_step)),
                            width: CheatWidth::U32,
                            compare: None,
                        });
                    }
                    i += 1;
                }
                DcCodeBreakerOp::Conditional {
                    addr,
                    width,
                    op: DcCodeBreakerCondOp::Equal,
                    expected,
                    skip_to_op,
                } if *skip_to_op == i + 2 => {
                    if let Some(DcCodeBreakerOp::Write {
                        addr: w_addr,
                        value: w_val,
                        width: w_width,
                    }) = self.ops.get(i + 1)
                    {
                        if w_addr == addr && w_width == width {
                            out.push(CheatKind::RamWrite {
                                region_id: 0,
                                addr: *w_addr,
                                value: *w_val,
                                width: *w_width,
                                compare: Some(*expected),
                            });
                            i += 2;
                            continue;
                        }
                    }
                    return None;
                }
                _ => return None,
            }
        }
        Some(out)
    }

    /// Executes this compiled Dreamcast CodeBreaker program once per frame via little-endian
    /// `(read, write)` callbacks targeting Region 0 (`16 MiB` SH-4 Main RAM).
    pub fn apply<T: ?Sized, R, W>(&self, target: &mut T, mut read: R, mut write: W) -> usize
    where
        R: FnMut(&T, u8, u32, CheatWidth) -> Option<u32>,
        W: FnMut(&mut T, u8, u32, u32, CheatWidth),
    {
        let mut applied = 0usize;
        let mut idx = 0usize;
        while idx < self.ops.len() {
            match &self.ops[idx] {
                DcCodeBreakerOp::Write { addr, value, width } => {
                    write(target, 0, *addr, *value, *width);
                    applied += 1;
                    idx += 1;
                }
                DcCodeBreakerOp::Inc { addr, delta, width } => {
                    let mask = match width {
                        CheatWidth::U8 => 0xFF,
                        CheatWidth::U16 => 0xFFFF,
                        CheatWidth::U32 => u32::MAX,
                    };
                    if let Some(cur) = read(target, 0, *addr, *width) {
                        write(target, 0, *addr, cur.wrapping_add(*delta) & mask, *width);
                        applied += 1;
                    }
                    idx += 1;
                }
                DcCodeBreakerOp::Dec { addr, delta, width } => {
                    let mask = match width {
                        CheatWidth::U8 => 0xFF,
                        CheatWidth::U16 => 0xFFFF,
                        CheatWidth::U32 => u32::MAX,
                    };
                    if let Some(cur) = read(target, 0, *addr, *width) {
                        write(target, 0, *addr, cur.wrapping_sub(*delta) & mask, *width);
                        applied += 1;
                    }
                    idx += 1;
                }
                DcCodeBreakerOp::SlideWrite {
                    addr,
                    count,
                    addr_step_bytes,
                    value,
                    value_step,
                } => {
                    for step in 0..*count {
                        let a = addr.wrapping_add(step.wrapping_mul(*addr_step_bytes))
                            & DC_MAIN_RAM_MASK;
                        let v = value.wrapping_add(step.wrapping_mul(*value_step));
                        write(target, 0, a, v, CheatWidth::U32);
                        applied += 1;
                    }
                    idx += 1;
                }
                DcCodeBreakerOp::Conditional {
                    addr,
                    width,
                    op,
                    expected,
                    skip_to_op,
                } => {
                    let mask = match width {
                        CheatWidth::U8 => 0xFF,
                        CheatWidth::U16 => 0xFFFF,
                        CheatWidth::U32 => u32::MAX,
                    };
                    let passed = read(target, 0, *addr, *width).is_some_and(|raw| {
                        let actual = raw & mask;
                        match op {
                            DcCodeBreakerCondOp::Equal => actual == *expected,
                            DcCodeBreakerCondOp::NotEqual => actual != *expected,
                            DcCodeBreakerCondOp::LessThan => actual < *expected,
                            DcCodeBreakerCondOp::GreaterThan => actual > *expected,
                        }
                    });
                    if passed {
                        idx += 1;
                    } else {
                        idx = (*skip_to_op).max(idx + 1);
                    }
                }
            }
        }
        applied
    }

    /// Executes this compiled Dreamcast CodeBreaker program directly against little-endian
    /// SH-4 Main RAM bytes, matching `apps/web/src/abi/cheats.ts::DcCodeBreakerDecoder.applyToRam`.
    pub fn apply_to_ram(&self, ram: &mut [u8]) -> usize {
        let len = ram.len();
        if len == 0 {
            return 0;
        }
        self.apply(
            ram,
            |buf, _, addr, width| match width {
                CheatWidth::U8 => Some(u32::from(buf[(addr as usize) % len])),
                CheatWidth::U16 => {
                    let b0 = buf[(addr as usize) % len];
                    let b1 = buf[(addr.wrapping_add(1) as usize) % len];
                    Some(u32::from(u16::from_le_bytes([b0, b1])))
                }
                CheatWidth::U32 => {
                    let b0 = buf[(addr as usize) % len];
                    let b1 = buf[(addr.wrapping_add(1) as usize) % len];
                    let b2 = buf[(addr.wrapping_add(2) as usize) % len];
                    let b3 = buf[(addr.wrapping_add(3) as usize) % len];
                    Some(u32::from_le_bytes([b0, b1, b2, b3]))
                }
            },
            |buf, _, addr, val, width| match width {
                CheatWidth::U8 => {
                    buf[(addr as usize) % len] = val as u8;
                }
                CheatWidth::U16 => {
                    let b = (val as u16).to_le_bytes();
                    buf[(addr as usize) % len] = b[0];
                    buf[(addr.wrapping_add(1) as usize) % len] = b[1];
                }
                CheatWidth::U32 => {
                    let b = val.to_le_bytes();
                    buf[(addr as usize) % len] = b[0];
                    buf[(addr.wrapping_add(1) as usize) % len] = b[1];
                    buf[(addr.wrapping_add(2) as usize) % len] = b[2];
                    buf[(addr.wrapping_add(3) as usize) % len] = b[3];
                }
            },
        )
    }

    fn primary_addr(&self) -> u32 {
        match self.ops.first() {
            Some(
                DcCodeBreakerOp::Write { addr, .. }
                | DcCodeBreakerOp::Inc { addr, .. }
                | DcCodeBreakerOp::Dec { addr, .. }
                | DcCodeBreakerOp::SlideWrite { addr, .. }
                | DcCodeBreakerOp::Conditional { addr, .. },
            ) => *addr,
            None => 0,
        }
    }
}

/// Clean-room Sega Dreamcast CodeBreaker / Action Replay decoder targeting SH-4 16 MiB
/// little-endian Main RAM (`0x0C00_0000` / `0x8C00_0000`, masked to `0x00FF_FFFF`):
/// - `00AAAAAA 000000VV`: 8-bit constant RAM write
/// - `01AAAAAA 0000VVVV`: 16-bit little-endian constant RAM write (`addr & !1`)
/// - `02AAAAAA VVVVVVVV`: 32-bit little-endian constant RAM write (`addr & !3`)
/// - `030000VV AAAAAAAA` / `030100VV AAAAAAAA`: 8-bit wrapping inc / dec
/// - `0302VVVV AAAAAAAA` / `0303VVVV AAAAAAAA`: 16-bit little-endian wrapping inc / dec
/// - `04AAAAAA VVVVVVVV` + `CCCCSSSS DDDDDDDD`: 32-bit LE serial slide/repeater (`CCCC` in `1..=256`, `SSSS * 4` byte stride)
/// - `05AAAAAA VVVVVVVV` / `0CAAAAAA VVVVVVVV`: 32-bit LE equal conditional (`RAM32_LE[addr & !3] == VVVVVVVV`)
/// - `06AAAAAA VVVVVVVV`: 32-bit LE not-equal conditional (`RAM32_LE[addr & !3] != VVVVVVVV`)
/// - `0DAAAAAA 000SVVVV`: 16-bit LE conditional (`S=0: eq`, `1: ne`, `2: lt`, `3: gt`)
/// - `0EAAAAAA 0000VVVV`: 16-bit LE not-equal conditional (`RAM16_LE[addr & !1] != VVVV`)
#[derive(Copy, Clone, Debug, Default)]
pub struct DcCodeBreakerDecoder;

impl DcCodeBreakerDecoder {
    fn parse_word_pairs(code: &str) -> Result<Vec<(u32, u32)>, CheatDecodeError> {
        let mut words: Vec<u32> = Vec::new();
        for raw_line in code.lines() {
            let line = raw_line
                .split("//")
                .next()
                .unwrap_or("")
                .split('#')
                .next()
                .unwrap_or("");
            for tok in line.split(|c: char| c.is_ascii_whitespace() || matches!(c, ';' | ',' | ':'))
            {
                let trimmed = tok.trim();
                if trimmed.is_empty() {
                    continue;
                }
                let clean = trimmed
                    .strip_prefix("0x")
                    .or_else(|| trimmed.strip_prefix("0X"))
                    .unwrap_or(trimmed);
                if !clean.chars().all(|c| c.is_ascii_hexdigit()) {
                    return Err(CheatDecodeError::InvalidSyntax(format!(
                        "invalid hex token '{trimmed}' in Dreamcast CodeBreaker code"
                    )));
                }
                if clean.len() == 16 {
                    let w0 = u32::from_str_radix(&clean[0..8], 16)
                        .map_err(|_| CheatDecodeError::InvalidSyntax(trimmed.to_string()))?;
                    let w1 = u32::from_str_radix(&clean[8..16], 16)
                        .map_err(|_| CheatDecodeError::InvalidSyntax(trimmed.to_string()))?;
                    words.push(w0);
                    words.push(w1);
                } else if clean.len() == 8 {
                    let w = u32::from_str_radix(clean, 16)
                        .map_err(|_| CheatDecodeError::InvalidSyntax(trimmed.to_string()))?;
                    words.push(w);
                } else {
                    return Err(CheatDecodeError::InvalidLength {
                        expected: "8-hex + 8-hex pairs (TTAAAAAA VVVVVVVV)",
                        actual: clean.len(),
                    });
                }
            }
        }
        if words.is_empty() {
            return Err(CheatDecodeError::EmptyCode);
        }
        if !words.len().is_multiple_of(2) {
            return Err(CheatDecodeError::InvalidSyntax(String::from(
                "incomplete Dreamcast CodeBreaker code (expected pairs of 8-hex words)",
            )));
        }
        let mut pairs = Vec::with_capacity(words.len() / 2);
        for chunk in words.chunks_exact(2) {
            pairs.push((chunk[0], chunk[1]));
        }
        Ok(pairs)
    }

    /// Parses a single-line or multi-line Dreamcast CodeBreaker script into an executable
    /// [`DcCodeBreakerProgram`].
    pub fn parse_program(code: &str) -> Result<DcCodeBreakerProgram, CheatDecodeError> {
        let pairs = Self::parse_word_pairs(code)?;
        let mut ops: Vec<DcCodeBreakerOp> = Vec::with_capacity(pairs.len());
        let mut pending_conds: Vec<usize> = Vec::new();

        let mut idx = 0usize;
        while idx < pairs.len() {
            let (w0, w1) = pairs[idx];
            idx += 1;

            let tt = (w0 >> 24) & 0xFF;
            let addr = w0 & DC_MAIN_RAM_MASK;

            match tt {
                0x00 => {
                    let action_idx = ops.len();
                    ops.push(DcCodeBreakerOp::Write {
                        addr,
                        value: w1 & 0xFF,
                        width: CheatWidth::U8,
                    });
                    for c_idx in pending_conds.drain(..) {
                        if let DcCodeBreakerOp::Conditional { skip_to_op, .. } = &mut ops[c_idx] {
                            *skip_to_op = action_idx + 1;
                        }
                    }
                }
                0x01 => {
                    let action_idx = ops.len();
                    ops.push(DcCodeBreakerOp::Write {
                        addr: addr & !1,
                        value: w1 & 0xFFFF,
                        width: CheatWidth::U16,
                    });
                    for c_idx in pending_conds.drain(..) {
                        if let DcCodeBreakerOp::Conditional { skip_to_op, .. } = &mut ops[c_idx] {
                            *skip_to_op = action_idx + 1;
                        }
                    }
                }
                0x02 => {
                    let action_idx = ops.len();
                    ops.push(DcCodeBreakerOp::Write {
                        addr: addr & !3,
                        value: w1,
                        width: CheatWidth::U32,
                    });
                    for c_idx in pending_conds.drain(..) {
                        if let DcCodeBreakerOp::Conditional { skip_to_op, .. } = &mut ops[c_idx] {
                            *skip_to_op = action_idx + 1;
                        }
                    }
                }
                0x03 => {
                    let sub_op = (w0 >> 16) & 0xFF;
                    let target_addr = w1 & DC_MAIN_RAM_MASK;
                    let op = match sub_op {
                        0x00 => DcCodeBreakerOp::Inc {
                            addr: target_addr,
                            delta: w0 & 0xFF,
                            width: CheatWidth::U8,
                        },
                        0x01 => DcCodeBreakerOp::Dec {
                            addr: target_addr,
                            delta: w0 & 0xFF,
                            width: CheatWidth::U8,
                        },
                        0x02 => DcCodeBreakerOp::Inc {
                            addr: target_addr & !1,
                            delta: w0 & 0xFFFF,
                            width: CheatWidth::U16,
                        },
                        0x03 => DcCodeBreakerOp::Dec {
                            addr: target_addr & !1,
                            delta: w0 & 0xFFFF,
                            width: CheatWidth::U16,
                        },
                        other => {
                            return Err(CheatDecodeError::UnsupportedFormat(format!(
                                "unsupported Dreamcast CodeBreaker 03 sub-opcode 0x{other:02X}"
                            )));
                        }
                    };
                    let action_idx = ops.len();
                    ops.push(op);
                    for c_idx in pending_conds.drain(..) {
                        if let DcCodeBreakerOp::Conditional { skip_to_op, .. } = &mut ops[c_idx] {
                            *skip_to_op = action_idx + 1;
                        }
                    }
                }
                0x04 => {
                    if idx >= pairs.len() {
                        return Err(CheatDecodeError::InvalidSyntax(String::from(
                            "incomplete Dreamcast CodeBreaker 04 slide (missing CCCCSSSS DDDDDDDD line)",
                        )));
                    }
                    let (param0, param1) = pairs[idx];
                    idx += 1;
                    let count = (param0 >> 16) & 0xFFFF;
                    if count == 0 || count > DC_MAX_SLIDE_COUNT {
                        return Err(CheatDecodeError::InvalidSyntax(format!(
                            "Dreamcast CodeBreaker 04 slide count {count} out of range 1..={DC_MAX_SLIDE_COUNT}"
                        )));
                    }
                    let addr_step_bytes = (param0 & 0xFFFF).wrapping_mul(4);
                    let action_idx = ops.len();
                    ops.push(DcCodeBreakerOp::SlideWrite {
                        addr: addr & !3,
                        count,
                        addr_step_bytes,
                        value: w1,
                        value_step: param1,
                    });
                    for c_idx in pending_conds.drain(..) {
                        if let DcCodeBreakerOp::Conditional { skip_to_op, .. } = &mut ops[c_idx] {
                            *skip_to_op = action_idx + 1;
                        }
                    }
                }
                0x05 | 0x0C => {
                    let cond_idx = ops.len();
                    ops.push(DcCodeBreakerOp::Conditional {
                        addr: addr & !3,
                        width: CheatWidth::U32,
                        op: DcCodeBreakerCondOp::Equal,
                        expected: w1,
                        skip_to_op: 0,
                    });
                    pending_conds.push(cond_idx);
                }
                0x06 => {
                    let cond_idx = ops.len();
                    ops.push(DcCodeBreakerOp::Conditional {
                        addr: addr & !3,
                        width: CheatWidth::U32,
                        op: DcCodeBreakerCondOp::NotEqual,
                        expected: w1,
                        skip_to_op: 0,
                    });
                    pending_conds.push(cond_idx);
                }
                0x0D => {
                    let cmp_mode = (w1 >> 16) & 0xFFFF;
                    let op = match cmp_mode {
                        0 => DcCodeBreakerCondOp::Equal,
                        1 => DcCodeBreakerCondOp::NotEqual,
                        2 => DcCodeBreakerCondOp::LessThan,
                        3 => DcCodeBreakerCondOp::GreaterThan,
                        other => {
                            return Err(CheatDecodeError::UnsupportedFormat(format!(
                                "unsupported Dreamcast CodeBreaker 0D condition mode 0x{other:04X}"
                            )));
                        }
                    };
                    let cond_idx = ops.len();
                    ops.push(DcCodeBreakerOp::Conditional {
                        addr: addr & !1,
                        width: CheatWidth::U16,
                        op,
                        expected: w1 & 0xFFFF,
                        skip_to_op: 0,
                    });
                    pending_conds.push(cond_idx);
                }
                0x0E => {
                    let cond_idx = ops.len();
                    ops.push(DcCodeBreakerOp::Conditional {
                        addr: addr & !1,
                        width: CheatWidth::U16,
                        op: DcCodeBreakerCondOp::NotEqual,
                        expected: w1 & 0xFFFF,
                        skip_to_op: 0,
                    });
                    pending_conds.push(cond_idx);
                }
                other => {
                    return Err(CheatDecodeError::UnsupportedFormat(format!(
                        "unsupported Dreamcast CodeBreaker opcode 0x{other:02X} in '{w0:08X} {w1:08X}'"
                    )));
                }
            }
        }

        if !pending_conds.is_empty() {
            return Err(CheatDecodeError::InvalidSyntax(String::from(
                "Dreamcast CodeBreaker conditional code has no following write operation",
            )));
        }
        if ops.is_empty() {
            return Err(CheatDecodeError::InvalidSyntax(String::from(
                "Dreamcast CodeBreaker script produced no write operations",
            )));
        }

        Ok(DcCodeBreakerProgram { ops })
    }

    /// Parses a Dreamcast CodeBreaker script into static [`CheatKind::RamWrite`] entries when
    /// lossless.
    pub fn decode_script(code: &str) -> Result<Vec<CheatKind>, CheatDecodeError> {
        let program = Self::parse_program(code)?;
        program.to_static_ram_writes().ok_or_else(|| {
            CheatDecodeError::UnsupportedFormat(String::from(
                "Dreamcast CodeBreaker script requires dynamic evaluation; use DcCodeBreakerDecoder::parse_program or CheatEngine::parse_and_add",
            ))
        })
    }
}

impl CheatCodeDecoder for DcCodeBreakerDecoder {
    fn format_name(&self) -> &'static str {
        "Dreamcast CodeBreaker/AR"
    }

    fn decode(&self, code: &str) -> Result<CheatKind, CheatDecodeError> {
        let writes = Self::decode_script(code)?;
        match writes.as_slice() {
            [single] => Ok(*single),
            [] => Err(CheatDecodeError::InvalidSyntax(String::from(
                "Dreamcast CodeBreaker script produced no RAM write operations",
            ))),
            many => Err(CheatDecodeError::InvalidSyntax(format!(
                "Dreamcast CodeBreaker script produced {} writes; use DcCodeBreakerDecoder::decode_script",
                many.len()
            ))),
        }
    }
}

/// Comparison predicate used by Sega Saturn Action Replay conditionals (`D0`..`D3`, `D6`, `E0`/`E1`).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum SaturnActionReplayCondOp {
    Equal,
    NotEqual,
    LessThan,
    GreaterThan,
}

impl SaturnActionReplayCondOp {
    #[inline]
    fn eval(self, actual: u32, expected: u32) -> bool {
        match self {
            Self::Equal => actual == expected,
            Self::NotEqual => actual != expected,
            Self::LessThan => actual < expected,
            Self::GreaterThan => actual > expected,
        }
    }
}

/// One compiled Sega Saturn Action Replay operation targeting Big-Endian SH-2 Work RAM High
/// (`region_id = 0`, `0x0600_0000..=0x060F_FFFF`) or Work RAM Low
/// (`region_id = 1`, `0x0020_0000..=0x002F_FFFF`).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum SaturnActionReplayOp {
    /// Constant 8-bit (`36`/`30`), 16-bit BE (`16`/`06`/`10`/`00`), or raw 32-bit BE RAM write.
    Write {
        region_id: u8,
        addr: u32,
        value: u32,
        width: CheatWidth,
    },
    /// Conditional guard (`D0`/`D6` ==, `D1` !=, `D2` <, `D3` > 16-bit BE; `E0` ==, `E1` != 8-bit)
    /// skipping to `skip_to_op` if false.
    Conditional {
        region_id: u8,
        addr: u32,
        width: CheatWidth,
        op: SaturnActionReplayCondOp,
        expected: u32,
        skip_to_op: usize,
    },
}

/// Compiled Sega Saturn Action Replay script evaluated once per frame with zero heap allocations
/// in Big-Endian SH-2 byte order, aligned with `apps/web/src/abi/cheats.ts::SaturnActionReplayDecoder`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct SaturnActionReplayProgram {
    ops: Vec<SaturnActionReplayOp>,
}

impl SaturnActionReplayProgram {
    /// Inspect compiled Saturn Action Replay operations.
    #[inline]
    pub fn ops(&self) -> &[SaturnActionReplayOp] {
        &self.ops
    }

    /// Builds a single-entry Big-Endian Saturn program from a raw RAM cheat so
    /// `CheatEngine::apply_frame_to_inspector` evaluates and writes strictly in Big-Endian order.
    pub fn from_raw_ram_write(
        region_id: u8,
        addr: u32,
        value: u32,
        width: CheatWidth,
        compare: Option<u32>,
    ) -> Self {
        let mut ops = Vec::with_capacity(if compare.is_some() { 2 } else { 1 });
        if let Some(expected) = compare {
            ops.push(SaturnActionReplayOp::Conditional {
                region_id,
                addr,
                width,
                op: SaturnActionReplayCondOp::Equal,
                expected,
                skip_to_op: 2,
            });
        }
        ops.push(SaturnActionReplayOp::Write {
            region_id,
            addr,
            value,
            width,
        });
        Self { ops }
    }

    /// Lowers this program into static [`CheatKind::RamWrite`] entries when lossless:
    /// constant writes and single same-region, same-address, same-width equality conditionals.
    pub fn to_static_ram_writes(&self) -> Option<Vec<CheatKind>> {
        let mut out = Vec::new();
        let mut i = 0usize;
        while i < self.ops.len() {
            match &self.ops[i] {
                SaturnActionReplayOp::Write {
                    region_id,
                    addr,
                    value,
                    width,
                } => {
                    out.push(CheatKind::RamWrite {
                        region_id: *region_id,
                        addr: *addr,
                        value: *value,
                        width: *width,
                        compare: None,
                    });
                    i += 1;
                }
                SaturnActionReplayOp::Conditional {
                    region_id,
                    addr,
                    width,
                    op: SaturnActionReplayCondOp::Equal,
                    expected,
                    skip_to_op,
                } if *skip_to_op == i + 2 => {
                    if let Some(SaturnActionReplayOp::Write {
                        region_id: w_reg,
                        addr: w_addr,
                        value: w_val,
                        width: w_width,
                    }) = self.ops.get(i + 1)
                    {
                        if w_reg == region_id && w_addr == addr && w_width == width {
                            out.push(CheatKind::RamWrite {
                                region_id: *w_reg,
                                addr: *w_addr,
                                value: *w_val,
                                width: *w_width,
                                compare: Some(*expected),
                            });
                            i += 2;
                            continue;
                        }
                    }
                    return None;
                }
                _ => return None,
            }
        }
        Some(out)
    }

    /// Returns `true` when every operation is an unconditional 8-bit write (endian-neutral).
    fn is_pure_unconditional_u8(&self) -> bool {
        !self.ops.is_empty()
            && self.ops.iter().all(|op| {
                matches!(
                    op,
                    SaturnActionReplayOp::Write {
                        width: CheatWidth::U8,
                        ..
                    }
                )
            })
    }

    /// Executes this compiled Saturn Action Replay program once per frame via Big-Endian
    /// `(read, write)` callbacks (`region_id = 0` for WRAM-H, `1` for WRAM-L).
    pub fn apply<T: ?Sized, R, W>(&self, target: &mut T, mut read: R, mut write: W) -> usize
    where
        R: FnMut(&T, u8, u32, CheatWidth) -> Option<u32>,
        W: FnMut(&mut T, u8, u32, u32, CheatWidth),
    {
        let mut applied = 0usize;
        let mut idx = 0usize;
        while idx < self.ops.len() {
            match &self.ops[idx] {
                SaturnActionReplayOp::Write {
                    region_id,
                    addr,
                    value,
                    width,
                } => {
                    write(target, *region_id, *addr, *value, *width);
                    applied += 1;
                    idx += 1;
                }
                SaturnActionReplayOp::Conditional {
                    region_id,
                    addr,
                    width,
                    op,
                    expected,
                    skip_to_op,
                } => {
                    let mask = match width {
                        CheatWidth::U8 => 0xFF,
                        CheatWidth::U16 => 0xFFFF,
                        CheatWidth::U32 => u32::MAX,
                    };
                    let passed = read(target, *region_id, *addr, *width)
                        .is_some_and(|actual| op.eval(actual & mask, *expected));
                    if passed {
                        idx += 1;
                    } else {
                        idx = (*skip_to_op).max(idx + 1);
                    }
                }
            }
        }
        applied
    }

    /// Executes this compiled Saturn Action Replay program directly against Big-Endian SH-2
    /// Work RAM High bytes, matching `apps/web/src/abi/cheats.ts::SaturnActionReplayDecoder.applyToRam`.
    pub fn apply_to_ram(&self, wram_h: &mut [u8]) -> usize {
        self.apply_to_wram(wram_h, &mut [])
    }

    /// Executes this compiled Saturn Action Replay program directly against Big-Endian SH-2
    /// Work RAM High (`region_id = 0`) and Work RAM Low (`region_id = 1`) byte buffers.
    pub fn apply_to_wram(&self, wram_h: &mut [u8], wram_l: &mut [u8]) -> usize {
        if wram_h.is_empty() && wram_l.is_empty() {
            return 0;
        }
        let mut banks = (wram_h, wram_l);
        let mut written = 0usize;
        let _ = self.apply(
            &mut banks,
            |(hi, lo), region_id, addr, width| {
                let buf: &[u8] = match region_id {
                    SATURN_CHEAT_REGION_WRAM_H => hi,
                    SATURN_CHEAT_REGION_WRAM_L => lo,
                    _ => return None,
                };
                read_slice_be(buf, addr, width)
            },
            |(hi, lo), region_id, addr, val, width| {
                let buf: &mut [u8] = match region_id {
                    SATURN_CHEAT_REGION_WRAM_H => hi,
                    SATURN_CHEAT_REGION_WRAM_L => lo,
                    _ => return,
                };
                if write_slice_be(buf, addr, val, width) {
                    written += 1;
                }
            },
        );
        written
    }

    fn primary_addr(&self) -> u32 {
        match self.ops.first() {
            Some(
                SaturnActionReplayOp::Write { addr, .. }
                | SaturnActionReplayOp::Conditional { addr, .. },
            ) => *addr,
            None => 0,
        }
    }
}

/// Clean-room Sega Saturn Action Replay / Pro Action Replay decoder targeting Big-Endian SH-2
/// Work RAM High (`0x0600_0000..=0x060F_FFFF`, `region_id = 0`) and Work RAM Low
/// (`0x0020_0000..=0x002F_FFFF`, `region_id = 1`):
/// - `16XXXXXX YYYY` / `06XXXXXX YYYY`: 16-bit big-endian constant WRAM-H write (`addr & !1`)
/// - `36XXXXXX 00YY`: 8-bit constant WRAM-H write
/// - `102XXXXX YYYY` / `002XXXXX YYYY`: 16-bit big-endian constant WRAM-L write (`addr & !1`)
/// - `302XXXXX 00YY`: 8-bit constant WRAM-L write (`100XXXXX` / `300XXXXX` alias WRAM-H offsets)
/// - `D0XXXXXX YYYY` / `D6XXXXXX YYYY`: 16-bit BE equal conditional (`==`, `0xxxxx` WRAM-H / `2xxxxx` WRAM-L)
/// - `D1XXXXXX YYYY`: 16-bit BE not-equal conditional (`!=`)
/// - `D2XXXXXX YYYY` / `D3XXXXXX YYYY`: 16-bit BE `<` / `>` conditionals
/// - `E0XXXXXX 00YY` / `E1XXXXXX 00YY`: 8-bit `==` / `!=` conditionals
/// - Raw Saturn RAM writes (`06012340:2:03E7`, `00201234:8:FF`, `001000:FF`, optional `=CMP`)
#[derive(Copy, Clone, Debug, Default)]
pub struct SaturnActionReplayDecoder;

impl SaturnActionReplayDecoder {
    /// Resolves a raw Saturn SH-2 bus address (or 0-based WRAM-H offset) into
    /// `(region_id, offset_within_1mib_bank)`.
    #[inline]
    pub const fn resolve_ram_address(raw_addr: u32) -> Option<(u8, u32)> {
        if (raw_addr >= 0x0600_0000 && raw_addr <= 0x060F_FFFF)
            || (raw_addr >= 0x2600_0000 && raw_addr <= 0x260F_FFFF)
        {
            Some((SATURN_CHEAT_REGION_WRAM_H, raw_addr & SATURN_WORK_RAM_MASK))
        } else if (raw_addr >= 0x0020_0000 && raw_addr <= 0x002F_FFFF)
            || (raw_addr >= 0x2020_0000 && raw_addr <= 0x202F_FFFF)
        {
            Some((SATURN_CHEAT_REGION_WRAM_L, raw_addr & SATURN_WORK_RAM_MASK))
        } else if raw_addr <= SATURN_WORK_RAM_MASK {
            Some((SATURN_CHEAT_REGION_WRAM_H, raw_addr))
        } else {
            None
        }
    }

    fn resolve_cond_addr24(addr24: u32, w0: u32, w1: u16) -> Result<(u8, u32), CheatDecodeError> {
        if (0x0020_0000..=0x002F_FFFF).contains(&addr24) {
            Ok((SATURN_CHEAT_REGION_WRAM_L, addr24 & SATURN_WORK_RAM_MASK))
        } else if addr24 <= SATURN_WORK_RAM_MASK || (0x0060_0000..=0x006F_FFFF).contains(&addr24) {
            Ok((SATURN_CHEAT_REGION_WRAM_H, addr24 & SATURN_WORK_RAM_MASK))
        } else {
            Err(CheatDecodeError::InvalidSyntax(format!(
                "Saturn Action Replay conditional address '{w0:08X} {w1:04X}' out of Work RAM High / Low range"
            )))
        }
    }

    fn decode_raw_colon(code: &str) -> Result<CheatKind, CheatDecodeError> {
        let trimmed = code.trim();
        let main_part = trimmed.split_once('=').map_or(trimmed, |(lhs, _)| lhs);
        let explicit_region = main_part.split(':').count() == 4;
        let kind = RawCheatDecoder.decode(trimmed)?;
        match kind {
            CheatKind::RamWrite {
                region_id: _,
                addr,
                value,
                width,
                compare,
            } if !explicit_region => {
                let Some((resolved_region, resolved_addr)) = Self::resolve_ram_address(addr) else {
                    return Err(CheatDecodeError::InvalidSyntax(format!(
                        "Saturn RAM cheat address 0x{addr:08X} out of Work RAM High (0x06000000..=0x060FFFFF) and Work RAM Low (0x00200000..=0x002FFFFF) ranges"
                    )));
                };
                Ok(CheatKind::RamWrite {
                    region_id: resolved_region,
                    addr: resolved_addr,
                    value,
                    width,
                    compare,
                })
            }
            other => Ok(other),
        }
    }

    /// Parses a single-line or multi-line Sega Saturn Action Replay script (or colon-delimited
    /// Saturn raw RAM cheat) into an executable [`SaturnActionReplayProgram`].
    pub fn parse_program(code: &str) -> Result<SaturnActionReplayProgram, CheatDecodeError> {
        let trimmed = code.trim();
        if trimmed.is_empty() {
            return Err(CheatDecodeError::EmptyCode);
        }
        if trimmed.contains(':') {
            return match Self::decode_raw_colon(trimmed)? {
                CheatKind::RamWrite {
                    region_id,
                    addr,
                    value,
                    width,
                    compare,
                } => Ok(SaturnActionReplayProgram::from_raw_ram_write(
                    region_id, addr, value, width, compare,
                )),
                CheatKind::RomCompareReplace { .. } => Err(CheatDecodeError::UnsupportedFormat(
                    String::from("Saturn Action Replay program only executes RAM writes"),
                )),
            };
        }

        let lines = PsxGameSharkDecoder::parse_lines(trimmed, GameShark12HexSystem::Saturn)?;
        let mut ops: Vec<SaturnActionReplayOp> = Vec::with_capacity(lines.len());
        let mut pending_conds: Vec<usize> = Vec::new();

        for &(w0, w1) in &lines {
            let tt = (w0 >> 24) & 0xFF;
            let addr24 = w0 & 0x00FF_FFFF;

            match tt {
                0x16 | 0x06 => {
                    let action_idx = ops.len();
                    ops.push(SaturnActionReplayOp::Write {
                        region_id: SATURN_CHEAT_REGION_WRAM_H,
                        addr: (addr24 & SATURN_WORK_RAM_MASK) & !1,
                        value: u32::from(w1),
                        width: CheatWidth::U16,
                    });
                    for c_idx in pending_conds.drain(..) {
                        if let SaturnActionReplayOp::Conditional { skip_to_op, .. } =
                            &mut ops[c_idx]
                        {
                            *skip_to_op = action_idx + 1;
                        }
                    }
                }
                0x36 => {
                    let action_idx = ops.len();
                    ops.push(SaturnActionReplayOp::Write {
                        region_id: SATURN_CHEAT_REGION_WRAM_H,
                        addr: addr24 & SATURN_WORK_RAM_MASK,
                        value: u32::from(w1 & 0xFF),
                        width: CheatWidth::U8,
                    });
                    for c_idx in pending_conds.drain(..) {
                        if let SaturnActionReplayOp::Conditional { skip_to_op, .. } =
                            &mut ops[c_idx]
                        {
                            *skip_to_op = action_idx + 1;
                        }
                    }
                }
                0x10 => {
                    let (region_id, off) = if (0x0020_0000..=0x002F_FFFF).contains(&addr24) {
                        (SATURN_CHEAT_REGION_WRAM_L, addr24 & SATURN_WORK_RAM_MASK)
                    } else if addr24 <= SATURN_WORK_RAM_MASK {
                        (SATURN_CHEAT_REGION_WRAM_H, addr24)
                    } else {
                        return Err(CheatDecodeError::InvalidSyntax(format!(
                            "Saturn Action Replay 10-opcode address '{w0:08X} {w1:04X}' out of Work RAM High / Low range"
                        )));
                    };
                    let action_idx = ops.len();
                    ops.push(SaturnActionReplayOp::Write {
                        region_id,
                        addr: off & !1,
                        value: u32::from(w1),
                        width: CheatWidth::U16,
                    });
                    for c_idx in pending_conds.drain(..) {
                        if let SaturnActionReplayOp::Conditional { skip_to_op, .. } =
                            &mut ops[c_idx]
                        {
                            *skip_to_op = action_idx + 1;
                        }
                    }
                }
                0x30 => {
                    let (region_id, off) = if (0x0020_0000..=0x002F_FFFF).contains(&addr24) {
                        (SATURN_CHEAT_REGION_WRAM_L, addr24 & SATURN_WORK_RAM_MASK)
                    } else if addr24 <= SATURN_WORK_RAM_MASK {
                        (SATURN_CHEAT_REGION_WRAM_H, addr24)
                    } else {
                        return Err(CheatDecodeError::InvalidSyntax(format!(
                            "Saturn Action Replay 30-opcode address '{w0:08X} {w1:04X}' out of Work RAM High / Low range"
                        )));
                    };
                    let action_idx = ops.len();
                    ops.push(SaturnActionReplayOp::Write {
                        region_id,
                        addr: off,
                        value: u32::from(w1 & 0xFF),
                        width: CheatWidth::U8,
                    });
                    for c_idx in pending_conds.drain(..) {
                        if let SaturnActionReplayOp::Conditional { skip_to_op, .. } =
                            &mut ops[c_idx]
                        {
                            *skip_to_op = action_idx + 1;
                        }
                    }
                }
                0x00 if (0x0020_0000..=0x002F_FFFF).contains(&addr24) => {
                    let action_idx = ops.len();
                    ops.push(SaturnActionReplayOp::Write {
                        region_id: SATURN_CHEAT_REGION_WRAM_L,
                        addr: (addr24 & SATURN_WORK_RAM_MASK) & !1,
                        value: u32::from(w1),
                        width: CheatWidth::U16,
                    });
                    for c_idx in pending_conds.drain(..) {
                        if let SaturnActionReplayOp::Conditional { skip_to_op, .. } =
                            &mut ops[c_idx]
                        {
                            *skip_to_op = action_idx + 1;
                        }
                    }
                }
                0xD0..=0xD3 => {
                    let (region_id, off) = Self::resolve_cond_addr24(addr24, w0, w1)?;
                    let op = match tt {
                        0xD0 => SaturnActionReplayCondOp::Equal,
                        0xD1 => SaturnActionReplayCondOp::NotEqual,
                        0xD2 => SaturnActionReplayCondOp::LessThan,
                        _ => SaturnActionReplayCondOp::GreaterThan,
                    };
                    let cond_idx = ops.len();
                    ops.push(SaturnActionReplayOp::Conditional {
                        region_id,
                        addr: off & !1,
                        width: CheatWidth::U16,
                        op,
                        expected: u32::from(w1),
                        skip_to_op: 0,
                    });
                    pending_conds.push(cond_idx);
                }
                0xD6 => {
                    let cond_idx = ops.len();
                    ops.push(SaturnActionReplayOp::Conditional {
                        region_id: SATURN_CHEAT_REGION_WRAM_H,
                        addr: (addr24 & SATURN_WORK_RAM_MASK) & !1,
                        width: CheatWidth::U16,
                        op: SaturnActionReplayCondOp::Equal,
                        expected: u32::from(w1),
                        skip_to_op: 0,
                    });
                    pending_conds.push(cond_idx);
                }
                0xE0 | 0xE1 => {
                    let (region_id, off) = Self::resolve_cond_addr24(addr24, w0, w1)?;
                    let op = if tt == 0xE0 {
                        SaturnActionReplayCondOp::Equal
                    } else {
                        SaturnActionReplayCondOp::NotEqual
                    };
                    let cond_idx = ops.len();
                    ops.push(SaturnActionReplayOp::Conditional {
                        region_id,
                        addr: off,
                        width: CheatWidth::U8,
                        op,
                        expected: u32::from(w1 & 0xFF),
                        skip_to_op: 0,
                    });
                    pending_conds.push(cond_idx);
                }
                other => {
                    return Err(CheatDecodeError::UnsupportedFormat(format!(
                        "unsupported Saturn Action Replay opcode 0x{other:02X} in '{w0:08X} {w1:04X}'"
                    )));
                }
            }
        }

        if !pending_conds.is_empty() {
            return Err(CheatDecodeError::InvalidSyntax(String::from(
                "Saturn Action Replay conditional code has no following write operation",
            )));
        }
        if ops.is_empty() {
            return Err(CheatDecodeError::InvalidSyntax(String::from(
                "Saturn Action Replay script produced no write operations",
            )));
        }

        Ok(SaturnActionReplayProgram { ops })
    }

    /// Parses a Saturn Action Replay script into static [`CheatKind::RamWrite`] entries when
    /// lossless.
    pub fn decode_script(code: &str) -> Result<Vec<CheatKind>, CheatDecodeError> {
        let program = Self::parse_program(code)?;
        program.to_static_ram_writes().ok_or_else(|| {
            CheatDecodeError::UnsupportedFormat(String::from(
                "Saturn Action Replay script requires dynamic evaluation; use SaturnActionReplayDecoder::parse_program or CheatEngine::parse_and_add",
            ))
        })
    }
}

impl CheatCodeDecoder for SaturnActionReplayDecoder {
    fn format_name(&self) -> &'static str {
        "Saturn Action Replay"
    }

    fn decode(&self, code: &str) -> Result<CheatKind, CheatDecodeError> {
        let trimmed = code.trim();
        if trimmed.is_empty() {
            return Err(CheatDecodeError::EmptyCode);
        }
        if trimmed.contains(':') {
            return Self::decode_raw_colon(trimmed);
        }
        let writes = Self::decode_script(trimmed)?;
        match writes.as_slice() {
            [single] => Ok(*single),
            [] => Err(CheatDecodeError::InvalidSyntax(String::from(
                "Saturn Action Replay script produced no RAM write operations",
            ))),
            many => Err(CheatDecodeError::InvalidSyntax(format!(
                "Saturn Action Replay script produced {} writes; use SaturnActionReplayDecoder::decode_script",
                many.len()
            ))),
        }
    }
}

/// Comparison predicate used by Sega 32X Action Replay conditionals (`D0`..`D3`, `D6`, `E0`/`E1`).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum Sega32xActionReplayCondOp {
    Equal,
    NotEqual,
    LessThan,
    GreaterThan,
}

impl Sega32xActionReplayCondOp {
    #[inline]
    fn eval(self, actual: u32, expected: u32) -> bool {
        match self {
            Self::Equal => actual == expected,
            Self::NotEqual => actual != expected,
            Self::LessThan => actual < expected,
            Self::GreaterThan => actual > expected,
        }
    }
}

/// One compiled Sega 32X Action Replay operation targeting Big-Endian 68000 Work RAM
/// (`region_id = 0`, `0xFF0000..=0xFFFFFF`) or 256 KiB SH-2 SDRAM
/// (`region_id = 1`, `0x0600_0000..=0x0603_FFFF`).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum Sega32xActionReplayOp {
    /// Constant 8-bit, 16-bit BE, or 32-bit BE RAM write targeting 68k WRAM or 32X SDRAM.
    Write {
        region_id: u8,
        addr: u32,
        value: u32,
        width: CheatWidth,
    },
    /// Conditional guard skipping to `skip_to_op` if false.
    Conditional {
        region_id: u8,
        addr: u32,
        width: CheatWidth,
        op: Sega32xActionReplayCondOp,
        expected: u32,
        skip_to_op: usize,
    },
}

/// Compiled Sega 32X Action Replay program evaluated once per frame with zero heap allocations
/// in Big-Endian 68k / SH-2 byte order.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Sega32xActionReplayProgram {
    ops: Vec<Sega32xActionReplayOp>,
}

impl Sega32xActionReplayProgram {
    /// Inspect compiled Sega 32X Action Replay operations.
    #[inline]
    pub fn ops(&self) -> &[Sega32xActionReplayOp] {
        &self.ops
    }

    /// Builds a single-entry Big-Endian Sega 32X program from a decoded RAM write.
    pub fn from_ram_write(
        region_id: u8,
        addr: u32,
        value: u32,
        width: CheatWidth,
        compare: Option<u32>,
    ) -> Self {
        let mut ops = Vec::with_capacity(if compare.is_some() { 2 } else { 1 });
        if let Some(expected) = compare {
            ops.push(Sega32xActionReplayOp::Conditional {
                region_id,
                addr,
                width,
                op: Sega32xActionReplayCondOp::Equal,
                expected,
                skip_to_op: 2,
            });
        }
        ops.push(Sega32xActionReplayOp::Write {
            region_id,
            addr,
            value,
            width,
        });
        Self { ops }
    }

    /// Lowers this program into static [`CheatKind::RamWrite`] entries when lossless.
    pub fn to_static_ram_writes(&self) -> Option<Vec<CheatKind>> {
        let mut out = Vec::new();
        let mut i = 0usize;
        while i < self.ops.len() {
            match &self.ops[i] {
                Sega32xActionReplayOp::Write {
                    region_id,
                    addr,
                    value,
                    width,
                } => {
                    out.push(CheatKind::RamWrite {
                        region_id: *region_id,
                        addr: *addr,
                        value: *value,
                        width: *width,
                        compare: None,
                    });
                    i += 1;
                }
                Sega32xActionReplayOp::Conditional {
                    region_id,
                    addr,
                    width,
                    op: Sega32xActionReplayCondOp::Equal,
                    expected,
                    skip_to_op,
                } if *skip_to_op == i + 2 => {
                    if let Some(Sega32xActionReplayOp::Write {
                        region_id: w_reg,
                        addr: w_addr,
                        value: w_val,
                        width: w_width,
                    }) = self.ops.get(i + 1)
                    {
                        if w_reg == region_id && w_addr == addr && w_width == width {
                            out.push(CheatKind::RamWrite {
                                region_id: *w_reg,
                                addr: *w_addr,
                                value: *w_val,
                                width: *w_width,
                                compare: Some(*expected),
                            });
                            i += 2;
                            continue;
                        }
                    }
                    return None;
                }
                _ => return None,
            }
        }
        Some(out)
    }

    /// Returns `true` when every operation is an unconditional 8-bit write (endian-neutral).
    fn is_pure_unconditional_u8(&self) -> bool {
        !self.ops.is_empty()
            && self.ops.iter().all(|op| {
                matches!(
                    op,
                    Sega32xActionReplayOp::Write {
                        width: CheatWidth::U8,
                        ..
                    }
                )
            })
    }

    /// Executes this compiled Sega 32X Action Replay program once per frame via Big-Endian
    /// `(read, write)` callbacks (`region_id = 0` for 68k WRAM, `1` for 32X SDRAM).
    pub fn apply<T: ?Sized, R, W>(&self, target: &mut T, mut read: R, mut write: W) -> usize
    where
        R: FnMut(&T, u8, u32, CheatWidth) -> Option<u32>,
        W: FnMut(&mut T, u8, u32, u32, CheatWidth),
    {
        let mut applied = 0usize;
        let mut idx = 0usize;
        while idx < self.ops.len() {
            match &self.ops[idx] {
                Sega32xActionReplayOp::Write {
                    region_id,
                    addr,
                    value,
                    width,
                } => {
                    write(target, *region_id, *addr, *value, *width);
                    applied += 1;
                    idx += 1;
                }
                Sega32xActionReplayOp::Conditional {
                    region_id,
                    addr,
                    width,
                    op,
                    expected,
                    skip_to_op,
                } => {
                    let mask = match width {
                        CheatWidth::U8 => 0xFF,
                        CheatWidth::U16 => 0xFFFF,
                        CheatWidth::U32 => u32::MAX,
                    };
                    let passed = read(target, *region_id, *addr, *width)
                        .is_some_and(|actual| op.eval(actual & mask, *expected));
                    if passed {
                        idx += 1;
                    } else {
                        idx = (*skip_to_op).max(idx + 1);
                    }
                }
            }
        }
        applied
    }

    /// Executes this compiled Sega 32X Action Replay program directly against Big-Endian 68k WRAM
    /// (`region_id = 0`) and 32X SH-2 SDRAM (`region_id = 1`) byte buffers.
    pub fn apply_to_ram(&self, m68k_wram: &mut [u8], sdram: &mut [u8]) -> usize {
        if m68k_wram.is_empty() && sdram.is_empty() {
            return 0;
        }
        let mut banks = (m68k_wram, sdram);
        let mut written = 0usize;
        let _ = self.apply(
            &mut banks,
            |(wram, sd), region_id, addr, width| {
                let buf: &[u8] = match region_id {
                    SEGA32X_CHEAT_REGION_M68K_WRAM => wram,
                    SEGA32X_CHEAT_REGION_SDRAM => sd,
                    _ => return None,
                };
                read_slice_be(buf, addr, width)
            },
            |(wram, sd), region_id, addr, val, width| {
                let buf: &mut [u8] = match region_id {
                    SEGA32X_CHEAT_REGION_M68K_WRAM => wram,
                    SEGA32X_CHEAT_REGION_SDRAM => sd,
                    _ => return,
                };
                if write_slice_be(buf, addr, val, width) {
                    written += 1;
                }
            },
        );
        written
    }

    fn primary_addr(&self) -> u32 {
        match self.ops.first() {
            Some(
                Sega32xActionReplayOp::Write { addr, .. }
                | Sega32xActionReplayOp::Conditional { addr, .. },
            ) => *addr,
            None => 0,
        }
    }
}

/// Clean-room Sega 32X Action Replay & Raw RAM decoder targeting:
/// - **68000 Work RAM** (`0xFF0000..=0xFFFFFF`, `region_id = 0`, 64 KiB):
///   - Mega Drive / 32X PAR `FFXXXX:VVVV` / `FFXXXX:VV` (or `-` separator)
///   - 12-hex SH-2/68k AR `10FFXXXX YYYY` / `00FFXXXX YYYY` (16-bit BE), `30FFXXXX 00YY` (8-bit)
///   - Raw `FFXXXX:SIZE:VAL[=CMP]` or 0-based `XXXX:VAL` (`0x0000..=0xFFFF`)
/// - **32X SH-2 SDRAM** (`0x0600_0000..=0x0603_FFFF`, cache-through `0x2600_0000..=0x2603_FFFF`,
///   `region_id = 1`, 256 KiB):
///   - 8-hex PAR `060XXXXX:VV` / `060XXXXX:VVVV` / `060XXXXX:VVVVVVVV` (or `-` separator)
///   - 12-hex SH-2 AR `160XXXXX YYYY` / `060XXXXX YYYY` (16-bit BE), `360XXXXX 00YY` (8-bit),
///     and `D0`..`D3`/`D6`/`E0`/`E1` conditionals
///   - Raw `060XXXXX:SIZE:VAL[=CMP]`
/// - **Cartridge ROM** (`0x000000..=0x3FFFFF`): 6-hex PAR (`000368:4E71`) or `ROM:ADDR:VAL`
#[derive(Copy, Clone, Debug, Default)]
pub struct Sega32xActionReplayDecoder;

impl Sega32xActionReplayDecoder {
    /// Resolves a raw Sega 32X 68k WRAM (`0xFF0000..=0xFFFFFF` or `0x0000..=0xFFFF`) or 32X
    /// SH-2 SDRAM (`0x0600_0000..=0x0603_FFFF` / `0x2600_0000..=0x2603_FFFF`) address into
    /// `(region_id, bank_offset)`.
    #[inline]
    pub const fn resolve_ram_address(raw_addr: u32) -> Option<(u8, u32)> {
        if raw_addr >= MD_WORK_RAM_BASE && raw_addr <= 0x00FF_FFFF {
            Some((SEGA32X_CHEAT_REGION_M68K_WRAM, raw_addr & MD_WORK_RAM_MASK))
        } else if (raw_addr >= SEGA32X_SDRAM_BASE && raw_addr <= SEGA32X_SDRAM_END)
            || (raw_addr >= 0x2600_0000 && raw_addr <= 0x2603_FFFF)
        {
            Some((SEGA32X_CHEAT_REGION_SDRAM, raw_addr & SEGA32X_SDRAM_MASK))
        } else if raw_addr <= MD_WORK_RAM_MASK {
            Some((SEGA32X_CHEAT_REGION_M68K_WRAM, raw_addr))
        } else {
            None
        }
    }

    /// Returns `true` when `code` matches 8-hex SDRAM / 32X PAR syntax (`AAAAAAAA:VV[VV[VVVV]]`
    /// or `AAAAAAAA-VV` / `AAAAAAAA-VVVVVVVV`, no `=`).
    pub(crate) fn looks_like_sdram_par(code: &str) -> bool {
        let trimmed = code.trim();
        if trimmed.contains('=') || trimmed.contains('\n') || trimmed.contains(';') {
            return false;
        }
        if let Some((lhs, rhs)) = trimmed.split_once(':') {
            let lhs = lhs.trim();
            let rhs = rhs.trim();
            return lhs.len() == 8
                && matches!(rhs.len(), 2 | 4 | 8)
                && lhs.chars().all(|c| c.is_ascii_hexdigit())
                && rhs.chars().all(|c| c.is_ascii_hexdigit());
        }
        if let Some((lhs, rhs)) = trimmed.split_once('-') {
            let lhs = lhs.trim();
            let rhs = rhs.trim();
            return lhs.len() == 8
                && matches!(rhs.len(), 2 | 8)
                && lhs.chars().all(|c| c.is_ascii_hexdigit())
                && rhs.chars().all(|c| c.is_ascii_hexdigit());
        }
        false
    }

    fn decode_sdram_par(code: &str) -> Result<CheatKind, CheatDecodeError> {
        let trimmed = code.trim();
        let (lhs, rhs) = trimmed
            .split_once(':')
            .or_else(|| trimmed.split_once('-'))
            .ok_or_else(|| {
                CheatDecodeError::InvalidSyntax(format!(
                    "invalid Sega 32X PAR code '{code}' (expected AAAAAAAA:VV / AAAAAAAA:VVVV / AAAAAAAA:VVVVVVVV)"
                ))
            })?;
        let lhs = lhs.trim();
        let rhs = rhs.trim();
        let raw_addr = u32::from_str_radix(lhs, 16).map_err(|_| {
            CheatDecodeError::InvalidSyntax(format!("invalid Sega 32X PAR address '{lhs}'"))
        })?;
        let value = u32::from_str_radix(rhs, 16).map_err(|_| {
            CheatDecodeError::InvalidSyntax(format!("invalid Sega 32X PAR value '{rhs}'"))
        })?;
        let width = match rhs.len() {
            2 => CheatWidth::U8,
            4 => CheatWidth::U16,
            8 => CheatWidth::U32,
            other => {
                return Err(CheatDecodeError::InvalidLength {
                    expected: "2, 4, or 8 hex value digits",
                    actual: other,
                });
            }
        };
        let (region_id, offset) = if (MD_WORK_RAM_BASE..=0x00FF_FFFF).contains(&raw_addr) {
            (SEGA32X_CHEAT_REGION_M68K_WRAM, raw_addr & MD_WORK_RAM_MASK)
        } else if (SEGA32X_SDRAM_BASE..=SEGA32X_SDRAM_END).contains(&raw_addr)
            || (0x2600_0000..=0x2603_FFFF).contains(&raw_addr)
        {
            (SEGA32X_CHEAT_REGION_SDRAM, raw_addr & SEGA32X_SDRAM_MASK)
        } else {
            return Err(CheatDecodeError::InvalidSyntax(format!(
                "Sega 32X PAR address 0x{raw_addr:08X} out of 68k WRAM (0x00FF0000..=0x00FFFFFF) and 32X SDRAM (0x06000000..=0x0603FFFF) ranges"
            )));
        };
        Ok(CheatKind::RamWrite {
            region_id,
            addr: offset,
            value,
            width,
            compare: None,
        })
    }

    fn decode_raw_colon(code: &str) -> Result<CheatKind, CheatDecodeError> {
        let trimmed = code.trim();
        let main_part = trimmed.split_once('=').map_or(trimmed, |(lhs, _)| lhs);
        let explicit_region = main_part.split(':').count() == 4;
        let kind = RawCheatDecoder.decode(trimmed)?;
        match kind {
            CheatKind::RamWrite {
                region_id: _,
                addr,
                value,
                width,
                compare,
            } if !explicit_region => {
                let Some((resolved_region, resolved_addr)) = Self::resolve_ram_address(addr) else {
                    return Err(CheatDecodeError::InvalidSyntax(format!(
                        "Sega 32X RAM cheat address 0x{addr:08X} out of 68k WRAM (0xFF0000..=0xFFFFFF) and 32X SDRAM (0x06000000..=0x0603FFFF) ranges"
                    )));
                };
                Ok(CheatKind::RamWrite {
                    region_id: resolved_region,
                    addr: resolved_addr,
                    value,
                    width,
                    compare,
                })
            }
            other => Ok(other),
        }
    }

    fn resolve_ar_cond_addr24(
        addr24: u32,
        w0: u32,
        w1: u16,
    ) -> Result<(u8, u32), CheatDecodeError> {
        if (MD_WORK_RAM_BASE..=0x00FF_FFFF).contains(&addr24) {
            Ok((SEGA32X_CHEAT_REGION_M68K_WRAM, addr24 & MD_WORK_RAM_MASK))
        } else if addr24 <= SEGA32X_SDRAM_MASK {
            Ok((SEGA32X_CHEAT_REGION_SDRAM, addr24))
        } else {
            Err(CheatDecodeError::InvalidSyntax(format!(
                "Sega 32X Action Replay conditional address '{w0:08X} {w1:04X}' out of 68k WRAM / 32X SDRAM range"
            )))
        }
    }

    /// Parses a Sega 32X Action Replay script or RAM PAR / Raw RAM cheat into an executable
    /// Big-Endian [`Sega32xActionReplayProgram`].
    pub fn parse_program(code: &str) -> Result<Sega32xActionReplayProgram, CheatDecodeError> {
        let trimmed = code.trim();
        if trimmed.is_empty() {
            return Err(CheatDecodeError::EmptyCode);
        }
        if MdParDecoder::looks_like_md_par(trimmed) {
            let entries = MdParDecoder::decode_entries(trimmed)?;
            if let [CheatKind::RamWrite {
                region_id,
                addr,
                value,
                width,
                compare,
            }] = entries.as_slice()
            {
                return Ok(Sega32xActionReplayProgram::from_ram_write(
                    *region_id, *addr, *value, *width, *compare,
                ));
            }
            return Err(CheatDecodeError::UnsupportedFormat(String::from(
                "Sega 32X ROM patch requires Sega32xActionReplayDecoder::decode_entries",
            )));
        }
        if Self::looks_like_sdram_par(trimmed) {
            if let CheatKind::RamWrite {
                region_id,
                addr,
                value,
                width,
                compare,
            } = Self::decode_sdram_par(trimmed)?
            {
                return Ok(Sega32xActionReplayProgram::from_ram_write(
                    region_id, addr, value, width, compare,
                ));
            }
        }
        if trimmed.contains(':') {
            return match Self::decode_raw_colon(trimmed)? {
                CheatKind::RamWrite {
                    region_id,
                    addr,
                    value,
                    width,
                    compare,
                } => Ok(Sega32xActionReplayProgram::from_ram_write(
                    region_id, addr, value, width, compare,
                )),
                CheatKind::RomCompareReplace { .. } => {
                    Err(CheatDecodeError::UnsupportedFormat(String::from(
                        "Sega 32X ROM patch requires Sega32xActionReplayDecoder::decode_entries",
                    )))
                }
            };
        }

        let lines = PsxGameSharkDecoder::parse_lines(trimmed, GameShark12HexSystem::Sega32x)?;
        let mut ops: Vec<Sega32xActionReplayOp> = Vec::with_capacity(lines.len());
        let mut pending_conds: Vec<usize> = Vec::new();

        for &(w0, w1) in &lines {
            let tt = (w0 >> 24) & 0xFF;
            let addr24 = w0 & 0x00FF_FFFF;

            match tt {
                0x16 | 0x06 => {
                    if addr24 > SEGA32X_SDRAM_MASK {
                        return Err(CheatDecodeError::InvalidSyntax(format!(
                            "Sega 32X Action Replay SDRAM address '{w0:08X} {w1:04X}' out of 256 KiB range (0x06000000..=0x0603FFFF)"
                        )));
                    }
                    let action_idx = ops.len();
                    ops.push(Sega32xActionReplayOp::Write {
                        region_id: SEGA32X_CHEAT_REGION_SDRAM,
                        addr: addr24 & !1,
                        value: u32::from(w1),
                        width: CheatWidth::U16,
                    });
                    for c_idx in pending_conds.drain(..) {
                        if let Sega32xActionReplayOp::Conditional { skip_to_op, .. } =
                            &mut ops[c_idx]
                        {
                            *skip_to_op = action_idx + 1;
                        }
                    }
                }
                0x36 => {
                    if addr24 > SEGA32X_SDRAM_MASK {
                        return Err(CheatDecodeError::InvalidSyntax(format!(
                            "Sega 32X Action Replay SDRAM address '{w0:08X} {w1:04X}' out of 256 KiB range (0x06000000..=0x0603FFFF)"
                        )));
                    }
                    let action_idx = ops.len();
                    ops.push(Sega32xActionReplayOp::Write {
                        region_id: SEGA32X_CHEAT_REGION_SDRAM,
                        addr: addr24,
                        value: u32::from(w1 & 0xFF),
                        width: CheatWidth::U8,
                    });
                    for c_idx in pending_conds.drain(..) {
                        if let Sega32xActionReplayOp::Conditional { skip_to_op, .. } =
                            &mut ops[c_idx]
                        {
                            *skip_to_op = action_idx + 1;
                        }
                    }
                }
                0x10 | 0x00 => {
                    if !(MD_WORK_RAM_BASE..=0x00FF_FFFF).contains(&addr24) {
                        return Err(CheatDecodeError::InvalidSyntax(format!(
                            "Sega 32X Action Replay 68k WRAM address '{w0:08X} {w1:04X}' out of range (0xFF0000..=0xFFFFFF)"
                        )));
                    }
                    let action_idx = ops.len();
                    ops.push(Sega32xActionReplayOp::Write {
                        region_id: SEGA32X_CHEAT_REGION_M68K_WRAM,
                        addr: (addr24 & MD_WORK_RAM_MASK) & !1,
                        value: u32::from(w1),
                        width: CheatWidth::U16,
                    });
                    for c_idx in pending_conds.drain(..) {
                        if let Sega32xActionReplayOp::Conditional { skip_to_op, .. } =
                            &mut ops[c_idx]
                        {
                            *skip_to_op = action_idx + 1;
                        }
                    }
                }
                0x30 => {
                    if !(MD_WORK_RAM_BASE..=0x00FF_FFFF).contains(&addr24) {
                        return Err(CheatDecodeError::InvalidSyntax(format!(
                            "Sega 32X Action Replay 68k WRAM address '{w0:08X} {w1:04X}' out of range (0xFF0000..=0xFFFFFF)"
                        )));
                    }
                    let action_idx = ops.len();
                    ops.push(Sega32xActionReplayOp::Write {
                        region_id: SEGA32X_CHEAT_REGION_M68K_WRAM,
                        addr: addr24 & MD_WORK_RAM_MASK,
                        value: u32::from(w1 & 0xFF),
                        width: CheatWidth::U8,
                    });
                    for c_idx in pending_conds.drain(..) {
                        if let Sega32xActionReplayOp::Conditional { skip_to_op, .. } =
                            &mut ops[c_idx]
                        {
                            *skip_to_op = action_idx + 1;
                        }
                    }
                }
                0xD0..=0xD3 => {
                    let (region_id, off) = Self::resolve_ar_cond_addr24(addr24, w0, w1)?;
                    let op = match tt {
                        0xD0 => Sega32xActionReplayCondOp::Equal,
                        0xD1 => Sega32xActionReplayCondOp::NotEqual,
                        0xD2 => Sega32xActionReplayCondOp::LessThan,
                        _ => Sega32xActionReplayCondOp::GreaterThan,
                    };
                    let cond_idx = ops.len();
                    ops.push(Sega32xActionReplayOp::Conditional {
                        region_id,
                        addr: off & !1,
                        width: CheatWidth::U16,
                        op,
                        expected: u32::from(w1),
                        skip_to_op: 0,
                    });
                    pending_conds.push(cond_idx);
                }
                0xD6 => {
                    if addr24 > SEGA32X_SDRAM_MASK {
                        return Err(CheatDecodeError::InvalidSyntax(format!(
                            "Sega 32X Action Replay SDRAM conditional address '{w0:08X} {w1:04X}' out of 256 KiB range"
                        )));
                    }
                    let cond_idx = ops.len();
                    ops.push(Sega32xActionReplayOp::Conditional {
                        region_id: SEGA32X_CHEAT_REGION_SDRAM,
                        addr: addr24 & !1,
                        width: CheatWidth::U16,
                        op: Sega32xActionReplayCondOp::Equal,
                        expected: u32::from(w1),
                        skip_to_op: 0,
                    });
                    pending_conds.push(cond_idx);
                }
                0xE0 | 0xE1 => {
                    let (region_id, off) = Self::resolve_ar_cond_addr24(addr24, w0, w1)?;
                    let op = if tt == 0xE0 {
                        Sega32xActionReplayCondOp::Equal
                    } else {
                        Sega32xActionReplayCondOp::NotEqual
                    };
                    let cond_idx = ops.len();
                    ops.push(Sega32xActionReplayOp::Conditional {
                        region_id,
                        addr: off,
                        width: CheatWidth::U8,
                        op,
                        expected: u32::from(w1 & 0xFF),
                        skip_to_op: 0,
                    });
                    pending_conds.push(cond_idx);
                }
                other => {
                    return Err(CheatDecodeError::UnsupportedFormat(format!(
                        "unsupported Sega 32X Action Replay opcode 0x{other:02X} in '{w0:08X} {w1:04X}'"
                    )));
                }
            }
        }

        if !pending_conds.is_empty() {
            return Err(CheatDecodeError::InvalidSyntax(String::from(
                "Sega 32X Action Replay conditional code has no following write operation",
            )));
        }
        if ops.is_empty() {
            return Err(CheatDecodeError::InvalidSyntax(String::from(
                "Sega 32X Action Replay script produced no write operations",
            )));
        }

        Ok(Sega32xActionReplayProgram { ops })
    }

    /// Decodes a Sega 32X Action Replay, Pro Action Replay, or Raw RAM/ROM cheat into static
    /// [`CheatKind`] entries when lossless (including 2-byte big-endian ROM PAR patches).
    pub fn decode_entries(code: &str) -> Result<Vec<CheatKind>, CheatDecodeError> {
        let trimmed = code.trim();
        if trimmed.is_empty() {
            return Err(CheatDecodeError::EmptyCode);
        }
        if MdParDecoder::looks_like_md_par(trimmed) {
            return MdParDecoder::decode_entries(trimmed);
        }
        if Self::looks_like_sdram_par(trimmed) {
            return Ok(vec![Self::decode_sdram_par(trimmed)?]);
        }
        if trimmed.contains(':') {
            return Ok(vec![Self::decode_raw_colon(trimmed)?]);
        }
        let program = Self::parse_program(trimmed)?;
        program.to_static_ram_writes().ok_or_else(|| {
            CheatDecodeError::UnsupportedFormat(String::from(
                "Sega 32X Action Replay script requires dynamic evaluation; use Sega32xActionReplayDecoder::parse_program or CheatEngine::parse_and_add",
            ))
        })
    }
}

impl CheatCodeDecoder for Sega32xActionReplayDecoder {
    fn format_name(&self) -> &'static str {
        "Sega 32X Action Replay"
    }

    fn decode(&self, code: &str) -> Result<CheatKind, CheatDecodeError> {
        let entries = Self::decode_entries(code)?;
        match entries.as_slice() {
            [single] => Ok(*single),
            [] => Err(CheatDecodeError::InvalidSyntax(String::from(
                "Sega 32X Action Replay code produced no operations",
            ))),
            many => Err(CheatDecodeError::InvalidSyntax(format!(
                "Sega 32X Action Replay code produced {} entries; use Sega32xActionReplayDecoder::decode_entries or CheatEngine::parse_and_add",
                many.len()
            ))),
        }
    }
}

fn read_slice_be(buf: &[u8], addr: u32, width: CheatWidth) -> Option<u32> {
    let len = buf.len();
    if len == 0 {
        return None;
    }
    match width {
        CheatWidth::U8 => Some(u32::from(buf[(addr as usize) % len])),
        CheatWidth::U16 => {
            let hi = buf[(addr as usize) % len];
            let lo = buf[(addr.wrapping_add(1) as usize) % len];
            Some(u32::from(u16::from_be_bytes([hi, lo])))
        }
        CheatWidth::U32 => {
            let b0 = buf[(addr as usize) % len];
            let b1 = buf[(addr.wrapping_add(1) as usize) % len];
            let b2 = buf[(addr.wrapping_add(2) as usize) % len];
            let b3 = buf[(addr.wrapping_add(3) as usize) % len];
            Some(u32::from_be_bytes([b0, b1, b2, b3]))
        }
    }
}

fn write_slice_be(buf: &mut [u8], addr: u32, val: u32, width: CheatWidth) -> bool {
    let len = buf.len();
    if len == 0 {
        return false;
    }
    match width {
        CheatWidth::U8 => {
            buf[(addr as usize) % len] = val as u8;
        }
        CheatWidth::U16 => {
            let b = (val as u16).to_be_bytes();
            buf[(addr as usize) % len] = b[0];
            buf[(addr.wrapping_add(1) as usize) % len] = b[1];
        }
        CheatWidth::U32 => {
            let b = val.to_be_bytes();
            buf[(addr as usize) % len] = b[0];
            buf[(addr.wrapping_add(1) as usize) % len] = b[1];
            buf[(addr.wrapping_add(2) as usize) % len] = b[2];
            buf[(addr.wrapping_add(3) as usize) % len] = b[3];
        }
    }
    true
}

fn read_inspector_be<'a>(
    insp: &(dyn DebugInspector + 'a),
    reg: u8,
    addr: u32,
    width: CheatWidth,
) -> Option<u32> {
    match width {
        CheatWidth::U8 => {
            let mut b = [0u8; 1];
            (insp.read_memory(reg, addr, &mut b) == 1).then_some(u32::from(b[0]))
        }
        CheatWidth::U16 => {
            let mut b = [0u8; 2];
            (insp.read_memory(reg, addr, &mut b) == 2).then_some(u32::from(u16::from_be_bytes(b)))
        }
        CheatWidth::U32 => {
            let mut b = [0u8; 4];
            (insp.read_memory(reg, addr, &mut b) == 4).then_some(u32::from_be_bytes(b))
        }
    }
}

fn write_inspector_be<'a>(
    insp: &mut (dyn DebugInspector + 'a),
    reg: u8,
    addr: u32,
    val: u32,
    width: CheatWidth,
) {
    match width {
        CheatWidth::U8 => {
            let _ = insp.write_memory(reg, addr, &[val as u8]);
        }
        CheatWidth::U16 => {
            let _ = insp.write_memory(reg, addr, &(val as u16).to_be_bytes());
        }
        CheatWidth::U32 => {
            let _ = insp.write_memory(reg, addr, &val.to_be_bytes());
        }
    }
}

/// Canonical 32-character Sega Mega Drive / Genesis Game Genie alphabet (`0..=31`, 5 bits/char).
///
/// Omits `I`, `O`, `Q`, and `U` to prevent visual ambiguity.
pub const MD_GAME_GENIE_ALPHABET: &str = "ABCDEFGHJKLMNPRSTVWXYZ0123456789";

/// Upper inclusive bound of standard 4 MiB Mega Drive cartridge ROM space (`0x000000..=0x3FFFFF`)
/// accepted for ROM patches by [`MdParDecoder`].
pub const MD_ROM_MAX_ADDR: u32 = 0x003F_FFFF;

/// Base 24-bit 68000 bus address of Sega Mega Drive 64 KiB Work RAM (`0xFF0000..=0xFFFFFF`).
pub const MD_WORK_RAM_BASE: u32 = 0x00FF_0000;

/// Mask converting Mega Drive 68000 Work RAM addresses (`0xFF0000..=0xFFFFFF`) into 64 KiB offsets.
pub const MD_WORK_RAM_MASK: u32 = 0x0000_FFFF;

/// Upper inclusive bound of SMS / Game Gear cartridge ROM slots 0..=2 (`0x0000..=0xBFFF`).
pub const SMS_ROM_MAX_ADDR: u16 = 0xBFFF;

/// Inclusive start of SMS / Game Gear 8 KiB Z80 Work RAM (`0xC000..=0xDFFF`).
pub const SMS_WORK_RAM_START: u16 = 0xC000;

/// Inclusive end of SMS / Game Gear 8 KiB Z80 Work RAM (`0xC000..=0xDFFF`).
pub const SMS_WORK_RAM_END: u16 = 0xDFFF;

/// Mask converting SMS / Game Gear Work RAM addresses (`0xC000..=0xDFFF`) into 8 KiB offsets.
pub const SMS_WORK_RAM_MASK: u16 = 0x1FFF;

/// Clean-room 8-character Sega Mega Drive / Genesis Game Genie decoder (`XXXX-XXXX`, 5-bit
/// alphabet [`MD_GAME_GENIE_ALPHABET`]).
///
/// Bit-unscrambling maps the 40-bit encrypted stream (`b0 b1 b2 b3 b4` MSB-first, where
/// `b0 = ijklmnop`, `b1 = IJKLMNOP`, `b2 = ABCDEFGH`, `b3 = defghabc`, `b4 = QRSTUVWX`) into:
/// - 24-bit ROM address: `(b2 << 16) | (b1 << 8) | b4`
/// - 16-bit big-endian 68000 replacement word: `(b3.rotate_right(3) << 8) | b0`
///
/// For CoW ROM Fastmem patching, [`MdGameGenieDecoder::decode_patches`] emits the two 68000
/// big-endian [`CheatKind::RomCompareReplace`] bytes (`hi` at `addr`, `lo` at `(addr + 1) & 0xFFFFFF`).
#[derive(Copy, Clone, Debug, Default)]
pub struct MdGameGenieDecoder;

impl MdGameGenieDecoder {
    fn decode_char(c: char) -> Result<u64, CheatDecodeError> {
        let up = c.to_ascii_uppercase();
        MD_GAME_GENIE_ALPHABET
            .as_bytes()
            .iter()
            .position(|&b| b as char == up)
            .map(|idx| idx as u64)
            .ok_or(CheatDecodeError::InvalidCharacter(c))
    }

    /// Decodes an 8-character Mega Drive Game Genie code (`XXXX-XXXX` or `XXXXXXXX`) into its
    /// exact 24-bit ROM address and 16-bit big-endian replacement word.
    pub fn decode_word(code: &str) -> Result<(u32, u16), CheatDecodeError> {
        let chars: Vec<char> = code
            .trim()
            .chars()
            .filter(|&c| c != '-' && !c.is_ascii_whitespace())
            .collect();
        if chars.is_empty() {
            return Err(CheatDecodeError::EmptyCode);
        }
        if chars.len() != 8 {
            return Err(CheatDecodeError::InvalidLength {
                expected: "8",
                actual: chars.len(),
            });
        }

        let mut enc = 0u64;
        for ch in chars {
            let v = Self::decode_char(ch)?;
            enc = (enc << 5) | v;
        }

        let b0 = ((enc >> 32) & 0xFF) as u8;
        let b1 = ((enc >> 24) & 0xFF) as u8;
        let b2 = ((enc >> 16) & 0xFF) as u8;
        let b3 = ((enc >> 8) & 0xFF) as u8;
        let b4 = (enc & 0xFF) as u8;

        let addr = (u32::from(b2) << 16) | (u32::from(b1) << 8) | u32::from(b4);
        let value = (u16::from(b3.rotate_right(3)) << 8) | u16::from(b0);
        Ok((addr, value))
    }

    /// Encodes a 24-bit ROM address and 16-bit replacement word into canonical `XXXX-XXXX`
    /// Mega Drive Game Genie syntax (exact mathematical inverse of [`Self::decode_word`]).
    pub fn encode_word(addr: u32, value: u16) -> String {
        let b0 = (value & 0xFF) as u8;
        let b1 = ((addr >> 8) & 0xFF) as u8;
        let b2 = ((addr >> 16) & 0xFF) as u8;
        let b3 = ((value >> 8) as u8).rotate_left(3);
        let b4 = (addr & 0xFF) as u8;

        let enc = (u64::from(b0) << 32)
            | (u64::from(b1) << 24)
            | (u64::from(b2) << 16)
            | (u64::from(b3) << 8)
            | u64::from(b4);

        let alphabet = MD_GAME_GENIE_ALPHABET.as_bytes();
        let mut out = String::with_capacity(9);
        for i in 0..8 {
            if i == 4 {
                out.push('-');
            }
            let idx = ((enc >> (35 - i * 5)) & 0x1F) as usize;
            out.push(alphabet[idx] as char);
        }
        out
    }

    /// Decodes a Mega Drive Game Genie code into two 68000 big-endian Copy-on-Write ROM byte
    /// patches (`[high_byte @ addr, low_byte @ (addr + 1) & 0x00FF_FFFF]`).
    pub fn decode_patches(code: &str) -> Result<[CheatKind; 2], CheatDecodeError> {
        let (addr, value) = Self::decode_word(code)?;
        Ok([
            CheatKind::RomCompareReplace {
                addr,
                value: (value >> 8) as u8,
                compare: None,
            },
            CheatKind::RomCompareReplace {
                addr: addr.wrapping_add(1) & 0x00FF_FFFF,
                value: (value & 0xFF) as u8,
                compare: None,
            },
        ])
    }

    /// Decodes a Mega Drive Game Genie code into a 2-element [`Vec<CheatKind>`] of big-endian
    /// CoW ROM byte patches.
    pub fn decode_script(code: &str) -> Result<Vec<CheatKind>, CheatDecodeError> {
        Ok(Self::decode_patches(code)?.to_vec())
    }
}

impl CheatCodeDecoder for MdGameGenieDecoder {
    fn format_name(&self) -> &'static str {
        "MD Game Genie"
    }

    fn decode(&self, code: &str) -> Result<CheatKind, CheatDecodeError> {
        let _ = Self::decode_word(code)?;
        Err(CheatDecodeError::InvalidSyntax(String::from(
            "MD Game Genie decodes a 16-bit big-endian ROM word (2 bytes); use MdGameGenieDecoder::decode_word, MdGameGenieDecoder::decode_patches, or CheatEngine::parse_and_add",
        )))
    }
}

/// Clean-room Sega Mega Drive / Genesis Pro Action Replay decoder (`AAAAAA:VVVV` / `AAAAAA:VV`,
/// also accepting `-` separator at index 6).
///
/// Address routing:
/// - `0xFF0000..=0xFFFFFF` -> 64 KiB 68k Work RAM [`CheatKind::RamWrite`] (`region_id = 0`,
///   `addr = raw_addr & 0xFFFF`, width `U8` for 2-hex value or `U16` for 4-hex value).
/// - `0x000000..=0x3FFFFF` (`< 0x400000`) -> Copy-on-Write ROM patch (`U8`: 1 byte; `U16`: 2
///   68000 big-endian [`CheatKind::RomCompareReplace`] bytes via [`MdParDecoder::decode_entries`]).
/// - `0x400000..=0xFEFFFF` -> rejected as out of range.
#[derive(Copy, Clone, Debug, Default)]
pub struct MdParDecoder;

impl MdParDecoder {
    /// Returns `true` when `code` matches strict Mega Drive PAR syntax:
    /// 6 hex digits + `:` (or `-`) + 2 or 4 hex digits (no `=` compare suffix).
    pub(crate) fn looks_like_md_par(code: &str) -> bool {
        let trimmed = code.trim();
        if trimmed.contains('=') {
            return false;
        }
        let split = trimmed.split_once(':').or_else(|| trimmed.split_once('-'));
        let Some((lhs, rhs)) = split else {
            return false;
        };
        let lhs = lhs.trim();
        let rhs = rhs.trim();
        lhs.len() == 6
            && (rhs.len() == 2 || rhs.len() == 4)
            && lhs.chars().all(|c| c.is_ascii_hexdigit())
            && rhs.chars().all(|c| c.is_ascii_hexdigit())
    }

    /// Parses `code` into `(raw_24bit_addr, value, width)` after validating syntax and range.
    pub fn decode_raw(code: &str) -> Result<(u32, u16, CheatWidth), CheatDecodeError> {
        let trimmed = code.trim();
        if trimmed.is_empty() {
            return Err(CheatDecodeError::EmptyCode);
        }
        let (lhs, rhs) = trimmed
            .split_once(':')
            .or_else(|| trimmed.split_once('-'))
            .ok_or_else(|| {
                CheatDecodeError::InvalidSyntax(format!(
                    "invalid MD Pro Action Replay code '{code}' (expected AAAAAA:VVVV or AAAAAA:VV)"
                ))
            })?;
        let lhs = lhs.trim();
        let rhs = rhs.trim();

        if let Some(bad) = lhs.chars().find(|c| !c.is_ascii_hexdigit()) {
            return Err(CheatDecodeError::InvalidCharacter(bad));
        }
        if let Some(bad) = rhs.chars().find(|c| !c.is_ascii_hexdigit()) {
            return Err(CheatDecodeError::InvalidCharacter(bad));
        }
        if lhs.len() != 6 {
            return Err(CheatDecodeError::InvalidLength {
                expected: "6 hex address digits",
                actual: lhs.len(),
            });
        }
        if rhs.len() != 2 && rhs.len() != 4 {
            return Err(CheatDecodeError::InvalidLength {
                expected: "2 or 4 hex value digits",
                actual: rhs.len(),
            });
        }

        let addr = u32::from_str_radix(lhs, 16).map_err(|_| {
            CheatDecodeError::InvalidSyntax(format!("invalid MD PAR address '{lhs}'"))
        })?;
        let value = u16::from_str_radix(rhs, 16).map_err(|_| {
            CheatDecodeError::InvalidSyntax(format!("invalid MD PAR value '{rhs}'"))
        })?;
        let width = if rhs.len() == 4 {
            CheatWidth::U16
        } else {
            CheatWidth::U8
        };

        if addr > MD_ROM_MAX_ADDR && addr < MD_WORK_RAM_BASE {
            return Err(CheatDecodeError::InvalidSyntax(format!(
                "MD Pro Action Replay address 0x{addr:06X} out of ROM (0x000000..=0x3FFFFF) and 68k Work RAM (0xFF0000..=0xFFFFFF) ranges"
            )));
        }

        Ok((addr, value, width))
    }

    /// Decodes a Mega Drive Pro Action Replay code into one or two [`CheatKind`] entries
    /// (1 entry for 8/16-bit Work RAM writes and 8-bit ROM patches; 2 big-endian
    /// [`CheatKind::RomCompareReplace`] bytes for 16-bit ROM patches).
    pub fn decode_entries(code: &str) -> Result<Vec<CheatKind>, CheatDecodeError> {
        let (addr, value, width) = Self::decode_raw(code)?;
        if addr >= MD_WORK_RAM_BASE {
            Ok(vec![CheatKind::RamWrite {
                region_id: 0,
                addr: addr & MD_WORK_RAM_MASK,
                value: u32::from(value),
                width,
                compare: None,
            }])
        } else if width == CheatWidth::U16 {
            Ok(vec![
                CheatKind::RomCompareReplace {
                    addr,
                    value: (value >> 8) as u8,
                    compare: None,
                },
                CheatKind::RomCompareReplace {
                    addr: addr.wrapping_add(1) & 0x00FF_FFFF,
                    value: (value & 0xFF) as u8,
                    compare: None,
                },
            ])
        } else {
            Ok(vec![CheatKind::RomCompareReplace {
                addr,
                value: (value & 0xFF) as u8,
                compare: None,
            }])
        }
    }
}

impl CheatCodeDecoder for MdParDecoder {
    fn format_name(&self) -> &'static str {
        "MD Pro Action Replay"
    }

    fn decode(&self, code: &str) -> Result<CheatKind, CheatDecodeError> {
        let entries = Self::decode_entries(code)?;
        match entries.as_slice() {
            [single] => Ok(*single),
            many => Err(CheatDecodeError::InvalidSyntax(format!(
                "MD Pro Action Replay 16-bit ROM patch produced {} bytes; use MdParDecoder::decode_entries or CheatEngine::parse_and_add",
                many.len()
            ))),
        }
    }
}

/// Clean-room 6-character (`XXX-XXX`) and 9-character (`XXX-XXX-XXX`) Sega Master System /
/// Game Gear Game Genie decoder producing Copy-on-Write ROM compare-and-replace entries.
///
/// Wire layout (hex nibbles `n[0..6]` or `n[0..9]`):
/// - `value = (n[0] << 4) | n[1]`
/// - `addr = (((n[5] ^ 0xF) << 12) | (n[2] << 8) | (n[3] << 4) | n[4])` (must be `0x0000..=0xBFFF`,
///   covering all three 16 KiB SMS/GG cartridge ROM slots 0..=2)
/// - For 9-char codes: `raw_cmp = (n[6] << 4) | n[8]`; `compare = raw_cmp.rotate_right(2) ^ 0xBA`
///   (`n[7]` is validated as hex and ignored).
#[derive(Copy, Clone, Debug, Default)]
pub struct SmsGameGenieDecoder;

impl SmsGameGenieDecoder {
    fn decode_hex_nibble(c: char) -> Result<u8, CheatDecodeError> {
        match c {
            '0'..='9' => Ok((c as u8) - b'0'),
            'a'..='f' => Ok((c as u8) - b'a' + 10),
            'A'..='F' => Ok((c as u8) - b'A' + 10),
            other => Err(CheatDecodeError::InvalidCharacter(other)),
        }
    }
}

impl CheatCodeDecoder for SmsGameGenieDecoder {
    fn format_name(&self) -> &'static str {
        "SMS/GG Game Genie"
    }

    fn decode(&self, code: &str) -> Result<CheatKind, CheatDecodeError> {
        let chars: Vec<char> = code
            .trim()
            .chars()
            .filter(|&c| c != '-' && !c.is_ascii_whitespace())
            .collect();
        if chars.is_empty() {
            return Err(CheatDecodeError::EmptyCode);
        }
        if chars.len() != 6 && chars.len() != 9 {
            return Err(CheatDecodeError::InvalidLength {
                expected: "6 or 9",
                actual: chars.len(),
            });
        }

        let mut n = [0u8; 9];
        for (i, &ch) in chars.iter().enumerate() {
            n[i] = Self::decode_hex_nibble(ch)?;
        }

        let value = (n[0] << 4) | n[1];
        let raw_addr =
            ((n[5] as u16) << 12) | ((n[2] as u16) << 8) | ((n[3] as u16) << 4) | (n[4] as u16);
        let addr = raw_addr ^ 0xF000;
        if addr > SMS_ROM_MAX_ADDR {
            return Err(CheatDecodeError::InvalidSyntax(format!(
                "SMS/GG Game Genie ROM address 0x{addr:04X} out of cartridge ROM range (0x0000..=0xBFFF)"
            )));
        }

        let compare = if chars.len() == 9 {
            let raw_cmp = (n[6] << 4) | n[8];
            Some(raw_cmp.rotate_right(2) ^ 0xBA)
        } else {
            None
        };

        Ok(CheatKind::RomCompareReplace {
            addr: u32::from(addr),
            value,
            compare,
        })
    }
}

/// Clean-room 8-hex-digit Sega Master System / Game Gear Pro Action Replay decoder
/// (`00AAAA-VV` / `00AAAAVV`).
///
/// Format:
/// - Prefix byte MUST be `0x00`
/// - `AAAA`: 16-bit Z80 Work RAM address (`0xC000..=0xDFFF`), masked to 8 KiB offset `addr & 0x1FFF`
/// - `VV`: 8-bit value to write (`CheatKind::RamWrite`, `region_id = 0`, `CheatWidth::U8`)
#[derive(Copy, Clone, Debug, Default)]
pub struct SmsParDecoder;

impl CheatCodeDecoder for SmsParDecoder {
    fn format_name(&self) -> &'static str {
        "SMS/GG Pro Action Replay"
    }

    fn decode(&self, code: &str) -> Result<CheatKind, CheatDecodeError> {
        let hex: String = code
            .trim()
            .chars()
            .filter(|&c| c != '-' && !c.is_ascii_whitespace())
            .collect();
        if hex.is_empty() {
            return Err(CheatDecodeError::EmptyCode);
        }
        if let Some(bad) = hex.chars().find(|c| !c.is_ascii_hexdigit()) {
            return Err(CheatDecodeError::InvalidCharacter(bad));
        }
        if hex.len() != 8 {
            return Err(CheatDecodeError::InvalidLength {
                expected: "8 hex digits",
                actual: hex.len(),
            });
        }

        let raw = u32::from_str_radix(&hex, 16).map_err(|_| {
            CheatDecodeError::InvalidSyntax(format!("invalid SMS/GG PAR hex '{code}'"))
        })?;
        let prefix = ((raw >> 24) & 0xFF) as u8;
        if prefix != 0x00 {
            return Err(CheatDecodeError::InvalidSyntax(format!(
                "SMS/GG Pro Action Replay prefix must be 0x00 (got 0x{prefix:02X})"
            )));
        }

        let addr16 = ((raw >> 8) & 0xFFFF) as u16;
        if !(SMS_WORK_RAM_START..=SMS_WORK_RAM_END).contains(&addr16) {
            return Err(CheatDecodeError::InvalidSyntax(format!(
                "SMS/GG Pro Action Replay address 0x{addr16:04X} out of Work RAM range (0xC000..=0xDFFF)"
            )));
        }

        let value = raw & 0xFF;
        Ok(CheatKind::RamWrite {
            region_id: 0,
            addr: u32::from(addr16 & SMS_WORK_RAM_MASK),
            value,
            width: CheatWidth::U8,
            compare: None,
        })
    }
}

/// SNK Neo Geo 64 KiB 68000 Work RAM (`0x100000..=0x10FFFF`) cheat region (`region_id = 0`).
pub const NEOGEO_CHEAT_REGION_M68K_WRAM: u8 = 0;

/// SNK Neo Geo 2 KiB Z80 Sound RAM (`0xF800..=0xFFFF`) cheat region (`region_id = 1`).
pub const NEOGEO_CHEAT_REGION_Z80_RAM: u8 = 1;

/// Base 24-bit 68000 bus address of Neo Geo 64 KiB Work RAM (`0x100000..=0x10FFFF`).
pub const NEOGEO_WORK_RAM_BASE: u32 = 0x0010_0000;

/// Upper inclusive 24-bit 68000 bus address of Neo Geo 64 KiB Work RAM (`0x10FFFF`).
pub const NEOGEO_WORK_RAM_END: u32 = 0x0010_FFFF;

/// Mask converting Neo Geo 68000 Work RAM addresses (`0x100000..=0x10FFFF`) into 64 KiB offsets.
pub const NEOGEO_WORK_RAM_MASK: u32 = 0x0000_FFFF;

/// Base 16-bit Z80 bus address of Neo Geo 2 KiB Sound RAM (`0xF800..=0xFFFF`).
pub const NEOGEO_Z80_RAM_BASE: u32 = 0x0000_F800;

/// Upper inclusive 16-bit Z80 bus address of Neo Geo 2 KiB Sound RAM (`0xFFFF`).
pub const NEOGEO_Z80_RAM_END: u32 = 0x0000_FFFF;

/// Mask converting Neo Geo Z80 Sound RAM addresses (`0xF800..=0xFFFF`) into 2 KiB offsets.
pub const NEOGEO_Z80_RAM_MASK: u32 = 0x0000_07FF;

/// Capcom CPS-1 / CPS-2 64 KiB 68000 Work RAM (`0xFF0000..=0xFFFFFF`) cheat region (`region_id = 0`).
pub const CPS_CHEAT_REGION_M68K_WRAM: u8 = 0;

/// Capcom CPS-1 / CPS-2 Z80 Sound RAM (`region_id = 1`: CPS-1 2 KiB `$D000..=$D7FF`,
/// CPS-1 QSound / CPS-2 4 KiB `$C000..=$CFFF` / `$F000..=$FFFF`, or 0-based `$0000..=$0FFF`).
pub const CPS_CHEAT_REGION_Z80_RAM: u8 = 1;

/// Base 24-bit 68000 bus address of CPS-1 / CPS-2 64 KiB Work RAM (`0xFF0000..=0xFFFFFF`).
pub const CPS_WORK_RAM_BASE: u32 = 0x00FF_0000;

/// Upper inclusive 24-bit 68000 bus address of CPS-1 / CPS-2 64 KiB Work RAM (`0xFFFFFF`).
pub const CPS_WORK_RAM_END: u32 = 0x00FF_FFFF;

/// Mask converting CPS-1 / CPS-2 68000 Work RAM addresses (`0xFF0000..=0xFFFFFF`) into 64 KiB offsets.
pub const CPS_WORK_RAM_MASK: u32 = 0x0000_FFFF;

/// Mask converting CPS-1 / CPS-2 Z80 Sound RAM addresses into 4 KiB offsets (`0x0000..=0x0FFF`).
pub const CPS_Z80_RAM_MASK: u32 = 0x0000_0FFF;

/// Bandai WonderSwan / Color Internal RAM (`0x0000..=0xFFFF`: 16 KiB Mono / 64 KiB Color) cheat
/// region (`region_id = 0`).
pub const WS_CHEAT_REGION_RAM: u8 = 0;

/// Bandai WonderSwan / Color Cartridge SRAM (`0x10000..=0x1FFFF` -> `0x0000..=0xFFFF`) cheat
/// region (`region_id = 1`).
pub const WS_CHEAT_REGION_SRAM: u8 = 1;

/// Mask covering WonderSwan / Color 64 KiB Internal RAM (`0x0000..=0xFFFF`).
pub const WS_RAM_MASK: u32 = 0x0000_FFFF;

/// Base 20-bit bus address of WonderSwan / Color Cartridge SRAM (`0x10000..=0x1FFFF`).
pub const WS_SRAM_BASE: u32 = 0x0001_0000;

/// Upper inclusive 20-bit bus address of WonderSwan / Color Cartridge SRAM (`0x1FFFF`).
pub const WS_SRAM_END: u32 = 0x0001_FFFF;

/// Mask converting WonderSwan / Color Cartridge SRAM addresses into 64 KiB offsets (`0x0000..=0xFFFF`).
pub const WS_SRAM_MASK: u32 = 0x0000_FFFF;

/// SNK Neo Geo Pocket / Color 12 KiB TLCS-900H Main RAM (`0x004000..=0x006FFF`) cheat region
/// (`region_id = 0`).
pub const NGP_CHEAT_REGION_MAIN_RAM: u8 = 0;

/// SNK Neo Geo Pocket / Color 4 KiB Z80 Shared Sound RAM (`0x007000..=0x007FFF`) cheat region
/// (`region_id = 1`).
pub const NGP_CHEAT_REGION_Z80_RAM: u8 = 1;

/// Base 24-bit bus address of Neo Geo Pocket 12 KiB Main RAM (`0x004000..=0x006FFF`).
pub const NGP_MAIN_RAM_BASE: u32 = 0x0000_4000;

/// Upper inclusive 24-bit bus address of Neo Geo Pocket 12 KiB Main RAM (`0x006FFF`).
pub const NGP_MAIN_RAM_END: u32 = 0x0000_6FFF;

/// Upper inclusive 0-based byte offset within Neo Geo Pocket 12 KiB Main RAM (`0x0000..=0x2FFF`).
pub const NGP_MAIN_RAM_MAX_OFFSET: u32 = 0x0000_2FFF;

/// Base 24-bit bus address of Neo Geo Pocket 4 KiB Z80 Shared Sound RAM (`0x007000..=0x007FFF`).
pub const NGP_Z80_RAM_BASE: u32 = 0x0000_7000;

/// Upper inclusive 24-bit bus address of Neo Geo Pocket 4 KiB Z80 Shared Sound RAM (`0x007FFF`).
pub const NGP_Z80_RAM_END: u32 = 0x0000_7FFF;

/// Mask converting Neo Geo Pocket Z80 Shared Sound RAM addresses into 4 KiB offsets (`0x0000..=0x0FFF`).
pub const NGP_Z80_RAM_MASK: u32 = 0x0000_0FFF;

/// Nintendo Virtual Boy 64 KiB V810 Work RAM (`0x05000000..=0x0500FFFF`) cheat region
/// (`region_id = 0`).
pub const VB_CHEAT_REGION_WRAM: u8 = 0;

/// Nintendo Virtual Boy Cartridge Battery SRAM (`0x06000000..=0x0600FFFF`) cheat region
/// (`region_id = 1`).
pub const VB_CHEAT_REGION_SRAM: u8 = 1;

/// Base 32-bit V810 bus address of Virtual Boy 64 KiB Work RAM (`0x05000000..=0x0500FFFF`).
pub const VB_WRAM_BASE: u32 = 0x0500_0000;

/// Upper inclusive 32-bit V810 bus address of Virtual Boy 64 KiB Work RAM (`0x0500FFFF`).
pub const VB_WRAM_END: u32 = 0x0500_FFFF;

/// Mask converting Virtual Boy Work RAM addresses into 64 KiB offsets (`0x0000..=0xFFFF`).
pub const VB_WRAM_MASK: u32 = 0x0000_FFFF;

/// Base 32-bit V810 bus address of Virtual Boy Cartridge SRAM (`0x06000000..=0x0600FFFF`).
pub const VB_SRAM_BASE: u32 = 0x0600_0000;

/// Upper inclusive 32-bit V810 bus address of Virtual Boy Cartridge SRAM (`0x0600FFFF`).
pub const VB_SRAM_END: u32 = 0x0600_FFFF;

/// Mask converting Virtual Boy Cartridge SRAM addresses into 64 KiB offsets (`0x0000..=0xFFFF`).
pub const VB_SRAM_MASK: u32 = 0x0000_FFFF;

fn parse_m68k_z80_hex(s: &str) -> Result<(u32, usize), CheatDecodeError> {
    let trimmed = s.trim();
    let hex = trimmed
        .strip_prefix('$')
        .or_else(|| trimmed.strip_prefix("0x"))
        .or_else(|| trimmed.strip_prefix("0X"))
        .unwrap_or(trimmed);
    if hex.is_empty() {
        return Err(CheatDecodeError::InvalidSyntax(format!(
            "empty hex value '{s}'"
        )));
    }
    if let Some(bad) = hex.chars().find(|c| !c.is_ascii_hexdigit()) {
        return Err(CheatDecodeError::InvalidCharacter(bad));
    }
    if hex.len() > 8 {
        return Err(CheatDecodeError::InvalidLength {
            expected: "1..=8 hex digits",
            actual: hex.len(),
        });
    }
    let val = u32::from_str_radix(hex, 16)
        .map_err(|_| CheatDecodeError::InvalidSyntax(format!("invalid hex '{s}'")))?;
    Ok((val, hex.len()))
}

fn parse_explicit_cheat_width(s: &str) -> Option<CheatWidth> {
    match s.trim() {
        "1" | "8" | "u8" | "U8" => Some(CheatWidth::U8),
        "2" | "16" | "u16" | "U16" => Some(CheatWidth::U16),
        "4" | "32" | "u32" | "U32" => Some(CheatWidth::U32),
        _ => None,
    }
}

fn infer_width_from_hex_len(len: usize) -> Result<CheatWidth, CheatDecodeError> {
    match len {
        1..=2 => Ok(CheatWidth::U8),
        3..=4 => Ok(CheatWidth::U16),
        5..=8 => Ok(CheatWidth::U32),
        other => Err(CheatDecodeError::InvalidLength {
            expected: "1..=8 hex digits",
            actual: other,
        }),
    }
}

fn validate_value_for_width(
    val: u32,
    width: CheatWidth,
    label: &str,
) -> Result<(), CheatDecodeError> {
    match width {
        CheatWidth::U8 if val > u32::from(u8::MAX) => Err(CheatDecodeError::InvalidSyntax(
            format!("{label} 0x{val:X} exceeds 8-bit width (0x00..=0xFF)"),
        )),
        CheatWidth::U16 if val > u32::from(u16::MAX) => Err(CheatDecodeError::InvalidSyntax(
            format!("{label} 0x{val:X} exceeds 16-bit width (0x0000..=0xFFFF)"),
        )),
        _ => Ok(()),
    }
}

struct TwoRegionRawSpec {
    system_name: &'static str,
    primary_label: &'static str,
    secondary_tag: &'static str,
    primary_range_desc: &'static str,
    secondary_range_desc: &'static str,
    resolve_primary: fn(u32) -> Option<(u8, u32)>,
    resolve_secondary: fn(u32) -> Option<u32>,
}

fn decode_two_region_raw_cheat(
    code: &str,
    spec: &TwoRegionRawSpec,
) -> Result<CheatKind, CheatDecodeError> {
    let trimmed = code.trim();
    if trimmed.is_empty() {
        return Err(CheatDecodeError::EmptyCode);
    }

    let system_name = spec.system_name;
    let primary_label = spec.primary_label;
    let sec_tag = spec.secondary_tag;
    let primary_range_desc = spec.primary_range_desc;
    let secondary_range_desc = spec.secondary_range_desc;

    if !trimmed.contains(':') {
        if let Some((lhs, rhs)) = trimmed.split_once('=') {
            if rhs.contains('=') {
                return Err(CheatDecodeError::InvalidSyntax(format!(
                    "invalid {system_name} cheat '{code}': unexpected multiple '=' separators"
                )));
            }
            let (raw_addr, _) = parse_m68k_z80_hex(lhs)?;
            let (value, v_len) = parse_m68k_z80_hex(rhs)?;
            let width = infer_width_from_hex_len(v_len)?;
            let Some((region_id, addr)) = (spec.resolve_primary)(raw_addr) else {
                return Err(CheatDecodeError::InvalidSyntax(format!(
                    "{system_name} {primary_label} address 0x{raw_addr:06X} out of range ({primary_range_desc})"
                )));
            };
            return Ok(CheatKind::RamWrite {
                region_id,
                addr,
                value,
                width,
                compare: None,
            });
        }

        if let Some((lhs, rhs)) = trimmed.split_once('-') {
            if rhs.contains('-') {
                return Err(CheatDecodeError::UnsupportedFormat(trimmed.to_string()));
            }
            let (raw_addr, _) = parse_m68k_z80_hex(lhs)?;
            let (value, v_len) = parse_m68k_z80_hex(rhs)?;
            let width = infer_width_from_hex_len(v_len)?;
            let Some((region_id, addr)) = (spec.resolve_primary)(raw_addr) else {
                return Err(CheatDecodeError::InvalidSyntax(format!(
                    "{system_name} {primary_label} address 0x{raw_addr:06X} out of range ({primary_range_desc})"
                )));
            };
            return Ok(CheatKind::RamWrite {
                region_id,
                addr,
                value,
                width,
                compare: None,
            });
        }

        // Contiguous 8-hex `AAAAAAVV` shorthand (e.g. `10010099` / `FF010099` / `00410099`).
        if trimmed.len() == 8 && trimmed.chars().all(|c| c.is_ascii_hexdigit()) {
            let raw = u32::from_str_radix(trimmed, 16).map_err(|_| {
                CheatDecodeError::InvalidSyntax(format!("invalid {system_name} hex '{code}'"))
            })?;
            let raw_addr = (raw >> 8) & 0x00FF_FFFF;
            let value = raw & 0xFF;
            let Some((region_id, addr)) = (spec.resolve_primary)(raw_addr) else {
                return Err(CheatDecodeError::InvalidSyntax(format!(
                    "{system_name} {primary_label} address 0x{raw_addr:06X} out of range ({primary_range_desc})"
                )));
            };
            return Ok(CheatKind::RamWrite {
                region_id,
                addr,
                value,
                width: CheatWidth::U8,
                compare: None,
            });
        }

        return Err(CheatDecodeError::UnsupportedFormat(trimmed.to_string()));
    }

    let (main_part, eq_compare) = if let Some((lhs, rhs)) = trimmed.split_once('=') {
        if rhs.contains('=') || rhs.contains(':') {
            return Err(CheatDecodeError::InvalidSyntax(format!(
                "invalid compare suffix in {system_name} cheat '{code}'"
            )));
        }
        (lhs, Some(parse_m68k_z80_hex(rhs)?))
    } else {
        (trimmed, None)
    };

    let decode_mid_last = |region_id: u8, addr: u32, mid: &str, last: &str| {
        if let Some(width) = parse_explicit_cheat_width(mid) {
            let (value, _) = parse_m68k_z80_hex(last)?;
            validate_value_for_width(value, width, "value")?;
            let compare = match eq_compare {
                Some((c, _)) => {
                    validate_value_for_width(c, width, "compare")?;
                    Some(c)
                }
                None => None,
            };
            Ok(CheatKind::RamWrite {
                region_id,
                addr,
                value,
                width,
                compare,
            })
        } else if eq_compare.is_none() {
            let (value, v_len) = parse_m68k_z80_hex(mid)?;
            let (cmp, c_len) = parse_m68k_z80_hex(last)?;
            let width = infer_width_from_hex_len(v_len.max(c_len))?;
            Ok(CheatKind::RamWrite {
                region_id,
                addr,
                value,
                width,
                compare: Some(cmp),
            })
        } else {
            Err(CheatDecodeError::InvalidSyntax(format!(
                "invalid width '{mid}' (expected 8/16/32 or 1/2/4)"
            )))
        }
    };

    let parts: Vec<&str> = main_part.split(':').map(str::trim).collect();
    match parts.as_slice() {
        [tag, a, v] if tag.eq_ignore_ascii_case("rom") => {
            let (addr, _) = parse_m68k_z80_hex(a)?;
            let (val_u32, _) = parse_m68k_z80_hex(v)?;
            let value = u8::try_from(val_u32).map_err(|_| {
                CheatDecodeError::InvalidSyntax(String::from(
                    "ROM cheat replacement value must fit in u8 (00..=FF)",
                ))
            })?;
            let compare = match eq_compare {
                Some((c, _)) => Some(u8::try_from(c).map_err(|_| {
                    CheatDecodeError::InvalidSyntax(String::from(
                        "ROM cheat compare value must fit in u8 (00..=FF)",
                    ))
                })?),
                None => None,
            };
            Ok(CheatKind::RomCompareReplace {
                addr,
                value,
                compare,
            })
        }
        [tag, a, sz, v] if tag.eq_ignore_ascii_case("rom") => {
            if parse_explicit_cheat_width(sz) != Some(CheatWidth::U8) {
                return Err(CheatDecodeError::InvalidSyntax(String::from(
                    "ROM compare-and-replace cheat width must be 8-bit (1/8/u8)",
                )));
            }
            let (addr, _) = parse_m68k_z80_hex(a)?;
            let (val_u32, _) = parse_m68k_z80_hex(v)?;
            let value = u8::try_from(val_u32).map_err(|_| {
                CheatDecodeError::InvalidSyntax(String::from(
                    "ROM cheat replacement value must fit in u8 (00..=FF)",
                ))
            })?;
            let compare = match eq_compare {
                Some((c, _)) => Some(u8::try_from(c).map_err(|_| {
                    CheatDecodeError::InvalidSyntax(String::from(
                        "ROM cheat compare value must fit in u8 (00..=FF)",
                    ))
                })?),
                None => None,
            };
            Ok(CheatKind::RomCompareReplace {
                addr,
                value,
                compare,
            })
        }
        [tag, a] if tag.eq_ignore_ascii_case(sec_tag) => {
            let Some((value, v_len)) = eq_compare else {
                return Err(CheatDecodeError::InvalidSyntax(format!(
                    "missing value in {system_name} {sec_tag} cheat '{code}'"
                )));
            };
            let (raw_addr, _) = parse_m68k_z80_hex(a)?;
            let Some(addr) = (spec.resolve_secondary)(raw_addr) else {
                return Err(CheatDecodeError::InvalidSyntax(format!(
                    "{system_name} {sec_tag} address 0x{raw_addr:04X} out of range ({secondary_range_desc})"
                )));
            };
            let width = infer_width_from_hex_len(v_len)?;
            Ok(CheatKind::RamWrite {
                region_id: 1,
                addr,
                value,
                width,
                compare: None,
            })
        }
        [tag, a, v] if tag.eq_ignore_ascii_case(sec_tag) => {
            let (raw_addr, _) = parse_m68k_z80_hex(a)?;
            let Some(addr) = (spec.resolve_secondary)(raw_addr) else {
                return Err(CheatDecodeError::InvalidSyntax(format!(
                    "{system_name} {sec_tag} address 0x{raw_addr:04X} out of range ({secondary_range_desc})"
                )));
            };
            let (value, v_len) = parse_m68k_z80_hex(v)?;
            let (width, compare) = match eq_compare {
                Some((cmp, c_len)) => (infer_width_from_hex_len(v_len.max(c_len))?, Some(cmp)),
                None => (infer_width_from_hex_len(v_len)?, None),
            };
            Ok(CheatKind::RamWrite {
                region_id: 1,
                addr,
                value,
                width,
                compare,
            })
        }
        [tag, a, mid, last] if tag.eq_ignore_ascii_case(sec_tag) => {
            let (raw_addr, _) = parse_m68k_z80_hex(a)?;
            let Some(addr) = (spec.resolve_secondary)(raw_addr) else {
                return Err(CheatDecodeError::InvalidSyntax(format!(
                    "{system_name} {sec_tag} address 0x{raw_addr:04X} out of range ({secondary_range_desc})"
                )));
            };
            decode_mid_last(1, addr, mid, last)
        }
        [a, v] => {
            let (raw_addr, _) = parse_m68k_z80_hex(a)?;
            let Some((region_id, addr)) = (spec.resolve_primary)(raw_addr) else {
                return Err(CheatDecodeError::InvalidSyntax(format!(
                    "{system_name} {primary_label} address 0x{raw_addr:06X} out of range ({primary_range_desc})"
                )));
            };
            let (value, v_len) = parse_m68k_z80_hex(v)?;
            let (width, compare) = match eq_compare {
                Some((cmp, c_len)) => (infer_width_from_hex_len(v_len.max(c_len))?, Some(cmp)),
                None => (infer_width_from_hex_len(v_len)?, None),
            };
            Ok(CheatKind::RamWrite {
                region_id,
                addr,
                value,
                width,
                compare,
            })
        }
        [a, mid, last] => {
            let (raw_addr, _) = parse_m68k_z80_hex(a)?;
            let Some((region_id, addr)) = (spec.resolve_primary)(raw_addr) else {
                return Err(CheatDecodeError::InvalidSyntax(format!(
                    "{system_name} {primary_label} address 0x{raw_addr:06X} out of range ({primary_range_desc})"
                )));
            };
            decode_mid_last(region_id, addr, mid, last)
        }
        [r, a, mid, last] => {
            let (reg_u32, _) = parse_m68k_z80_hex(r)?;
            let region_id = u8::try_from(reg_u32).map_err(|_| {
                CheatDecodeError::InvalidSyntax(String::from("region_id must fit in u8"))
            })?;
            let (raw_addr, _) = parse_m68k_z80_hex(a)?;
            let addr = match region_id {
                0 => match (spec.resolve_primary)(raw_addr) {
                    Some((0, off)) => off,
                    _ => {
                        return Err(CheatDecodeError::InvalidSyntax(format!(
                            "{system_name} {primary_label} address 0x{raw_addr:06X} out of range ({primary_range_desc})"
                        )));
                    }
                },
                1 => (spec.resolve_secondary)(raw_addr).ok_or_else(|| {
                    CheatDecodeError::InvalidSyntax(format!(
                        "{system_name} {sec_tag} address 0x{raw_addr:04X} out of range ({secondary_range_desc})"
                    ))
                })?,
                other => {
                    return Err(CheatDecodeError::InvalidSyntax(format!(
                        "unsupported {system_name} cheat region {other} (expected 0 = {primary_label} or 1 = {sec_tag})"
                    )));
                }
            };
            decode_mid_last(region_id, addr, mid, last)
        }
        _ => Err(CheatDecodeError::InvalidSyntax(format!(
            "invalid {system_name} cheat syntax '{code}' (expected ADDR:VAL, ADDR=VAL, ADDR-VAL, ADDR:VAL:CMP, ADDR:SIZE:VAL[=CMP], {sec_tag}:ADDR:VAL[=CMP], REGION:ADDR:SIZE:VAL[=CMP], or ROM:ADDR:VAL[=CMP])"
        ))),
    }
}

/// Clean-room SNK Neo Geo (AES / MVS) cheat decoder for 68000 Work RAM and Z80 Sound RAM.
///
/// Supported address ranges & normalization:
/// - **68000 Work RAM** (`region_id = 0`, 64 KiB): `$100000..=$10FFFF` or 16-bit offset
///   `$0000..=$FFFF` -> normalized to `$0000..=$FFFF`.
/// - **Z80 Sound RAM** (`region_id = 1`, 2 KiB): `$F800..=$FFFF` or 11-bit offset
///   `$0000..=$07FF` -> normalized to `$0000..=$07FF` (via `1:ADDR:SIZE:VAL[=CMP]`,
///   `1:ADDR:VAL:CMP`, or `Z80:ADDR:VAL[=CMP]`).
/// - **Raw syntax**: `ADDR:VAL`, `ADDR=VAL`, `ADDR-VAL`, `ADDR:VAL:CMP`, `ADDR:VAL=CMP`,
///   `ADDR:SIZE:VAL[=CMP]`, `REGION:ADDR:SIZE:VAL[=CMP]`, `8-hex AAAAAAVV`, and `ROM:ADDR:VAL[=CMP]`
///   supporting 8/16/32-bit writes (`U8` / `U16` / `U32`).
#[derive(Copy, Clone, Debug, Default)]
pub struct NeoGeoCheatDecoder;

impl NeoGeoCheatDecoder {
    /// Resolves a Neo Geo 68000 Work RAM bus address (`0x100000..=0x10FFFF`) or 16-bit offset
    /// (`0x0000..=0xFFFF`) into `(NEOGEO_CHEAT_REGION_M68K_WRAM, offset_16bit)`.
    #[inline]
    pub const fn resolve_ram_address(raw_addr: u32) -> Option<(u8, u32)> {
        if raw_addr >= NEOGEO_WORK_RAM_BASE && raw_addr <= NEOGEO_WORK_RAM_END {
            Some((
                NEOGEO_CHEAT_REGION_M68K_WRAM,
                raw_addr & NEOGEO_WORK_RAM_MASK,
            ))
        } else if raw_addr <= NEOGEO_WORK_RAM_MASK {
            Some((NEOGEO_CHEAT_REGION_M68K_WRAM, raw_addr))
        } else {
            None
        }
    }

    /// Resolves a Neo Geo Z80 Sound RAM bus address (`0xF800..=0xFFFF`) or 11-bit offset
    /// (`0x0000..=0x07FF`) into a 2 KiB bank offset (`0x0000..=0x07FF`).
    #[inline]
    pub const fn resolve_z80_ram_address(raw_addr: u32) -> Option<u32> {
        if raw_addr >= NEOGEO_Z80_RAM_BASE && raw_addr <= NEOGEO_Z80_RAM_END {
            Some(raw_addr & NEOGEO_Z80_RAM_MASK)
        } else if raw_addr <= NEOGEO_Z80_RAM_MASK {
            Some(raw_addr)
        } else {
            None
        }
    }
}

impl CheatCodeDecoder for NeoGeoCheatDecoder {
    fn format_name(&self) -> &'static str {
        "Neo Geo Raw RAM"
    }

    fn decode(&self, code: &str) -> Result<CheatKind, CheatDecodeError> {
        const SPEC: TwoRegionRawSpec = TwoRegionRawSpec {
            system_name: "Neo Geo",
            primary_label: "68k WRAM",
            secondary_tag: "Z80",
            primary_range_desc: "0x100000..=0x10FFFF or 0x0000..=0xFFFF",
            secondary_range_desc: "0xF800..=0xFFFF or 0x0000..=0x07FF",
            resolve_primary: NeoGeoCheatDecoder::resolve_ram_address,
            resolve_secondary: NeoGeoCheatDecoder::resolve_z80_ram_address,
        };
        decode_two_region_raw_cheat(code, &SPEC)
    }
}

/// Clean-room Capcom CPS-1 / CPS-2 cheat decoder for 68000 Work RAM and Z80 Sound RAM.
///
/// Supported address ranges & normalization:
/// - **68000 Work RAM** (`region_id = 0`, 64 KiB): `$FF0000..=$FFFFFF` or 16-bit offset
///   `$0000..=$FFFF` -> normalized to `$0000..=$FFFF`.
/// - **Z80 Sound RAM** (`region_id = 1`): CPS-1 2 KiB `$D000..=$D7FF` -> `$0000..=$07FF`,
///   CPS-1 QSound / CPS-2 4 KiB `$C000..=$CFFF` / `$F000..=$FFFF` -> `$0000..=$0FFF`, or direct
///   0-based `$0000..=$0FFF` (via `1:ADDR:SIZE:VAL[=CMP]`, `1:ADDR:VAL:CMP`, or `Z80:ADDR:VAL[=CMP]`).
/// - **Raw syntax**: `ADDR:VAL`, `ADDR=VAL`, `ADDR-VAL`, `ADDR:VAL:CMP`, `ADDR:VAL=CMP`,
///   `ADDR:SIZE:VAL[=CMP]`, `REGION:ADDR:SIZE:VAL[=CMP]`, `8-hex AAAAAAVV`, and `ROM:ADDR:VAL[=CMP]`
///   supporting 8/16/32-bit writes (`U8` / `U16` / `U32`).
#[derive(Copy, Clone, Debug, Default)]
pub struct CpsCheatDecoder;

impl CpsCheatDecoder {
    /// Resolves a CPS-1 / CPS-2 68000 Work RAM bus address (`0xFF0000..=0xFFFFFF`) or 16-bit
    /// offset (`0x0000..=0xFFFF`) into `(CPS_CHEAT_REGION_M68K_WRAM, offset_16bit)`.
    #[inline]
    pub const fn resolve_ram_address(raw_addr: u32) -> Option<(u8, u32)> {
        if raw_addr >= CPS_WORK_RAM_BASE && raw_addr <= CPS_WORK_RAM_END {
            Some((CPS_CHEAT_REGION_M68K_WRAM, raw_addr & CPS_WORK_RAM_MASK))
        } else if raw_addr <= CPS_WORK_RAM_MASK {
            Some((CPS_CHEAT_REGION_M68K_WRAM, raw_addr))
        } else {
            None
        }
    }

    /// Resolves a CPS-1 / CPS-2 Z80 Sound RAM bus address (`0xD000..=0xD7FF`, `0xC000..=0xCFFF`,
    /// `0xF000..=0xFFFF`) or 12-bit offset (`0x0000..=0x0FFF`) into a Sound RAM offset.
    #[inline]
    pub const fn resolve_z80_ram_address(raw_addr: u32) -> Option<u32> {
        if raw_addr >= 0x0000_D000 && raw_addr <= 0x0000_D7FF {
            Some(raw_addr & 0x0000_07FF)
        } else if (raw_addr >= 0x0000_C000 && raw_addr <= 0x0000_CFFF)
            || (raw_addr >= 0x0000_F000 && raw_addr <= 0x0000_FFFF)
        {
            Some(raw_addr & CPS_Z80_RAM_MASK)
        } else if raw_addr <= CPS_Z80_RAM_MASK {
            Some(raw_addr)
        } else {
            None
        }
    }
}

impl CheatCodeDecoder for CpsCheatDecoder {
    fn format_name(&self) -> &'static str {
        "CPS Raw RAM"
    }

    fn decode(&self, code: &str) -> Result<CheatKind, CheatDecodeError> {
        const SPEC: TwoRegionRawSpec = TwoRegionRawSpec {
            system_name: "CPS",
            primary_label: "68k WRAM",
            secondary_tag: "Z80",
            primary_range_desc: "0xFF0000..=0xFFFFFF or 0x0000..=0xFFFF",
            secondary_range_desc:
                "0xD000..=0xD7FF, 0xC000..=0xCFFF, 0xF000..=0xFFFF, or 0x0000..=0x0FFF",
            resolve_primary: CpsCheatDecoder::resolve_ram_address,
            resolve_secondary: CpsCheatDecoder::resolve_z80_ram_address,
        };
        decode_two_region_raw_cheat(code, &SPEC)
    }
}

/// Clean-room Bandai WonderSwan / Color cheat decoder for Internal RAM and Cartridge SRAM.
///
/// Matches Web `apps/web/src/abi/cheats.ts::WsCheatDecoder` 1:1:
/// - **Internal RAM** (`region_id = 0`, 16 KiB Mono / 64 KiB Color): `$0000..=$FFFF` -> `$0000..=$FFFF`.
/// - **Cartridge SRAM** (`region_id = 1`, 64 KiB): `$10000..=$1FFFF` or `SRAM:$0000..=$FFFF` /
///   `1:$0000..=$FFFF` -> normalized to `$0000..=$FFFF`.
/// - **Raw syntax**: `ADDR:VAL`, `ADDR=VAL`, `ADDR-VAL`, `ADDR:VAL:CMP`, `ADDR:VAL=CMP`,
///   `ADDR:SIZE:VAL[=CMP]`, `SRAM:ADDR:VAL[=CMP]`, `REGION:ADDR:SIZE:VAL[=CMP]`, `8-hex AAAAAAVV`,
///   and `ROM:ADDR:VAL[=CMP]` supporting 8/16/32-bit writes (`U8` / `U16` / `U32`).
#[derive(Copy, Clone, Debug, Default)]
pub struct WsCheatDecoder;

impl WsCheatDecoder {
    /// Resolves a WonderSwan Internal RAM (`0x0000..=0xFFFF`) or Cartridge SRAM
    /// (`0x10000..=0x1FFFF`) address into `(region_id, offset_16bit)`.
    #[inline]
    pub const fn resolve_ram_address(raw_addr: u32) -> Option<(u8, u32)> {
        if raw_addr <= WS_RAM_MASK {
            Some((WS_CHEAT_REGION_RAM, raw_addr))
        } else if raw_addr >= WS_SRAM_BASE && raw_addr <= WS_SRAM_END {
            Some((WS_CHEAT_REGION_SRAM, raw_addr & WS_SRAM_MASK))
        } else {
            None
        }
    }

    /// Resolves a WonderSwan Cartridge SRAM bus address (`0x10000..=0x1FFFF`) or 16-bit offset
    /// (`0x0000..=0xFFFF`) into a 64 KiB SRAM offset (`0x0000..=0xFFFF`).
    #[inline]
    pub const fn resolve_sram_address(raw_addr: u32) -> Option<u32> {
        if raw_addr >= WS_SRAM_BASE && raw_addr <= WS_SRAM_END {
            Some(raw_addr & WS_SRAM_MASK)
        } else if raw_addr <= WS_SRAM_MASK {
            Some(raw_addr)
        } else {
            None
        }
    }
}

impl CheatCodeDecoder for WsCheatDecoder {
    fn format_name(&self) -> &'static str {
        "WonderSwan Raw RAM"
    }

    fn decode(&self, code: &str) -> Result<CheatKind, CheatDecodeError> {
        const SPEC: TwoRegionRawSpec = TwoRegionRawSpec {
            system_name: "WonderSwan",
            primary_label: "RAM",
            secondary_tag: "SRAM",
            primary_range_desc: "0x0000..=0xFFFF (Internal RAM) or 0x10000..=0x1FFFF (Cart SRAM)",
            secondary_range_desc: "0x10000..=0x1FFFF or 0x0000..=0xFFFF",
            resolve_primary: WsCheatDecoder::resolve_ram_address,
            resolve_secondary: WsCheatDecoder::resolve_sram_address,
        };
        decode_two_region_raw_cheat(code, &SPEC)
    }
}

/// Clean-room SNK Neo Geo Pocket / Color cheat decoder for TLCS-900H Main RAM and Z80 Shared RAM.
///
/// Matches Web `apps/web/src/abi/cheats.ts::NgpCheatDecoder` 1:1:
/// - **Main RAM** (`region_id = 0`, 12 KiB): `$004000..=$006FFF` or `$0000..=$2FFF` -> `$0000..=$2FFF`.
/// - **Z80 Shared Sound RAM** (`region_id = 1`, 4 KiB): `$007000..=$007FFF` or `Z80:$0000..=$0FFF` /
///   `1:$0000..=$0FFF` -> normalized to `$0000..=$0FFF`.
/// - **Raw syntax**: `ADDR:VAL`, `ADDR=VAL`, `ADDR-VAL`, `ADDR:VAL:CMP`, `ADDR:VAL=CMP`,
///   `ADDR:SIZE:VAL[=CMP]`, `Z80:ADDR:VAL[=CMP]`, `REGION:ADDR:SIZE:VAL[=CMP]`, `8-hex AAAAAAVV`,
///   and `ROM:ADDR:VAL[=CMP]` supporting 8/16/32-bit writes (`U8` / `U16` / `U32`).
#[derive(Copy, Clone, Debug, Default)]
pub struct NgpCheatDecoder;

impl NgpCheatDecoder {
    /// Resolves a Neo Geo Pocket Main RAM (`0x004000..=0x006FFF` or `0x0000..=0x2FFF`) or Z80
    /// Shared Sound RAM (`0x007000..=0x007FFF`) address into `(region_id, offset)`.
    #[inline]
    pub const fn resolve_ram_address(raw_addr: u32) -> Option<(u8, u32)> {
        if raw_addr >= NGP_MAIN_RAM_BASE && raw_addr <= NGP_MAIN_RAM_END {
            Some((NGP_CHEAT_REGION_MAIN_RAM, raw_addr - NGP_MAIN_RAM_BASE))
        } else if raw_addr <= NGP_MAIN_RAM_MAX_OFFSET {
            Some((NGP_CHEAT_REGION_MAIN_RAM, raw_addr))
        } else if raw_addr >= NGP_Z80_RAM_BASE && raw_addr <= NGP_Z80_RAM_END {
            Some((NGP_CHEAT_REGION_Z80_RAM, raw_addr - NGP_Z80_RAM_BASE))
        } else {
            None
        }
    }

    /// Resolves a Neo Geo Pocket Z80 Shared Sound RAM bus address (`0x007000..=0x007FFF`) or
    /// 12-bit offset (`0x0000..=0x0FFF`) into a 4 KiB offset (`0x0000..=0x0FFF`).
    #[inline]
    pub const fn resolve_z80_ram_address(raw_addr: u32) -> Option<u32> {
        if raw_addr >= NGP_Z80_RAM_BASE && raw_addr <= NGP_Z80_RAM_END {
            Some(raw_addr - NGP_Z80_RAM_BASE)
        } else if raw_addr <= NGP_Z80_RAM_MASK {
            Some(raw_addr)
        } else {
            None
        }
    }
}

impl CheatCodeDecoder for NgpCheatDecoder {
    fn format_name(&self) -> &'static str {
        "NGP Raw RAM"
    }

    fn decode(&self, code: &str) -> Result<CheatKind, CheatDecodeError> {
        const SPEC: TwoRegionRawSpec = TwoRegionRawSpec {
            system_name: "NGP",
            primary_label: "RAM",
            secondary_tag: "Z80",
            primary_range_desc: "0x004000..=0x006FFF (12 KiB Main RAM), 0x0000..=0x2FFF, or 0x007000..=0x007FFF (4 KiB Z80 RAM)",
            secondary_range_desc: "0x007000..=0x007FFF or 0x0000..=0x0FFF",
            resolve_primary: NgpCheatDecoder::resolve_ram_address,
            resolve_secondary: NgpCheatDecoder::resolve_z80_ram_address,
        };
        decode_two_region_raw_cheat(code, &SPEC)
    }
}

/// Clean-room Nintendo Virtual Boy cheat decoder for V810 Work RAM and Cartridge Battery SRAM.
///
/// Matches Web `apps/web/src/abi/cheats.ts::VbCheatDecoder` 1:1:
/// - **Work RAM** (`region_id = 0`, 64 KiB): `$05000000..=$0500FFFF` or `$0000..=$FFFF` -> `$0000..=$FFFF`.
/// - **Cartridge SRAM** (`region_id = 1`, 64 KiB): `$06000000..=$0600FFFF` or `SRAM:$0000..=$FFFF` /
///   `1:$0000..=$FFFF` -> normalized to `$0000..=$FFFF`.
/// - **Raw syntax**: `ADDR:VAL`, `ADDR=VAL`, `ADDR-VAL`, `ADDR:VAL:CMP`, `ADDR:VAL=CMP`,
///   `ADDR:SIZE:VAL[=CMP]`, `SRAM:ADDR:VAL[=CMP]`, `REGION:ADDR:SIZE:VAL[=CMP]`, `8-hex AAAAAAVV`,
///   and `ROM:ADDR:VAL[=CMP]` supporting 8/16/32-bit writes (`U8` / `U16` / `U32`).
#[derive(Copy, Clone, Debug, Default)]
pub struct VbCheatDecoder;

impl VbCheatDecoder {
    /// Resolves a Virtual Boy V810 Work RAM (`0x05000000..=0x0500FFFF` or `0x0000..=0xFFFF`) or
    /// Cartridge SRAM (`0x06000000..=0x0600FFFF`) address into `(region_id, offset_16bit)`.
    #[inline]
    pub const fn resolve_ram_address(raw_addr: u32) -> Option<(u8, u32)> {
        if raw_addr >= VB_WRAM_BASE && raw_addr <= VB_WRAM_END {
            Some((VB_CHEAT_REGION_WRAM, raw_addr & VB_WRAM_MASK))
        } else if raw_addr <= VB_WRAM_MASK {
            Some((VB_CHEAT_REGION_WRAM, raw_addr))
        } else if raw_addr >= VB_SRAM_BASE && raw_addr <= VB_SRAM_END {
            Some((VB_CHEAT_REGION_SRAM, raw_addr & VB_SRAM_MASK))
        } else {
            None
        }
    }

    /// Resolves a Virtual Boy Cartridge SRAM bus address (`0x06000000..=0x0600FFFF`) or 16-bit
    /// offset (`0x0000..=0xFFFF`) into a 64 KiB SRAM offset (`0x0000..=0xFFFF`).
    #[inline]
    pub const fn resolve_sram_address(raw_addr: u32) -> Option<u32> {
        if raw_addr >= VB_SRAM_BASE && raw_addr <= VB_SRAM_END {
            Some(raw_addr & VB_SRAM_MASK)
        } else if raw_addr <= VB_SRAM_MASK {
            Some(raw_addr)
        } else {
            None
        }
    }
}

impl CheatCodeDecoder for VbCheatDecoder {
    fn format_name(&self) -> &'static str {
        "Virtual Boy Raw RAM"
    }

    fn decode(&self, code: &str) -> Result<CheatKind, CheatDecodeError> {
        const SPEC: TwoRegionRawSpec = TwoRegionRawSpec {
            system_name: "Virtual Boy",
            primary_label: "RAM",
            secondary_tag: "SRAM",
            primary_range_desc: "0x05000000..=0x0500FFFF (64 KiB WRAM), 0x0000..=0xFFFF, or 0x06000000..=0x0600FFFF (Cart SRAM)",
            secondary_range_desc: "0x06000000..=0x0600FFFF or 0x0000..=0xFFFF",
            resolve_primary: VbCheatDecoder::resolve_ram_address,
            resolve_secondary: VbCheatDecoder::resolve_sram_address,
        };
        decode_two_region_raw_cheat(code, &SPEC)
    }
}

#[path = "cheat_p19.rs"]
mod p19;
pub use p19::*;

#[path = "cheat_p20.rs"]
mod p20;
pub use p20::*;

#[path = "cheat_p21.rs"]
mod p21;
pub use p21::*;

/// Platform-wide Cheat Engine coordinating decoding, per-frame RAM application, and CoW ROM
/// patching with zero hot-loop cost.
#[derive(Clone, Debug, Default)]
pub struct CheatEngine {
    table: CheatTable,
    last_rom_sync_revision: u64,
    /// Compiled dynamic CWCheat programs (`0x6` pointer writes, complex `0xD`/`0xE` conditionals,
    /// `0x3` inc/dec) keyed by [`CheatEntry::id`], evaluated once per frame.
    cwcheat_programs: Vec<(u32, CwCheatProgram)>,
    /// Compiled dynamic PS1 GameShark programs (`10`/`11`/`20`/`21` inc/dec, general/chained
    /// `D0..D3`/`E0..E3` conditionals) keyed by [`CheatEntry::id`], evaluated once per frame.
    psx_programs: Vec<(u32, PsxGameSharkProgram)>,
    /// Compiled dynamic N64 GameShark programs (big-endian 16-bit `81`/`A1`, `D0..D3` conditionals,
    /// `50` repeaters) keyed by [`CheatEntry::id`], evaluated once per frame in Big-Endian.
    n64_programs: Vec<(u32, N64GameSharkProgram)>,
    /// Compiled dynamic Dreamcast CodeBreaker programs (`03` inc/dec, `04` slide, `05`/`06`/`0C`/
    /// `0D`/`0E` conditionals) keyed by [`CheatEntry::id`], evaluated once per frame in Little-Endian.
    dc_programs: Vec<(u32, DcCodeBreakerProgram)>,
    /// Compiled dynamic Sega Saturn Action Replay programs (big-endian 16/32-bit WRAM-H/WRAM-L
    /// writes & `D0`..`D3`/`D6`/`E0`/`E1` conditionals) keyed by [`CheatEntry::id`].
    saturn_programs: Vec<(u32, SaturnActionReplayProgram)>,
    /// Compiled dynamic Sega 32X Action Replay programs (big-endian 16/32-bit 68k WRAM / SH-2
    /// SDRAM writes & conditionals) keyed by [`CheatEntry::id`].
    sega32x_programs: Vec<(u32, Sega32xActionReplayProgram)>,
    /// Compiled dynamic Sega Mega-CD / Sega CD Action Replay programs (big-endian 16/32-bit
    /// Main WRAM / Sub PRG-RAM / Shared Word RAM writes & conditionals) keyed by [`CheatEntry::id`].
    mcd_programs: Vec<(u32, McdActionReplayProgram)>,
}

impl CheatEngine {
    pub fn new() -> Self {
        Self {
            table: CheatTable::new(),
            last_rom_sync_revision: u64::MAX,
            cwcheat_programs: Vec::new(),
            psx_programs: Vec::new(),
            n64_programs: Vec::new(),
            dc_programs: Vec::new(),
            saturn_programs: Vec::new(),
            sega32x_programs: Vec::new(),
            mcd_programs: Vec::new(),
        }
    }

    #[inline]
    pub fn table(&self) -> &CheatTable {
        &self.table
    }

    #[inline]
    pub fn table_mut(&mut self) -> &mut CheatTable {
        &mut self.table
    }

    /// Replaces the entire cheat table (e.g. from Web UI or CLI config), re-compiling any
    /// dynamic CWCheat, PS1 GameShark, N64 GameShark, Dreamcast CodeBreaker, Saturn Action
    /// Replay, or Sega 32X Action Replay entries.
    pub fn replace_table(&mut self, table: CheatTable) {
        self.cwcheat_programs.clear();
        self.psx_programs.clear();
        self.n64_programs.clear();
        self.dc_programs.clear();
        self.saturn_programs.clear();
        self.sega32x_programs.clear();
        self.mcd_programs.clear();
        for entry in table.entries() {
            match entry.kind {
                CheatKind::RamWrite {
                    region_id: DYNAMIC_CWCHEAT_REGION_ID,
                    ..
                } => {
                    if let Ok(program) = CwCheatDecoder::parse_program(&entry.raw_code) {
                        self.cwcheat_programs.push((entry.id, program));
                    }
                }
                CheatKind::RamWrite {
                    region_id: DYNAMIC_PSX_GS_REGION_ID,
                    ..
                } => {
                    if let Ok(program) = PsxGameSharkDecoder::parse_program(&entry.raw_code) {
                        self.psx_programs.push((entry.id, program));
                    }
                }
                CheatKind::RamWrite {
                    region_id: DYNAMIC_N64_GS_REGION_ID,
                    ..
                } => {
                    if entry.raw_code.contains(':') {
                        if let Ok(CheatKind::RamWrite {
                            region_id: 0,
                            addr,
                            value,
                            width,
                            compare,
                        }) = RawCheatDecoder.decode(&entry.raw_code)
                        {
                            self.n64_programs.push((
                                entry.id,
                                N64GameSharkProgram::from_raw_ram_write(
                                    addr, value, width, compare,
                                ),
                            ));
                        }
                    } else if let Ok(program) = N64GameSharkDecoder::parse_program(&entry.raw_code)
                    {
                        self.n64_programs.push((entry.id, program));
                    }
                }
                CheatKind::RamWrite {
                    region_id: DYNAMIC_DC_CB_REGION_ID,
                    ..
                } => {
                    if let Ok(program) = DcCodeBreakerDecoder::parse_program(&entry.raw_code) {
                        self.dc_programs.push((entry.id, program));
                    }
                }
                CheatKind::RamWrite {
                    region_id: DYNAMIC_SATURN_AR_REGION_ID,
                    ..
                } => {
                    if let Ok(program) = SaturnActionReplayDecoder::parse_program(&entry.raw_code) {
                        self.saturn_programs.push((entry.id, program));
                    }
                }
                CheatKind::RamWrite {
                    region_id: DYNAMIC_SEGA32X_AR_REGION_ID,
                    ..
                } => {
                    if let Ok(program) = Sega32xActionReplayDecoder::parse_program(&entry.raw_code)
                    {
                        self.sega32x_programs.push((entry.id, program));
                    }
                }
                CheatKind::RamWrite {
                    region_id: DYNAMIC_MCD_AR_REGION_ID,
                    ..
                } => {
                    if let Ok(program) = McdActionReplayDecoder::parse_program(&entry.raw_code) {
                        self.mcd_programs.push((entry.id, program));
                    }
                }
                _ => {}
            }
        }
        self.table = table;
        self.last_rom_sync_revision = u64::MAX;
    }

    /// Auto-detects format (`Raw`, `NES Game Genie`, `SNES Game Genie`, `GB Game Genie`,
    /// `GB/GBC GameShark`, `Pro Action Replay`, `Action Replay DS`, `CWCheat`) for `system`,
    /// decodes `code`, and adds enabled entry/entries to the table (returning the first added
    /// entry ID).
    pub fn parse_and_add(
        &mut self,
        system: SystemId,
        name: impl Into<String>,
        code: &str,
    ) -> Result<u32, CheatDecodeError> {
        let trimmed = code.trim();
        if trimmed.is_empty() {
            return Err(CheatDecodeError::EmptyCode);
        }
        if system == SystemId::Psp && CwCheatDecoder::looks_like_cwcheat(trimmed) {
            let program = CwCheatDecoder::parse_program(trimmed)?;
            let label = name.into();
            if let Some(kinds) = program.to_static_ram_writes() {
                if kinds.is_empty() {
                    return Err(CheatDecodeError::InvalidSyntax(String::from(
                        "CWCheat script produced no RAM write operations",
                    )));
                }
                let mut first_id = 0u32;
                for (i, kind) in kinds.into_iter().enumerate() {
                    let id = self.table.add(CheatEntry {
                        id: 0,
                        name: label.clone(),
                        raw_code: trimmed.to_string(),
                        enabled: true,
                        kind,
                    });
                    if i == 0 {
                        first_id = id;
                    }
                }
                return Ok(first_id);
            }
            let primary_addr = program.primary_addr();
            let id = self.table.add(CheatEntry {
                id: 0,
                name: label,
                raw_code: trimmed.to_string(),
                enabled: true,
                kind: CheatKind::RamWrite {
                    region_id: DYNAMIC_CWCHEAT_REGION_ID,
                    addr: primary_addr,
                    value: 0,
                    width: CheatWidth::U32,
                    compare: None,
                },
            });
            self.cwcheat_programs.push((id, program));
            return Ok(id);
        }
        if system == SystemId::Nds && !trimmed.contains(':') {
            let stripped: String = trimmed
                .chars()
                .filter(|&c| c != '-' && !c.is_ascii_whitespace())
                .collect();
            if !(stripped.len() == 8 && stripped.chars().all(|c| c.is_ascii_hexdigit())) {
                let kinds = ArdsCheatDecoder::decode_script(trimmed)?;
                if kinds.is_empty() {
                    return Err(CheatDecodeError::InvalidSyntax(String::from(
                        "ARDS script produced no RAM write operations",
                    )));
                }
                let label = name.into();
                let mut first_id = 0u32;
                for (i, kind) in kinds.into_iter().enumerate() {
                    let id = self.table.add(CheatEntry {
                        id: 0,
                        name: label.clone(),
                        raw_code: trimmed.to_string(),
                        enabled: true,
                        kind,
                    });
                    if i == 0 {
                        first_id = id;
                    }
                }
                return Ok(first_id);
            }
        }
        if system == SystemId::Gba && !trimmed.contains(':') {
            let stripped: String = trimmed
                .chars()
                .filter(|&c| c != '-' && !c.is_ascii_whitespace())
                .collect();
            if !(stripped.len() == 8 && stripped.chars().all(|c| c.is_ascii_hexdigit())) {
                let kinds = GbaCheatDecoder::decode_script(trimmed)?;
                if kinds.is_empty() {
                    return Err(CheatDecodeError::InvalidSyntax(String::from(
                        "GBA GameShark/AR script produced no write operations",
                    )));
                }
                let label = name.into();
                let mut first_id = 0u32;
                for (i, kind) in kinds.into_iter().enumerate() {
                    let id = self.table.add(CheatEntry {
                        id: 0,
                        name: label.clone(),
                        raw_code: trimmed.to_string(),
                        enabled: true,
                        kind,
                    });
                    if i == 0 {
                        first_id = id;
                    }
                }
                return Ok(first_id);
            }
        }
        if system == SystemId::Psx && !trimmed.contains(':') {
            let program = PsxGameSharkDecoder::parse_program(trimmed)?;
            let label = name.into();
            if let Some(kinds) = program.to_static_ram_writes() {
                if kinds.is_empty() {
                    return Err(CheatDecodeError::InvalidSyntax(String::from(
                        "PS1 GameShark script produced no RAM write operations",
                    )));
                }
                let mut first_id = 0u32;
                for (i, kind) in kinds.into_iter().enumerate() {
                    let id = self.table.add(CheatEntry {
                        id: 0,
                        name: label.clone(),
                        raw_code: trimmed.to_string(),
                        enabled: true,
                        kind,
                    });
                    if i == 0 {
                        first_id = id;
                    }
                }
                return Ok(first_id);
            }
            let primary_addr = program.primary_addr();
            let id = self.table.add(CheatEntry {
                id: 0,
                name: label,
                raw_code: trimmed.to_string(),
                enabled: true,
                kind: CheatKind::RamWrite {
                    region_id: DYNAMIC_PSX_GS_REGION_ID,
                    addr: primary_addr,
                    value: 0,
                    width: CheatWidth::U16,
                    compare: None,
                },
            });
            self.psx_programs.push((id, program));
            return Ok(id);
        }
        if system == SystemId::N64 {
            if trimmed.contains(':') {
                let kind = RawCheatDecoder.decode(trimmed)?;
                if let CheatKind::RamWrite {
                    region_id: 0,
                    addr,
                    value,
                    width: width @ (CheatWidth::U16 | CheatWidth::U32),
                    compare,
                } = kind
                {
                    let program =
                        N64GameSharkProgram::from_raw_ram_write(addr, value, width, compare);
                    let id = self.table.add(CheatEntry {
                        id: 0,
                        name: name.into(),
                        raw_code: trimmed.to_string(),
                        enabled: true,
                        kind: CheatKind::RamWrite {
                            region_id: DYNAMIC_N64_GS_REGION_ID,
                            addr: addr & N64_RDRAM_MASK,
                            value,
                            width,
                            compare,
                        },
                    });
                    self.n64_programs.push((id, program));
                    return Ok(id);
                }
                let id = self.table.add(CheatEntry {
                    id: 0,
                    name: name.into(),
                    raw_code: trimmed.to_string(),
                    enabled: true,
                    kind,
                });
                return Ok(id);
            }

            let program = N64GameSharkDecoder::parse_program(trimmed)?;
            let label = name.into();
            if program.is_pure_unconditional_u8() {
                if let Some(kinds) = program.to_static_ram_writes() {
                    let mut first_id = 0u32;
                    for (i, kind) in kinds.into_iter().enumerate() {
                        let id = self.table.add(CheatEntry {
                            id: 0,
                            name: label.clone(),
                            raw_code: trimmed.to_string(),
                            enabled: true,
                            kind,
                        });
                        if i == 0 {
                            first_id = id;
                        }
                    }
                    return Ok(first_id);
                }
            }
            // Keep 16-bit Big-Endian writes (`81`/`A1`), `D0..D3` conditionals, and `50` repeaters
            // inside `n64_programs` so `apply_frame_to_inspector` always uses Big-Endian RDRAM order.
            let primary_addr = program.primary_addr();
            let id = self.table.add(CheatEntry {
                id: 0,
                name: label,
                raw_code: trimmed.to_string(),
                enabled: true,
                kind: CheatKind::RamWrite {
                    region_id: DYNAMIC_N64_GS_REGION_ID,
                    addr: primary_addr,
                    value: 0,
                    width: CheatWidth::U16,
                    compare: None,
                },
            });
            self.n64_programs.push((id, program));
            return Ok(id);
        }
        if system == SystemId::Dc && !trimmed.contains(':') {
            let program = DcCodeBreakerDecoder::parse_program(trimmed)?;
            let label = name.into();
            if let Some(kinds) = program.to_static_ram_writes() {
                if kinds.is_empty() {
                    return Err(CheatDecodeError::InvalidSyntax(String::from(
                        "Dreamcast CodeBreaker script produced no RAM write operations",
                    )));
                }
                let mut first_id = 0u32;
                for (i, kind) in kinds.into_iter().enumerate() {
                    let id = self.table.add(CheatEntry {
                        id: 0,
                        name: label.clone(),
                        raw_code: trimmed.to_string(),
                        enabled: true,
                        kind,
                    });
                    if i == 0 {
                        first_id = id;
                    }
                }
                return Ok(first_id);
            }
            let primary_addr = program.primary_addr();
            let id = self.table.add(CheatEntry {
                id: 0,
                name: label,
                raw_code: trimmed.to_string(),
                enabled: true,
                kind: CheatKind::RamWrite {
                    region_id: DYNAMIC_DC_CB_REGION_ID,
                    addr: primary_addr,
                    value: 0,
                    width: CheatWidth::U32,
                    compare: None,
                },
            });
            self.dc_programs.push((id, program));
            return Ok(id);
        }
        if system == SystemId::Saturn {
            if trimmed.contains(':') {
                let kind = SaturnActionReplayDecoder::decode_raw_colon(trimmed)?;
                if let CheatKind::RamWrite {
                    region_id,
                    addr,
                    value,
                    width: width @ (CheatWidth::U16 | CheatWidth::U32),
                    compare,
                } = kind
                {
                    let program = SaturnActionReplayProgram::from_raw_ram_write(
                        region_id, addr, value, width, compare,
                    );
                    let id = self.table.add(CheatEntry {
                        id: 0,
                        name: name.into(),
                        raw_code: trimmed.to_string(),
                        enabled: true,
                        kind: CheatKind::RamWrite {
                            region_id: DYNAMIC_SATURN_AR_REGION_ID,
                            addr,
                            value,
                            width,
                            compare,
                        },
                    });
                    self.saturn_programs.push((id, program));
                    return Ok(id);
                }
                let id = self.table.add(CheatEntry {
                    id: 0,
                    name: name.into(),
                    raw_code: trimmed.to_string(),
                    enabled: true,
                    kind,
                });
                return Ok(id);
            }

            let program = SaturnActionReplayDecoder::parse_program(trimmed)?;
            let label = name.into();
            if program.is_pure_unconditional_u8() {
                if let Some(kinds) = program.to_static_ram_writes() {
                    let mut first_id = 0u32;
                    for (i, kind) in kinds.into_iter().enumerate() {
                        let id = self.table.add(CheatEntry {
                            id: 0,
                            name: label.clone(),
                            raw_code: trimmed.to_string(),
                            enabled: true,
                            kind,
                        });
                        if i == 0 {
                            first_id = id;
                        }
                    }
                    return Ok(first_id);
                }
            }
            let primary_addr = program.primary_addr();
            let id = self.table.add(CheatEntry {
                id: 0,
                name: label,
                raw_code: trimmed.to_string(),
                enabled: true,
                kind: CheatKind::RamWrite {
                    region_id: DYNAMIC_SATURN_AR_REGION_ID,
                    addr: primary_addr,
                    value: 0,
                    width: CheatWidth::U16,
                    compare: None,
                },
            });
            self.saturn_programs.push((id, program));
            return Ok(id);
        }
        if system == SystemId::Sega32x {
            let label = name.into();
            // 1. 6-hex Mega Drive / 32X PAR (covers both 68k WRAM and Cartridge ROM patches).
            if MdParDecoder::looks_like_md_par(trimmed) {
                let entries = MdParDecoder::decode_entries(trimmed)?;
                if let [CheatKind::RamWrite {
                    region_id,
                    addr,
                    value,
                    width: CheatWidth::U16,
                    compare,
                }] = entries.as_slice()
                {
                    let program = Sega32xActionReplayProgram::from_ram_write(
                        *region_id,
                        *addr,
                        *value,
                        CheatWidth::U16,
                        *compare,
                    );
                    let id = self.table.add(CheatEntry {
                        id: 0,
                        name: label,
                        raw_code: trimmed.to_string(),
                        enabled: true,
                        kind: CheatKind::RamWrite {
                            region_id: DYNAMIC_SEGA32X_AR_REGION_ID,
                            addr: *addr,
                            value: *value,
                            width: CheatWidth::U16,
                            compare: *compare,
                        },
                    });
                    self.sega32x_programs.push((id, program));
                    return Ok(id);
                }
                let mut first_id = 0u32;
                for (i, kind) in entries.into_iter().enumerate() {
                    let id = self.table.add(CheatEntry {
                        id: 0,
                        name: label.clone(),
                        raw_code: trimmed.to_string(),
                        enabled: true,
                        kind,
                    });
                    if i == 0 {
                        first_id = id;
                    }
                }
                return Ok(first_id);
            }
            // 2. 8-hex SDRAM PAR or colon-delimited Raw RAM/ROM cheat.
            if Sega32xActionReplayDecoder::looks_like_sdram_par(trimmed) || trimmed.contains(':') {
                let kind = if Sega32xActionReplayDecoder::looks_like_sdram_par(trimmed) {
                    Sega32xActionReplayDecoder::decode_sdram_par(trimmed)?
                } else {
                    Sega32xActionReplayDecoder::decode_raw_colon(trimmed)?
                };
                if let CheatKind::RamWrite {
                    region_id,
                    addr,
                    value,
                    width: width @ (CheatWidth::U16 | CheatWidth::U32),
                    compare,
                } = kind
                {
                    let program = Sega32xActionReplayProgram::from_ram_write(
                        region_id, addr, value, width, compare,
                    );
                    let id = self.table.add(CheatEntry {
                        id: 0,
                        name: label,
                        raw_code: trimmed.to_string(),
                        enabled: true,
                        kind: CheatKind::RamWrite {
                            region_id: DYNAMIC_SEGA32X_AR_REGION_ID,
                            addr,
                            value,
                            width,
                            compare,
                        },
                    });
                    self.sega32x_programs.push((id, program));
                    return Ok(id);
                }
                let id = self.table.add(CheatEntry {
                    id: 0,
                    name: label,
                    raw_code: trimmed.to_string(),
                    enabled: true,
                    kind,
                });
                return Ok(id);
            }
            // 3. 8-character Mega Drive / 32X Game Genie (`XXXX-XXXX`).
            let stripped: String = trimmed
                .chars()
                .filter(|&c| c != '-' && !c.is_ascii_whitespace())
                .collect();
            if stripped.len() == 8 {
                let patches = MdGameGenieDecoder::decode_patches(trimmed)?;
                let mut first_id = 0u32;
                for (i, kind) in patches.into_iter().enumerate() {
                    let id = self.table.add(CheatEntry {
                        id: 0,
                        name: label.clone(),
                        raw_code: trimmed.to_string(),
                        enabled: true,
                        kind,
                    });
                    if i == 0 {
                        first_id = id;
                    }
                }
                return Ok(first_id);
            }
            // 4. 12-hex Sega 32X SH-2 / 68k Action Replay script (`16`/`36`/`10`/`30`/`D0`..).
            let program = Sega32xActionReplayDecoder::parse_program(trimmed)?;
            if program.is_pure_unconditional_u8() {
                if let Some(kinds) = program.to_static_ram_writes() {
                    let mut first_id = 0u32;
                    for (i, kind) in kinds.into_iter().enumerate() {
                        let id = self.table.add(CheatEntry {
                            id: 0,
                            name: label.clone(),
                            raw_code: trimmed.to_string(),
                            enabled: true,
                            kind,
                        });
                        if i == 0 {
                            first_id = id;
                        }
                    }
                    return Ok(first_id);
                }
            }
            let primary_addr = program.primary_addr();
            let id = self.table.add(CheatEntry {
                id: 0,
                name: label,
                raw_code: trimmed.to_string(),
                enabled: true,
                kind: CheatKind::RamWrite {
                    region_id: DYNAMIC_SEGA32X_AR_REGION_ID,
                    addr: primary_addr,
                    value: 0,
                    width: CheatWidth::U16,
                    compare: None,
                },
            });
            self.sega32x_programs.push((id, program));
            return Ok(id);
        }
        if system == SystemId::Mcd {
            let label = name.into();
            let program = McdActionReplayDecoder::parse_program(trimmed)?;
            if program.is_pure_unconditional_u8() {
                if let Some(kinds) = program.to_static_ram_writes() {
                    let mut first_id = 0u32;
                    for (i, kind) in kinds.into_iter().enumerate() {
                        let id = self.table.add(CheatEntry {
                            id: 0,
                            name: label.clone(),
                            raw_code: trimmed.to_string(),
                            enabled: true,
                            kind,
                        });
                        if i == 0 {
                            first_id = id;
                        }
                    }
                    return Ok(first_id);
                }
            }
            let primary_addr = program.primary_addr();
            let id = self.table.add(CheatEntry {
                id: 0,
                name: label,
                raw_code: trimmed.to_string(),
                enabled: true,
                kind: CheatKind::RamWrite {
                    region_id: DYNAMIC_MCD_AR_REGION_ID,
                    addr: primary_addr,
                    value: 0,
                    width: CheatWidth::U16,
                    compare: None,
                },
            });
            self.mcd_programs.push((id, program));
            return Ok(id);
        }
        if system == SystemId::Md {
            if MdParDecoder::looks_like_md_par(trimmed) {
                let kinds = MdParDecoder::decode_entries(trimmed)?;
                let label = name.into();
                let mut first_id = 0u32;
                for (i, kind) in kinds.into_iter().enumerate() {
                    let id = self.table.add(CheatEntry {
                        id: 0,
                        name: label.clone(),
                        raw_code: trimmed.to_string(),
                        enabled: true,
                        kind,
                    });
                    if i == 0 {
                        first_id = id;
                    }
                }
                return Ok(first_id);
            }
            if !trimmed.contains(':') {
                let stripped: String = trimmed
                    .chars()
                    .filter(|&c| c != '-' && !c.is_ascii_whitespace())
                    .collect();
                if stripped.len() == 8 {
                    let patches = MdGameGenieDecoder::decode_patches(trimmed)?;
                    let label = name.into();
                    let mut first_id = 0u32;
                    for (i, kind) in patches.into_iter().enumerate() {
                        let id = self.table.add(CheatEntry {
                            id: 0,
                            name: label.clone(),
                            raw_code: trimmed.to_string(),
                            enabled: true,
                            kind,
                        });
                        if i == 0 {
                            first_id = id;
                        }
                    }
                    return Ok(first_id);
                }
            }
        }
        let kind = Self::decode_for_system(system, code)?;
        let id = self.table.add(CheatEntry {
            id: 0,
            name: name.into(),
            raw_code: trimmed.to_string(),
            enabled: true,
            kind,
        });
        Ok(id)
    }

    /// Decodes a user-entered code string using system-appropriate format detection.
    pub fn decode_for_system(system: SystemId, code: &str) -> Result<CheatKind, CheatDecodeError> {
        let trimmed = code.trim();
        if trimmed.is_empty() {
            return Err(CheatDecodeError::EmptyCode);
        }

        if system == SystemId::Psp && CwCheatDecoder::looks_like_cwcheat(trimmed) {
            return CwCheatDecoder.decode(trimmed);
        }

        if system == SystemId::Md && MdParDecoder::looks_like_md_par(trimmed) {
            return MdParDecoder.decode(trimmed);
        }

        if system == SystemId::Saturn {
            return SaturnActionReplayDecoder.decode(trimmed);
        }

        if system == SystemId::NeoGeo {
            return NeoGeoCheatDecoder.decode(trimmed);
        }

        if system == SystemId::Cps {
            return CpsCheatDecoder.decode(trimmed);
        }

        if system == SystemId::Ws {
            return WsCheatDecoder.decode(trimmed);
        }

        if system == SystemId::Ngp {
            return NgpCheatDecoder.decode(trimmed);
        }

        if system == SystemId::Vb {
            return VbCheatDecoder.decode(trimmed);
        }

        if system == SystemId::Dos {
            return DosCheatDecoder.decode(trimmed);
        }

        if system == SystemId::FmTowns {
            return FmTownsCheatDecoder.decode(trimmed);
        }

        if system == SystemId::Mcd {
            return McdActionReplayDecoder.decode(trimmed);
        }

        if system == SystemId::C64 {
            return C64CheatDecoder.decode(trimmed);
        }

        if system == SystemId::Amiga {
            return AmigaCheatDecoder.decode(trimmed);
        }

        if system == SystemId::Coleco {
            return ColecoCheatDecoder.decode(trimmed);
        }

        if system == SystemId::Atari {
            return AtariCheatDecoder.decode(trimmed);
        }

        if system == SystemId::Lynx {
            return LynxCheatDecoder.decode(trimmed);
        }

        if system == SystemId::Sega32x {
            if trimmed.contains(':')
                || MdParDecoder::looks_like_md_par(trimmed)
                || Sega32xActionReplayDecoder::looks_like_sdram_par(trimmed)
            {
                return Sega32xActionReplayDecoder.decode(trimmed);
            }
            let stripped: String = trimmed
                .chars()
                .filter(|&c| c != '-' && !c.is_ascii_whitespace())
                .collect();
            if stripped.len() == 8 {
                return MdGameGenieDecoder.decode(trimmed);
            }
            return Sega32xActionReplayDecoder.decode(trimmed);
        }

        // Raw syntax always contains ':' (with 2..4 segments or '=' compare).
        if trimmed.contains(':') {
            // Distinguish `AAAAAA:VV` (6-hex + 2-hex PAR) from Raw `ADDR:VAL`? Both map cleanly to
            // an 8-bit RAM write at `addr`, so Raw handles both seamlessly!
            return RawCheatDecoder.decode(trimmed);
        }

        let stripped: String = trimmed
            .chars()
            .filter(|&c| c != '-' && !c.is_ascii_whitespace())
            .collect();
        match system {
            SystemId::Nes => {
                if (stripped.len() == 6 || stripped.len() == 8)
                    && stripped.chars().all(|c| c.is_ascii_alphabetic())
                {
                    NesGameGenieDecoder.decode(trimmed)
                } else if stripped.len() == 8 && stripped.chars().all(|c| c.is_ascii_hexdigit()) {
                    ProActionReplayDecoder.decode(trimmed)
                } else {
                    Err(CheatDecodeError::UnsupportedFormat(trimmed.to_string()))
                }
            }
            SystemId::Snes => {
                if trimmed.contains('-') && stripped.len() == 8 {
                    SnesGameGenieDecoder.decode(trimmed)
                } else if stripped.len() == 8 && stripped.chars().all(|c| c.is_ascii_hexdigit()) {
                    ProActionReplayDecoder.decode(trimmed)
                } else {
                    Err(CheatDecodeError::UnsupportedFormat(trimmed.to_string()))
                }
            }
            SystemId::Nds => {
                if stripped.len() == 8 && stripped.chars().all(|c| c.is_ascii_hexdigit()) {
                    ProActionReplayDecoder.decode(trimmed)
                } else {
                    ArdsCheatDecoder.decode(trimmed)
                }
            }
            SystemId::Psp => CwCheatDecoder.decode(trimmed),
            SystemId::Gba => {
                if stripped.len() == 8 && stripped.chars().all(|c| c.is_ascii_hexdigit()) {
                    ProActionReplayDecoder.decode(trimmed)
                } else {
                    GbaCheatDecoder.decode(trimmed)
                }
            }
            SystemId::Gb => {
                if stripped.len() == 6 || stripped.len() == 9 {
                    GbGameGenieDecoder.decode(trimmed)
                } else if stripped.len() == 8 {
                    GbGameSharkDecoder.decode(trimmed)
                } else {
                    Err(CheatDecodeError::UnsupportedFormat(trimmed.to_string()))
                }
            }
            SystemId::Msx | SystemId::Pc88 | SystemId::X68k | SystemId::Pc98 => {
                if stripped.len() == 8 && stripped.chars().all(|c| c.is_ascii_hexdigit()) {
                    ProActionReplayDecoder.decode(trimmed)
                } else {
                    Err(CheatDecodeError::UnsupportedFormat(trimmed.to_string()))
                }
            }
            SystemId::Psx => PsxGameSharkDecoder.decode(trimmed),
            SystemId::N64 => N64GameSharkDecoder.decode(trimmed),
            SystemId::Dc => DcCodeBreakerDecoder.decode(trimmed),
            SystemId::Saturn => SaturnActionReplayDecoder.decode(trimmed),
            SystemId::NeoGeo => NeoGeoCheatDecoder.decode(trimmed),
            SystemId::Cps => CpsCheatDecoder.decode(trimmed),
            SystemId::Ws => WsCheatDecoder.decode(trimmed),
            SystemId::Ngp => NgpCheatDecoder.decode(trimmed),
            SystemId::Vb => VbCheatDecoder.decode(trimmed),
            SystemId::Dos => DosCheatDecoder.decode(trimmed),
            SystemId::FmTowns => FmTownsCheatDecoder.decode(trimmed),
            SystemId::C64 => C64CheatDecoder.decode(trimmed),
            SystemId::Amiga => AmigaCheatDecoder.decode(trimmed),
            SystemId::Coleco => ColecoCheatDecoder.decode(trimmed),
            SystemId::Atari => AtariCheatDecoder.decode(trimmed),
            SystemId::Lynx => LynxCheatDecoder.decode(trimmed),
            SystemId::Sega32x => Sega32xActionReplayDecoder.decode(trimmed),
            SystemId::Mcd => McdActionReplayDecoder.decode(trimmed),
            SystemId::Pce => {
                if !trimmed.contains('-')
                    && stripped.len() == 8
                    && stripped.chars().all(|c| c.is_ascii_hexdigit())
                {
                    ProActionReplayDecoder.decode(trimmed)
                } else {
                    Err(CheatDecodeError::UnsupportedFormat(trimmed.to_string()))
                }
            }
            SystemId::Md => {
                if MdParDecoder::looks_like_md_par(trimmed) {
                    MdParDecoder.decode(trimmed)
                } else if stripped.len() == 8 {
                    MdGameGenieDecoder.decode(trimmed)
                } else {
                    Err(CheatDecodeError::UnsupportedFormat(trimmed.to_string()))
                }
            }
            SystemId::Sms => {
                if stripped.len() == 6 || stripped.len() == 9 {
                    SmsGameGenieDecoder.decode(trimmed)
                } else if stripped.len() == 8 {
                    SmsParDecoder.decode(trimmed)
                } else {
                    Err(CheatDecodeError::UnsupportedFormat(trimmed.to_string()))
                }
            }
        }
    }

    /// Applies all enabled RAM cheats (including dynamic CWCheat scripts) once per frame against
    /// `target` via caller-supplied `(read, write)` callbacks.
    pub fn apply_frame_ram_cheats<T, R, W>(&self, target: &mut T, read: R, write: W) -> usize
    where
        R: FnMut(&T, u8, u32, CheatWidth) -> Option<u32>,
        W: FnMut(&mut T, u8, u32, u32, CheatWidth),
    {
        self.apply_frame_ram_cheats_with_buttons(0, target, read, write)
    }

    /// Applies all enabled RAM cheats once per frame with active controller `buttons` bitmask
    /// (for CWCheat `0xD00000NN 0x1000XXXX` joker codes).
    pub fn apply_frame_ram_cheats_with_buttons<T, R, W>(
        &self,
        buttons: u32,
        target: &mut T,
        mut read: R,
        mut write: W,
    ) -> usize
    where
        R: FnMut(&T, u8, u32, CheatWidth) -> Option<u32>,
        W: FnMut(&mut T, u8, u32, u32, CheatWidth),
    {
        let mut applied = 0usize;
        for entry in self.table.active_ram_cheats() {
            if let CheatKind::RamWrite {
                region_id,
                addr,
                value,
                width,
                compare,
            } = entry.kind
            {
                if region_id == DYNAMIC_CWCHEAT_REGION_ID {
                    if let Some((_, prog)) =
                        self.cwcheat_programs.iter().find(|(id, _)| *id == entry.id)
                    {
                        applied += prog.apply_with_buttons(buttons, target, &mut read, &mut write);
                    }
                    continue;
                }
                if region_id == DYNAMIC_PSX_GS_REGION_ID {
                    if let Some((_, prog)) =
                        self.psx_programs.iter().find(|(id, _)| *id == entry.id)
                    {
                        applied += prog.apply(target, &mut read, &mut write);
                    }
                    continue;
                }
                if region_id == DYNAMIC_N64_GS_REGION_ID {
                    if let Some((_, prog)) =
                        self.n64_programs.iter().find(|(id, _)| *id == entry.id)
                    {
                        applied += prog.apply(target, &mut read, &mut write);
                    }
                    continue;
                }
                if region_id == DYNAMIC_DC_CB_REGION_ID {
                    if let Some((_, prog)) = self.dc_programs.iter().find(|(id, _)| *id == entry.id)
                    {
                        applied += prog.apply(target, &mut read, &mut write);
                    }
                    continue;
                }
                if region_id == DYNAMIC_SATURN_AR_REGION_ID {
                    if let Some((_, prog)) =
                        self.saturn_programs.iter().find(|(id, _)| *id == entry.id)
                    {
                        applied += prog.apply(target, &mut read, &mut write);
                    }
                    continue;
                }
                if region_id == DYNAMIC_SEGA32X_AR_REGION_ID {
                    if let Some((_, prog)) =
                        self.sega32x_programs.iter().find(|(id, _)| *id == entry.id)
                    {
                        applied += prog.apply(target, &mut read, &mut write);
                    }
                    continue;
                }
                if region_id == DYNAMIC_MCD_AR_REGION_ID {
                    if let Some((_, prog)) =
                        self.mcd_programs.iter().find(|(id, _)| *id == entry.id)
                    {
                        applied += prog.apply(target, &mut read, &mut write);
                    }
                    continue;
                }
                if let Some(expected) = compare {
                    if read(target, region_id, addr, width) != Some(expected) {
                        continue;
                    }
                }
                write(target, region_id, addr, value, width);
                applied += 1;
            }
        }
        applied
    }

    /// Applies all enabled RAM cheats (including dynamic CWCheat scripts) through a core's
    /// [`DebugInspector`].
    pub fn apply_frame_to_inspector(&self, inspector: &mut dyn DebugInspector) -> usize {
        let mut applied = 0usize;
        for entry in self.table.active_ram_cheats() {
            if let CheatKind::RamWrite {
                region_id,
                addr,
                value,
                width,
                compare,
            } = entry.kind
            {
                if region_id == DYNAMIC_CWCHEAT_REGION_ID {
                    if let Some((_, prog)) =
                        self.cwcheat_programs.iter().find(|(id, _)| *id == entry.id)
                    {
                        applied += prog.apply(
                            inspector,
                            |insp, reg, a, w| {
                                let n = w.byte_len();
                                let mut buf = [0u8; 4];
                                if insp.read_memory(reg, a, &mut buf[..n]) == n {
                                    Some(u32::from_le_bytes(buf))
                                } else {
                                    None
                                }
                            },
                            |insp, reg, a, val, w| {
                                let n = w.byte_len();
                                let bytes = val.to_le_bytes();
                                let _ = insp.write_memory(reg, a, &bytes[..n]);
                            },
                        );
                    }
                    continue;
                }
                if region_id == DYNAMIC_PSX_GS_REGION_ID {
                    if let Some((_, prog)) =
                        self.psx_programs.iter().find(|(id, _)| *id == entry.id)
                    {
                        applied += prog.apply(
                            inspector,
                            |insp, reg, a, w| {
                                let n = w.byte_len();
                                let mut buf = [0u8; 4];
                                if insp.read_memory(reg, a, &mut buf[..n]) == n {
                                    Some(u32::from_le_bytes(buf))
                                } else {
                                    None
                                }
                            },
                            |insp, reg, a, val, w| {
                                let n = w.byte_len();
                                let bytes = val.to_le_bytes();
                                let _ = insp.write_memory(reg, a, &bytes[..n]);
                            },
                        );
                    }
                    continue;
                }
                if region_id == DYNAMIC_N64_GS_REGION_ID {
                    if let Some((_, prog)) =
                        self.n64_programs.iter().find(|(id, _)| *id == entry.id)
                    {
                        applied += prog.apply(inspector, read_inspector_be, write_inspector_be);
                    }
                    continue;
                }
                if region_id == DYNAMIC_DC_CB_REGION_ID {
                    if let Some((_, prog)) = self.dc_programs.iter().find(|(id, _)| *id == entry.id)
                    {
                        applied += prog.apply(
                            inspector,
                            |insp, reg, a, w| {
                                let n = w.byte_len();
                                let mut buf = [0u8; 4];
                                if insp.read_memory(reg, a, &mut buf[..n]) == n {
                                    Some(u32::from_le_bytes(buf))
                                } else {
                                    None
                                }
                            },
                            |insp, reg, a, val, w| {
                                let n = w.byte_len();
                                let bytes = val.to_le_bytes();
                                let _ = insp.write_memory(reg, a, &bytes[..n]);
                            },
                        );
                    }
                    continue;
                }
                if region_id == DYNAMIC_SATURN_AR_REGION_ID {
                    if let Some((_, prog)) =
                        self.saturn_programs.iter().find(|(id, _)| *id == entry.id)
                    {
                        applied += prog.apply(inspector, read_inspector_be, write_inspector_be);
                    }
                    continue;
                }
                if region_id == DYNAMIC_SEGA32X_AR_REGION_ID {
                    if let Some((_, prog)) =
                        self.sega32x_programs.iter().find(|(id, _)| *id == entry.id)
                    {
                        applied += prog.apply(inspector, read_inspector_be, write_inspector_be);
                    }
                    continue;
                }
                if region_id == DYNAMIC_MCD_AR_REGION_ID {
                    if let Some((_, prog)) =
                        self.mcd_programs.iter().find(|(id, _)| *id == entry.id)
                    {
                        applied += prog.apply(inspector, read_inspector_be, write_inspector_be);
                    }
                    continue;
                }
                let n = width.byte_len();
                if let Some(expected) = compare {
                    let mut cur = [0u8; 4];
                    if inspector.read_memory(region_id, addr, &mut cur[..n]) != n {
                        continue;
                    }
                    let actual = u32::from_le_bytes(cur);
                    if actual != expected {
                        continue;
                    }
                }
                let bytes = value.to_le_bytes();
                if inspector.write_memory(region_id, addr, &bytes[..n]) == n {
                    applied += 1;
                }
            }
        }
        applied
    }

    /// Synchronizes CoW ROM patch pages in `page_table` ONLY when the cheat table revision has
    /// changed (O(1) no-op on every normal frame).
    pub fn sync_rom_cheats(&mut self, page_table: &mut FastmemPageTable, rom: &[u8]) -> usize {
        let rev = self.table.revision();
        if rev == self.last_rom_sync_revision {
            return 0;
        }
        self.last_rom_sync_revision = rev;
        page_table.apply_rom_cheats(rom, self.table.entries())
    }

    /// Computes a deterministic SHA-256 hash of all currently active cheats (for `WMOV` headers).
    /// Returns all zeros when no cheats are enabled.
    pub fn active_table_hash(&self) -> [u8; 32] {
        if !self.table.has_active_cheats() {
            return [0u8; 32];
        }
        let mut hasher = Sha256::new();
        for entry in self.table.active_entries() {
            match entry.kind {
                CheatKind::RamWrite {
                    region_id: DYNAMIC_CWCHEAT_REGION_ID,
                    ..
                } => {
                    hasher.update(&[3]);
                    let raw = entry.raw_code.as_bytes();
                    hasher.update(&(raw.len() as u32).to_le_bytes());
                    hasher.update(raw);
                }
                CheatKind::RamWrite {
                    region_id: DYNAMIC_PSX_GS_REGION_ID,
                    ..
                } => {
                    hasher.update(&[4]);
                    let raw = entry.raw_code.as_bytes();
                    hasher.update(&(raw.len() as u32).to_le_bytes());
                    hasher.update(raw);
                }
                CheatKind::RamWrite {
                    region_id: DYNAMIC_N64_GS_REGION_ID,
                    ..
                } => {
                    hasher.update(&[5]);
                    let raw = entry.raw_code.as_bytes();
                    hasher.update(&(raw.len() as u32).to_le_bytes());
                    hasher.update(raw);
                }
                CheatKind::RamWrite {
                    region_id: DYNAMIC_DC_CB_REGION_ID,
                    ..
                } => {
                    hasher.update(&[6]);
                    let raw = entry.raw_code.as_bytes();
                    hasher.update(&(raw.len() as u32).to_le_bytes());
                    hasher.update(raw);
                }
                CheatKind::RamWrite {
                    region_id: DYNAMIC_SATURN_AR_REGION_ID,
                    ..
                } => {
                    hasher.update(&[7]);
                    let raw = entry.raw_code.as_bytes();
                    hasher.update(&(raw.len() as u32).to_le_bytes());
                    hasher.update(raw);
                }
                CheatKind::RamWrite {
                    region_id: DYNAMIC_SEGA32X_AR_REGION_ID,
                    ..
                } => {
                    hasher.update(&[8]);
                    let raw = entry.raw_code.as_bytes();
                    hasher.update(&(raw.len() as u32).to_le_bytes());
                    hasher.update(raw);
                }
                CheatKind::RamWrite {
                    region_id: DYNAMIC_MCD_AR_REGION_ID,
                    ..
                } => {
                    hasher.update(&[9]);
                    let raw = entry.raw_code.as_bytes();
                    hasher.update(&(raw.len() as u32).to_le_bytes());
                    hasher.update(raw);
                }
                CheatKind::RamWrite {
                    region_id,
                    addr,
                    value,
                    width,
                    compare,
                } => {
                    hasher.update(&[1, region_id, width as u8]);
                    hasher.update(&addr.to_le_bytes());
                    hasher.update(&value.to_le_bytes());
                    match compare {
                        Some(c) => {
                            hasher.update(&[1]);
                            hasher.update(&c.to_le_bytes());
                        }
                        None => hasher.update(&[0]),
                    }
                }
                CheatKind::RomCompareReplace {
                    addr,
                    value,
                    compare,
                } => {
                    hasher.update(&[2, value]);
                    hasher.update(&addr.to_le_bytes());
                    match compare {
                        Some(c) => hasher.update(&[1, c]),
                        None => hasher.update(&[0]),
                    }
                }
            }
        }
        hasher.finalize()
    }
}

/// Element width and endianness for interactive [`RamSearcher`].
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum SearchWidth {
    U8,
    U16Le,
    U16Be,
    U32Le,
    U32Be,
}

impl SearchWidth {
    #[inline]
    pub const fn byte_len(self) -> usize {
        match self {
            Self::U8 => 1,
            Self::U16Le | Self::U16Be => 2,
            Self::U32Le | Self::U32Be => 4,
        }
    }

    #[inline]
    fn read(self, mem: &[u8], offset: usize) -> Option<u32> {
        match self {
            Self::U8 => mem.get(offset).map(|&b| b as u32),
            Self::U16Le => {
                let s = mem.get(offset..offset + 2)?;
                Some(u16::from_le_bytes([s[0], s[1]]) as u32)
            }
            Self::U16Be => {
                let s = mem.get(offset..offset + 2)?;
                Some(u16::from_be_bytes([s[0], s[1]]) as u32)
            }
            Self::U32Le => {
                let s = mem.get(offset..offset + 4)?;
                Some(u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
            }
            Self::U32Be => {
                let s = mem.get(offset..offset + 4)?;
                Some(u32::from_be_bytes([s[0], s[1], s[2], s[3]]))
            }
        }
    }
}

/// Comparison predicate applied during interactive RAM cheat searching.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum SearchFilter {
    Exact(u32),
    NotEqual(u32),
    GreaterThan(u32),
    LessThan(u32),
    Changed,
    Unchanged,
    Increased,
    Decreased,
    IncreasedBy(u32),
    DecreasedBy(u32),
}

/// Matching address candidate tracked by [`RamSearcher`].
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct RamCandidate {
    pub offset: u32,
    pub previous: u32,
    pub current: u32,
}

/// Interactive RAM value search engine for Web UI (`<wmul-cheat-panel>`) and CLI TUI.
#[derive(Clone, Debug)]
pub struct RamSearcher {
    width: SearchWidth,
    candidates: Vec<RamCandidate>,
}

impl RamSearcher {
    pub fn new(width: SearchWidth) -> Self {
        Self {
            width,
            candidates: Vec::new(),
        }
    }

    #[inline]
    pub const fn width(&self) -> SearchWidth {
        self.width
    }

    #[inline]
    pub fn candidates(&self) -> &[RamCandidate] {
        &self.candidates
    }

    /// Initializes the candidate list from an initial RAM snapshot, optionally applying an
    /// immediate `initial_filter` (e.g. `Some(SearchFilter::Exact(3))`).
    pub fn start(&mut self, mem: &[u8], width: SearchWidth, initial_filter: Option<SearchFilter>) {
        self.width = width;
        self.candidates.clear();
        let step = width.byte_len();
        if mem.len() < step {
            return;
        }
        for offset in 0..=mem.len() - step {
            if let Some(val) = width.read(mem, offset) {
                let keep = match initial_filter {
                    Some(SearchFilter::Exact(target)) => val == target,
                    Some(SearchFilter::NotEqual(target)) => val != target,
                    Some(SearchFilter::GreaterThan(target)) => val > target,
                    Some(SearchFilter::LessThan(target)) => val < target,
                    _ => true,
                };
                if keep {
                    self.candidates.push(RamCandidate {
                        offset: offset as u32,
                        previous: val,
                        current: val,
                    });
                }
            }
        }
    }

    /// Refines the candidate list against a newer RAM snapshot and returns the surviving matches.
    pub fn filter(&mut self, mem: &[u8], filter: SearchFilter) -> &[RamCandidate] {
        let width = self.width;
        self.candidates.retain_mut(|cand| {
            let Some(new_val) = width.read(mem, cand.offset as usize) else {
                return false;
            };
            let prev = cand.current;
            let keep = match filter {
                SearchFilter::Exact(v) => new_val == v,
                SearchFilter::NotEqual(v) => new_val != v,
                SearchFilter::GreaterThan(v) => new_val > v,
                SearchFilter::LessThan(v) => new_val < v,
                SearchFilter::Changed => new_val != prev,
                SearchFilter::Unchanged => new_val == prev,
                SearchFilter::Increased => new_val > prev,
                SearchFilter::Decreased => new_val < prev,
                SearchFilter::IncreasedBy(d) => new_val == prev.wrapping_add(d),
                SearchFilter::DecreasedBy(d) => prev == new_val.wrapping_add(d),
            };
            if keep {
                cand.previous = prev;
                cand.current = new_val;
            }
            keep
        });
        &self.candidates
    }
}

impl Default for RamSearcher {
    fn default() -> Self {
        Self::new(SearchWidth::U8)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fastmem::PAGE_SIZE;

    #[test]
    fn nes_game_genie_6_and_8_char_decode() {
        let c6 = NesGameGenieDecoder.decode("GOSSIP").unwrap();
        assert_eq!(
            c6,
            CheatKind::RomCompareReplace {
                addr: 0xD1DD,
                value: 0x14,
                compare: None
            }
        );

        let c8 = NesGameGenieDecoder.decode("APZLGITY").unwrap();
        assert_eq!(
            c8,
            CheatKind::RomCompareReplace {
                addr: 0xB524,
                value: 0x10,
                compare: Some(0x76)
            }
        );
    }

    #[test]
    fn snes_game_genie_par_and_raw_decode() {
        let snes = SnesGameGenieDecoder.decode("3C6D-4DDD").unwrap();
        assert_eq!(
            snes,
            CheatKind::RomCompareReplace {
                addr: 0x80_8000,
                value: 0xEA,
                compare: None
            }
        );

        let par = ProActionReplayDecoder.decode("7E0DBE63").unwrap();
        assert_eq!(
            par,
            CheatKind::RamWrite {
                region_id: 0,
                addr: 0x7E_0DBE,
                value: 0x63,
                width: CheatWidth::U8,
                compare: None,
            }
        );

        let raw = RawCheatDecoder.decode("01:075A:16:03E7=0005").unwrap();
        assert_eq!(
            raw,
            CheatKind::RamWrite {
                region_id: 1,
                addr: 0x075A,
                value: 0x03E7,
                width: CheatWidth::U16,
                compare: Some(5),
            }
        );
    }

    #[test]
    fn cheat_engine_ram_apply_and_cow_sync() {
        let mut engine = CheatEngine::new();
        assert_eq!(engine.active_table_hash(), [0u8; 32]);

        engine
            .parse_and_add(SystemId::Nes, "Lives", "075A:8:09")
            .unwrap();
        engine
            .parse_and_add(SystemId::Nes, "GG6", "GOSSIP")
            .unwrap();
        assert_ne!(engine.active_table_hash(), [0u8; 32]);

        let mut wram = vec![0u8; 0x800];
        let applied = engine.apply_frame_ram_cheats(
            &mut wram,
            |ram, _, addr, _| ram.get(addr as usize).map(|&b| b as u32),
            |ram, _, addr, val, _| {
                if let Some(slot) = ram.get_mut(addr as usize) {
                    *slot = val as u8;
                }
            },
        );
        assert_eq!(applied, 1);
        assert_eq!(wram[0x75A], 9);

        let rom = vec![0x33u8; PAGE_SIZE * 8];
        let mut pt = FastmemPageTable::new(16, 1);
        // Map $D000..$DFFF to rom page 5.
        pt.map_rom_page(0xD, PAGE_SIZE * 5);
        assert_eq!(engine.sync_rom_cheats(&mut pt, &rom), 1);
        assert_eq!(pt.read_u8(0xD1DD, &wram, &rom), Some(0x14));
        // Second sync with unchanged revision is a zero-work no-op.
        assert_eq!(engine.sync_rom_cheats(&mut pt, &rom), 0);
    }

    #[test]
    fn ram_searcher_narrows_candidates() {
        let mut mem = vec![0u8; 64];
        mem[10] = 3;
        mem[25] = 3;
        mem[40] = 5;

        let mut searcher = RamSearcher::default();
        searcher.start(&mem, SearchWidth::U8, Some(SearchFilter::Exact(3)));
        assert_eq!(searcher.candidates().len(), 2);

        mem[10] = 2; // decreased by 1
        mem[25] = 3; // unchanged
        let matches = searcher.filter(&mem, SearchFilter::DecreasedBy(1));
        assert_eq!(matches.len(), 1);
        assert_eq!(
            matches[0],
            RamCandidate {
                offset: 10,
                previous: 3,
                current: 2
            }
        );
    }

    #[test]
    fn ards_decodes_8_16_32_bit_writes() {
        assert_eq!(ArdsCheatDecoder.format_name(), "Action Replay DS");

        let w32 = ArdsCheatDecoder.decode("020A1234 12345678").unwrap();
        assert_eq!(
            w32,
            CheatKind::RamWrite {
                region_id: 0,
                addr: 0x020A_1234,
                value: 0x1234_5678,
                width: CheatWidth::U32,
                compare: None,
            }
        );

        let w16 = ArdsCheatDecoder.decode("120A1238 ABCD03E7").unwrap();
        assert_eq!(
            w16,
            CheatKind::RamWrite {
                region_id: 0,
                addr: 0x020A_1238,
                value: 0x03E7,
                width: CheatWidth::U16,
                compare: None,
            }
        );

        let w8 = ArdsCheatDecoder.decode("220A123A FFFFFF63").unwrap();
        assert_eq!(
            w8,
            CheatKind::RamWrite {
                region_id: 0,
                addr: 0x020A_123A,
                value: 0x63,
                width: CheatWidth::U8,
                compare: None,
            }
        );
    }

    #[test]
    fn ards_decodes_offset_conditionals_patch_block_and_terminator() {
        // D3 sets offset, DC adds to offset, D2 resets offset and clears conditionals.
        let offset_script = "\
            D3000000 02000000\n\
            000A1000 DEADBEEF\n\
            DC000000 00000100\n\
            100A1004 00001234; 200A1006 0000007F\n\
            D2000000 00000000\n\
            220B0000 00000001";
        let writes = ArdsCheatDecoder::decode_script(offset_script).unwrap();
        assert_eq!(
            writes,
            vec![
                CheatKind::RamWrite {
                    region_id: 0,
                    addr: 0x020A_1000,
                    value: 0xDEAD_BEEF,
                    width: CheatWidth::U32,
                    compare: None,
                },
                CheatKind::RamWrite {
                    region_id: 0,
                    addr: 0x020A_1104,
                    value: 0x1234,
                    width: CheatWidth::U16,
                    compare: None,
                },
                CheatKind::RamWrite {
                    region_id: 0,
                    addr: 0x020A_1106,
                    value: 0x7F,
                    width: CheatWidth::U8,
                    compare: None,
                },
                CheatKind::RamWrite {
                    region_id: 0,
                    addr: 0x020B_0000,
                    value: 0x01,
                    width: CheatWidth::U8,
                    compare: None,
                },
            ]
        );

        // Single offset-adjusted write also works via CheatCodeDecoder::decode.
        let single_offset = ArdsCheatDecoder
            .decode("D3000000 02000000; 00000040 00000099; D2000000 00000000")
            .unwrap();
        assert_eq!(
            single_offset,
            CheatKind::RamWrite {
                region_id: 0,
                addr: 0x0200_0040,
                value: 0x99,
                width: CheatWidth::U32,
                compare: None,
            }
        );

        // Conditionals 0x3..=0xA: exact 0x5 and unmasked 0x9 preserve `compare`, others parse cleanly.
        let cond_script = "\
            52001000 00000005\n\
            02001000 00000009\n\
            D0000000 00000000\n\
            92001004 0000000A\n\
            12001004 000000FF\n\
            D0000000 00000000\n\
            94000130 FFFB0000\n\
            32001008 00000010\n\
            4200100C 00000020\n\
            62001010 00000000\n\
            72001014 00000001\n\
            82001018 00000002\n\
            A200101C 00000003\n\
            22001020 00000042\n\
            D2000000 00000000";
        let cond_writes = ArdsCheatDecoder::decode_script(cond_script).unwrap();
        assert_eq!(
            cond_writes,
            vec![
                CheatKind::RamWrite {
                    region_id: 0,
                    addr: 0x0200_1000,
                    value: 9,
                    width: CheatWidth::U32,
                    compare: Some(5),
                },
                CheatKind::RamWrite {
                    region_id: 0,
                    addr: 0x0200_1004,
                    value: 0xFF,
                    width: CheatWidth::U16,
                    compare: Some(0x0A),
                },
                CheatKind::RamWrite {
                    region_id: 0,
                    addr: 0x0200_1020,
                    value: 0x42,
                    width: CheatWidth::U8,
                    compare: None,
                },
            ]
        );

        // 0xE patch block: 7 bytes -> 1x U32 + 1x U16 + 1x U8 with offset adjustment.
        let patch_script = "\
            D3000000 02000000\n\
            E0000200 00000007\n\
            44332211 00776655\n\
            D2000000 00000000";
        let patch_writes = ArdsCheatDecoder::decode_script(patch_script).unwrap();
        assert_eq!(
            patch_writes,
            vec![
                CheatKind::RamWrite {
                    region_id: 0,
                    addr: 0x0200_0200,
                    value: 0x4433_2211,
                    width: CheatWidth::U32,
                    compare: None,
                },
                CheatKind::RamWrite {
                    region_id: 0,
                    addr: 0x0200_0204,
                    value: 0x6655,
                    width: CheatWidth::U16,
                    compare: None,
                },
                CheatKind::RamWrite {
                    region_id: 0,
                    addr: 0x0200_0206,
                    value: 0x77,
                    width: CheatWidth::U8,
                    compare: None,
                },
            ]
        );

        // CheatEngine::parse_and_add integrates multi-entry ARDS scripts for SystemId::Nds.
        let mut engine = CheatEngine::new();
        let first_id = engine
            .parse_and_add(SystemId::Nds, "NDS Patch", patch_script)
            .unwrap();
        assert_eq!(first_id, 1);
        assert_eq!(engine.table().entries().len(), 3);
    }

    #[test]
    fn ards_rejects_invalid_codes() {
        assert_eq!(
            ArdsCheatDecoder::decode_script("   ; \n  "),
            Err(CheatDecodeError::EmptyCode)
        );
        // Odd number of words.
        assert!(matches!(
            ArdsCheatDecoder::decode_script("020A1234"),
            Err(CheatDecodeError::InvalidLength { .. })
        ));
        // Word not 8 hex digits.
        assert!(matches!(
            ArdsCheatDecoder::decode_script("020A123 00000001"),
            Err(CheatDecodeError::InvalidLength { .. })
        ));
        // Non-hex character.
        assert_eq!(
            ArdsCheatDecoder::decode_script("020A123G 00000001"),
            Err(CheatDecodeError::InvalidCharacter('G'))
        );
        // Unsupported opcodes (0xB, 0xC, 0xF, bad 0xD subtype, malformed D2).
        assert!(matches!(
            ArdsCheatDecoder::decode_script("F2000000 00000000"),
            Err(CheatDecodeError::UnsupportedFormat(_))
        ));
        assert!(matches!(
            ArdsCheatDecoder::decode_script("B2000000 00000000"),
            Err(CheatDecodeError::UnsupportedFormat(_))
        ));
        assert!(matches!(
            ArdsCheatDecoder::decode_script("D2000001 00000000"),
            Err(CheatDecodeError::UnsupportedFormat(_))
        ));
        // Truncated 0xE patch block and overflow-guarded huge length.
        assert!(matches!(
            ArdsCheatDecoder::decode_script("E2000100 00000010\n11223344 55667788"),
            Err(CheatDecodeError::InvalidSyntax(_))
        ));
        assert!(matches!(
            ArdsCheatDecoder::decode_script("E2000100 FFFFFFFF"),
            Err(CheatDecodeError::InvalidSyntax(_))
        ));
        // Single-entry decode rejects empty-effect control-only scripts and multi-write scripts.
        assert!(matches!(
            ArdsCheatDecoder.decode("D2000000 00000000"),
            Err(CheatDecodeError::InvalidSyntax(_))
        ));
        assert!(matches!(
            ArdsCheatDecoder.decode("02000000 00000001\n02000004 00000002"),
            Err(CheatDecodeError::InvalidSyntax(_))
        ));
    }

    fn psp_ram_read(ram: &[u8], _region: u8, addr: u32, width: CheatWidth) -> Option<u32> {
        let off = addr.checked_sub(PSP_USER_RAM_BASE)? as usize;
        let n = width.byte_len();
        let slice = ram.get(off..off + n)?;
        let mut buf = [0u8; 4];
        buf[..n].copy_from_slice(slice);
        Some(u32::from_le_bytes(buf))
    }

    fn psp_ram_write(ram: &mut [u8], _region: u8, addr: u32, val: u32, width: CheatWidth) {
        let Some(off) = addr.checked_sub(PSP_USER_RAM_BASE).map(|v| v as usize) else {
            return;
        };
        let n = width.byte_len();
        if let Some(dst) = ram.get_mut(off..off + n) {
            dst.copy_from_slice(&val.to_le_bytes()[..n]);
        }
    }

    #[test]
    fn cwcheat_decodes_8_16_32_bit_writes_and_headers() {
        assert_eq!(CwCheatDecoder.format_name(), "CWCheat");

        let w8 = CwCheatDecoder.decode("_L 0x00123456 0x00000063").unwrap();
        assert_eq!(
            w8,
            CheatKind::RamWrite {
                region_id: 0,
                addr: PSP_USER_RAM_BASE + 0x0012_3456,
                value: 0x63,
                width: CheatWidth::U8,
                compare: None,
            }
        );

        let w16 = CwCheatDecoder.decode("_L 0x10001000 0xABCD03E7").unwrap();
        assert_eq!(
            w16,
            CheatKind::RamWrite {
                region_id: 0,
                addr: PSP_USER_RAM_BASE + 0x1000,
                value: 0x03E7,
                width: CheatWidth::U16,
                compare: None,
            }
        );

        let w32 = CwCheatDecoder
            .decode("_S ULUS-10000\n_G Demo: PSP\n_C1 Max Gil: 999999\n_L 0x20002000 0x000F423F # comment")
            .unwrap();
        assert_eq!(
            w32,
            CheatKind::RamWrite {
                region_id: 0,
                addr: PSP_USER_RAM_BASE + 0x2000,
                value: 999_999,
                width: CheatWidth::U32,
                compare: None,
            }
        );

        // SystemId::Psp routes both CWCheat and Raw codes seamlessly.
        let psp_cw =
            CheatEngine::decode_for_system(SystemId::Psp, "_L 0x20010000 0xDEADBEEF").unwrap();
        assert_eq!(
            psp_cw,
            CheatKind::RamWrite {
                region_id: 0,
                addr: 0x0881_0000,
                value: 0xDEAD_BEEF,
                width: CheatWidth::U32,
                compare: None,
            }
        );
        let psp_cw_header_with_colon = CheatEngine::decode_for_system(
            SystemId::Psp,
            "_C0 Health: Full\n_L 0x10010004 0x000003E7",
        )
        .unwrap();
        assert_eq!(
            psp_cw_header_with_colon,
            CheatKind::RamWrite {
                region_id: 0,
                addr: 0x0881_0004,
                value: 999,
                width: CheatWidth::U16,
                compare: None,
            }
        );
        let psp_raw =
            CheatEngine::decode_for_system(SystemId::Psp, "08900000:32:12345678").unwrap();
        assert_eq!(
            psp_raw,
            CheatKind::RamWrite {
                region_id: 0,
                addr: 0x0890_0000,
                value: 0x1234_5678,
                width: CheatWidth::U32,
                compare: None,
            }
        );
    }

    #[test]
    fn cwcheat_decodes_multi_write_0x8_and_0x4_and_same_addr_conditionals() {
        // 0x8 8-bit multi-write: 3 writes at offset 0x100, step +2 bytes, value 0x10 step +5.
        let mw8 = "\
            _L 0x80000100 0x00030002\n\
            _L 0x00000010 0x00000005";
        let writes8 = CwCheatDecoder::decode_script(mw8).unwrap();
        assert_eq!(
            writes8,
            vec![
                CheatKind::RamWrite {
                    region_id: 0,
                    addr: PSP_USER_RAM_BASE + 0x100,
                    value: 0x10,
                    width: CheatWidth::U8,
                    compare: None,
                },
                CheatKind::RamWrite {
                    region_id: 0,
                    addr: PSP_USER_RAM_BASE + 0x102,
                    value: 0x15,
                    width: CheatWidth::U8,
                    compare: None,
                },
                CheatKind::RamWrite {
                    region_id: 0,
                    addr: PSP_USER_RAM_BASE + 0x104,
                    value: 0x1A,
                    width: CheatWidth::U8,
                    compare: None,
                },
            ]
        );

        // 0x8 16-bit multi-write: 2 writes at offset 0x200, step 2 halfwords (+4 bytes), val 0x100 +0x10.
        let mw16 = "\
            _L 0x80000200 0x00020002\n\
            _L 0x10000100 0x00000010";
        let writes16 = CwCheatDecoder::decode_script(mw16).unwrap();
        assert_eq!(
            writes16,
            vec![
                CheatKind::RamWrite {
                    region_id: 0,
                    addr: PSP_USER_RAM_BASE + 0x200,
                    value: 0x0100,
                    width: CheatWidth::U16,
                    compare: None,
                },
                CheatKind::RamWrite {
                    region_id: 0,
                    addr: PSP_USER_RAM_BASE + 0x204,
                    value: 0x0110,
                    width: CheatWidth::U16,
                    compare: None,
                },
            ]
        );

        // 0x4 32-bit multi-write.
        let mw32 = "\
            _L 0x40000300 0x00020001\n\
            _L 0x00001000 0x00000100";
        let writes32 = CwCheatDecoder::decode_script(mw32).unwrap();
        assert_eq!(
            writes32,
            vec![
                CheatKind::RamWrite {
                    region_id: 0,
                    addr: PSP_USER_RAM_BASE + 0x300,
                    value: 0x1000,
                    width: CheatWidth::U32,
                    compare: None,
                },
                CheatKind::RamWrite {
                    region_id: 0,
                    addr: PSP_USER_RAM_BASE + 0x304,
                    value: 0x1100,
                    width: CheatWidth::U32,
                    compare: None,
                },
            ]
        );

        // Same-address 0xD equality conditional lowers directly to RamWrite { compare: Some(...) }.
        let cond_d = "\
            _L 0xD0000400 0x00000005\n\
            _L 0x10000400 0x000003E7\n\
            _L 0xD0000000 0x00000000";
        assert_eq!(
            CwCheatDecoder.decode(cond_d).unwrap(),
            CheatKind::RamWrite {
                region_id: 0,
                addr: PSP_USER_RAM_BASE + 0x400,
                value: 0x03E7,
                width: CheatWidth::U16,
                compare: Some(5),
            }
        );

        // Same-address 0xE 8-bit 1-line equality conditional also lowers to RamWrite { compare }.
        let cond_e = "\
            _L 0xE101000A 0x00000410\n\
            _L 0x00000410 0x000000FF";
        assert_eq!(
            CwCheatDecoder.decode(cond_e).unwrap(),
            CheatKind::RamWrite {
                region_id: 0,
                addr: PSP_USER_RAM_BASE + 0x410,
                value: 0xFF,
                width: CheatWidth::U8,
                compare: Some(0x0A),
            }
        );
    }

    #[test]
    fn cwcheat_engine_evaluates_pointer_writes_conditionals_jokers_and_inc_dec() {
        let mut engine = CheatEngine::new();
        let mut ram = vec![0u8; 0x4000];

        // 1. Single-level 0x6 32-bit pointer write: *[0x0880_0100] + 0x20 = 0x11223344
        let ptr_single = "\
            _L 0x60000100 0x11223344\n\
            _L 0x00020001 0x00000020";
        let id_ptr = engine
            .parse_and_add(SystemId::Psp, "Single Pointer", ptr_single)
            .unwrap();

        // 2. Multi-level 0x6 16-bit negative-offset pointer write:
        //    ptr1 = *[0x0880_0110], ptr2 = *[ptr1 + 0x10], *[ptr2 - 0x04] = 0x03E7
        let ptr_multi = "\
            _L 0x60000110 0x000003E7\n\
            _L 0x00040002 0x00000004\n\
            _L 0x20000010 0x00000000";
        engine
            .parse_and_add(SystemId::Psp, "Multi Pointer", ptr_multi)
            .unwrap();

        // 3. 0xE multi-line cross-address conditional: if u16[0x0880_0200] == 0x0001, execute 2 writes.
        let cond_multi = "\
            _L 0xE0020001 0x00000200\n\
            _L 0x00000210 0x000000AA\n\
            _L 0x00000211 0x000000BB\n\
            _L 0x00000212 0x000000CC";
        engine
            .parse_and_add(SystemId::Psp, "Cond Multi", cond_multi)
            .unwrap();

        // 4. Joker button conditional (0xD0000000 0x10000100 -> L trigger 0x0100).
        let joker_code = "\
            _L 0xD0000000 0x10000100\n\
            _L 0x00000220 0x00000077";
        engine
            .parse_and_add(SystemId::Psp, "Joker L", joker_code)
            .unwrap();

        // 5. 0x3 16-bit increment at 0x0880_0230 by +5.
        engine
            .parse_and_add(SystemId::Psp, "Inc16", "_L 0x30300005 0x00000230")
            .unwrap();

        assert_ne!(engine.active_table_hash(), [0u8; 32]);

        // Frame 1: pointers are null (0) and condition flag is 0 -> pointers skipped safely,
        // cond lines 1..2 skipped while unguarded line 3 (0x212 = 0xCC) runs, joker skipped, inc runs!
        engine.apply_frame_ram_cheats_with_buttons(
            0,
            &mut ram,
            |r, reg, a, w| psp_ram_read(r, reg, a, w),
            |r, reg, a, v, w| psp_ram_write(r, reg, a, v, w),
        );
        assert_eq!(ram[0x210], 0);
        assert_eq!(ram[0x211], 0);
        assert_eq!(ram[0x212], 0xCC);
        assert_eq!(ram[0x220], 0);
        assert_eq!(u16::from_le_bytes([ram[0x230], ram[0x231]]), 5);

        // Populate pointers & condition flag, press L button (0x0100).
        psp_ram_write(
            &mut ram,
            0,
            PSP_USER_RAM_BASE + 0x100,
            PSP_USER_RAM_BASE + 0x500,
            CheatWidth::U32,
        );
        psp_ram_write(
            &mut ram,
            0,
            PSP_USER_RAM_BASE + 0x110,
            PSP_USER_RAM_BASE + 0x600,
            CheatWidth::U32,
        );
        psp_ram_write(
            &mut ram,
            0,
            PSP_USER_RAM_BASE + 0x610,
            PSP_USER_RAM_BASE + 0x700,
            CheatWidth::U32,
        );
        psp_ram_write(&mut ram, 0, PSP_USER_RAM_BASE + 0x200, 1, CheatWidth::U16);

        engine.apply_frame_ram_cheats_with_buttons(
            0x0100,
            &mut ram,
            |r, reg, a, w| psp_ram_read(r, reg, a, w),
            |r, reg, a, v, w| psp_ram_write(r, reg, a, v, w),
        );
        assert_eq!(
            psp_ram_read(&ram, 0, PSP_USER_RAM_BASE + 0x520, CheatWidth::U32),
            Some(0x1122_3344)
        );
        assert_eq!(
            psp_ram_read(&ram, 0, PSP_USER_RAM_BASE + 0x6FC, CheatWidth::U16),
            Some(0x03E7)
        );
        assert_eq!(ram[0x210], 0xAA);
        assert_eq!(ram[0x211], 0xBB);
        assert_eq!(ram[0x220], 0x77);
        assert_eq!(u16::from_le_bytes([ram[0x230], ram[0x231]]), 10);

        // Disabling entry `id_ptr` stops writing through that pointer; replacing table preserves programs.
        assert!(engine.table_mut().set_enabled(id_ptr, false));
        psp_ram_write(&mut ram, 0, PSP_USER_RAM_BASE + 0x520, 0, CheatWidth::U32);
        let cloned_table = engine.table().clone();
        let mut engine2 = CheatEngine::new();
        engine2.replace_table(cloned_table);
        engine2.apply_frame_ram_cheats(
            &mut ram,
            |r, reg, a, w| psp_ram_read(r, reg, a, w),
            |r, reg, a, v, w| psp_ram_write(r, reg, a, v, w),
        );
        assert_eq!(
            psp_ram_read(&ram, 0, PSP_USER_RAM_BASE + 0x520, CheatWidth::U32),
            Some(0)
        );
        // Re-enabling on engine2 resumes pointer writes!
        assert!(engine2.table_mut().set_enabled(id_ptr, true));
        engine2.apply_frame_ram_cheats(
            &mut ram,
            |r, reg, a, w| psp_ram_read(r, reg, a, w),
            |r, reg, a, v, w| psp_ram_write(r, reg, a, v, w),
        );
        assert_eq!(
            psp_ram_read(&ram, 0, PSP_USER_RAM_BASE + 0x520, CheatWidth::U32),
            Some(0x1122_3344)
        );
    }

    #[test]
    fn cwcheat_rejects_invalid_and_truncated_codes() {
        assert_eq!(
            CwCheatDecoder::parse_program("  _C0 Only Header\n# comment "),
            Err(CheatDecodeError::EmptyCode)
        );
        assert_eq!(
            CwCheatDecoder::parse_program("_L 0x2000100G 0x00000001"),
            Err(CheatDecodeError::InvalidCharacter('G'))
        );
        assert!(matches!(
            CwCheatDecoder::parse_program("_L 0x20001000"),
            Err(CheatDecodeError::InvalidLength { .. })
        ));
        assert!(matches!(
            CwCheatDecoder::parse_program("_L 0x60000100 0x12345678"),
            Err(CheatDecodeError::InvalidSyntax(_))
        ));
        assert!(matches!(
            CwCheatDecoder::parse_program("_L 0x80000100 0xFFFF0001\n_L 0x00000001 0x00000000"),
            Err(CheatDecodeError::InvalidSyntax(_))
        ));
        assert!(matches!(
            CwCheatDecoder::parse_program("_L 0xF0000000 0x00000000"),
            Err(CheatDecodeError::UnsupportedFormat(_))
        ));
        // Dynamic 0x6 code rejected by static-only decode_script, accepted by parse_program.
        assert!(matches!(
            CwCheatDecoder::decode_script("_L 0x60000100 0x11223344\n_L 0x00020001 0x00000020"),
            Err(CheatDecodeError::UnsupportedFormat(_))
        ));
    }

    #[test]
    fn cwcheat_apply_frame_to_inspector_handles_static_and_dynamic_cheats() {
        use wasmulator_core_api::{
            BreakpointKind, DisasmLine, MemoryRegionDesc, RegisterEntry, VideoDebugSnapshot,
        };

        struct MockPspInspector {
            ram: Vec<u8>,
        }
        impl DebugInspector for MockPspInspector {
            fn cpu_count(&self) -> u8 {
                1
            }
            fn read_registers(&self, _cpu_id: u8) -> Vec<RegisterEntry> {
                Vec::new()
            }
            fn disassemble(&self, _cpu_id: u8, _addr: u32, _count: usize) -> Vec<DisasmLine> {
                Vec::new()
            }
            fn memory_regions(&self) -> &'static [MemoryRegionDesc] {
                &[]
            }
            fn read_memory(&self, region_id: u8, offset: u32, out: &mut [u8]) -> usize {
                if region_id != 0 {
                    return 0;
                }
                let Some(rel) = offset.checked_sub(PSP_USER_RAM_BASE).map(|v| v as usize) else {
                    return 0;
                };
                if rel + out.len() > self.ram.len() {
                    return 0;
                }
                out.copy_from_slice(&self.ram[rel..rel + out.len()]);
                out.len()
            }
            fn write_memory(&mut self, region_id: u8, offset: u32, data: &[u8]) -> usize {
                if region_id != 0 {
                    return 0;
                }
                let Some(rel) = offset.checked_sub(PSP_USER_RAM_BASE).map(|v| v as usize) else {
                    return 0;
                };
                if rel + data.len() > self.ram.len() {
                    return 0;
                }
                self.ram[rel..rel + data.len()].copy_from_slice(data);
                data.len()
            }
            fn inspect_video_state(&self) -> VideoDebugSnapshot {
                VideoDebugSnapshot::default()
            }
            fn set_breakpoint(&mut self, _cpu_id: u8, _addr: u32, _kind: BreakpointKind) -> u32 {
                0
            }
            fn clear_breakpoint(&mut self, _id: u32) {}
        }

        let mut insp = MockPspInspector {
            ram: vec![0u8; 0x2000],
        };
        // Write pointer at 0x0880_0040 -> 0x0880_0800.
        let ptr_bytes = (PSP_USER_RAM_BASE + 0x0800).to_le_bytes();
        insp.ram[0x40..0x44].copy_from_slice(&ptr_bytes);

        let mut engine = CheatEngine::new();
        engine
            .parse_and_add(SystemId::Psp, "Static", "_L 0x20000010 0xCAFEBABE")
            .unwrap();
        engine
            .parse_and_add(
                SystemId::Psp,
                "DynamicPtr",
                "_L 0x60000040 0x00001234\n_L 0x00010001 0x00000008",
            )
            .unwrap();

        let applied = engine.apply_frame_to_inspector(&mut insp);
        assert_eq!(applied, 2);
        assert_eq!(
            u32::from_le_bytes([
                insp.ram[0x10],
                insp.ram[0x11],
                insp.ram[0x12],
                insp.ram[0x13]
            ]),
            0xCAFE_BABE
        );
        assert_eq!(
            u16::from_le_bytes([insp.ram[0x808], insp.ram[0x809]]),
            0x1234
        );
    }

    #[test]
    fn gb_game_genie_6_and_9_char_decode_and_cow_patch() {
        assert_eq!(GbGameGenieDecoder.format_name(), "GB Game Genie");

        // 6-char codes (with hyphens, without hyphens, lowercase, and ROM bounds 0x0000 & 0x7FFF).
        assert_eq!(
            GbGameGenieDecoder.decode("004-BCE").unwrap(),
            CheatKind::RomCompareReplace {
                addr: 0x14BC,
                value: 0x00,
                compare: None,
            }
        );
        assert_eq!(
            GbGameGenieDecoder.decode("004bce").unwrap(),
            CheatKind::RomCompareReplace {
                addr: 0x14BC,
                value: 0x00,
                compare: None,
            }
        );
        assert_eq!(
            GbGameGenieDecoder.decode("FF0-00F").unwrap(),
            CheatKind::RomCompareReplace {
                addr: 0x0000,
                value: 0xFF,
                compare: None,
            }
        );
        assert_eq!(
            GbGameGenieDecoder.decode("A5F-FF8").unwrap(),
            CheatKind::RomCompareReplace {
                addr: 0x7FFF,
                value: 0xA5,
                compare: None,
            }
        );

        // 9-char codes: raw_cmp = (n6 << 4) | n8; compare = raw_cmp.rotate_right(2) ^ 0xBA.
        assert_eq!(
            GbGameGenieDecoder.decode("004-BCE-E66").unwrap(),
            CheatKind::RomCompareReplace {
                addr: 0x14BC,
                value: 0x00,
                compare: Some(0x03),
            }
        );
        assert_eq!(
            GbGameGenieDecoder.decode("011-76F-E6A").unwrap(),
            CheatKind::RomCompareReplace {
                addr: 0x0176,
                value: 0x01,
                compare: Some(0x00),
            }
        );
        assert_eq!(
            GbGameGenieDecoder.decode("FF2-50F-6E2").unwrap(),
            CheatKind::RomCompareReplace {
                addr: 0x0250,
                value: 0xFF,
                compare: Some(0x22),
            }
        );
        assert_eq!(
            GbGameGenieDecoder.decode("3E4-A8A-2AA").unwrap(),
            CheatKind::RomCompareReplace {
                addr: 0x54A8,
                value: 0x3E,
                compare: Some(0x30),
            }
        );
        assert_eq!(
            GbGameGenieDecoder.decode("  3e4a8a2aa  ").unwrap(),
            CheatKind::RomCompareReplace {
                addr: 0x54A8,
                value: 0x3E,
                compare: Some(0x30),
            }
        );

        // Exhaustive round-trip across all 256 compare bytes, cross-checking both mathematically
        // equivalent formulas: `ror2(raw) ^ 0xBA == ror2(!raw) ^ 0x45`.
        for expected_cmp in 0u8..=255u8 {
            let encoded = (expected_cmp ^ 0xBA).rotate_left(2);
            assert_eq!((!encoded).rotate_right(2) ^ 0x45, expected_cmp);
            let n6 = encoded >> 4;
            let n7 = n6 ^ 0x8;
            let n8 = encoded & 0xF;
            let code = format!("5A1-23B-{n6:X}{n7:X}{n8:X}");
            assert_eq!(
                GbGameGenieDecoder.decode(&code).unwrap(),
                CheatKind::RomCompareReplace {
                    addr: 0x4123,
                    value: 0x5A,
                    compare: Some(expected_cmp),
                }
            );
        }

        // Verify CoW Fastmem ROM patching applies matching compare bytes and skips mismatches.
        let mut rom = vec![0x99u8; PAGE_SIZE * 8];
        rom[0x14BC] = 0x03; // matches 004-BCE-E66 compare byte 0x03
        rom[0x54A8] = 0xFF; // mismatches 3E4-A8A-2AA compare byte 0x30
        let mut pt = FastmemPageTable::new(16, 2);
        for p in 0..8 {
            pt.map_rom_page(p, p * PAGE_SIZE);
        }
        let mut engine = CheatEngine::new();
        engine
            .parse_and_add(SystemId::Gb, "GG9 Match", "004-BCE-E66")
            .unwrap();
        engine
            .parse_and_add(SystemId::Gb, "GG9 Mismatch", "3E4-A8A-2AA")
            .unwrap();
        engine
            .parse_and_add(SystemId::Gb, "GG6 Uncond", "A5F-FF8")
            .unwrap();
        assert_eq!(engine.sync_rom_cheats(&mut pt, &rom), 2);
        assert_eq!(pt.read_u8(0x14BC, &[], &rom), Some(0x00));
        assert_eq!(pt.read_u8(0x54A8, &[], &rom), Some(0xFF));
        assert_eq!(pt.read_u8(0x7FFF, &[], &rom), Some(0xA5));
        assert_eq!(rom[0x14BC], 0x03); // original ROM remains unmodified (CoW)
    }

    #[test]
    fn gb_game_genie_rejects_invalid_codes() {
        assert_eq!(
            GbGameGenieDecoder.decode(""),
            Err(CheatDecodeError::EmptyCode)
        );
        assert_eq!(
            GbGameGenieDecoder.decode("  ---  "),
            Err(CheatDecodeError::EmptyCode)
        );
        for bad_len in ["12345", "123-4567", "01FF16D0", "123-456-7890"] {
            assert!(
                matches!(
                    GbGameGenieDecoder.decode(bad_len),
                    Err(CheatDecodeError::InvalidLength { .. })
                ),
                "expected InvalidLength for '{bad_len}'"
            );
        }
        assert_eq!(
            GbGameGenieDecoder.decode("004-BCG"),
            Err(CheatDecodeError::InvalidCharacter('G'))
        );
        assert_eq!(
            GbGameGenieDecoder.decode("004-BCE-E6Z"),
            Err(CheatDecodeError::InvalidCharacter('Z'))
        );
        // 6th nibble in 0..=7 decodes to addr >= 0x8000 (outside GB ROM 0x0000..=0x7FFF).
        assert!(matches!(
            GbGameGenieDecoder.decode("120-007"),
            Err(CheatDecodeError::InvalidSyntax(_))
        ));
        assert!(matches!(
            GbGameGenieDecoder.decode("120-000-E66"),
            Err(CheatDecodeError::InvalidSyntax(_))
        ));
    }

    #[test]
    fn gb_gameshark_decodes_standard_wram_banked_and_sram_banked_codes() {
        assert_eq!(GbGameSharkDecoder.format_name(), "GB/GBC GameShark");

        // 01: Standard RAM writes across WRAM0, WRAM1, SRAM, OAM, HRAM (little-endian addr).
        let gs_wram0 = GbGameSharkDecoder.decode("016310C0").unwrap();
        assert_eq!(
            gs_wram0,
            CheatKind::RamWrite {
                region_id: GB_CHEAT_REGION_RAM,
                addr: 0x0000_C010,
                value: 0x63,
                width: CheatWidth::U8,
                compare: None,
            }
        );
        assert_eq!(GbGameSharkDecoder::cpu_addr(0x0000_C010), 0xC010);
        assert_eq!(GbGameSharkDecoder::wram_bank(0x0000_C010), None);

        let gs_wram1 = GbGameSharkDecoder.decode("01FF-16D0").unwrap();
        assert_eq!(
            gs_wram1,
            CheatKind::RamWrite {
                region_id: GB_CHEAT_REGION_RAM,
                addr: 0x0000_D016,
                value: 0xFF,
                width: CheatWidth::U8,
                compare: None,
            }
        );

        let gs_hram = GbGameSharkDecoder.decode("01 42 80 ff").unwrap();
        assert_eq!(
            gs_hram,
            CheatKind::RamWrite {
                region_id: GB_CHEAT_REGION_RAM,
                addr: 0x0000_FF80,
                value: 0x42,
                width: CheatWidth::U8,
                compare: None,
            }
        );

        // 90..=97: GBC WRAM bank selection for 0xD000..=0xDFFF (SVBK=0 aliases to bank 1).
        assert_eq!(
            GbGameSharkDecoder.decode("90EE00D0").unwrap(),
            CheatKind::RamWrite {
                region_id: GB_CHEAT_REGION_RAM,
                addr: 0x0001_D000,
                value: 0xEE,
                width: CheatWidth::U8,
                compare: None,
            }
        );
        for bank in 1u8..=7u8 {
            let code = format!("9{bank:X}AB34D1");
            let expected_addr = ((bank as u32) << 16) | 0xD134;
            assert_eq!(
                GbGameSharkDecoder.decode(&code).unwrap(),
                CheatKind::RamWrite {
                    region_id: GB_CHEAT_REGION_RAM,
                    addr: expected_addr,
                    value: 0xAB,
                    width: CheatWidth::U8,
                    compare: None,
                }
            );
            assert_eq!(GbGameSharkDecoder::wram_bank(expected_addr), Some(bank));
            assert_eq!(GbGameSharkDecoder::cpu_addr(expected_addr), 0xD134);
        }
        // Echo RAM 0xF000..=0xFDFF under 9X mirrors banked WRAM 0xD000..=0xDDFF.
        assert_eq!(
            GbGameSharkDecoder.decode("935512F1").unwrap(),
            CheatKind::RamWrite {
                region_id: GB_CHEAT_REGION_RAM,
                addr: 0x0003_D112,
                value: 0x55,
                width: CheatWidth::U8,
                compare: None,
            }
        );
        // Fixed WRAM0 (0xC000..=0xCFFF) under 9X stays unbanked (WRAM bank 0).
        assert_eq!(
            GbGameSharkDecoder.decode("927710C0").unwrap(),
            CheatKind::RamWrite {
                region_id: GB_CHEAT_REGION_RAM,
                addr: 0x0000_C010,
                value: 0x77,
                width: CheatWidth::U8,
                compare: None,
            }
        );

        // 80..=8F: Cartridge External SRAM bank selection for 0xA000..=0xBFFF.
        let gs_sram0 = GbGameSharkDecoder.decode("801100A0").unwrap();
        assert_eq!(
            gs_sram0,
            CheatKind::RamWrite {
                region_id: GB_CHEAT_REGION_SRAM,
                addr: 0x0000_A000,
                value: 0x11,
                width: CheatWidth::U8,
                compare: None,
            }
        );
        assert_eq!(GbGameSharkDecoder::sram_bank(0x0000_A000), 0);

        let gs_sram15 = GbGameSharkDecoder.decode("8F99FFBF").unwrap();
        assert_eq!(
            gs_sram15,
            CheatKind::RamWrite {
                region_id: GB_CHEAT_REGION_SRAM,
                addr: 0x000F_BFFF,
                value: 0x99,
                width: CheatWidth::U8,
                compare: None,
            }
        );
        assert_eq!(GbGameSharkDecoder::sram_bank(0x000F_BFFF), 15);
        assert_eq!(GbGameSharkDecoder::cpu_addr(0x000F_BFFF), 0xBFFF);
    }

    #[test]
    fn gb_gameshark_rejects_invalid_codes() {
        assert_eq!(
            GbGameSharkDecoder.decode(""),
            Err(CheatDecodeError::EmptyCode)
        );
        assert_eq!(
            GbGameSharkDecoder.decode("01FF16DG"),
            Err(CheatDecodeError::InvalidCharacter('G'))
        );
        for bad_len in ["01FF16D", "01FF16D00", "01FF"] {
            assert!(
                matches!(
                    GbGameSharkDecoder.decode(bad_len),
                    Err(CheatDecodeError::InvalidLength { .. })
                ),
                "expected InvalidLength for '{bad_len}'"
            );
        }
        // ROM addresses (< 0x8000) rejected.
        assert!(matches!(
            GbGameSharkDecoder.decode("01FF0000"),
            Err(CheatDecodeError::InvalidSyntax(_))
        ));
        assert!(matches!(
            GbGameSharkDecoder.decode("01FFFF7F"),
            Err(CheatDecodeError::InvalidSyntax(_))
        ));
        assert!(matches!(
            GbGameSharkDecoder.decode("91FF0040"),
            Err(CheatDecodeError::InvalidSyntax(_))
        ));
        // SRAM bank prefix 8X outside 0xA000..=0xBFFF rejected.
        assert!(matches!(
            GbGameSharkDecoder.decode("81FF00C0"),
            Err(CheatDecodeError::InvalidSyntax(_))
        ));
        assert!(matches!(
            GbGameSharkDecoder.decode("80FF00D0"),
            Err(CheatDecodeError::InvalidSyntax(_))
        ));
        // Unsupported bank/type prefix bytes rejected.
        for bad_type in ["00FF00C0", "02FF00D0", "98FF00D0", "FFFF00C0"] {
            assert!(
                matches!(
                    GbGameSharkDecoder.decode(bad_type),
                    Err(CheatDecodeError::UnsupportedFormat(_))
                ),
                "expected UnsupportedFormat for '{bad_type}'"
            );
        }
    }

    #[test]
    fn cheat_engine_gb_routes_game_genie_gameshark_and_raw_ram_rom() {
        let mut engine = CheatEngine::new();
        assert_eq!(engine.active_table_hash(), [0u8; 32]);

        // Game Genie (6-char & 9-char)
        let id_gg6 = engine
            .parse_and_add(SystemId::Gb, "GG6", "004-BCE")
            .unwrap();
        let id_gg9 = engine
            .parse_and_add(SystemId::Gb, "GG9", "004-BCE-E66")
            .unwrap();
        // GameShark (standard 01, GBC WRAM bank 92, SRAM bank 81)
        let id_gs_std = engine
            .parse_and_add(SystemId::Gb, "GS Std", "016310C0")
            .unwrap();
        let id_gs_wram = engine
            .parse_and_add(SystemId::Gb, "GS GBC WRAM2", "92AB20D1")
            .unwrap();
        let id_gs_sram = engine
            .parse_and_add(SystemId::Gb, "GS SRAM1", "817705A0")
            .unwrap();
        // Raw RAM & Raw ROM
        let id_raw_ram = engine
            .parse_and_add(SystemId::Gb, "Raw RAM", "C020:8:55=11")
            .unwrap();
        let id_raw_rom = engine
            .parse_and_add(SystemId::Gb, "Raw ROM", "ROM:0150:EA=00")
            .unwrap();

        assert_eq!(
            [id_gg6, id_gg9, id_gs_std, id_gs_wram, id_gs_sram, id_raw_ram, id_raw_rom],
            [1, 2, 3, 4, 5, 6, 7]
        );
        assert_ne!(engine.active_table_hash(), [0u8; 32]);
        assert_eq!(engine.table().active_rom_cheats().count(), 3);
        assert_eq!(engine.table().active_ram_cheats().count(), 4);

        // Verify Raw ROM validation rejects > 0xFF values/compare bytes.
        assert!(matches!(
            CheatEngine::decode_for_system(SystemId::Gb, "ROM:0150:100"),
            Err(CheatDecodeError::InvalidSyntax(_))
        ));
        assert!(matches!(
            CheatEngine::decode_for_system(SystemId::Gb, "ROM:0150:00=100"),
            Err(CheatDecodeError::InvalidSyntax(_))
        ));
        // Unsupported length for GB returns UnsupportedFormat.
        assert!(matches!(
            CheatEngine::decode_for_system(SystemId::Gb, "12345"),
            Err(CheatDecodeError::UnsupportedFormat(_))
        ));

        // Apply all 4 GB/GBC RAM cheats against a mock 32 KiB (8-bank) GBC WRAM + 16 KiB SRAM.
        struct MockGbMem {
            wram: [u8; 8 * 0x1000],
            sram: [u8; 2 * 0x2000],
            active_wram_bank: usize,
        }
        let mut mem = MockGbMem {
            wram: [0u8; 8 * 0x1000],
            sram: [0u8; 2 * 0x2000],
            active_wram_bank: 1,
        };
        mem.wram[0x0020] = 0x11; // satisfies Raw RAM compare `C020:8:55=11`

        let applied = engine.apply_frame_ram_cheats(
            &mut mem,
            |m, region, addr, _| {
                let cpu = GbGameSharkDecoder::cpu_addr(addr);
                if region == GB_CHEAT_REGION_SRAM {
                    let bank = GbGameSharkDecoder::sram_bank(addr) as usize;
                    let off = bank * 0x2000 + ((cpu as usize) - 0xA000);
                    m.sram.get(off).map(|&b| b as u32)
                } else if (0xC000..=0xCFFF).contains(&cpu) {
                    Some(m.wram[(cpu - 0xC000) as usize] as u32)
                } else if (0xD000..=0xDFFF).contains(&cpu) {
                    let bank = GbGameSharkDecoder::wram_bank(addr)
                        .map(usize::from)
                        .unwrap_or(m.active_wram_bank);
                    Some(m.wram[bank * 0x1000 + (cpu - 0xD000) as usize] as u32)
                } else {
                    None
                }
            },
            |m, region, addr, val, _| {
                let cpu = GbGameSharkDecoder::cpu_addr(addr);
                if region == GB_CHEAT_REGION_SRAM {
                    let bank = GbGameSharkDecoder::sram_bank(addr) as usize;
                    let off = bank * 0x2000 + ((cpu as usize) - 0xA000);
                    if let Some(slot) = m.sram.get_mut(off) {
                        *slot = val as u8;
                    }
                } else if (0xC000..=0xCFFF).contains(&cpu) {
                    m.wram[(cpu - 0xC000) as usize] = val as u8;
                } else if (0xD000..=0xDFFF).contains(&cpu) {
                    let bank = GbGameSharkDecoder::wram_bank(addr)
                        .map(usize::from)
                        .unwrap_or(m.active_wram_bank);
                    m.wram[bank * 0x1000 + (cpu - 0xD000) as usize] = val as u8;
                }
            },
        );
        assert_eq!(applied, 4);
        assert_eq!(mem.wram[0x0010], 0x63); // 016310C0 -> WRAM0[0x010]
        assert_eq!(mem.wram[0x0020], 0x55); // C020:8:55=11 -> WRAM0[0x020]
        assert_eq!(mem.wram[2 * 0x1000 + 0x0120], 0xAB); // 92AB20D1 -> WRAM2[0x120]
        assert_eq!(mem.wram[0x1000 + 0x0120], 0x00); // WRAM1 untouched
        assert_eq!(mem.sram[0x2000 + 0x0005], 0x77); // 817705A0 -> SRAM1[0x005]
    }

    #[test]
    fn gba_cheat_decoder_supports_writes_slide_patch_and_conditionals() {
        assert_eq!(GbaCheatDecoder.format_name(), "GBA GameShark/AR");

        // 8-bit, 16-bit, 32-bit direct RAM writes (EWRAM 0x02xxxxxx & IWRAM 0x03xxxxxx)
        let w8 = GbaCheatDecoder.decode("02001234 00000063").unwrap();
        assert_eq!(
            w8,
            CheatKind::RamWrite {
                region_id: 0,
                addr: 0x0200_1234,
                value: 0x63,
                width: CheatWidth::U8,
                compare: None,
            }
        );
        let w16 = GbaCheatDecoder.decode("13000100 ABCD03E7").unwrap();
        assert_eq!(
            w16,
            CheatKind::RamWrite {
                region_id: 0,
                addr: 0x0300_0100,
                value: 0x03E7,
                width: CheatWidth::U16,
                compare: None,
            }
        );
        let w32 = GbaCheatDecoder.decode("22020000 DEADBEEF").unwrap();
        assert_eq!(
            w32,
            CheatKind::RamWrite {
                region_id: 0,
                addr: 0x0202_0000,
                value: 0xDEAD_BEEF,
                width: CheatWidth::U32,
                compare: None,
            }
        );

        // Slide code: 3 halfwords starting at 0x0200_0400, step +2, initial 0x0010, val_inc +0x0005
        let slide = GbaCheatDecoder::decode_script("42000400 00000010\n00030002 00000005").unwrap();
        assert_eq!(
            slide,
            vec![
                CheatKind::RamWrite {
                    region_id: 0,
                    addr: 0x0200_0400,
                    value: 0x0010,
                    width: CheatWidth::U16,
                    compare: None,
                },
                CheatKind::RamWrite {
                    region_id: 0,
                    addr: 0x0200_0402,
                    value: 0x0015,
                    width: CheatWidth::U16,
                    compare: None,
                },
                CheatKind::RamWrite {
                    region_id: 0,
                    addr: 0x0200_0404,
                    value: 0x001A,
                    width: CheatWidth::U16,
                    compare: None,
                },
            ]
        );

        // Conditional compare codes (8/16/32-bit + D0/D2 terminators)
        let cond_script = "\
            82001000 00000005\n\
            02001000 00000009\n\
            D0000000 00000000\n\
            D2001004 0000000A\n\
            12001004 000000FF\n\
            D2000000 00000000\n\
            A2001008 11223344\n\
            22001008 55667788\n\
            D2000000 00000000";
        let conds = GbaCheatDecoder::decode_script(cond_script).unwrap();
        assert_eq!(
            conds,
            vec![
                CheatKind::RamWrite {
                    region_id: 0,
                    addr: 0x0200_1000,
                    value: 0x09,
                    width: CheatWidth::U8,
                    compare: Some(0x05),
                },
                CheatKind::RamWrite {
                    region_id: 0,
                    addr: 0x0200_1004,
                    value: 0xFF,
                    width: CheatWidth::U16,
                    compare: Some(0x0A),
                },
                CheatKind::RamWrite {
                    region_id: 0,
                    addr: 0x0200_1008,
                    value: 0x5566_7788,
                    width: CheatWidth::U32,
                    compare: Some(0x1122_3344),
                },
            ]
        );

        // 0xE multi-byte patch block (7 bytes -> U32 + U16 + U8)
        let patch = GbaCheatDecoder::decode_script("E2000200 00000007\n44332211 00776655").unwrap();
        assert_eq!(patch.len(), 3);
        assert_eq!(
            patch[0],
            CheatKind::RamWrite {
                region_id: 0,
                addr: 0x0200_0200,
                value: 0x4433_2211,
                width: CheatWidth::U32,
                compare: None,
            }
        );

        // CheatEngine routes SystemId::Gba cleanly for both GameShark/AR and Raw syntax
        let mut engine = CheatEngine::new();
        let id = engine
            .parse_and_add(
                SystemId::Gba,
                "GBA Slide",
                "42000400 00000010\n00020002 00000001",
            )
            .unwrap();
        assert_eq!(id, 1);
        assert_eq!(engine.table().entries().len(), 2);
        let raw_kind = CheatEngine::decode_for_system(SystemId::Gba, "02000010:16:1234").unwrap();
        assert_eq!(
            raw_kind,
            CheatKind::RamWrite {
                region_id: 0,
                addr: 0x0200_0010,
                value: 0x1234,
                width: CheatWidth::U16,
                compare: None,
            }
        );
    }

    fn psx_ram_read(ram: &[u8], _region: u8, addr: u32, width: CheatWidth) -> Option<u32> {
        let off = (addr & PSX_MAIN_RAM_MASK) as usize;
        let n = width.byte_len();
        let slice = ram.get(off..off + n)?;
        let mut buf = [0u8; 4];
        buf[..n].copy_from_slice(slice);
        Some(u32::from_le_bytes(buf))
    }

    fn psx_ram_write(ram: &mut [u8], _region: u8, addr: u32, val: u32, width: CheatWidth) {
        let off = (addr & PSX_MAIN_RAM_MASK) as usize;
        let n = width.byte_len();
        if let Some(dst) = ram.get_mut(off..off + n) {
            dst.copy_from_slice(&val.to_le_bytes()[..n]);
        }
    }

    #[test]
    fn psx_gameshark_decodes_static_writes_slide_and_same_addr_conditionals() {
        assert_eq!(PsxGameSharkDecoder.format_name(), "PS1 GameShark/AR");

        // 30: 8-bit RAM write (masks high value byte & 2 MiB Main RAM mirror)
        assert_eq!(
            PsxGameSharkDecoder.decode("30012345 AB63").unwrap(),
            CheatKind::RamWrite {
                region_id: 0,
                addr: 0x0001_2345,
                value: 0x63,
                width: CheatWidth::U8,
                compare: None,
            }
        );
        // Contiguous 12-hex, hyphenated, and 0x-prefixed forms + RAM mirroring (& 0x1FFFFF)
        assert_eq!(
            PsxGameSharkDecoder.decode("80212344-03E7").unwrap(),
            CheatKind::RamWrite {
                region_id: 0,
                addr: 0x0001_2344,
                value: 0x03E7,
                width: CheatWidth::U16,
                compare: None,
            }
        );
        assert_eq!(
            PsxGameSharkDecoder.decode("8001234403E7").unwrap(),
            CheatKind::RamWrite {
                region_id: 0,
                addr: 0x0001_2344,
                value: 0x03E7,
                width: CheatWidth::U16,
                compare: None,
            }
        );
        assert_eq!(
            PsxGameSharkDecoder
                .decode("0x80012344 0x03E7 # inline comment")
                .unwrap(),
            CheatKind::RamWrite {
                region_id: 0,
                addr: 0x0001_2344,
                value: 0x03E7,
                width: CheatWidth::U16,
                compare: None,
            }
        );

        // 50 slide + 80 (16-bit) base: 3 entries, +2 byte step, +5 value step
        let slide16 = PsxGameSharkDecoder::decode_script("50000302 0005\n80010000 0010").unwrap();
        assert_eq!(
            slide16,
            vec![
                CheatKind::RamWrite {
                    region_id: 0,
                    addr: 0x010000,
                    value: 0x0010,
                    width: CheatWidth::U16,
                    compare: None,
                },
                CheatKind::RamWrite {
                    region_id: 0,
                    addr: 0x010002,
                    value: 0x0015,
                    width: CheatWidth::U16,
                    compare: None,
                },
                CheatKind::RamWrite {
                    region_id: 0,
                    addr: 0x010004,
                    value: 0x001A,
                    width: CheatWidth::U16,
                    compare: None,
                },
            ]
        );

        // 50 slide + 30 (8-bit) base: wraps value mod 256 and addr mod 2 MiB
        let slide8 = PsxGameSharkDecoder::decode_script("50000301 0010; 301FFFFF 00F8").unwrap();
        assert_eq!(
            slide8,
            vec![
                CheatKind::RamWrite {
                    region_id: 0,
                    addr: 0x1FFFFF,
                    value: 0xF8,
                    width: CheatWidth::U8,
                    compare: None,
                },
                CheatKind::RamWrite {
                    region_id: 0,
                    addr: 0x000000,
                    value: 0x08,
                    width: CheatWidth::U8,
                    compare: None,
                },
                CheatKind::RamWrite {
                    region_id: 0,
                    addr: 0x000001,
                    value: 0x18,
                    width: CheatWidth::U8,
                    compare: None,
                },
            ]
        );

        // Same-address D0+80 and E0+30 lower directly to RamWrite { compare: Some(...) }
        assert_eq!(
            PsxGameSharkDecoder
                .decode("D0010020 0005\n80010020 03E7")
                .unwrap(),
            CheatKind::RamWrite {
                region_id: 0,
                addr: 0x010020,
                value: 0x03E7,
                width: CheatWidth::U16,
                compare: Some(5),
            }
        );
        assert_eq!(
            PsxGameSharkDecoder
                .decode("E0010030 000A\n30010030 00FF")
                .unwrap(),
            CheatKind::RamWrite {
                region_id: 0,
                addr: 0x010030,
                value: 0xFF,
                width: CheatWidth::U8,
                compare: Some(0x0A),
            }
        );

        // CheatEngine::decode_for_system routes both PSX GameShark and Raw syntax
        assert_eq!(
            CheatEngine::decode_for_system(SystemId::Psx, "80010040 1234").unwrap(),
            CheatKind::RamWrite {
                region_id: 0,
                addr: 0x010040,
                value: 0x1234,
                width: CheatWidth::U16,
                compare: None,
            }
        );
        assert_eq!(
            CheatEngine::decode_for_system(SystemId::Psx, "010040:16:1234=0001").unwrap(),
            CheatKind::RamWrite {
                region_id: 0,
                addr: 0x010040,
                value: 0x1234,
                width: CheatWidth::U16,
                compare: Some(1),
            }
        );
    }

    #[test]
    fn psx_gameshark_engine_evaluates_inc_dec_all_conditionals_and_chained_guards() {
        let mut engine = CheatEngine::new();
        let mut ram = vec![0u8; 0x2000];

        // 10/11 16-bit inc/dec and 20/21 8-bit inc/dec
        let id_inc16 = engine
            .parse_and_add(SystemId::Psx, "Inc16", "10000100 0010")
            .unwrap();
        engine
            .parse_and_add(SystemId::Psx, "Dec16", "11000102 0005")
            .unwrap();
        engine
            .parse_and_add(SystemId::Psx, "Inc8", "20000104 0003")
            .unwrap();
        engine
            .parse_and_add(SystemId::Psx, "Dec8", "21000105 0002")
            .unwrap();

        // D0/D1/D2/D3 16-bit conditionals (==, !=, <, >)
        engine
            .parse_and_add(
                SystemId::Psx,
                "Cond16",
                "\
                D0000200 0005\n80000300 0011\n\
                D1000202 0005\n80000302 0022\n\
                D2000204 0010\n80000304 0033\n\
                D3000206 0010\n80000306 0044",
            )
            .unwrap();

        // E0/E1/E2/E3 8-bit conditionals (==, !=, <, >)
        engine
            .parse_and_add(
                SystemId::Psx,
                "Cond8",
                "\
                E0000210 000A\n30000310 00A1\n\
                E1000211 000A\n30000311 00B2\n\
                E2000212 0020\n30000312 00C3\n\
                E3000213 0020\n30000313 00D4",
            )
            .unwrap();

        // Chained conditionals (AND) guarding a 50 slide code
        engine
            .parse_and_add(
                SystemId::Psx,
                "ChainedSlide",
                "D0000220 0001\nE1000222 0000\n50000202 0001\n80000320 0050",
            )
            .unwrap();

        assert_ne!(engine.active_table_hash(), [0u8; 32]);

        // Set initial RAM values:
        // 0x100 = 0xFFF8 -> +0x10 wraps to 0x0008
        // 0x102 = 0x0002 -> -0x05 wraps to 0xFFFD
        // 0x104 = 0xFE -> +0x03 wraps to 0x01
        // 0x105 = 0x01 -> -0x02 wraps to 0xFF
        psx_ram_write(&mut ram, 0, 0x100, 0xFFF8, CheatWidth::U16);
        psx_ram_write(&mut ram, 0, 0x102, 0x0002, CheatWidth::U16);
        ram[0x104] = 0xFE;
        ram[0x105] = 0x01;

        // Conditions:
        // D0(0x200 == 5): true; D1(0x202 != 5): false (set to 5);
        // D2(0x204 < 0x10): true (set to 0x0F); D3(0x206 > 0x10): true (set to 0x8000 unsigned!)
        psx_ram_write(&mut ram, 0, 0x200, 0x0005, CheatWidth::U16);
        psx_ram_write(&mut ram, 0, 0x202, 0x0005, CheatWidth::U16);
        psx_ram_write(&mut ram, 0, 0x204, 0x000F, CheatWidth::U16);
        psx_ram_write(&mut ram, 0, 0x206, 0x8000, CheatWidth::U16);

        // E0(0x210 == 0x0A): true; E1(0x211 != 0x0A): true (0x0B);
        // E2(0x212 < 0x20): false (0x20); E3(0x213 > 0x20): true (0xF0 unsigned!)
        ram[0x210] = 0x0A;
        ram[0x211] = 0x0B;
        ram[0x212] = 0x20;
        ram[0x213] = 0xF0;

        // Chained guard: first true (0x220 == 1), second false (0x222 == 0) -> slide must NOT run
        psx_ram_write(&mut ram, 0, 0x220, 0x0001, CheatWidth::U16);
        ram[0x222] = 0x00;

        engine.apply_frame_ram_cheats(
            &mut ram,
            |r, reg, a, w| psx_ram_read(r, reg, a, w),
            |r, reg, a, v, w| psx_ram_write(r, reg, a, v, w),
        );

        assert_eq!(psx_ram_read(&ram, 0, 0x100, CheatWidth::U16), Some(0x0008));
        assert_eq!(psx_ram_read(&ram, 0, 0x102, CheatWidth::U16), Some(0xFFFD));
        assert_eq!(ram[0x104], 0x01);
        assert_eq!(ram[0x105], 0xFF);

        assert_eq!(psx_ram_read(&ram, 0, 0x300, CheatWidth::U16), Some(0x0011));
        assert_eq!(psx_ram_read(&ram, 0, 0x302, CheatWidth::U16), Some(0x0000));
        assert_eq!(psx_ram_read(&ram, 0, 0x304, CheatWidth::U16), Some(0x0033));
        assert_eq!(psx_ram_read(&ram, 0, 0x306, CheatWidth::U16), Some(0x0044));

        assert_eq!(ram[0x310], 0xA1);
        assert_eq!(ram[0x311], 0xB2);
        assert_eq!(ram[0x312], 0x00);
        assert_eq!(ram[0x313], 0xD4);

        assert_eq!(psx_ram_read(&ram, 0, 0x320, CheatWidth::U16), Some(0x0000));
        assert_eq!(psx_ram_read(&ram, 0, 0x322, CheatWidth::U16), Some(0x0000));

        // Now satisfy second chained cond and verify replace_table preserves dynamic programs
        ram[0x222] = 0x01;
        assert!(engine.table_mut().set_enabled(id_inc16, false));
        let mut engine2 = CheatEngine::new();
        engine2.replace_table(engine.table().clone());
        engine2.apply_frame_ram_cheats(
            &mut ram,
            |r, reg, a, w| psx_ram_read(r, reg, a, w),
            |r, reg, a, v, w| psx_ram_write(r, reg, a, v, w),
        );
        // id_inc16 disabled -> stays 0x0008; chained slide now executes!
        assert_eq!(psx_ram_read(&ram, 0, 0x100, CheatWidth::U16), Some(0x0008));
        assert_eq!(psx_ram_read(&ram, 0, 0x320, CheatWidth::U16), Some(0x0050));
        assert_eq!(psx_ram_read(&ram, 0, 0x322, CheatWidth::U16), Some(0x0051));
    }

    #[test]
    fn psx_gameshark_rejects_invalid_codes() {
        assert_eq!(
            PsxGameSharkDecoder::parse_program("  // empty\n# comment "),
            Err(CheatDecodeError::EmptyCode)
        );
        assert_eq!(
            PsxGameSharkDecoder::parse_program("8001234G 0001"),
            Err(CheatDecodeError::InvalidCharacter('G'))
        );
        assert_eq!(
            PsxGameSharkDecoder::parse_program("80012344 00Z1"),
            Err(CheatDecodeError::InvalidCharacter('Z'))
        );
        // Wrong lengths / missing value word
        assert!(matches!(
            PsxGameSharkDecoder::parse_program("80012344"),
            Err(CheatDecodeError::InvalidLength { .. })
        ));
        assert!(matches!(
            PsxGameSharkDecoder::parse_program("8001234 0001"),
            Err(CheatDecodeError::InvalidLength { .. })
        ));
        assert!(matches!(
            PsxGameSharkDecoder::parse_program("80012344 001"),
            Err(CheatDecodeError::InvalidLength { .. })
        ));
        // Unsupported opcode
        assert!(matches!(
            PsxGameSharkDecoder::parse_program("90012344 0001"),
            Err(CheatDecodeError::UnsupportedFormat(_))
        ));
        assert!(matches!(
            PsxGameSharkDecoder::parse_program("D4012344 0001\n80012344 0002"),
            Err(CheatDecodeError::UnsupportedFormat(_))
        ));
        // 50 slide validation errors: non-zero byte2, NN == 0, truncated, non-80/30 base
        assert!(matches!(
            PsxGameSharkDecoder::parse_program("50010202 0001\n80010000 0010"),
            Err(CheatDecodeError::InvalidSyntax(_))
        ));
        assert!(matches!(
            PsxGameSharkDecoder::parse_program("50000002 0001\n80010000 0010"),
            Err(CheatDecodeError::InvalidSyntax(_))
        ));
        assert!(matches!(
            PsxGameSharkDecoder::parse_program("50000202 0001"),
            Err(CheatDecodeError::InvalidSyntax(_))
        ));
        assert!(matches!(
            PsxGameSharkDecoder::parse_program("50000202 0001\n10010000 0010"),
            Err(CheatDecodeError::InvalidSyntax(_))
        ));
        // Trailing conditional with no following code to guard
        assert!(matches!(
            PsxGameSharkDecoder::parse_program("D0010000 0001"),
            Err(CheatDecodeError::InvalidSyntax(_))
        ));
        assert!(matches!(
            PsxGameSharkDecoder::parse_program("E2010000 0005"),
            Err(CheatDecodeError::InvalidSyntax(_))
        ));
        // Dynamic-only code rejected by static decode_script
        assert!(matches!(
            PsxGameSharkDecoder::decode_script("10010000 0001"),
            Err(CheatDecodeError::UnsupportedFormat(_))
        ));
    }

    #[test]
    fn cheat_engine_pce_routes_raw_ram_rom_logical_and_21bit_physical() {
        let mut engine = CheatEngine::new();
        assert_eq!(engine.active_table_hash(), [0u8; 32]);

        // 16-bit logical / 8 KiB Work RAM (`$2000..=$3FFF` or 0-based `$0000..=$1FFF`)
        let id_log8 = engine
            .parse_and_add(SystemId::Pce, "Logical8", "2010:63")
            .unwrap();
        let id_log16 = engine
            .parse_and_add(SystemId::Pce, "Logical16Cmp", "0x2012:16:03E7=0005")
            .unwrap();
        // 21-bit physical HuC6280 addresses:
        // - Bank $F8..$FB (0x1F_0000..=0x1F_7FFF): 8 KiB PCE / 32 KiB SuperGrafx Work RAM
        // - Bank $F7 (0x1E_E000..=0x1E_FFFF): 2 KiB BRAM
        // - Bank $68..$7F (0x0D_0000..=0x0F_FFFF): 192 KiB Super CD-ROM^2 RAM
        // - Bank $80..$87 (0x10_0000..=0x10_FFFF): 64 KiB CD-ROM^2 RAM
        let id_phys_wram = engine
            .parse_and_add(SystemId::Pce, "PhysWram", "1F0020:8:7F=11")
            .unwrap();
        let id_phys_scd = engine
            .parse_and_add(SystemId::Pce, "SuperCdRam", "0D0400:32:DEADBEEF")
            .unwrap();
        let id_phys_cd = engine
            .parse_and_add(SystemId::Pce, "CdRam", "100200:8:AA")
            .unwrap();
        // Explicit region + 21-bit Arcade Card 2 MiB DRAM (`region_id = 2`, 0x00_0000..=0x1F_FFFF)
        let id_arcade = engine
            .parse_and_add(SystemId::Pce, "ArcadeDram", "02:180000:16:CAFE=0001")
            .unwrap();
        // 8-hex 24-bit raw/PAR shorthand (`AAAAAAVV`, e.g. physical 0x1F_0030 <- 0x42)
        let id_par = engine
            .parse_and_add(SystemId::Pce, "RawPar21", "1F003042")
            .unwrap();
        // Raw CoW ROM compare-and-replace patches: 16-bit logical and 21-bit physical / 2.5 MiB HuCard
        let id_rom_log = engine
            .parse_and_add(SystemId::Pce, "RomLog", "ROM:8123:EA")
            .unwrap();
        let id_rom_phys = engine
            .parse_and_add(SystemId::Pce, "RomPhys21", "ROM:028123:EA=A9")
            .unwrap();
        let id_rom_sf2 = engine
            .parse_and_add(SystemId::Pce, "RomSf2", "ROM:200100:00=01")
            .unwrap();

        assert_eq!(
            [
                id_log8,
                id_log16,
                id_phys_wram,
                id_phys_scd,
                id_phys_cd,
                id_arcade,
                id_par,
                id_rom_log,
                id_rom_phys,
                id_rom_sf2,
            ],
            [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
        );
        assert_ne!(engine.active_table_hash(), [0u8; 32]);
        assert_eq!(engine.table().active_ram_cheats().count(), 7);
        assert_eq!(engine.table().active_rom_cheats().count(), 3);

        // Verify exact decoded payloads for logical, 21-bit physical, Arcade Card, and ROM cheats.
        assert_eq!(
            CheatEngine::decode_for_system(SystemId::Pce, "2010:63").unwrap(),
            CheatKind::RamWrite {
                region_id: 0,
                addr: 0x0000_2010,
                value: 0x63,
                width: CheatWidth::U8,
                compare: None,
            }
        );
        assert_eq!(
            CheatEngine::decode_for_system(SystemId::Pce, "02:180000:16:CAFE=0001").unwrap(),
            CheatKind::RamWrite {
                region_id: 2,
                addr: 0x0018_0000,
                value: 0xCAFE,
                width: CheatWidth::U16,
                compare: Some(1),
            }
        );
        assert_eq!(
            CheatEngine::decode_for_system(SystemId::Pce, "ROM:028123:EA=A9").unwrap(),
            CheatKind::RomCompareReplace {
                addr: 0x0002_8123,
                value: 0xEA,
                compare: Some(0xA9),
            }
        );

        // Reject empty, unsupported non-PCE formats, and invalid Raw bounds cleanly.
        assert_eq!(
            CheatEngine::decode_for_system(SystemId::Pce, "   "),
            Err(CheatDecodeError::EmptyCode)
        );
        for unsupported in ["GOSSIP", "004-BCE", "004-BCE-E66", "3C6D-4DDD", "12345"] {
            assert!(
                matches!(
                    CheatEngine::decode_for_system(SystemId::Pce, unsupported),
                    Err(CheatDecodeError::UnsupportedFormat(_))
                ),
                "expected UnsupportedFormat on PCE for '{unsupported}'"
            );
        }
        assert!(matches!(
            CheatEngine::decode_for_system(SystemId::Pce, "ROM:8123:100"),
            Err(CheatDecodeError::InvalidSyntax(_))
        ));
        assert!(matches!(
            CheatEngine::decode_for_system(SystemId::Pce, "ROM:8123:00=100"),
            Err(CheatDecodeError::InvalidSyntax(_))
        ));

        // Apply all 7 PCE RAM cheats against a mock PCE + Super CD-ROM^2 + 2 MiB Arcade Card bus.
        struct MockPceMem {
            wram: [u8; 0x2000], // 8 KiB Work RAM ($2000..$3FFF logical / $1F0000..$1F1FFF phys)
            cd_ram: Vec<u8>,    // 256 KiB Super CD-ROM^2 RAM ($0D0000..$10FFFF)
            arcade_dram: Vec<u8>, // 2 MiB Arcade Card DRAM (region_id = 2)
        }
        let mut mem = MockPceMem {
            wram: [0u8; 0x2000],
            cd_ram: vec![0u8; 0x4_0000],
            arcade_dram: vec![0u8; 0x20_0000],
        };
        // Seed compare guards so matching writes fire cleanly.
        mem.wram[0x0012..0x0014].copy_from_slice(&5u16.to_le_bytes());
        mem.wram[0x0020] = 0x11;
        mem.arcade_dram[0x18_0000..0x18_0002].copy_from_slice(&1u16.to_le_bytes());

        fn resolve_slice(m: &MockPceMem, region: u8, addr: u32, len: usize) -> Option<&[u8]> {
            if region == 2 {
                let off = addr as usize;
                return m.arcade_dram.get(off..off + len);
            }
            if (0x2000..0x4000).contains(&addr) {
                let off = (addr - 0x2000) as usize;
                m.wram.get(off..off + len)
            } else if (0x1F_0000..0x1F_2000).contains(&addr) {
                let off = (addr - 0x1F_0000) as usize;
                m.wram.get(off..off + len)
            } else if (0x0D_0000..0x11_0000).contains(&addr) {
                let off = (addr - 0x0D_0000) as usize;
                m.cd_ram.get(off..off + len)
            } else {
                None
            }
        }

        let applied = engine.apply_frame_ram_cheats(
            &mut mem,
            |m, region, addr, width| {
                let n = width.byte_len();
                let s = resolve_slice(m, region, addr, n)?;
                let mut buf = [0u8; 4];
                buf[..n].copy_from_slice(s);
                Some(u32::from_le_bytes(buf))
            },
            |m, region, addr, val, width| {
                let n = width.byte_len();
                let bytes = val.to_le_bytes();
                let dst = if region == 2 {
                    let off = addr as usize;
                    m.arcade_dram.get_mut(off..off + n)
                } else if (0x2000..0x4000).contains(&addr) {
                    let off = (addr - 0x2000) as usize;
                    m.wram.get_mut(off..off + n)
                } else if (0x1F_0000..0x1F_2000).contains(&addr) {
                    let off = (addr - 0x1F_0000) as usize;
                    m.wram.get_mut(off..off + n)
                } else if (0x0D_0000..0x11_0000).contains(&addr) {
                    let off = (addr - 0x0D_0000) as usize;
                    m.cd_ram.get_mut(off..off + n)
                } else {
                    None
                };
                if let Some(slot) = dst {
                    slot.copy_from_slice(&bytes[..n]);
                }
            },
        );
        assert_eq!(applied, 7);
        assert_eq!(mem.wram[0x0010], 0x63);
        assert_eq!(
            u16::from_le_bytes([mem.wram[0x0012], mem.wram[0x0013]]),
            0x03E7
        );
        assert_eq!(mem.wram[0x0020], 0x7F);
        assert_eq!(mem.wram[0x0030], 0x42);
        assert_eq!(
            u32::from_le_bytes(mem.cd_ram[0x0400..0x0404].try_into().unwrap()),
            0xDEAD_BEEF
        );
        assert_eq!(mem.cd_ram[0x3_0200], 0xAA);
        assert_eq!(
            u16::from_le_bytes([mem.arcade_dram[0x18_0000], mem.arcade_dram[0x18_0001]]),
            0xCAFE
        );

        // Verify CoW ROM patching on both 16-bit logical and 21-bit physical Fastmem tables.
        let mut rom = vec![0x33u8; 0x3_0000];
        rom[0x02_8123] = 0xA9;
        let mut pt_logical = FastmemPageTable::new(16, 2);
        pt_logical.map_rom_page(0x8, 0);
        let mut engine_log = CheatEngine::new();
        engine_log
            .parse_and_add(SystemId::Pce, "RomLog", "ROM:8123:EA")
            .unwrap();
        assert_eq!(engine_log.sync_rom_cheats(&mut pt_logical, &rom), 1);
        assert_eq!(pt_logical.read_u8(0x8123, &[], &rom), Some(0xEA));
        assert_eq!(engine_log.sync_rom_cheats(&mut pt_logical, &rom), 0);

        let mut pt_phys = FastmemPageTable::new(512, 8);
        pt_phys.map_rom_page(0x28, 0x02_8000);
        let mut engine_phys = CheatEngine::new();
        engine_phys
            .parse_and_add(SystemId::Pce, "RomPhys", "ROM:028123:EA=A9")
            .unwrap();
        assert_eq!(engine_phys.sync_rom_cheats(&mut pt_phys, &rom), 1);
        assert_eq!(pt_phys.read_u8(0x02_8123, &[], &rom), Some(0xEA));
        assert_eq!(rom[0x02_8123], 0xA9); // underlying ROM untouched (CoW)
    }

    #[test]
    fn pc88_raw_ram_cheat_routing() {
        let mut engine = CheatEngine::new();
        engine
            .parse_and_add(SystemId::Pc88, "Gold", "C010:16:03E7")
            .expect("decode PC-88 raw 16-bit RAM cheat");
        engine
            .parse_and_add(SystemId::Pc88, "HpCmp", "0:B020:8:63=01")
            .expect("decode PC-88 raw conditional RAM cheat");
        assert_eq!(engine.table().entries().len(), 2);
        assert!(matches!(
            CheatEngine::decode_for_system(SystemId::Pc88, "INVALID"),
            Err(CheatDecodeError::UnsupportedFormat(_))
        ));
    }

    #[test]
    fn pc98_raw_ram_cheat_routing() {
        let mut engine = CheatEngine::new();
        engine
            .parse_and_add(SystemId::Pc98, "Gold", "012000:16:03E7")
            .expect("decode PC-98 raw 16-bit RAM cheat");
        engine
            .parse_and_add(SystemId::Pc98, "HpCmp", "0:004020:8:63=01")
            .expect("decode PC-98 raw conditional RAM cheat");
        assert_eq!(engine.table().entries().len(), 2);
        assert!(matches!(
            CheatEngine::decode_for_system(SystemId::Pc98, "INVALID"),
            Err(CheatDecodeError::UnsupportedFormat(_))
        ));
    }

    #[test]
    fn x68k_raw_ram_and_rom_cheats_24bit_and_32bit() {
        let mut engine = CheatEngine::new();
        // 24-bit MC68000 Main RAM (8-bit, 16-bit, conditional 32-bit)
        engine
            .parse_and_add(SystemId::X68k, "Lives24", "001234:63")
            .unwrap();
        engine
            .parse_and_add(SystemId::X68k, "Score24", "00018000:16:270F")
            .unwrap();
        engine
            .parse_and_add(SystemId::X68k, "Cond24", "0:001F0000:32:DEADBEEF=01020304")
            .unwrap();
        // 32-bit MC68030 High Memory (above 16 MiB 24-bit boundary)
        engine
            .parse_and_add(SystemId::X68k, "HighRam32", "01:02001000:32:CAFEBABE")
            .unwrap();
        // 24-bit 8-hex PAR code (`AAAAAAVV`)
        engine
            .parse_and_add(SystemId::X68k, "Par24", "0012357F")
            .unwrap();
        // CoW Fastmem ROM compare-and-replace cheat (24-bit IPL ROM & 32-bit ROM, with or without width)
        engine
            .parse_and_add(SystemId::X68k, "RomIpl", "ROM:$00000100:4E=66")
            .unwrap();
        engine
            .parse_and_add(SystemId::X68k, "Rom32", "ROM:80001000:8:71=67")
            .unwrap();

        assert_eq!(engine.table().entries().len(), 7);
        assert!(matches!(
            CheatEngine::decode_for_system(SystemId::X68k, "INVALID"),
            Err(CheatDecodeError::UnsupportedFormat(_))
        ));

        // Verify exact decoded addresses for 24-bit 68000 and 32-bit 68030 entries.
        assert_eq!(
            engine.table().entries()[3].kind,
            CheatKind::RamWrite {
                region_id: 1,
                addr: 0x0200_1000,
                value: 0xCAFE_BABE,
                width: CheatWidth::U32,
                compare: None,
            }
        );
        assert_eq!(
            engine.table().entries()[6].kind,
            CheatKind::RomCompareReplace {
                addr: 0x8000_1000,
                value: 0x71,
                compare: Some(0x67),
            }
        );

        // Apply frame RAM cheats across both 24-bit Main RAM (region 0) and 32-bit High RAM (region 1).
        struct MockX68kMem {
            main_ram: Vec<u8>,
            high_ram: Vec<u8>, // mapped at base 0x0200_0000
        }
        let mut mem = MockX68kMem {
            main_ram: vec![0u8; 0x20_0000],
            high_ram: vec![0u8; 0x4000],
        };
        mem.main_ram[0x1F_0000..0x1F_0004].copy_from_slice(&0x0102_0304u32.to_le_bytes());

        let applied = engine.apply_frame_ram_cheats(
            &mut mem,
            |m, reg, addr, w| {
                let n = w.byte_len();
                let mut buf = [0u8; 4];
                let slice = match reg {
                    0 => m.main_ram.get(addr as usize..addr as usize + n)?,
                    1 => {
                        let off = addr.checked_sub(0x0200_0000)? as usize;
                        m.high_ram.get(off..off + n)?
                    }
                    _ => return None,
                };
                buf[..n].copy_from_slice(slice);
                Some(u32::from_le_bytes(buf))
            },
            |m, reg, addr, val, w| {
                let n = w.byte_len();
                let bytes = val.to_le_bytes();
                match reg {
                    0 => m.main_ram[addr as usize..addr as usize + n].copy_from_slice(&bytes[..n]),
                    1 => {
                        let off = (addr - 0x0200_0000) as usize;
                        m.high_ram[off..off + n].copy_from_slice(&bytes[..n]);
                    }
                    _ => {}
                }
            },
        );
        assert_eq!(applied, 5);
        assert_eq!(mem.main_ram[0x1234], 0x63);
        assert_eq!(mem.main_ram[0x1235], 0x7F);
        assert_eq!(
            u16::from_le_bytes([mem.main_ram[0x01_8000], mem.main_ram[0x01_8001]]),
            0x270F
        );
        assert_eq!(
            u32::from_le_bytes(mem.main_ram[0x1F_0000..0x1F_0004].try_into().unwrap()),
            0xDEAD_BEEF
        );
        assert_eq!(
            u32::from_le_bytes(mem.high_ram[0x1000..0x1004].try_into().unwrap()),
            0xCAFE_BABE
        );

        // Verify zero-overhead CoW Fastmem ROM patching.
        let mut rom = vec![0x4Eu8; 0x2000];
        rom[0x0100] = 0x66;
        let mut pt = FastmemPageTable::new(4, 2);
        pt.map_rom_page(0, 0);
        let mut rom_engine = CheatEngine::new();
        rom_engine
            .parse_and_add(SystemId::X68k, "IplPatch", "ROM:00000100:4E=66")
            .unwrap();
        assert_eq!(rom_engine.sync_rom_cheats(&mut pt, &rom), 1);
        assert_eq!(pt.read_u8(0x0100, &[], &rom), Some(0x4E));
        assert_eq!(rom[0x0100], 0x66); // underlying ROM untouched (CoW)
    }

    #[test]
    fn md_game_genie_bit_unscrambling_and_round_trip() {
        assert_eq!(MdGameGenieDecoder.format_name(), "MD Game Genie");
        assert_eq!(MD_GAME_GENIE_ALPHABET.len(), 32);

        // Verified 40-bit vectors (case-insensitive, optional hyphen/whitespace):
        for (code, expected_addr, expected_val) in [
            ("AAAA-AAAA", 0x000000u32, 0x0000u16),
            ("ajdv-4a4l", 0x1D074A, 0x6002),
            ("ATBT-AA32", 0x000338, 0x6004),
            ("REBT-A6XJ", 0x000368, 0x4E71),
            ("REBT A6XJ", 0x000368, 0x4E71),
            ("9999-9999", 0xFFFFFF, 0xFFFF),
        ] {
            let (addr, val) = MdGameGenieDecoder::decode_word(code).unwrap();
            assert_eq!(addr, expected_addr, "addr mismatch for '{code}'");
            assert_eq!(val, expected_val, "val mismatch for '{code}'");
            let reencoded = MdGameGenieDecoder::encode_word(addr, val);
            assert_eq!(
                MdGameGenieDecoder::decode_word(&reencoded).unwrap(),
                (addr, val)
            );
        }

        // Big-endian 68000 CoW ROM byte patch expansion:
        let patches = MdGameGenieDecoder::decode_patches("REBT-A6XJ").unwrap();
        assert_eq!(
            patches,
            [
                CheatKind::RomCompareReplace {
                    addr: 0x000368,
                    value: 0x4E,
                    compare: None,
                },
                CheatKind::RomCompareReplace {
                    addr: 0x000369,
                    value: 0x71,
                    compare: None,
                },
            ]
        );

        // Single-entry CheatCodeDecoder::decode directs multi-byte callers to decode_patches.
        assert!(matches!(
            MdGameGenieDecoder.decode("REBT-A6XJ"),
            Err(CheatDecodeError::InvalidSyntax(_))
        ));

        // Reject invalid characters (excluded I, O, Q, U), wrong lengths, and empty input.
        assert_eq!(
            MdGameGenieDecoder::decode_word("   "),
            Err(CheatDecodeError::EmptyCode)
        );
        for bad_ch in ['I', 'O', 'Q', 'U', '$'] {
            let code = format!("AAA{bad_ch}-AAAA");
            assert_eq!(
                MdGameGenieDecoder::decode_word(&code),
                Err(CheatDecodeError::InvalidCharacter(bad_ch))
            );
        }
        assert!(matches!(
            MdGameGenieDecoder::decode_word("AAAA-AAA"),
            Err(CheatDecodeError::InvalidLength { .. })
        ));
        assert!(matches!(
            MdGameGenieDecoder::decode_word("AAAA-AAAAA"),
            Err(CheatDecodeError::InvalidLength { .. })
        ));
    }

    #[test]
    fn md_par_ram_rom_routing_and_cheat_engine_cow_apply() {
        assert_eq!(MdParDecoder.format_name(), "MD Pro Action Replay");

        // 68k 64 KiB Work RAM (`0xFF0000..=0xFFFFFF` -> `addr & 0xFFFF`)
        assert_eq!(
            MdParDecoder.decode("FF1234:09").unwrap(),
            CheatKind::RamWrite {
                region_id: 0,
                addr: 0x1234,
                value: 0x09,
                width: CheatWidth::U8,
                compare: None,
            }
        );
        assert_eq!(
            MdParDecoder.decode("fffe00:03e7").unwrap(),
            CheatKind::RamWrite {
                region_id: 0,
                addr: 0xFE00,
                value: 0x03E7,
                width: CheatWidth::U16,
                compare: None,
            }
        );
        // Dash separator at index 6 also accepted
        assert_eq!(
            MdParDecoder.decode("FF0010-1234").unwrap(),
            CheatKind::RamWrite {
                region_id: 0,
                addr: 0x0010,
                value: 0x1234,
                width: CheatWidth::U16,
                compare: None,
            }
        );

        // Cartridge ROM (`< 0x400000`): 8-bit single patch & 16-bit big-endian pair
        assert_eq!(
            MdParDecoder.decode("000368:4E").unwrap(),
            CheatKind::RomCompareReplace {
                addr: 0x000368,
                value: 0x4E,
                compare: None,
            }
        );
        assert_eq!(
            MdParDecoder::decode_entries("000368:4E71").unwrap(),
            vec![
                CheatKind::RomCompareReplace {
                    addr: 0x000368,
                    value: 0x4E,
                    compare: None,
                },
                CheatKind::RomCompareReplace {
                    addr: 0x000369,
                    value: 0x71,
                    compare: None,
                },
            ]
        );
        assert!(matches!(
            MdParDecoder.decode("000368:4E71"),
            Err(CheatDecodeError::InvalidSyntax(_))
        ));

        // Reject addresses in `0x400000..=0xFEFFFF` (neither cartridge ROM nor 68k WRAM).
        for bad_addr in ["400000:00", "A00000:1234", "FEFFFF:FF"] {
            assert!(
                matches!(
                    MdParDecoder::decode_entries(bad_addr),
                    Err(CheatDecodeError::InvalidSyntax(_))
                ),
                "expected out-of-range error for '{bad_addr}'"
            );
        }

        // End-to-end CheatEngine wiring on SystemId::Md: GG + PAR RAM + PAR ROM + Raw fallback.
        let mut engine = CheatEngine::new();
        engine
            .parse_and_add(SystemId::Md, "NopGG", "REBT-A6XJ")
            .unwrap();
        engine
            .parse_and_add(SystemId::Md, "ParRom16", "000400:6006")
            .unwrap();
        engine
            .parse_and_add(SystemId::Md, "ParRam16", "FF0020:03E7")
            .unwrap();
        engine
            .parse_and_add(SystemId::Md, "ParRam8", "FF0024:63")
            .unwrap();
        engine
            .parse_and_add(SystemId::Md, "RawFallback", "0030:8:55")
            .unwrap();

        // 2 GG ROM bytes + 2 PAR ROM bytes = 4 active ROM patches; 3 RAM writes.
        assert_eq!(engine.table().active_rom_cheats().count(), 4);
        assert_eq!(engine.table().active_ram_cheats().count(), 3);

        let mut wram = vec![0u8; 0x1_0000];
        let applied = engine.apply_frame_ram_cheats(
            &mut wram,
            |ram, _, addr, width| {
                let n = width.byte_len();
                let s = ram.get(addr as usize..addr as usize + n)?;
                let mut buf = [0u8; 4];
                buf[..n].copy_from_slice(s);
                Some(u32::from_le_bytes(buf))
            },
            |ram, _, addr, val, width| match width {
                CheatWidth::U8 => {
                    if let Some(b) = ram.get_mut(addr as usize) {
                        *b = val as u8;
                    }
                }
                CheatWidth::U16 => {
                    let off = addr as usize;
                    if off + 1 < ram.len() {
                        ram[off] = (val >> 8) as u8;
                        ram[off + 1] = (val & 0xFF) as u8;
                    }
                }
                CheatWidth::U32 => {
                    let off = addr as usize;
                    if off + 3 < ram.len() {
                        ram[off..off + 4].copy_from_slice(&val.to_be_bytes());
                    }
                }
            },
        );
        assert_eq!(applied, 3);
        assert_eq!(&wram[0x0020..0x0022], &[0x03, 0xE7]);
        assert_eq!(wram[0x0024], 0x63);
        assert_eq!(wram[0x0030], 0x55);

        // CoW Fastmem ROM patching verifies 68000 big-endian words without mutating ROM.
        let rom = vec![0xAAu8; PAGE_SIZE * 4];
        let mut pt = FastmemPageTable::new(4, 1);
        pt.map_rom_page(0, 0);
        assert_eq!(engine.sync_rom_cheats(&mut pt, &rom), 4);
        assert_eq!(pt.read_u8(0x0368, &wram, &rom), Some(0x4E));
        assert_eq!(pt.read_u8(0x0369, &wram, &rom), Some(0x71));
        assert_eq!(pt.read_u8(0x0400, &wram, &rom), Some(0x60));
        assert_eq!(pt.read_u8(0x0401, &wram, &rom), Some(0x06));
        assert_eq!(rom[0x0368], 0xAA);
    }

    #[test]
    fn sms_game_genie_and_par_decoders_and_cheat_engine_routing() {
        assert_eq!(SmsGameGenieDecoder.format_name(), "SMS/GG Game Genie");
        assert_eq!(SmsParDecoder.format_name(), "SMS/GG Pro Action Replay");

        // 6-char SMS/GG Game Genie: value = 0x3E, addr = ((0xF ^ 0xF) << 12) | 0x123 = 0x0123
        assert_eq!(
            SmsGameGenieDecoder.decode("3E1-23F").unwrap(),
            CheatKind::RomCompareReplace {
                addr: 0x0123,
                value: 0x3E,
                compare: None,
            }
        );

        // Slot 2 ROM address (`0x8000..=0xBFFF`, valid on SMS/GG!):
        // n[5] = 4 -> (4 ^ 0xF) = 0xB -> addr = 0xB456; compare: raw_cmp = 0xA8 -> ror2(0xA8) ^ 0xBA
        // ror2(0b1010_1000) = 0b0010_1010 = 0x2A; 0x2A ^ 0xBA = 0x90
        assert_eq!(
            SmsGameGenieDecoder.decode("FF4-564-AF8").unwrap(),
            CheatKind::RomCompareReplace {
                addr: 0xB456,
                value: 0xFF,
                compare: Some(0x90),
            }
        );

        // Reject addresses >= 0xC000 (Work RAM range; n[5] in 0..=3 -> high nibble C..=F)
        for bad_gg in ["000-003", "000-000", "000-002-123"] {
            assert!(
                matches!(
                    SmsGameGenieDecoder.decode(bad_gg),
                    Err(CheatDecodeError::InvalidSyntax(_))
                ),
                "expected RAM-range rejection for SMS GG '{bad_gg}'"
            );
        }
        assert_eq!(
            SmsGameGenieDecoder.decode("00G-00F"),
            Err(CheatDecodeError::InvalidCharacter('G'))
        );

        // SMS/GG Pro Action Replay: 00AAAA-VV / 00AAAAVV -> addr & 0x1FFF in 0xC000..=0xDFFF
        assert_eq!(
            SmsParDecoder.decode("00C123-63").unwrap(),
            CheatKind::RamWrite {
                region_id: 0,
                addr: 0x0123,
                value: 0x63,
                width: CheatWidth::U8,
                compare: None,
            }
        );
        assert_eq!(
            SmsParDecoder.decode("00DFFF05").unwrap(),
            CheatKind::RamWrite {
                region_id: 0,
                addr: 0x1FFF,
                value: 0x05,
                width: CheatWidth::U8,
                compare: None,
            }
        );

        // Reject non-00 prefix and addresses outside 0xC000..=0xDFFF.
        for bad_par in ["01C123-63", "00BFFF-63", "00E000-63", "000010-FF"] {
            assert!(
                matches!(
                    SmsParDecoder.decode(bad_par),
                    Err(CheatDecodeError::InvalidSyntax(_))
                ),
                "expected rejection for SMS PAR '{bad_par}'"
            );
        }
        assert_eq!(
            SmsParDecoder.decode("00C12Z-63"),
            Err(CheatDecodeError::InvalidCharacter('Z'))
        );

        // End-to-end CheatEngine wiring on SystemId::Sms: GG6 + GG9 + PAR + Raw
        let mut engine = CheatEngine::new();
        engine
            .parse_and_add(SystemId::Sms, "GG6", "3E1-23F")
            .unwrap();
        engine
            .parse_and_add(SystemId::Sms, "GG9", "FF4-564-AF8")
            .unwrap();
        engine
            .parse_and_add(SystemId::Sms, "ParLives", "00C123-09")
            .unwrap();
        engine
            .parse_and_add(SystemId::Sms, "RawWram", "0200:8:42")
            .unwrap();

        assert_eq!(engine.table().active_rom_cheats().count(), 2);
        assert_eq!(engine.table().active_ram_cheats().count(), 2);

        let mut wram = vec![0u8; 0x2000];
        let applied = engine.apply_frame_ram_cheats(
            &mut wram,
            |ram, _, addr, _| ram.get(addr as usize).map(|&b| u32::from(b)),
            |ram, _, addr, val, _| {
                if let Some(slot) = ram.get_mut(addr as usize) {
                    *slot = val as u8;
                }
            },
        );
        assert_eq!(applied, 2);
        assert_eq!(wram[0x0123], 0x09);
        assert_eq!(wram[0x0200], 0x42);

        let mut rom = vec![0x11u8; PAGE_SIZE * 12];
        rom[0xB456] = 0x90; // matches GG9 compare byte
        let mut pt = FastmemPageTable::new(16, 2);
        pt.map_rom_page(0x0, 0);
        pt.map_rom_page(0xB, PAGE_SIZE * 0xB);
        assert_eq!(engine.sync_rom_cheats(&mut pt, &rom), 2);
        assert_eq!(pt.read_u8(0x0123, &wram, &rom), Some(0x3E));
        assert_eq!(pt.read_u8(0xB456, &wram, &rom), Some(0xFF));
        assert_eq!(rom[0xB456], 0x90);
    }

    #[test]
    fn n64_gameshark_decoder_and_engine_big_endian_round_trip() {
        assert_eq!(N64GameSharkDecoder.format_name(), "N64 GameShark/PAR");

        // 80/81 cached and A0/A1 uncached writes (16-bit addresses align with & !1).
        assert_eq!(
            N64GameSharkDecoder.decode("8033B21E 0008").unwrap(),
            CheatKind::RamWrite {
                region_id: 0,
                addr: 0x0033_B21E,
                value: 0x08,
                width: CheatWidth::U8,
                compare: None,
            }
        );
        assert_eq!(
            N64GameSharkDecoder.decode("8133B21F-03E7").unwrap(),
            CheatKind::RamWrite {
                region_id: 0,
                addr: 0x0033_B21E,
                value: 0x03E7,
                width: CheatWidth::U16,
                compare: None,
            }
        );
        assert_eq!(
            N64GameSharkDecoder.decode("A000123400FF").unwrap(),
            CheatKind::RamWrite {
                region_id: 0,
                addr: 0x0000_1234,
                value: 0xFF,
                width: CheatWidth::U8,
                compare: None,
            }
        );
        assert_eq!(
            N64GameSharkDecoder.decode("A17FFFFF BEEF").unwrap(),
            CheatKind::RamWrite {
                region_id: 0,
                addr: 0x007F_FFFE,
                value: 0xBEEF,
                width: CheatWidth::U16,
                compare: None,
            }
        );

        // Conditional D0/D1/D2/D3 + 50 repeater executed against Big-Endian RDRAM.
        let mut rdram = vec![0u8; 0x4000];
        rdram[0x0100] = 0x42;
        rdram[0x0102] = 0x12;
        rdram[0x0103] = 0x34;

        let cond_eq8 = N64GameSharkDecoder::parse_program("D0000100 0042\n80000200 0099").unwrap();
        assert_eq!(cond_eq8.apply_to_ram(&mut rdram), 1);
        assert_eq!(rdram[0x0200], 0x99);

        let cond_eq16 = N64GameSharkDecoder::parse_program("D1000102 1234\n81000202 CAFE").unwrap();
        assert_eq!(cond_eq16.apply_to_ram(&mut rdram), 1);
        assert_eq!(&rdram[0x0202..0x0204], &[0xCA, 0xFE]);

        let cond_ne8_skip =
            N64GameSharkDecoder::parse_program("D2000100 0042\n80000204 00AA").unwrap();
        assert_eq!(cond_ne8_skip.apply_to_ram(&mut rdram), 0);
        assert_eq!(rdram[0x0204], 0x00);

        let cond_ne16_pass =
            N64GameSharkDecoder::parse_program("D3000102 9999\nA1000206 BEEF").unwrap();
        assert_eq!(cond_ne16_pass.apply_to_ram(&mut rdram), 1);
        assert_eq!(&rdram[0x0206..0x0208], &[0xBE, 0xEF]);

        // 50 repeater: 4 x 16-bit writes starting at 0x0300, step +2, val 0x0100 step +0x0010
        let rep = N64GameSharkDecoder::parse_program("50000402 0010\n81000300 0100").unwrap();
        assert_eq!(rep.apply_to_ram(&mut rdram), 4);
        assert_eq!(&rdram[0x0300..0x0302], &[0x01, 0x00]);
        assert_eq!(&rdram[0x0302..0x0304], &[0x01, 0x10]);
        assert_eq!(&rdram[0x0304..0x0306], &[0x01, 0x20]);
        assert_eq!(&rdram[0x0306..0x0308], &[0x01, 0x30]);

        // Reject malformed/unsupported opcodes cleanly and ensure error messages say "N64 GameShark" (never "PS1 GameShark").
        assert!(N64GameSharkDecoder::parse_program("D0000100 0001").is_err());
        assert!(N64GameSharkDecoder::parse_program("50000002 0001\n81000100 0001").is_err());
        assert!(N64GameSharkDecoder::parse_program("50010202 0001\n81000100 0001").is_err());
        assert!(N64GameSharkDecoder::parse_program("50000202 0001\n30000100 0001").is_err());
        assert!(N64GameSharkDecoder::parse_program("30000100 0001").is_err());
        for bad_n64 in [
            "800001",
            "80000100",
            "80000100 01",
            "800001-0001",
            "80000100-01",
            "80000100-00-01",
        ] {
            let err_msg = N64GameSharkDecoder::parse_program(bad_n64)
                .unwrap_err()
                .to_string();
            assert!(
                err_msg.contains("N64 GameShark") && !err_msg.contains("PS1 GameShark"),
                "expected N64 GameShark error for '{bad_n64}', got: {err_msg}"
            );
        }
        let ps1_err = PsxGameSharkDecoder::parse_program("800001")
            .unwrap_err()
            .to_string();
        assert!(ps1_err.contains("PS1 GameShark"));

        // End-to-end CheatEngine::parse_and_add + apply_frame_to_inspector on SystemId::N64.
        let mut engine = CheatEngine::new();
        engine
            .parse_and_add(SystemId::N64, "Lives8", "80000010 0009")
            .unwrap();
        engine
            .parse_and_add(SystemId::N64, "Coins16BE", "81000020 03E7")
            .unwrap();
        engine
            .parse_and_add(SystemId::N64, "Cond16", "D1000020 03E7\n81000022 1234")
            .unwrap();
        engine
            .parse_and_add(SystemId::N64, "Slide8", "50000301 0001\nA0000030 0010")
            .unwrap();
        let hash1 = engine.active_table_hash();
        assert_ne!(hash1, [0u8; 32]);

        struct MockN64Inspector(Vec<u8>);
        impl DebugInspector for MockN64Inspector {
            fn cpu_count(&self) -> u8 {
                1
            }
            fn read_registers(&self, _: u8) -> Vec<wasmulator_core_api::RegisterEntry> {
                Vec::new()
            }
            fn disassemble(&self, _: u8, _: u32, _: usize) -> Vec<wasmulator_core_api::DisasmLine> {
                Vec::new()
            }
            fn memory_regions(&self) -> &'static [wasmulator_core_api::MemoryRegionDesc] {
                &[]
            }
            fn read_memory(&self, _: u8, offset: u32, out: &mut [u8]) -> usize {
                let s = offset as usize;
                let n = out.len().min(self.0.len().saturating_sub(s));
                out[..n].copy_from_slice(&self.0[s..s + n]);
                n
            }
            fn write_memory(&mut self, _: u8, offset: u32, data: &[u8]) -> usize {
                let s = offset as usize;
                let n = data.len().min(self.0.len().saturating_sub(s));
                self.0[s..s + n].copy_from_slice(&data[..n]);
                n
            }
            fn inspect_video_state(&self) -> wasmulator_core_api::VideoDebugSnapshot {
                wasmulator_core_api::VideoDebugSnapshot::default()
            }
            fn set_breakpoint(
                &mut self,
                _: u8,
                _: u32,
                _: wasmulator_core_api::BreakpointKind,
            ) -> u32 {
                0
            }
            fn clear_breakpoint(&mut self, _: u32) {}
        }

        let mut insp = MockN64Inspector(vec![0u8; 0x100]);
        let applied = engine.apply_frame_to_inspector(&mut insp);
        assert_eq!(applied, 6);
        assert_eq!(insp.0[0x10], 0x09);
        assert_eq!(&insp.0[0x20..0x22], &[0x03, 0xE7]); // Big-Endian!
        assert_eq!(&insp.0[0x22..0x24], &[0x12, 0x34]); // Big-Endian conditional triggered!
        assert_eq!(&insp.0[0x30..0x33], &[0x10, 0x11, 0x12]);

        // Table clone + replace_table re-compiles dynamic N64 programs deterministically.
        let mut engine2 = CheatEngine::new();
        engine2.replace_table(engine.table().clone());
        assert_eq!(engine2.active_table_hash(), hash1);
        let mut insp2 = MockN64Inspector(vec![0u8; 0x100]);
        assert_eq!(engine2.apply_frame_to_inspector(&mut insp2), 6);
        assert_eq!(insp2.0, insp.0);

        // Multi-byte Raw RAM cheats on SystemId::N64 must evaluate & write Big-Endian via
        // `apply_frame_to_inspector` and survive `replace_table` cleanly (zero LE corruption!).
        let mut raw_be = CheatEngine::new();
        raw_be
            .parse_and_add(SystemId::N64, "PalindromicCmp", "0010:2:1234=5555")
            .unwrap();
        raw_be
            .parse_and_add(SystemId::N64, "NoFalseLeMatch", "0014:2:1234=ABCD")
            .unwrap();
        raw_be
            .parse_and_add(SystemId::N64, "Raw32Be", "0020:4:DEADBEEF=01020304")
            .unwrap();
        raw_be
            .parse_and_add(SystemId::N64, "RawBeforeGs", "0030:2:1234")
            .unwrap();
        raw_be
            .parse_and_add(SystemId::N64, "GsAfterRaw", "D1000030 1234\n81000032 CAFE")
            .unwrap();

        let mut raw_be_cloned = CheatEngine::new();
        raw_be_cloned.replace_table(raw_be.table().clone());

        let mut insp3 = MockN64Inspector(vec![0u8; 0x100]);
        insp3.0[0x10..0x12].copy_from_slice(&[0x55, 0x55]); // palindromic match
        insp3.0[0x14..0x16].copy_from_slice(&[0xCD, 0xAB]); // BE 0xCDAB != 0xABCD (LE would false-match!)
        insp3.0[0x20..0x24].copy_from_slice(&[0x01, 0x02, 0x03, 0x04]);

        assert_eq!(raw_be_cloned.apply_frame_to_inspector(&mut insp3), 4);
        assert_eq!(&insp3.0[0x10..0x12], &[0x12, 0x34]);
        assert_eq!(&insp3.0[0x14..0x16], &[0xCD, 0xAB]);
        assert_eq!(&insp3.0[0x20..0x24], &[0xDE, 0xAD, 0xBE, 0xEF]);
        assert_eq!(&insp3.0[0x30..0x32], &[0x12, 0x34]);
        assert_eq!(&insp3.0[0x32..0x34], &[0xCA, 0xFE]);
    }

    #[test]
    fn dc_codebreaker_decode_execute_and_cheat_engine_wiring() {
        // 00 (8-bit), 01 (16-bit LE), 02 (32-bit LE) writes with 0C/8C/00 Main RAM masking
        assert_eq!(
            DcCodeBreakerDecoder.decode("00012345 00000099").unwrap(),
            CheatKind::RamWrite {
                region_id: 0,
                addr: 0x0001_2345,
                value: 0x99,
                width: CheatWidth::U8,
                compare: None,
            }
        );
        assert_eq!(
            DcCodeBreakerDecoder.decode("01012347 00001234").unwrap(),
            CheatKind::RamWrite {
                region_id: 0,
                addr: 0x0001_2346,
                value: 0x1234,
                width: CheatWidth::U16,
                compare: None,
            }
        );
        assert_eq!(
            DcCodeBreakerDecoder.decode("0201234B DEADBEEF").unwrap(),
            CheatKind::RamWrite {
                region_id: 0,
                addr: 0x0001_2348,
                value: 0xDEAD_BEEF,
                width: CheatWidth::U32,
                compare: None,
            }
        );

        // 04 slide/repeater + 05/06/0C 32-bit conditionals + 0D/0E 16-bit conditionals + 03 inc/dec
        let prog = DcCodeBreakerDecoder::parse_program(
            "04000040 10000001\n\
             00030001 00000010\n\
             05000040 10000001\n\
             02000060 CAFEBABE\n\
             06000040 10000001\n\
             02000064 11111111\n\
             0D000060 0000BABE\n\
             01000070 000003E7\n\
             0E000070 00001234\n\
             00000072 0000005A\n\
             03000005 8C000072\n\
             03030007 0C000070",
        )
        .unwrap();

        let mut ram = vec![0u8; 0x100];
        let writes = prog.apply_to_ram(&mut ram);
        assert_eq!(writes, 8);
        assert_eq!(
            u32::from_le_bytes(ram[0x40..0x44].try_into().unwrap()),
            0x1000_0001
        );
        assert_eq!(
            u32::from_le_bytes(ram[0x44..0x48].try_into().unwrap()),
            0x1000_0011
        );
        assert_eq!(
            u32::from_le_bytes(ram[0x48..0x4C].try_into().unwrap()),
            0x1000_0021
        );
        assert_eq!(
            u32::from_le_bytes(ram[0x60..0x64].try_into().unwrap()),
            0xCAFE_BABE
        );
        assert_eq!(u32::from_le_bytes(ram[0x64..0x68].try_into().unwrap()), 0);
        // 0x70 written 0x03E7 then decremented by 7 -> 0x03E0 (LE)
        assert_eq!(
            u16::from_le_bytes(ram[0x70..0x72].try_into().unwrap()),
            0x03E0
        );
        // 0x72 written 0x5A then incremented by 5 -> 0x5F
        assert_eq!(ram[0x72], 0x5F);

        // CheatEngine wiring + replace_table + apply_frame_to_inspector + Raw fallback
        let mut engine = CheatEngine::new();
        engine
            .parse_and_add(SystemId::Dc, "Lives8", "00000010 00000009")
            .unwrap();
        engine
            .parse_and_add(SystemId::Dc, "Score32", "02000020 12345678")
            .unwrap();
        engine
            .parse_and_add(
                SystemId::Dc,
                "CondNe16",
                "0E000020 00000000\n01000024 0000BEEF",
            )
            .unwrap();
        engine
            .parse_and_add(SystemId::Dc, "RawLe", "000030:16:CAFE")
            .unwrap();
        let hash1 = engine.active_table_hash();
        assert_ne!(hash1, [0u8; 32]);

        struct MockDcInspector(Vec<u8>);
        impl DebugInspector for MockDcInspector {
            fn cpu_count(&self) -> u8 {
                2
            }
            fn read_registers(&self, _: u8) -> Vec<wasmulator_core_api::RegisterEntry> {
                Vec::new()
            }
            fn write_register(&mut self, _: u8, _: &str, _: u32) -> bool {
                false
            }
            fn disassemble(&self, _: u8, _: u32, _: usize) -> Vec<wasmulator_core_api::DisasmLine> {
                Vec::new()
            }
            fn memory_regions(&self) -> &'static [wasmulator_core_api::MemoryRegionDesc] {
                &[]
            }
            fn read_memory(&self, _: u8, offset: u32, out: &mut [u8]) -> usize {
                let s = (offset & DC_MAIN_RAM_MASK) as usize;
                let n = out.len().min(self.0.len().saturating_sub(s));
                out[..n].copy_from_slice(&self.0[s..s + n]);
                n
            }
            fn write_memory(&mut self, _: u8, offset: u32, data: &[u8]) -> usize {
                let s = (offset & DC_MAIN_RAM_MASK) as usize;
                let n = data.len().min(self.0.len().saturating_sub(s));
                self.0[s..s + n].copy_from_slice(&data[..n]);
                n
            }
            fn inspect_video_state(&self) -> wasmulator_core_api::VideoDebugSnapshot {
                wasmulator_core_api::VideoDebugSnapshot::default()
            }
            fn set_breakpoint(
                &mut self,
                _: u8,
                _: u32,
                _: wasmulator_core_api::BreakpointKind,
            ) -> u32 {
                0
            }
            fn clear_breakpoint(&mut self, _: u32) {}
        }

        let mut engine2 = CheatEngine::new();
        engine2.replace_table(engine.table().clone());
        assert_eq!(engine2.active_table_hash(), hash1);

        let mut insp = MockDcInspector(vec![0u8; 0x100]);
        assert_eq!(engine2.apply_frame_to_inspector(&mut insp), 4);
        assert_eq!(insp.0[0x10], 0x09);
        assert_eq!(&insp.0[0x20..0x24], &0x1234_5678u32.to_le_bytes());
        assert_eq!(&insp.0[0x24..0x26], &0xBEEFu16.to_le_bytes());
        assert_eq!(&insp.0[0x30..0x32], &0xCAFEu16.to_le_bytes());

        // Invalid syntax / unsupported opcodes rejected cleanly.
        assert!(DcCodeBreakerDecoder::parse_program("FF000010 00000001").is_err());
        assert!(DcCodeBreakerDecoder::parse_program("04000010 00000001").is_err());
        assert!(DcCodeBreakerDecoder::parse_program("05000010 00000001").is_err());
    }

    #[test]
    fn saturn_action_replay_decoder_and_engine_big_endian_round_trip() {
        assert_eq!(
            SaturnActionReplayDecoder.format_name(),
            "Saturn Action Replay"
        );

        // 16XXXXXX YYYY (16-bit WRAM-H), 36XXXXXX 00YY (8-bit WRAM-H),
        // 102XXXXX YYYY (16-bit WRAM-L), 302XXXXX 00YY (8-bit WRAM-L),
        // and same-address D0 conditional.
        assert_eq!(
            SaturnActionReplayDecoder.decode("16012341 03E7").unwrap(),
            CheatKind::RamWrite {
                region_id: SATURN_CHEAT_REGION_WRAM_H,
                addr: 0x0001_2340,
                value: 0x03E7,
                width: CheatWidth::U16,
                compare: None,
            }
        );
        assert_eq!(
            SaturnActionReplayDecoder.decode("36012345 0063").unwrap(),
            CheatKind::RamWrite {
                region_id: SATURN_CHEAT_REGION_WRAM_H,
                addr: 0x0001_2345,
                value: 0x63,
                width: CheatWidth::U8,
                compare: None,
            }
        );
        assert_eq!(
            SaturnActionReplayDecoder.decode("10200040 CAFE").unwrap(),
            CheatKind::RamWrite {
                region_id: SATURN_CHEAT_REGION_WRAM_L,
                addr: 0x0000_0040,
                value: 0xCAFE,
                width: CheatWidth::U16,
                compare: None,
            }
        );
        assert_eq!(
            SaturnActionReplayDecoder.decode("30200045 00AB").unwrap(),
            CheatKind::RamWrite {
                region_id: SATURN_CHEAT_REGION_WRAM_L,
                addr: 0x0000_0045,
                value: 0xAB,
                width: CheatWidth::U8,
                compare: None,
            }
        );
        assert_eq!(
            SaturnActionReplayDecoder
                .decode("D0000010 1234\n16000010 5678")
                .unwrap(),
            CheatKind::RamWrite {
                region_id: SATURN_CHEAT_REGION_WRAM_H,
                addr: 0x0000_0010,
                value: 0x5678,
                width: CheatWidth::U16,
                compare: Some(0x1234),
            }
        );

        // Raw Saturn RAM writes resolve WRAM-H (0x0600_0000 / 0x2600_0000) and WRAM-L
        // (0x0020_0000 / 0x2020_0000) automatically via decode_for_system.
        assert_eq!(
            CheatEngine::decode_for_system(SystemId::Saturn, "06012340:2:03E7").unwrap(),
            CheatKind::RamWrite {
                region_id: SATURN_CHEAT_REGION_WRAM_H,
                addr: 0x0001_2340,
                value: 0x03E7,
                width: CheatWidth::U16,
                compare: None,
            }
        );
        assert_eq!(
            CheatEngine::decode_for_system(SystemId::Saturn, "00200020:8:5A=01").unwrap(),
            CheatKind::RamWrite {
                region_id: SATURN_CHEAT_REGION_WRAM_L,
                addr: 0x0000_0020,
                value: 0x5A,
                width: CheatWidth::U8,
                compare: Some(0x01),
            }
        );
        assert_eq!(
            CheatEngine::decode_for_system(SystemId::Saturn, "26000080:4:DEADBEEF").unwrap(),
            CheatKind::RamWrite {
                region_id: SATURN_CHEAT_REGION_WRAM_H,
                addr: 0x0000_0080,
                value: 0xDEAD_BEEF,
                width: CheatWidth::U32,
                compare: None,
            }
        );
        assert_eq!(
            CheatEngine::decode_for_system(SystemId::Saturn, "001000:FF").unwrap(),
            CheatKind::RamWrite {
                region_id: SATURN_CHEAT_REGION_WRAM_H,
                addr: 0x0000_1000,
                value: 0xFF,
                width: CheatWidth::U8,
                compare: None,
            }
        );

        // Execute multi-line WRAM-H + WRAM-L conditional program in Big-Endian.
        let prog = SaturnActionReplayDecoder::parse_program(
            "16000010 1234\n\
             36000012 00AB\n\
             D0000010 1234\n\
             36000013 00CD\n\
             D1000010 1234\n\
             36000014 00EE\n\
             10200020 BEEF\n\
             D0200020 BEEF\n\
             30200022 0077",
        )
        .unwrap();
        let mut wram_h = vec![0u8; 0x100];
        let mut wram_l = vec![0u8; 0x100];
        assert_eq!(prog.apply_to_wram(&mut wram_h, &mut wram_l), 5);
        assert_eq!(&wram_h[0x10..0x15], &[0x12, 0x34, 0xAB, 0xCD, 0x00]);
        assert_eq!(&wram_l[0x20..0x23], &[0xBE, 0xEF, 0x77]);

        // Single-buffer apply_to_ram parity with apps/web/src/abi/cheats.ts.
        let mut web_ram = vec![0u8; 0x200];
        let web_prog = SaturnActionReplayDecoder::parse_program(
            "16000010 1234\n36000012 00AB\nD0000010 1234\n36000013 00CD",
        )
        .unwrap();
        assert_eq!(web_prog.apply_to_ram(&mut web_ram), 3);
        assert_eq!(&web_ram[0x10..0x14], &[0x12, 0x34, 0xAB, 0xCD]);

        // CheatEngine::parse_and_add + replace_table + Big-Endian apply_frame_to_inspector.
        struct MockSaturnInspector {
            wram_h: Vec<u8>,
            wram_l: Vec<u8>,
        }
        impl DebugInspector for MockSaturnInspector {
            fn cpu_count(&self) -> u8 {
                2
            }
            fn read_registers(&self, _: u8) -> Vec<wasmulator_core_api::RegisterEntry> {
                Vec::new()
            }
            fn disassemble(&self, _: u8, _: u32, _: usize) -> Vec<wasmulator_core_api::DisasmLine> {
                Vec::new()
            }
            fn memory_regions(&self) -> &'static [wasmulator_core_api::MemoryRegionDesc] {
                &[]
            }
            fn read_memory(&self, region_id: u8, offset: u32, out: &mut [u8]) -> usize {
                let bank = match region_id {
                    SATURN_CHEAT_REGION_WRAM_H => &self.wram_h,
                    SATURN_CHEAT_REGION_WRAM_L => &self.wram_l,
                    _ => return 0,
                };
                let s = offset as usize;
                let n = out.len().min(bank.len().saturating_sub(s));
                out[..n].copy_from_slice(&bank[s..s + n]);
                n
            }
            fn write_memory(&mut self, region_id: u8, offset: u32, data: &[u8]) -> usize {
                let bank = match region_id {
                    SATURN_CHEAT_REGION_WRAM_H => &mut self.wram_h,
                    SATURN_CHEAT_REGION_WRAM_L => &mut self.wram_l,
                    _ => return 0,
                };
                let s = offset as usize;
                let n = data.len().min(bank.len().saturating_sub(s));
                bank[s..s + n].copy_from_slice(&data[..n]);
                n
            }
            fn inspect_video_state(&self) -> wasmulator_core_api::VideoDebugSnapshot {
                wasmulator_core_api::VideoDebugSnapshot::default()
            }
            fn set_breakpoint(
                &mut self,
                _: u8,
                _: u32,
                _: wasmulator_core_api::BreakpointKind,
            ) -> u32 {
                0
            }
            fn clear_breakpoint(&mut self, _: u32) {}
        }

        let mut engine = CheatEngine::new();
        engine
            .parse_and_add(SystemId::Saturn, "HpHigh", "16000010 03E7")
            .unwrap();
        engine
            .parse_and_add(SystemId::Saturn, "LivesHigh", "36000012 0009")
            .unwrap();
        engine
            .parse_and_add(
                SystemId::Saturn,
                "CondToLow",
                "D0000010 03E7\n10200020 1234",
            )
            .unwrap();
        engine
            .parse_and_add(SystemId::Saturn, "RawLow32", "00200030:4:CAFEBABE")
            .unwrap();
        let hash1 = engine.active_table_hash();
        assert_ne!(hash1, [0u8; 32]);

        let mut engine2 = CheatEngine::new();
        engine2.replace_table(engine.table().clone());
        assert_eq!(engine2.active_table_hash(), hash1);

        let mut insp = MockSaturnInspector {
            wram_h: vec![0u8; 0x100],
            wram_l: vec![0u8; 0x100],
        };
        assert_eq!(engine2.apply_frame_to_inspector(&mut insp), 4);
        assert_eq!(&insp.wram_h[0x10..0x13], &[0x03, 0xE7, 0x09]);
        assert_eq!(&insp.wram_l[0x20..0x22], &[0x12, 0x34]);
        assert_eq!(&insp.wram_l[0x30..0x34], &[0xCA, 0xFE, 0xBA, 0xBE]);

        // Reject malformed / unsupported Saturn AR opcodes & out-of-range raw addresses.
        assert!(SaturnActionReplayDecoder::parse_program("D0000010 1234").is_err());
        assert!(SaturnActionReplayDecoder::parse_program("FF000010 1234").is_err());
        assert!(SaturnActionReplayDecoder::parse_program("10500010 1234").is_err());
        assert!(SaturnActionReplayDecoder::decode_raw_colon("08000000:FF").is_err());
        let err_msg = SaturnActionReplayDecoder::parse_program("160001")
            .unwrap_err()
            .to_string();
        assert!(err_msg.contains("Saturn Action Replay"));
    }

    #[test]
    fn sega32x_action_replay_decoder_and_engine_big_endian_round_trip() {
        assert_eq!(
            Sega32xActionReplayDecoder.format_name(),
            "Sega 32X Action Replay"
        );

        // 68k WRAM (0xFF0000..=0xFFFFFF) PAR & Raw writes -> region 0
        assert_eq!(
            Sega32xActionReplayDecoder.decode("FF0010:0063").unwrap(),
            CheatKind::RamWrite {
                region_id: SEGA32X_CHEAT_REGION_M68K_WRAM,
                addr: 0x0010,
                value: 0x0063,
                width: CheatWidth::U16,
                compare: None,
            }
        );
        assert_eq!(
            Sega32xActionReplayDecoder.decode("FF0014-5A").unwrap(),
            CheatKind::RamWrite {
                region_id: SEGA32X_CHEAT_REGION_M68K_WRAM,
                addr: 0x0014,
                value: 0x5A,
                width: CheatWidth::U8,
                compare: None,
            }
        );
        assert_eq!(
            CheatEngine::decode_for_system(SystemId::Sega32x, "0010:99").unwrap(),
            CheatKind::RamWrite {
                region_id: SEGA32X_CHEAT_REGION_M68K_WRAM,
                addr: 0x0010,
                value: 0x99,
                width: CheatWidth::U8,
                compare: None,
            }
        );

        // 32X SH-2 SDRAM (0x0600_0000..=0x0603_FFFF) PAR, Raw, and 12-hex AR -> region 1
        assert_eq!(
            Sega32xActionReplayDecoder.decode("06001234:03E7").unwrap(),
            CheatKind::RamWrite {
                region_id: SEGA32X_CHEAT_REGION_SDRAM,
                addr: 0x0000_1234,
                value: 0x03E7,
                width: CheatWidth::U16,
                compare: None,
            }
        );
        assert_eq!(
            Sega32xActionReplayDecoder.decode("0603FFFF:7F").unwrap(),
            CheatKind::RamWrite {
                region_id: SEGA32X_CHEAT_REGION_SDRAM,
                addr: 0x0003_FFFF,
                value: 0x7F,
                width: CheatWidth::U8,
                compare: None,
            }
        );
        assert_eq!(
            Sega32xActionReplayDecoder
                .decode("26000100:DEADBEEF")
                .unwrap(),
            CheatKind::RamWrite {
                region_id: SEGA32X_CHEAT_REGION_SDRAM,
                addr: 0x0000_0100,
                value: 0xDEAD_BEEF,
                width: CheatWidth::U32,
                compare: None,
            }
        );
        assert_eq!(
            CheatEngine::decode_for_system(SystemId::Sega32x, "06001234:16:03E7=0001").unwrap(),
            CheatKind::RamWrite {
                region_id: SEGA32X_CHEAT_REGION_SDRAM,
                addr: 0x0000_1234,
                value: 0x03E7,
                width: CheatWidth::U16,
                compare: Some(0x0001),
            }
        );
        assert_eq!(
            CheatEngine::decode_for_system(SystemId::Sega32x, "16001235 03E7").unwrap(),
            CheatKind::RamWrite {
                region_id: SEGA32X_CHEAT_REGION_SDRAM,
                addr: 0x0000_1234,
                value: 0x03E7,
                width: CheatWidth::U16,
                compare: None,
            }
        );
        assert_eq!(
            CheatEngine::decode_for_system(SystemId::Sega32x, "36001236 00AB").unwrap(),
            CheatKind::RamWrite {
                region_id: SEGA32X_CHEAT_REGION_SDRAM,
                addr: 0x0000_1236,
                value: 0xAB,
                width: CheatWidth::U8,
                compare: None,
            }
        );

        // Multi-line 32X AR program spanning both 68k WRAM and 32X SDRAM in Big-Endian.
        let prog = Sega32xActionReplayDecoder::parse_program(
            "10FF0010 1234\n\
             D0FF0010 1234\n\
             16000020 CAFE\n\
             D0000020 CAFE\n\
             36000022 0099\n\
             D1000020 CAFE\n\
             36000023 00EE",
        )
        .unwrap();
        let mut m68k = vec![0u8; 0x100];
        let mut sdram = vec![0u8; 0x100];
        assert_eq!(prog.apply_to_ram(&mut m68k, &mut sdram), 3);
        assert_eq!(&m68k[0x10..0x12], &[0x12, 0x34]);
        assert_eq!(&sdram[0x20..0x24], &[0xCA, 0xFE, 0x99, 0x00]);

        // CheatEngine wiring on SystemId::Sega32x: 68k PAR + SDRAM PAR + SDRAM AR + Raw + MD GG.
        struct Mock32xInspector {
            m68k_wram: Vec<u8>,
            sdram: Vec<u8>,
        }
        impl DebugInspector for Mock32xInspector {
            fn cpu_count(&self) -> u8 {
                3
            }
            fn read_registers(&self, _: u8) -> Vec<wasmulator_core_api::RegisterEntry> {
                Vec::new()
            }
            fn disassemble(&self, _: u8, _: u32, _: usize) -> Vec<wasmulator_core_api::DisasmLine> {
                Vec::new()
            }
            fn memory_regions(&self) -> &'static [wasmulator_core_api::MemoryRegionDesc] {
                &[]
            }
            fn read_memory(&self, region_id: u8, offset: u32, out: &mut [u8]) -> usize {
                let bank = match region_id {
                    SEGA32X_CHEAT_REGION_M68K_WRAM => &self.m68k_wram,
                    SEGA32X_CHEAT_REGION_SDRAM => &self.sdram,
                    _ => return 0,
                };
                let s = offset as usize;
                let n = out.len().min(bank.len().saturating_sub(s));
                out[..n].copy_from_slice(&bank[s..s + n]);
                n
            }
            fn write_memory(&mut self, region_id: u8, offset: u32, data: &[u8]) -> usize {
                let bank = match region_id {
                    SEGA32X_CHEAT_REGION_M68K_WRAM => &mut self.m68k_wram,
                    SEGA32X_CHEAT_REGION_SDRAM => &mut self.sdram,
                    _ => return 0,
                };
                let s = offset as usize;
                let n = data.len().min(bank.len().saturating_sub(s));
                bank[s..s + n].copy_from_slice(&data[..n]);
                n
            }
            fn inspect_video_state(&self) -> wasmulator_core_api::VideoDebugSnapshot {
                wasmulator_core_api::VideoDebugSnapshot::default()
            }
            fn set_breakpoint(
                &mut self,
                _: u8,
                _: u32,
                _: wasmulator_core_api::BreakpointKind,
            ) -> u32 {
                0
            }
            fn clear_breakpoint(&mut self, _: u32) {}
        }

        let mut engine = CheatEngine::new();
        engine
            .parse_and_add(SystemId::Sega32x, "M68kHp", "FF0010:03E7")
            .unwrap();
        engine
            .parse_and_add(SystemId::Sega32x, "SdramScore", "06000020:12345678")
            .unwrap();
        engine
            .parse_and_add(
                SystemId::Sega32x,
                "SdramCond",
                "D0000020 1234\n36000024 0077",
            )
            .unwrap();
        engine
            .parse_and_add(SystemId::Sega32x, "MdGgRom", "REBT-A6XJ")
            .unwrap();
        engine
            .parse_and_add(SystemId::Sega32x, "MdParRom", "000400:6006")
            .unwrap();

        // 2 GG ROM bytes + 2 PAR ROM bytes = 4 active ROM patches; 3 RAM cheats.
        assert_eq!(engine.table().active_rom_cheats().count(), 4);
        assert_eq!(engine.table().active_ram_cheats().count(), 3);
        let hash1 = engine.active_table_hash();
        assert_ne!(hash1, [0u8; 32]);

        let mut engine2 = CheatEngine::new();
        engine2.replace_table(engine.table().clone());
        assert_eq!(engine2.active_table_hash(), hash1);

        let mut insp = Mock32xInspector {
            m68k_wram: vec![0u8; 0x100],
            sdram: vec![0u8; 0x100],
        };
        assert_eq!(engine2.apply_frame_to_inspector(&mut insp), 3);
        assert_eq!(&insp.m68k_wram[0x10..0x12], &[0x03, 0xE7]);
        assert_eq!(&insp.sdram[0x20..0x24], &[0x12, 0x34, 0x56, 0x78]);
        assert_eq!(insp.sdram[0x24], 0x77);

        // Reject out-of-range 32X SDRAM (> 0x0603_FFFF) and invalid opcodes cleanly.
        assert!(Sega32xActionReplayDecoder.decode("06040000:FF").is_err());
        assert!(Sega32xActionReplayDecoder.decode("16040000 1234").is_err());
        assert!(Sega32xActionReplayDecoder.decode("36040000 00FF").is_err());
        assert!(Sega32xActionReplayDecoder.decode("400000:00").is_err());
        assert!(Sega32xActionReplayDecoder::parse_program("D0000010 1234").is_err());
        assert!(Sega32xActionReplayDecoder::parse_program("FF000010 1234").is_err());
    }

    #[test]
    fn neogeo_cheat_decoder_and_engine_round_trip() {
        assert_eq!(NeoGeoCheatDecoder.format_name(), "Neo Geo Raw RAM");

        // 1. 68000 Work RAM (`$100000..=$10FFFF` & normalized `$0000..=$FFFF`), 8/16/32-bit
        //    across `ADDR:VAL`, `ADDR=VAL`, `ADDR-VAL`, `ADDR:VAL:CMP`, `ADDR:SIZE:VAL[=CMP]`,
        //    `REGION:ADDR:SIZE:VAL[=CMP]`, and 8-hex `AAAAAAVV`.
        assert_eq!(
            NeoGeoCheatDecoder.decode("100100:99").unwrap(),
            CheatKind::RamWrite {
                region_id: NEOGEO_CHEAT_REGION_M68K_WRAM,
                addr: 0x0100,
                value: 0x99,
                width: CheatWidth::U8,
                compare: None,
            }
        );
        assert_eq!(
            NeoGeoCheatDecoder.decode("$10FFFF=$AB").unwrap(),
            CheatKind::RamWrite {
                region_id: NEOGEO_CHEAT_REGION_M68K_WRAM,
                addr: 0xFFFF,
                value: 0xAB,
                width: CheatWidth::U8,
                compare: None,
            }
        );
        assert_eq!(
            NeoGeoCheatDecoder.decode("0x100200=0x03E7").unwrap(),
            CheatKind::RamWrite {
                region_id: NEOGEO_CHEAT_REGION_M68K_WRAM,
                addr: 0x0200,
                value: 0x03E7,
                width: CheatWidth::U16,
                compare: None,
            }
        );
        assert_eq!(
            NeoGeoCheatDecoder.decode("100300=DEADBEEF").unwrap(),
            CheatKind::RamWrite {
                region_id: NEOGEO_CHEAT_REGION_M68K_WRAM,
                addr: 0x0300,
                value: 0xDEAD_BEEF,
                width: CheatWidth::U32,
                compare: None,
            }
        );
        assert_eq!(
            NeoGeoCheatDecoder.decode("0100:0099").unwrap(),
            CheatKind::RamWrite {
                region_id: NEOGEO_CHEAT_REGION_M68K_WRAM,
                addr: 0x0100,
                value: 0x0099,
                width: CheatWidth::U16,
                compare: None,
            }
        );
        assert_eq!(
            NeoGeoCheatDecoder.decode("100100:12345678").unwrap(),
            CheatKind::RamWrite {
                region_id: NEOGEO_CHEAT_REGION_M68K_WRAM,
                addr: 0x0100,
                value: 0x1234_5678,
                width: CheatWidth::U32,
                compare: None,
            }
        );
        assert_eq!(
            NeoGeoCheatDecoder.decode("100120-5A").unwrap(),
            CheatKind::RamWrite {
                region_id: NEOGEO_CHEAT_REGION_M68K_WRAM,
                addr: 0x0120,
                value: 0x5A,
                width: CheatWidth::U8,
                compare: None,
            }
        );
        assert_eq!(
            NeoGeoCheatDecoder.decode("10012299").unwrap(),
            CheatKind::RamWrite {
                region_id: NEOGEO_CHEAT_REGION_M68K_WRAM,
                addr: 0x0122,
                value: 0x99,
                width: CheatWidth::U8,
                compare: None,
            }
        );

        // 2. Compare forms: `ADDR:VAL:CMP` (8/16/32-bit), `ADDR:VAL=CMP`, and `ADDR:SIZE:VAL[=CMP]`.
        assert_eq!(
            NeoGeoCheatDecoder.decode("100100:99:01").unwrap(),
            CheatKind::RamWrite {
                region_id: NEOGEO_CHEAT_REGION_M68K_WRAM,
                addr: 0x0100,
                value: 0x99,
                width: CheatWidth::U8,
                compare: Some(0x01),
            }
        );
        assert_eq!(
            NeoGeoCheatDecoder.decode("100100:08:01").unwrap(),
            CheatKind::RamWrite {
                region_id: NEOGEO_CHEAT_REGION_M68K_WRAM,
                addr: 0x0100,
                value: 0x08,
                width: CheatWidth::U8,
                compare: Some(0x01),
            }
        );
        assert_eq!(
            NeoGeoCheatDecoder.decode("100100:03E7:0001").unwrap(),
            CheatKind::RamWrite {
                region_id: NEOGEO_CHEAT_REGION_M68K_WRAM,
                addr: 0x0100,
                value: 0x03E7,
                width: CheatWidth::U16,
                compare: Some(0x0001),
            }
        );
        assert_eq!(
            NeoGeoCheatDecoder
                .decode("100100:DEADBEEF:CAFEBABE")
                .unwrap(),
            CheatKind::RamWrite {
                region_id: NEOGEO_CHEAT_REGION_M68K_WRAM,
                addr: 0x0100,
                value: 0xDEAD_BEEF,
                width: CheatWidth::U32,
                compare: Some(0xCAFE_BABE),
            }
        );
        assert_eq!(
            NeoGeoCheatDecoder.decode("100100:2:03E7=0005").unwrap(),
            CheatKind::RamWrite {
                region_id: NEOGEO_CHEAT_REGION_M68K_WRAM,
                addr: 0x0100,
                value: 0x03E7,
                width: CheatWidth::U16,
                compare: Some(0x0005),
            }
        );
        assert_eq!(
            NeoGeoCheatDecoder
                .decode("0:100400:32:00010203=00000000")
                .unwrap(),
            CheatKind::RamWrite {
                region_id: NEOGEO_CHEAT_REGION_M68K_WRAM,
                addr: 0x0400,
                value: 0x0001_0203,
                width: CheatWidth::U32,
                compare: Some(0),
            }
        );

        // 3. Z80 Sound RAM (`region_id = 1`, 2 KiB `$F800..=$FFFF` / `$0000..=$07FF`) & ROM patch.
        assert_eq!(
            NeoGeoCheatDecoder.decode("1:F810:8:55").unwrap(),
            CheatKind::RamWrite {
                region_id: NEOGEO_CHEAT_REGION_Z80_RAM,
                addr: 0x0010,
                value: 0x55,
                width: CheatWidth::U8,
                compare: None,
            }
        );
        assert_eq!(
            NeoGeoCheatDecoder.decode("1:07FF:8:AA=11").unwrap(),
            CheatKind::RamWrite {
                region_id: NEOGEO_CHEAT_REGION_Z80_RAM,
                addr: 0x07FF,
                value: 0xAA,
                width: CheatWidth::U8,
                compare: Some(0x11),
            }
        );
        assert_eq!(
            NeoGeoCheatDecoder.decode("1:F820:77:00").unwrap(),
            CheatKind::RamWrite {
                region_id: NEOGEO_CHEAT_REGION_Z80_RAM,
                addr: 0x0020,
                value: 0x77,
                width: CheatWidth::U8,
                compare: Some(0x00),
            }
        );
        assert_eq!(
            NeoGeoCheatDecoder.decode("Z80:F830=42").unwrap(),
            CheatKind::RamWrite {
                region_id: NEOGEO_CHEAT_REGION_Z80_RAM,
                addr: 0x0030,
                value: 0x42,
                width: CheatWidth::U8,
                compare: None,
            }
        );
        assert_eq!(
            NeoGeoCheatDecoder.decode("Z80:F832:AB:CD").unwrap(),
            CheatKind::RamWrite {
                region_id: NEOGEO_CHEAT_REGION_Z80_RAM,
                addr: 0x0032,
                value: 0xAB,
                width: CheatWidth::U8,
                compare: Some(0xCD),
            }
        );
        assert_eq!(
            NeoGeoCheatDecoder.decode("ROM:000100:4E=71").unwrap(),
            CheatKind::RomCompareReplace {
                addr: 0x000100,
                value: 0x4E,
                compare: Some(0x71),
            }
        );

        // 4. CheatEngine routing, deterministic hashing, and per-frame 68k BE + Z80 LE application.
        let mut engine = CheatEngine::new();
        engine
            .parse_and_add(SystemId::NeoGeo, "Credits8", "100010:99")
            .unwrap();
        engine
            .parse_and_add(SystemId::NeoGeo, "Timer16", "100012=03E7")
            .unwrap();
        engine
            .parse_and_add(SystemId::NeoGeo, "Score32Cmp", "100014:12345678:00000001")
            .unwrap();
        engine
            .parse_and_add(SystemId::NeoGeo, "Z80Track", "1:F808:8:33=00")
            .unwrap();
        engine
            .parse_and_add(SystemId::NeoGeo, "RomNop", "ROM:000200:4E")
            .unwrap();
        assert_eq!(engine.table().active_ram_cheats().count(), 4);
        assert_eq!(engine.table().active_rom_cheats().count(), 1);
        let hash1 = engine.active_table_hash();
        assert_ne!(hash1, [0u8; 32]);

        let mut engine2 = CheatEngine::new();
        engine2.replace_table(engine.table().clone());
        assert_eq!(engine2.active_table_hash(), hash1);

        struct MockNeoGeoRam {
            m68k_wram: Vec<u8>,
            z80_ram: Vec<u8>,
        }
        let mut mem = MockNeoGeoRam {
            m68k_wram: vec![0u8; 0x100],
            z80_ram: vec![0u8; 0x100],
        };
        // Score32 compare (0x00000001) does not match yet -> 3 writes applied.
        let applied_before = engine2.apply_frame_ram_cheats(
            &mut mem,
            |m, reg, addr, width| match reg {
                NEOGEO_CHEAT_REGION_M68K_WRAM => read_slice_be(&m.m68k_wram, addr, width),
                NEOGEO_CHEAT_REGION_Z80_RAM => {
                    let a = addr as usize;
                    match width {
                        CheatWidth::U8 => m.z80_ram.get(a).copied().map(u32::from),
                        _ => None,
                    }
                }
                _ => None,
            },
            |m, reg, addr, val, width| match reg {
                NEOGEO_CHEAT_REGION_M68K_WRAM => {
                    let _ = write_slice_be(&mut m.m68k_wram, addr, val, width);
                }
                NEOGEO_CHEAT_REGION_Z80_RAM => {
                    if let Some(slot) = m.z80_ram.get_mut(addr as usize) {
                        *slot = val as u8;
                    }
                }
                _ => {}
            },
        );
        assert_eq!(applied_before, 3);
        assert_eq!(mem.m68k_wram[0x10], 0x99);
        assert_eq!(&mem.m68k_wram[0x12..0x14], &[0x03, 0xE7]);
        assert_eq!(&mem.m68k_wram[0x14..0x18], &[0, 0, 0, 0]);
        assert_eq!(mem.z80_ram[0x08], 0x33);

        // Now satisfy Score32 compare (0x00000001 in BE); Z80 compare (0x00) no longer matches.
        mem.m68k_wram[0x14..0x18].copy_from_slice(&0x0000_0001u32.to_be_bytes());
        let applied_after = engine2.apply_frame_ram_cheats(
            &mut mem,
            |m, reg, addr, width| match reg {
                NEOGEO_CHEAT_REGION_M68K_WRAM => read_slice_be(&m.m68k_wram, addr, width),
                NEOGEO_CHEAT_REGION_Z80_RAM => m.z80_ram.get(addr as usize).copied().map(u32::from),
                _ => None,
            },
            |m, reg, addr, val, width| match reg {
                NEOGEO_CHEAT_REGION_M68K_WRAM => {
                    let _ = write_slice_be(&mut m.m68k_wram, addr, val, width);
                }
                NEOGEO_CHEAT_REGION_Z80_RAM => {
                    if let Some(slot) = m.z80_ram.get_mut(addr as usize) {
                        *slot = val as u8;
                    }
                }
                _ => {}
            },
        );
        assert_eq!(applied_after, 3);
        assert_eq!(&mem.m68k_wram[0x14..0x18], &[0x12, 0x34, 0x56, 0x78]);

        // 5. Validation & error cases: empty, out-of-range 68k WRAM (including CPS $FF0000),
        //    out-of-range Z80 RAM, invalid region, value width overflow, bad syntax.
        assert_eq!(
            CheatEngine::decode_for_system(SystemId::NeoGeo, "   "),
            Err(CheatDecodeError::EmptyCode)
        );
        assert!(CheatEngine::decode_for_system(SystemId::NeoGeo, "110000:FF").is_err());
        assert!(CheatEngine::decode_for_system(SystemId::NeoGeo, "FF0100:FF").is_err());
        assert!(CheatEngine::decode_for_system(SystemId::NeoGeo, "010000:FF").is_err());
        assert!(CheatEngine::decode_for_system(SystemId::NeoGeo, "FF010099").is_err());
        assert!(CheatEngine::decode_for_system(SystemId::NeoGeo, "1:0800:8:FF").is_err());
        assert!(CheatEngine::decode_for_system(SystemId::NeoGeo, "1:F7FF:8:FF").is_err());
        assert!(CheatEngine::decode_for_system(SystemId::NeoGeo, "2:0010:8:FF").is_err());
        assert!(CheatEngine::decode_for_system(SystemId::NeoGeo, "100100:8:100").is_err());
        assert!(CheatEngine::decode_for_system(SystemId::NeoGeo, "100100:16:10000").is_err());
        assert!(CheatEngine::decode_for_system(SystemId::NeoGeo, "100100=1=2").is_err());
        assert!(CheatEngine::decode_for_system(SystemId::NeoGeo, "INVALID").is_err());
        assert!(CheatEngine::decode_for_system(SystemId::NeoGeo, "REBT-A6XJ").is_err());
    }

    #[test]
    fn cps_cheat_decoder_and_engine_round_trip() {
        assert_eq!(CpsCheatDecoder.format_name(), "CPS Raw RAM");

        // 1. 68000 Work RAM (`$FF0000..=$FFFFFF` & normalized `$0000..=$FFFF`), 8/16/32-bit
        //    across `ADDR:VAL`, `ADDR=VAL`, `ADDR-VAL`, `ADDR:VAL:CMP`, `ADDR:SIZE:VAL[=CMP]`,
        //    `REGION:ADDR:SIZE:VAL[=CMP]`, and 8-hex `AAAAAAVV`.
        assert_eq!(
            CpsCheatDecoder.decode("FF0100:99").unwrap(),
            CheatKind::RamWrite {
                region_id: CPS_CHEAT_REGION_M68K_WRAM,
                addr: 0x0100,
                value: 0x99,
                width: CheatWidth::U8,
                compare: None,
            }
        );
        assert_eq!(
            CpsCheatDecoder.decode("$FFFFFF=$7F").unwrap(),
            CheatKind::RamWrite {
                region_id: CPS_CHEAT_REGION_M68K_WRAM,
                addr: 0xFFFF,
                value: 0x7F,
                width: CheatWidth::U8,
                compare: None,
            }
        );
        assert_eq!(
            CpsCheatDecoder.decode("0xFF0200=0x03E7").unwrap(),
            CheatKind::RamWrite {
                region_id: CPS_CHEAT_REGION_M68K_WRAM,
                addr: 0x0200,
                value: 0x03E7,
                width: CheatWidth::U16,
                compare: None,
            }
        );
        assert_eq!(
            CpsCheatDecoder.decode("FF0300=CAFEBABE").unwrap(),
            CheatKind::RamWrite {
                region_id: CPS_CHEAT_REGION_M68K_WRAM,
                addr: 0x0300,
                value: 0xCAFE_BABE,
                width: CheatWidth::U32,
                compare: None,
            }
        );
        assert_eq!(
            CpsCheatDecoder.decode("0100:0063").unwrap(),
            CheatKind::RamWrite {
                region_id: CPS_CHEAT_REGION_M68K_WRAM,
                addr: 0x0100,
                value: 0x0063,
                width: CheatWidth::U16,
                compare: None,
            }
        );
        assert_eq!(
            CpsCheatDecoder.decode("FF0100:DEADBEEF").unwrap(),
            CheatKind::RamWrite {
                region_id: CPS_CHEAT_REGION_M68K_WRAM,
                addr: 0x0100,
                value: 0xDEAD_BEEF,
                width: CheatWidth::U32,
                compare: None,
            }
        );
        assert_eq!(
            CpsCheatDecoder.decode("FF0120-5A").unwrap(),
            CheatKind::RamWrite {
                region_id: CPS_CHEAT_REGION_M68K_WRAM,
                addr: 0x0120,
                value: 0x5A,
                width: CheatWidth::U8,
                compare: None,
            }
        );
        assert_eq!(
            CpsCheatDecoder.decode("FF012299").unwrap(),
            CheatKind::RamWrite {
                region_id: CPS_CHEAT_REGION_M68K_WRAM,
                addr: 0x0122,
                value: 0x99,
                width: CheatWidth::U8,
                compare: None,
            }
        );

        // 2. Compare forms: `ADDR:VAL:CMP` (8/16/32-bit), `ADDR:VAL=CMP`, and `ADDR:SIZE:VAL[=CMP]`.
        assert_eq!(
            CpsCheatDecoder.decode("FF0100:99:01").unwrap(),
            CheatKind::RamWrite {
                region_id: CPS_CHEAT_REGION_M68K_WRAM,
                addr: 0x0100,
                value: 0x99,
                width: CheatWidth::U8,
                compare: Some(0x01),
            }
        );
        assert_eq!(
            CpsCheatDecoder.decode("FF0100:03E7:0001").unwrap(),
            CheatKind::RamWrite {
                region_id: CPS_CHEAT_REGION_M68K_WRAM,
                addr: 0x0100,
                value: 0x03E7,
                width: CheatWidth::U16,
                compare: Some(0x0001),
            }
        );
        assert_eq!(
            CpsCheatDecoder.decode("FF0100:DEADBEEF:12345678").unwrap(),
            CheatKind::RamWrite {
                region_id: CPS_CHEAT_REGION_M68K_WRAM,
                addr: 0x0100,
                value: 0xDEAD_BEEF,
                width: CheatWidth::U32,
                compare: Some(0x1234_5678),
            }
        );
        assert_eq!(
            CpsCheatDecoder.decode("FF0100:2:03E7=0005").unwrap(),
            CheatKind::RamWrite {
                region_id: CPS_CHEAT_REGION_M68K_WRAM,
                addr: 0x0100,
                value: 0x03E7,
                width: CheatWidth::U16,
                compare: Some(0x0005),
            }
        );
        assert_eq!(
            CpsCheatDecoder
                .decode("0:FF0400:32:01020304=00000000")
                .unwrap(),
            CheatKind::RamWrite {
                region_id: CPS_CHEAT_REGION_M68K_WRAM,
                addr: 0x0400,
                value: 0x0102_0304,
                width: CheatWidth::U32,
                compare: Some(0),
            }
        );

        // 3. Z80 Sound RAM (`region_id = 1`: CPS-1 `$D000..=$D7FF`, QSound/CPS-2 `$C000..=$CFFF`
        //    & `$F000..=$FFFF`, direct `$0000..=$0FFF`) & ROM patch.
        assert_eq!(
            CpsCheatDecoder.decode("1:D010:8:55").unwrap(),
            CheatKind::RamWrite {
                region_id: CPS_CHEAT_REGION_Z80_RAM,
                addr: 0x0010,
                value: 0x55,
                width: CheatWidth::U8,
                compare: None,
            }
        );
        assert_eq!(
            CpsCheatDecoder.decode("1:C040:16:1234").unwrap(),
            CheatKind::RamWrite {
                region_id: CPS_CHEAT_REGION_Z80_RAM,
                addr: 0x0040,
                value: 0x1234,
                width: CheatWidth::U16,
                compare: None,
            }
        );
        assert_eq!(
            CpsCheatDecoder.decode("1:F120:8:AB=CD").unwrap(),
            CheatKind::RamWrite {
                region_id: CPS_CHEAT_REGION_Z80_RAM,
                addr: 0x0120,
                value: 0xAB,
                width: CheatWidth::U8,
                compare: Some(0xCD),
            }
        );
        assert_eq!(
            CpsCheatDecoder.decode("1:0FFF:8:EE").unwrap(),
            CheatKind::RamWrite {
                region_id: CPS_CHEAT_REGION_Z80_RAM,
                addr: 0x0FFF,
                value: 0xEE,
                width: CheatWidth::U8,
                compare: None,
            }
        );
        assert_eq!(
            CpsCheatDecoder.decode("Z80:D020:77:00").unwrap(),
            CheatKind::RamWrite {
                region_id: CPS_CHEAT_REGION_Z80_RAM,
                addr: 0x0020,
                value: 0x77,
                width: CheatWidth::U8,
                compare: Some(0x00),
            }
        );
        assert_eq!(
            CpsCheatDecoder.decode("ROM:000400:4E=71").unwrap(),
            CheatKind::RomCompareReplace {
                addr: 0x000400,
                value: 0x4E,
                compare: Some(0x71),
            }
        );

        // 4. CheatEngine routing, deterministic hashing, and per-frame 68k BE + Z80 application.
        let mut engine = CheatEngine::new();
        engine
            .parse_and_add(SystemId::Cps, "P1Health8", "FF0020:90")
            .unwrap();
        engine
            .parse_and_add(SystemId::Cps, "P1Energy16", "FF0022=0080")
            .unwrap();
        engine
            .parse_and_add(SystemId::Cps, "Score32Cmp", "FF0024:87654321:00000002")
            .unwrap();
        engine
            .parse_and_add(SystemId::Cps, "Z80Bgm", "1:D004:8:2A=00")
            .unwrap();
        engine
            .parse_and_add(SystemId::Cps, "RomPatch", "ROM:000800:60")
            .unwrap();
        assert_eq!(engine.table().active_ram_cheats().count(), 4);
        assert_eq!(engine.table().active_rom_cheats().count(), 1);
        let hash1 = engine.active_table_hash();
        assert_ne!(hash1, [0u8; 32]);

        let mut engine2 = CheatEngine::new();
        engine2.replace_table(engine.table().clone());
        assert_eq!(engine2.active_table_hash(), hash1);

        struct MockCpsRam {
            m68k_wram: Vec<u8>,
            z80_ram: Vec<u8>,
        }
        let mut mem = MockCpsRam {
            m68k_wram: vec![0u8; 0x100],
            z80_ram: vec![0u8; 0x100],
        };
        mem.m68k_wram[0x24..0x28].copy_from_slice(&0x0000_0002u32.to_be_bytes());
        let applied = engine2.apply_frame_ram_cheats(
            &mut mem,
            |m, reg, addr, width| match reg {
                CPS_CHEAT_REGION_M68K_WRAM => read_slice_be(&m.m68k_wram, addr, width),
                CPS_CHEAT_REGION_Z80_RAM => m.z80_ram.get(addr as usize).copied().map(u32::from),
                _ => None,
            },
            |m, reg, addr, val, width| match reg {
                CPS_CHEAT_REGION_M68K_WRAM => {
                    let _ = write_slice_be(&mut m.m68k_wram, addr, val, width);
                }
                CPS_CHEAT_REGION_Z80_RAM => {
                    if let Some(slot) = m.z80_ram.get_mut(addr as usize) {
                        *slot = val as u8;
                    }
                }
                _ => {}
            },
        );
        assert_eq!(applied, 4);
        assert_eq!(mem.m68k_wram[0x20], 0x90);
        assert_eq!(&mem.m68k_wram[0x22..0x24], &[0x00, 0x80]);
        assert_eq!(&mem.m68k_wram[0x24..0x28], &[0x87, 0x65, 0x43, 0x21]);
        assert_eq!(mem.z80_ram[0x04], 0x2A);

        // 5. Validation & error cases: empty, out-of-range 68k WRAM (including Neo Geo $100000),
        //    out-of-range Z80 RAM, invalid region, width overflow, bad syntax.
        assert_eq!(
            CheatEngine::decode_for_system(SystemId::Cps, ""),
            Err(CheatDecodeError::EmptyCode)
        );
        assert!(CheatEngine::decode_for_system(SystemId::Cps, "100100:FF").is_err());
        assert!(CheatEngine::decode_for_system(SystemId::Cps, "FEFFFF:FF").is_err());
        assert!(CheatEngine::decode_for_system(SystemId::Cps, "010000:FF").is_err());
        assert!(CheatEngine::decode_for_system(SystemId::Cps, "10010099").is_err());
        assert!(CheatEngine::decode_for_system(SystemId::Cps, "1:1000:8:FF").is_err());
        assert!(CheatEngine::decode_for_system(SystemId::Cps, "1:D800:8:FF").is_err());
        assert!(CheatEngine::decode_for_system(SystemId::Cps, "2:0010:8:FF").is_err());
        assert!(CheatEngine::decode_for_system(SystemId::Cps, "FF0100:8:100").is_err());
        assert!(CheatEngine::decode_for_system(SystemId::Cps, "FF0100:16:10000").is_err());
        assert!(CheatEngine::decode_for_system(SystemId::Cps, "FF0100=1=2").is_err());
        assert!(CheatEngine::decode_for_system(SystemId::Cps, "INVALID").is_err());
        assert!(CheatEngine::decode_for_system(SystemId::Cps, "REBT-A6XJ").is_err());
    }

    fn read_slice_le(buf: &[u8], addr: u32, width: CheatWidth) -> Option<u32> {
        let a = addr as usize;
        match width {
            CheatWidth::U8 => buf.get(a).copied().map(u32::from),
            CheatWidth::U16 => buf
                .get(a..a + 2)
                .map(|s| u32::from(u16::from_le_bytes([s[0], s[1]]))),
            CheatWidth::U32 => buf
                .get(a..a + 4)
                .map(|s| u32::from_le_bytes([s[0], s[1], s[2], s[3]])),
        }
    }

    fn write_slice_le(buf: &mut [u8], addr: u32, val: u32, width: CheatWidth) {
        let a = addr as usize;
        match width {
            CheatWidth::U8 => {
                if let Some(slot) = buf.get_mut(a) {
                    *slot = val as u8;
                }
            }
            CheatWidth::U16 => {
                if let Some(dst) = buf.get_mut(a..a + 2) {
                    dst.copy_from_slice(&(val as u16).to_le_bytes());
                }
            }
            CheatWidth::U32 => {
                if let Some(dst) = buf.get_mut(a..a + 4) {
                    dst.copy_from_slice(&val.to_le_bytes());
                }
            }
        }
    }

    #[test]
    fn ws_cheat_decoder_and_engine_round_trip() {
        assert_eq!(WsCheatDecoder.format_name(), "WonderSwan Raw RAM");

        // 1. Internal RAM (`$0000..=$FFFF`) & Cart SRAM (`$10000..=$1FFFF`), 8/16/32-bit
        //    across `ADDR:VAL`, `ADDR=VAL`, `ADDR-VAL`, `ADDR:VAL:CMP`, `ADDR:SIZE:VAL[=CMP]`,
        //    `SRAM:ADDR:...`, `REGION:ADDR:SIZE:VAL[=CMP]`, 8-hex `AAAAAAVV`, and `ROM:...`.
        assert_eq!(
            WsCheatDecoder.decode("0123:99").unwrap(),
            CheatKind::RamWrite {
                region_id: WS_CHEAT_REGION_RAM,
                addr: 0x0123,
                value: 0x99,
                width: CheatWidth::U8,
                compare: None,
            }
        );
        assert_eq!(
            WsCheatDecoder.decode("$FFFF=$7F").unwrap(),
            CheatKind::RamWrite {
                region_id: WS_CHEAT_REGION_RAM,
                addr: 0xFFFF,
                value: 0x7F,
                width: CheatWidth::U8,
                compare: None,
            }
        );
        assert_eq!(
            WsCheatDecoder.decode("0x0200=0x03E7").unwrap(),
            CheatKind::RamWrite {
                region_id: WS_CHEAT_REGION_RAM,
                addr: 0x0200,
                value: 0x03E7,
                width: CheatWidth::U16,
                compare: None,
            }
        );
        assert_eq!(
            WsCheatDecoder.decode("0300=12345678").unwrap(),
            CheatKind::RamWrite {
                region_id: WS_CHEAT_REGION_RAM,
                addr: 0x0300,
                value: 0x1234_5678,
                width: CheatWidth::U32,
                compare: None,
            }
        );
        assert_eq!(
            WsCheatDecoder.decode("0120-5A").unwrap(),
            CheatKind::RamWrite {
                region_id: WS_CHEAT_REGION_RAM,
                addr: 0x0120,
                value: 0x5A,
                width: CheatWidth::U8,
                compare: None,
            }
        );
        assert_eq!(
            WsCheatDecoder.decode("00012299").unwrap(),
            CheatKind::RamWrite {
                region_id: WS_CHEAT_REGION_RAM,
                addr: 0x0122,
                value: 0x99,
                width: CheatWidth::U8,
                compare: None,
            }
        );
        assert_eq!(
            WsCheatDecoder.decode("0100407F").unwrap(),
            CheatKind::RamWrite {
                region_id: WS_CHEAT_REGION_SRAM,
                addr: 0x0040,
                value: 0x7F,
                width: CheatWidth::U8,
                compare: None,
            }
        );

        // 2. Compare forms & explicit width / region forms.
        assert_eq!(
            WsCheatDecoder.decode("0100:08:01").unwrap(),
            CheatKind::RamWrite {
                region_id: WS_CHEAT_REGION_RAM,
                addr: 0x0100,
                value: 0x08,
                width: CheatWidth::U8,
                compare: Some(0x01),
            }
        );
        assert_eq!(
            WsCheatDecoder.decode("0100:03E7:0001").unwrap(),
            CheatKind::RamWrite {
                region_id: WS_CHEAT_REGION_RAM,
                addr: 0x0100,
                value: 0x03E7,
                width: CheatWidth::U16,
                compare: Some(0x0001),
            }
        );
        assert_eq!(
            WsCheatDecoder.decode("0100:2:03E7=0005").unwrap(),
            CheatKind::RamWrite {
                region_id: WS_CHEAT_REGION_RAM,
                addr: 0x0100,
                value: 0x03E7,
                width: CheatWidth::U16,
                compare: Some(0x0005),
            }
        );
        assert_eq!(
            WsCheatDecoder
                .decode("0:0400:32:DEADBEEF=CAFEBABE")
                .unwrap(),
            CheatKind::RamWrite {
                region_id: WS_CHEAT_REGION_RAM,
                addr: 0x0400,
                value: 0xDEAD_BEEF,
                width: CheatWidth::U32,
                compare: Some(0xCAFE_BABE),
            }
        );

        // 3. Cart SRAM (`region_id = 1`: `$10000..=$1FFFF`, `SRAM:...`, `1:...`) & ROM patch.
        assert_eq!(
            WsCheatDecoder.decode("10040:7F").unwrap(),
            CheatKind::RamWrite {
                region_id: WS_CHEAT_REGION_SRAM,
                addr: 0x0040,
                value: 0x7F,
                width: CheatWidth::U8,
                compare: None,
            }
        );
        assert_eq!(
            WsCheatDecoder.decode("SRAM:0040:7F").unwrap(),
            CheatKind::RamWrite {
                region_id: WS_CHEAT_REGION_SRAM,
                addr: 0x0040,
                value: 0x7F,
                width: CheatWidth::U8,
                compare: None,
            }
        );
        assert_eq!(
            WsCheatDecoder.decode("SRAM:10042=03E7").unwrap(),
            CheatKind::RamWrite {
                region_id: WS_CHEAT_REGION_SRAM,
                addr: 0x0042,
                value: 0x03E7,
                width: CheatWidth::U16,
                compare: None,
            }
        );
        assert_eq!(
            WsCheatDecoder.decode("1:10044:8:AB=CD").unwrap(),
            CheatKind::RamWrite {
                region_id: WS_CHEAT_REGION_SRAM,
                addr: 0x0044,
                value: 0xAB,
                width: CheatWidth::U8,
                compare: Some(0xCD),
            }
        );
        assert_eq!(
            WsCheatDecoder.decode("ROM:000100:90=EB").unwrap(),
            CheatKind::RomCompareReplace {
                addr: 0x000100,
                value: 0x90,
                compare: Some(0xEB),
            }
        );
        assert_eq!(
            WsCheatDecoder.decode("ROM:000104:8:90").unwrap(),
            CheatKind::RomCompareReplace {
                addr: 0x000104,
                value: 0x90,
                compare: None,
            }
        );

        // 4. CheatEngine routing, deterministic hashing, and per-frame LE application.
        let mut engine = CheatEngine::new();
        engine
            .parse_and_add(SystemId::Ws, "Hp8", "0010:99")
            .unwrap();
        engine
            .parse_and_add(SystemId::Ws, "Gold16", "0012=03E7")
            .unwrap();
        engine
            .parse_and_add(SystemId::Ws, "Score32Cmp", "0014:12345678:00000001")
            .unwrap();
        engine
            .parse_and_add(SystemId::Ws, "SramFlag", "SRAM:0008:55=00")
            .unwrap();
        engine
            .parse_and_add(SystemId::Ws, "RomNop", "ROM:000200:90")
            .unwrap();
        assert_eq!(engine.table().active_ram_cheats().count(), 4);
        assert_eq!(engine.table().active_rom_cheats().count(), 1);
        let hash1 = engine.active_table_hash();
        assert_ne!(hash1, [0u8; 32]);

        let mut engine2 = CheatEngine::new();
        engine2.replace_table(engine.table().clone());
        assert_eq!(engine2.active_table_hash(), hash1);

        struct MockWsRam {
            iram: Vec<u8>,
            sram: Vec<u8>,
        }
        let mut mem = MockWsRam {
            iram: vec![0u8; 0x100],
            sram: vec![0u8; 0x100],
        };
        mem.iram[0x14..0x18].copy_from_slice(&0x0000_0001u32.to_le_bytes());
        let applied = engine2.apply_frame_ram_cheats(
            &mut mem,
            |m, reg, addr, width| match reg {
                WS_CHEAT_REGION_RAM => read_slice_le(&m.iram, addr, width),
                WS_CHEAT_REGION_SRAM => read_slice_le(&m.sram, addr, width),
                _ => None,
            },
            |m, reg, addr, val, width| match reg {
                WS_CHEAT_REGION_RAM => write_slice_le(&mut m.iram, addr, val, width),
                WS_CHEAT_REGION_SRAM => write_slice_le(&mut m.sram, addr, val, width),
                _ => {}
            },
        );
        assert_eq!(applied, 4);
        assert_eq!(mem.iram[0x10], 0x99);
        assert_eq!(&mem.iram[0x12..0x14], &0x03E7u16.to_le_bytes());
        assert_eq!(&mem.iram[0x14..0x18], &0x1234_5678u32.to_le_bytes());
        assert_eq!(mem.sram[0x08], 0x55);

        // 5. Validation & error cases (exact Web parity).
        assert_eq!(
            CheatEngine::decode_for_system(SystemId::Ws, "   "),
            Err(CheatDecodeError::EmptyCode)
        );
        assert!(CheatEngine::decode_for_system(SystemId::Ws, "20000:11").is_err());
        assert!(CheatEngine::decode_for_system(SystemId::Ws, "02000011").is_err());
        assert!(CheatEngine::decode_for_system(SystemId::Ws, "0:10040:8:FF").is_err());
        assert!(CheatEngine::decode_for_system(SystemId::Ws, "SRAM:20000:FF").is_err());
        assert!(CheatEngine::decode_for_system(SystemId::Ws, "1:20000:8:FF").is_err());
        assert!(CheatEngine::decode_for_system(SystemId::Ws, "2:0010:8:FF").is_err());
        assert!(CheatEngine::decode_for_system(SystemId::Ws, "0100:8:100").is_err());
        assert!(CheatEngine::decode_for_system(SystemId::Ws, "0100:16:10000").is_err());
        assert!(CheatEngine::decode_for_system(SystemId::Ws, "ROM:000100:16:90").is_err());
        assert!(CheatEngine::decode_for_system(SystemId::Ws, "0100=1=2").is_err());
        assert!(CheatEngine::decode_for_system(SystemId::Ws, "INVALID").is_err());
    }

    #[test]
    fn ngp_cheat_decoder_and_engine_round_trip() {
        assert_eq!(NgpCheatDecoder.format_name(), "NGP Raw RAM");

        // 1. TLCS-900H 12 KiB Main RAM (`$004000..=$006FFF` or `$0000..=$2FFF` -> `$0000..=$2FFF`)
        //    and Z80 4 KiB Shared RAM (`$007000..=$007FFF` or `Z80:$0000..=$0FFF` -> `$0000..=$0FFF`).
        assert_eq!(
            NgpCheatDecoder.decode("004100:05").unwrap(),
            CheatKind::RamWrite {
                region_id: NGP_CHEAT_REGION_MAIN_RAM,
                addr: 0x0100,
                value: 0x05,
                width: CheatWidth::U8,
                compare: None,
            }
        );
        assert_eq!(
            NgpCheatDecoder.decode("$006FFF=$7F").unwrap(),
            CheatKind::RamWrite {
                region_id: NGP_CHEAT_REGION_MAIN_RAM,
                addr: 0x2FFF,
                value: 0x7F,
                width: CheatWidth::U8,
                compare: None,
            }
        );
        assert_eq!(
            NgpCheatDecoder.decode("0100:05").unwrap(),
            CheatKind::RamWrite {
                region_id: NGP_CHEAT_REGION_MAIN_RAM,
                addr: 0x0100,
                value: 0x05,
                width: CheatWidth::U8,
                compare: None,
            }
        );
        assert_eq!(
            NgpCheatDecoder.decode("0x004200=0x03E7").unwrap(),
            CheatKind::RamWrite {
                region_id: NGP_CHEAT_REGION_MAIN_RAM,
                addr: 0x0200,
                value: 0x03E7,
                width: CheatWidth::U16,
                compare: None,
            }
        );
        assert_eq!(
            NgpCheatDecoder.decode("004300=CAFEBABE").unwrap(),
            CheatKind::RamWrite {
                region_id: NGP_CHEAT_REGION_MAIN_RAM,
                addr: 0x0300,
                value: 0xCAFE_BABE,
                width: CheatWidth::U32,
                compare: None,
            }
        );
        assert_eq!(
            NgpCheatDecoder.decode("004120-5A").unwrap(),
            CheatKind::RamWrite {
                region_id: NGP_CHEAT_REGION_MAIN_RAM,
                addr: 0x0120,
                value: 0x5A,
                width: CheatWidth::U8,
                compare: None,
            }
        );
        assert_eq!(
            NgpCheatDecoder.decode("00412299").unwrap(),
            CheatKind::RamWrite {
                region_id: NGP_CHEAT_REGION_MAIN_RAM,
                addr: 0x0122,
                value: 0x99,
                width: CheatWidth::U8,
                compare: None,
            }
        );
        assert_eq!(
            NgpCheatDecoder.decode("007010AB").unwrap(),
            CheatKind::RamWrite {
                region_id: NGP_CHEAT_REGION_Z80_RAM,
                addr: 0x0010,
                value: 0xAB,
                width: CheatWidth::U8,
                compare: None,
            }
        );

        // 2. Compare & explicit width forms.
        assert_eq!(
            NgpCheatDecoder.decode("004100:99:01").unwrap(),
            CheatKind::RamWrite {
                region_id: NGP_CHEAT_REGION_MAIN_RAM,
                addr: 0x0100,
                value: 0x99,
                width: CheatWidth::U8,
                compare: Some(0x01),
            }
        );
        assert_eq!(
            NgpCheatDecoder.decode("004100:2:03E7=0005").unwrap(),
            CheatKind::RamWrite {
                region_id: NGP_CHEAT_REGION_MAIN_RAM,
                addr: 0x0100,
                value: 0x03E7,
                width: CheatWidth::U16,
                compare: Some(0x0005),
            }
        );
        assert_eq!(
            NgpCheatDecoder
                .decode("0:004400:32:01020304=00000000")
                .unwrap(),
            CheatKind::RamWrite {
                region_id: NGP_CHEAT_REGION_MAIN_RAM,
                addr: 0x0400,
                value: 0x0102_0304,
                width: CheatWidth::U32,
                compare: Some(0),
            }
        );

        // 3. Z80 Shared Sound RAM (`region_id = 1`) & ROM patch.
        assert_eq!(
            NgpCheatDecoder.decode("007010:AB").unwrap(),
            CheatKind::RamWrite {
                region_id: NGP_CHEAT_REGION_Z80_RAM,
                addr: 0x0010,
                value: 0xAB,
                width: CheatWidth::U8,
                compare: None,
            }
        );
        assert_eq!(
            NgpCheatDecoder.decode("Z80:0010:AB").unwrap(),
            CheatKind::RamWrite {
                region_id: NGP_CHEAT_REGION_Z80_RAM,
                addr: 0x0010,
                value: 0xAB,
                width: CheatWidth::U8,
                compare: None,
            }
        );
        assert_eq!(
            NgpCheatDecoder.decode("Z80:007020=42").unwrap(),
            CheatKind::RamWrite {
                region_id: NGP_CHEAT_REGION_Z80_RAM,
                addr: 0x0020,
                value: 0x42,
                width: CheatWidth::U8,
                compare: None,
            }
        );
        assert_eq!(
            NgpCheatDecoder.decode("1:007FFF:8:EE=11").unwrap(),
            CheatKind::RamWrite {
                region_id: NGP_CHEAT_REGION_Z80_RAM,
                addr: 0x0FFF,
                value: 0xEE,
                width: CheatWidth::U8,
                compare: Some(0x11),
            }
        );
        assert_eq!(
            NgpCheatDecoder.decode("ROM:000100:00=FF").unwrap(),
            CheatKind::RomCompareReplace {
                addr: 0x000100,
                value: 0x00,
                compare: Some(0xFF),
            }
        );

        // 4. CheatEngine routing, deterministic hashing, and per-frame LE application.
        let mut engine = CheatEngine::new();
        engine
            .parse_and_add(SystemId::Ngp, "P1Life8", "004010:64")
            .unwrap();
        engine
            .parse_and_add(SystemId::Ngp, "Timer16", "004012=0099")
            .unwrap();
        engine
            .parse_and_add(SystemId::Ngp, "Score32Cmp", "004014:87654321:00000002")
            .unwrap();
        engine
            .parse_and_add(SystemId::Ngp, "Z80Track", "Z80:0004:2A=00")
            .unwrap();
        engine
            .parse_and_add(SystemId::Ngp, "RomNop", "ROM:000300:00")
            .unwrap();
        assert_eq!(engine.table().active_ram_cheats().count(), 4);
        assert_eq!(engine.table().active_rom_cheats().count(), 1);
        let hash1 = engine.active_table_hash();
        assert_ne!(hash1, [0u8; 32]);

        struct MockNgpRam {
            main_ram: Vec<u8>,
            z80_ram: Vec<u8>,
        }
        let mut mem = MockNgpRam {
            main_ram: vec![0u8; 0x100],
            z80_ram: vec![0u8; 0x100],
        };
        mem.main_ram[0x14..0x18].copy_from_slice(&0x0000_0002u32.to_le_bytes());
        let applied = engine.apply_frame_ram_cheats(
            &mut mem,
            |m, reg, addr, width| match reg {
                NGP_CHEAT_REGION_MAIN_RAM => read_slice_le(&m.main_ram, addr, width),
                NGP_CHEAT_REGION_Z80_RAM => read_slice_le(&m.z80_ram, addr, width),
                _ => None,
            },
            |m, reg, addr, val, width| match reg {
                NGP_CHEAT_REGION_MAIN_RAM => write_slice_le(&mut m.main_ram, addr, val, width),
                NGP_CHEAT_REGION_Z80_RAM => write_slice_le(&mut m.z80_ram, addr, val, width),
                _ => {}
            },
        );
        assert_eq!(applied, 4);
        assert_eq!(mem.main_ram[0x10], 0x64);
        assert_eq!(&mem.main_ram[0x12..0x14], &0x0099u16.to_le_bytes());
        assert_eq!(&mem.main_ram[0x14..0x18], &0x8765_4321u32.to_le_bytes());
        assert_eq!(mem.z80_ram[0x04], 0x2A);

        // 5. Validation & error cases (gap 0x3000..=0x3FFF, >= 0x8000, region 0 vs 1 mismatch).
        assert_eq!(
            CheatEngine::decode_for_system(SystemId::Ngp, ""),
            Err(CheatDecodeError::EmptyCode)
        );
        assert!(CheatEngine::decode_for_system(SystemId::Ngp, "3000:FF").is_err());
        assert!(CheatEngine::decode_for_system(SystemId::Ngp, "3FFF:FF").is_err());
        assert!(CheatEngine::decode_for_system(SystemId::Ngp, "008000:FF").is_err());
        assert!(CheatEngine::decode_for_system(SystemId::Ngp, "00800099").is_err());
        assert!(CheatEngine::decode_for_system(SystemId::Ngp, "0:007010:8:FF").is_err());
        assert!(CheatEngine::decode_for_system(SystemId::Ngp, "Z80:1000:FF").is_err());
        assert!(CheatEngine::decode_for_system(SystemId::Ngp, "1:006FFF:8:FF").is_err());
        assert!(CheatEngine::decode_for_system(SystemId::Ngp, "2:0010:8:FF").is_err());
        assert!(CheatEngine::decode_for_system(SystemId::Ngp, "004100:8:100").is_err());
        assert!(CheatEngine::decode_for_system(SystemId::Ngp, "004100=1=2").is_err());
        assert!(CheatEngine::decode_for_system(SystemId::Ngp, "INVALID").is_err());
    }

    #[test]
    fn vb_cheat_decoder_and_engine_round_trip() {
        assert_eq!(VbCheatDecoder.format_name(), "Virtual Boy Raw RAM");

        // 1. V810 64 KiB WRAM (`$05000000..=$0500FFFF` or `$0000..=$FFFF` -> `$0000..=$FFFF`)
        //    and Cart SRAM (`$06000000..=$0600FFFF` or `SRAM:$0000..=$FFFF` -> `$0000..=$FFFF`).
        assert_eq!(
            VbCheatDecoder.decode("05001234:42").unwrap(),
            CheatKind::RamWrite {
                region_id: VB_CHEAT_REGION_WRAM,
                addr: 0x1234,
                value: 0x42,
                width: CheatWidth::U8,
                compare: None,
            }
        );
        assert_eq!(
            VbCheatDecoder.decode("1234:42").unwrap(),
            CheatKind::RamWrite {
                region_id: VB_CHEAT_REGION_WRAM,
                addr: 0x1234,
                value: 0x42,
                width: CheatWidth::U8,
                compare: None,
            }
        );
        assert_eq!(
            VbCheatDecoder.decode("$0500FFFF=$7F").unwrap(),
            CheatKind::RamWrite {
                region_id: VB_CHEAT_REGION_WRAM,
                addr: 0xFFFF,
                value: 0x7F,
                width: CheatWidth::U8,
                compare: None,
            }
        );
        assert_eq!(
            VbCheatDecoder.decode("0x05000200=0x03E7").unwrap(),
            CheatKind::RamWrite {
                region_id: VB_CHEAT_REGION_WRAM,
                addr: 0x0200,
                value: 0x03E7,
                width: CheatWidth::U16,
                compare: None,
            }
        );
        assert_eq!(
            VbCheatDecoder.decode("05000300=DEADBEEF").unwrap(),
            CheatKind::RamWrite {
                region_id: VB_CHEAT_REGION_WRAM,
                addr: 0x0300,
                value: 0xDEAD_BEEF,
                width: CheatWidth::U32,
                compare: None,
            }
        );
        assert_eq!(
            VbCheatDecoder.decode("05000120-5A").unwrap(),
            CheatKind::RamWrite {
                region_id: VB_CHEAT_REGION_WRAM,
                addr: 0x0120,
                value: 0x5A,
                width: CheatWidth::U8,
                compare: None,
            }
        );
        assert_eq!(
            VbCheatDecoder.decode("00123499").unwrap(),
            CheatKind::RamWrite {
                region_id: VB_CHEAT_REGION_WRAM,
                addr: 0x1234,
                value: 0x99,
                width: CheatWidth::U8,
                compare: None,
            }
        );

        // 2. Compare & explicit width forms.
        assert_eq!(
            VbCheatDecoder.decode("05000100:99:01").unwrap(),
            CheatKind::RamWrite {
                region_id: VB_CHEAT_REGION_WRAM,
                addr: 0x0100,
                value: 0x99,
                width: CheatWidth::U8,
                compare: Some(0x01),
            }
        );
        assert_eq!(
            VbCheatDecoder
                .decode("05000100:4:000003E7=00000001")
                .unwrap(),
            CheatKind::RamWrite {
                region_id: VB_CHEAT_REGION_WRAM,
                addr: 0x0100,
                value: 0x03E7,
                width: CheatWidth::U32,
                compare: Some(1),
            }
        );
        assert_eq!(
            VbCheatDecoder.decode("0:05000400:16:1234=5678").unwrap(),
            CheatKind::RamWrite {
                region_id: VB_CHEAT_REGION_WRAM,
                addr: 0x0400,
                value: 0x1234,
                width: CheatWidth::U16,
                compare: Some(0x5678),
            }
        );

        // 3. Cart SRAM (`region_id = 1`: `$06000000..=$0600FFFF`, `SRAM:...`, `1:...`) & ROM patch.
        assert_eq!(
            VbCheatDecoder.decode("06000010:FE").unwrap(),
            CheatKind::RamWrite {
                region_id: VB_CHEAT_REGION_SRAM,
                addr: 0x0010,
                value: 0xFE,
                width: CheatWidth::U8,
                compare: None,
            }
        );
        assert_eq!(
            VbCheatDecoder.decode("SRAM:0010:FE").unwrap(),
            CheatKind::RamWrite {
                region_id: VB_CHEAT_REGION_SRAM,
                addr: 0x0010,
                value: 0xFE,
                width: CheatWidth::U8,
                compare: None,
            }
        );
        assert_eq!(
            VbCheatDecoder.decode("SRAM:06000020=1234").unwrap(),
            CheatKind::RamWrite {
                region_id: VB_CHEAT_REGION_SRAM,
                addr: 0x0020,
                value: 0x1234,
                width: CheatWidth::U16,
                compare: None,
            }
        );
        assert_eq!(
            VbCheatDecoder.decode("1:0600FFFF:8:AA=BB").unwrap(),
            CheatKind::RamWrite {
                region_id: VB_CHEAT_REGION_SRAM,
                addr: 0xFFFF,
                value: 0xAA,
                width: CheatWidth::U8,
                compare: Some(0xBB),
            }
        );
        assert_eq!(
            VbCheatDecoder.decode("ROM:07000100:00=A5").unwrap(),
            CheatKind::RomCompareReplace {
                addr: 0x0700_0100,
                value: 0x00,
                compare: Some(0xA5),
            }
        );

        // 4. CheatEngine routing, deterministic hashing, and per-frame LE application.
        let mut engine = CheatEngine::new();
        engine
            .parse_and_add(SystemId::Vb, "Lives8", "05000010:09")
            .unwrap();
        engine
            .parse_and_add(SystemId::Vb, "Shield16", "05000012=00FF")
            .unwrap();
        engine
            .parse_and_add(SystemId::Vb, "Score32Cmp", "05000014:11223344:00000003")
            .unwrap();
        engine
            .parse_and_add(SystemId::Vb, "SaveSlot", "SRAM:0004:77=00")
            .unwrap();
        engine
            .parse_and_add(SystemId::Vb, "RomPatch", "ROM:000040:00")
            .unwrap();
        assert_eq!(engine.table().active_ram_cheats().count(), 4);
        assert_eq!(engine.table().active_rom_cheats().count(), 1);
        let hash1 = engine.active_table_hash();
        assert_ne!(hash1, [0u8; 32]);

        struct MockVbRam {
            wram: Vec<u8>,
            sram: Vec<u8>,
        }
        let mut mem = MockVbRam {
            wram: vec![0u8; 0x100],
            sram: vec![0u8; 0x100],
        };
        mem.wram[0x14..0x18].copy_from_slice(&0x0000_0003u32.to_le_bytes());
        let applied = engine.apply_frame_ram_cheats(
            &mut mem,
            |m, reg, addr, width| match reg {
                VB_CHEAT_REGION_WRAM => read_slice_le(&m.wram, addr, width),
                VB_CHEAT_REGION_SRAM => read_slice_le(&m.sram, addr, width),
                _ => None,
            },
            |m, reg, addr, val, width| match reg {
                VB_CHEAT_REGION_WRAM => write_slice_le(&mut m.wram, addr, val, width),
                VB_CHEAT_REGION_SRAM => write_slice_le(&mut m.sram, addr, val, width),
                _ => {}
            },
        );
        assert_eq!(applied, 4);
        assert_eq!(mem.wram[0x10], 0x09);
        assert_eq!(&mem.wram[0x12..0x14], &0x00FFu16.to_le_bytes());
        assert_eq!(&mem.wram[0x14..0x18], &0x1122_3344u32.to_le_bytes());
        assert_eq!(mem.sram[0x04], 0x77);

        // 5. Validation & error cases.
        assert_eq!(
            CheatEngine::decode_for_system(SystemId::Vb, " "),
            Err(CheatDecodeError::EmptyCode)
        );
        assert!(CheatEngine::decode_for_system(SystemId::Vb, "05010000:FF").is_err());
        assert!(CheatEngine::decode_for_system(SystemId::Vb, "07000000:11").is_err());
        assert!(CheatEngine::decode_for_system(SystemId::Vb, "010000:FF").is_err());
        assert!(CheatEngine::decode_for_system(SystemId::Vb, "0:06000010:8:FF").is_err());
        assert!(CheatEngine::decode_for_system(SystemId::Vb, "SRAM:05000010:FF").is_err());
        assert!(CheatEngine::decode_for_system(SystemId::Vb, "1:06010000:8:FF").is_err());
        assert!(CheatEngine::decode_for_system(SystemId::Vb, "2:0010:8:FF").is_err());
        assert!(CheatEngine::decode_for_system(SystemId::Vb, "05000100:8:100").is_err());
        assert!(CheatEngine::decode_for_system(SystemId::Vb, "05000100:16:10000").is_err());
        assert!(CheatEngine::decode_for_system(SystemId::Vb, "05000100=1=2").is_err());
        assert!(CheatEngine::decode_for_system(SystemId::Vb, "INVALID").is_err());
    }
}
