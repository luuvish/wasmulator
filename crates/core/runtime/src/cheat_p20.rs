// SPDX-License-Identifier: MIT
//! Phase 20 clean-room cheat decoders:
//! - Commodore 64 (`C64CheatDecoder`: 64 KiB Main RAM `region_id = 0`, Raw RAM, classic C64
//!   `POKE <dec_addr>,<dec_val>`, and C64 Action Replay `AAAAVV` / `AAAA:VV`)
//! - Commodore Amiga 500 / 1200 (`AmigaCheatDecoder`: Chip RAM `region_id = 0`, Fast RAM
//!   `region_id = 1`, Slow RAM `region_id = 2`, tagged `CHIP:`/`FAST:`/`SLOW:`/`RAM:`/`0:`/`1:`/`2:`,
//!   Raw RAM, and 24-bit Amiga Action Replay `AAAAAA:VVVV` / `AAAAAA:VV` auto-routed by physical
//!   bus address).

use super::*;

/// Commodore 64 64 KiB Main RAM (`0x0000..=0xFFFF`) cheat region (`region_id = 0`).
pub const C64_CHEAT_REGION_RAM: u8 = 0;

/// Upper inclusive 16-bit Main RAM address for Commodore 64 cheats (`64 KiB - 1`).
pub const C64_RAM_MAX_ADDR: u32 = 0x0000_FFFF;

/// Commodore Amiga Chip RAM (`0x000000..=0x1FFFFF`, up to 2 MiB) cheat region (`region_id = 0`).
pub const AMIGA_CHEAT_REGION_CHIP_RAM: u8 = 0;

/// Commodore Amiga Fast RAM (`0x200000..=0x9FFFFF`, up to 8 MiB) cheat region (`region_id = 1`).
pub const AMIGA_CHEAT_REGION_FAST_RAM: u8 = 1;

/// Commodore Amiga Slow / Ranger RAM (`0xC00000..=0xD7FFFF`, up to 1.5 MiB) cheat region
/// (`region_id = 2`).
pub const AMIGA_CHEAT_REGION_SLOW_RAM: u8 = 2;

/// Base 24-bit bus address of Commodore Amiga Chip RAM (`0x000000..=0x1FFFFF`).
pub const AMIGA_CHIP_RAM_BASE: u32 = 0x0000_0000;

/// Upper inclusive 24-bit bus address of Commodore Amiga Chip RAM (`2 MiB - 1`).
pub const AMIGA_CHIP_RAM_END: u32 = 0x001F_FFFF;

/// Mask converting Commodore Amiga Chip RAM addresses into 2 MiB offsets (`0x000000..=0x1FFFFF`).
pub const AMIGA_CHIP_RAM_MASK: u32 = 0x001F_FFFF;

/// Base 24-bit bus address of Commodore Amiga Zorro II Fast RAM (`0x200000..=0x9FFFFF`).
pub const AMIGA_FAST_RAM_BASE: u32 = 0x0020_0000;

/// Upper inclusive 24-bit bus address of Commodore Amiga Zorro II Fast RAM (`0x9FFFFF`).
pub const AMIGA_FAST_RAM_END: u32 = 0x009F_FFFF;

/// Upper inclusive 0-based byte offset within Commodore Amiga 8 MiB Fast RAM (`0x7FFFFF`).
pub const AMIGA_FAST_RAM_MAX_OFFSET: u32 = 0x007F_FFFF;

/// Base 24-bit bus address of Commodore Amiga Slow / Ranger RAM (`0xC00000..=0xD7FFFF`).
pub const AMIGA_SLOW_RAM_BASE: u32 = 0x00C0_0000;

/// Upper inclusive 24-bit bus address of Commodore Amiga Slow / Ranger RAM (`0xD7FFFF`).
pub const AMIGA_SLOW_RAM_END: u32 = 0x00D7_FFFF;

/// Upper inclusive 0-based byte offset within Commodore Amiga 1.5 MiB Slow RAM (`0x17FFFF`).
pub const AMIGA_SLOW_RAM_MAX_OFFSET: u32 = 0x0017_FFFF;

fn parse_strict_decimal(s: &str, label: &str) -> Result<u32, CheatDecodeError> {
    let trimmed = s.trim();
    if trimmed.is_empty() {
        return Err(CheatDecodeError::InvalidSyntax(format!(
            "empty decimal {label} in C64 POKE"
        )));
    }
    if let Some(bad) = trimmed.chars().find(|c| !c.is_ascii_digit()) {
        return Err(CheatDecodeError::InvalidCharacter(bad));
    }
    trimmed
        .parse::<u32>()
        .map_err(|_| CheatDecodeError::InvalidSyntax(format!("invalid decimal {label} '{s}'")))
}

/// Clean-room Commodore 64 cheat decoder targeting 64 KiB Main RAM
/// (`region_id = 0 = C64_CHEAT_REGION_RAM`, `0x0000..=0xFFFF`).
///
/// Supported syntaxes (case-insensitive):
/// - Classic C64 BASIC `POKE <dec_addr>,<dec_val>` (`dec_addr` in `0..=65535`, `dec_val` in `0..=255`)
/// - C64 Action Replay 6-hex `AAAAVV` (16-bit address + 8-bit value) and `AAAA:VV`
/// - Raw RAM `AAAA:VV[=CMP]`, `AAAA=VV`, `AAAA-VV`, `AAAA:VV:CMP`, `AAAA:SIZE:VAL[=CMP]`,
///   `RAM:AAAA:VV[=CMP]`, `RAM:AAAA:SIZE:VAL[=CMP]`, `0:AAAA:VV[=CMP]`, `0:AAAA:SIZE:VAL[=CMP]`
///   (optional `$`/`0x` hex prefixes; width inferred from hex digits: 1..=2 -> `U8`,
///   3..=4 -> `U16`, 5..=8 -> `U32`, or explicit `1`/`8`/`u8`, `2`/`16`/`u16`, `4`/`32`/`u32`).
#[derive(Copy, Clone, Debug, Default)]
pub struct C64CheatDecoder;

impl C64CheatDecoder {
    /// Resolves a Commodore 64 16-bit RAM address (`0x0000..=0xFFFF`) into
    /// `(C64_CHEAT_REGION_RAM, addr)`.
    #[inline]
    pub const fn resolve_ram_address(raw_addr: u32) -> Option<(u8, u32)> {
        if raw_addr <= C64_RAM_MAX_ADDR {
            Some((C64_CHEAT_REGION_RAM, raw_addr))
        } else {
            None
        }
    }

    fn decode_poke(trimmed: &str, code: &str) -> Result<CheatKind, CheatDecodeError> {
        let rest = trimmed[4..].trim();
        let Some((addr_str, val_str)) = rest.split_once(',') else {
            return Err(CheatDecodeError::InvalidSyntax(format!(
                "invalid C64 POKE syntax '{code}' (expected POKE <dec_addr>,<dec_val>)"
            )));
        };
        if val_str.contains(',') {
            return Err(CheatDecodeError::InvalidSyntax(format!(
                "invalid C64 POKE syntax '{code}': unexpected extra ','"
            )));
        }
        let addr = parse_strict_decimal(addr_str, "address")?;
        if addr > C64_RAM_MAX_ADDR {
            return Err(CheatDecodeError::InvalidSyntax(format!(
                "C64 POKE address {addr} out of range (0..=65535)"
            )));
        }
        let value = parse_strict_decimal(val_str, "value")?;
        if value > 0xFF {
            return Err(CheatDecodeError::InvalidSyntax(format!(
                "C64 POKE value {value} out of range (0..=255)"
            )));
        }
        Ok(CheatKind::RamWrite {
            region_id: C64_CHEAT_REGION_RAM,
            addr,
            value,
            width: CheatWidth::U8,
            compare: None,
        })
    }
}

impl CheatCodeDecoder for C64CheatDecoder {
    fn format_name(&self) -> &'static str {
        "C64 Raw RAM / POKE / Action Replay"
    }

    fn decode(&self, code: &str) -> Result<CheatKind, CheatDecodeError> {
        let trimmed = code.trim();
        if trimmed.is_empty() {
            return Err(CheatDecodeError::EmptyCode);
        }

        // 1. Classic C64 BASIC `POKE <dec_addr>,<dec_val>` (0..=65535, 0..=255).
        if trimmed.len() >= 5
            && trimmed[..4].eq_ignore_ascii_case("poke")
            && trimmed.as_bytes()[4].is_ascii_whitespace()
        {
            return Self::decode_poke(trimmed, code);
        }

        let validate_addr = |raw_addr: u32| -> Result<u32, CheatDecodeError> {
            if raw_addr <= C64_RAM_MAX_ADDR {
                Ok(raw_addr)
            } else {
                Err(CheatDecodeError::InvalidSyntax(format!(
                    "C64 RAM address 0x{raw_addr:04X} out of range (0x0000..=0xFFFF, 64 KiB Main RAM)"
                )))
            }
        };

        // 2. Non-colon forms: `AAAA=VV`, `AAAA-VV`, or 6-hex C64 Action Replay `AAAAVV`.
        if !trimmed.contains(':') {
            if let Some((lhs, rhs)) = trimmed.split_once('=') {
                if rhs.contains('=') {
                    return Err(CheatDecodeError::InvalidSyntax(format!(
                        "invalid C64 cheat '{code}': unexpected multiple '=' separators"
                    )));
                }
                let (raw_addr, _) = parse_m68k_z80_hex(lhs)?;
                let addr = validate_addr(raw_addr)?;
                let (value, v_len) = parse_m68k_z80_hex(rhs)?;
                let width = infer_width_from_hex_len(v_len)?;
                return Ok(CheatKind::RamWrite {
                    region_id: C64_CHEAT_REGION_RAM,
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
                let addr = validate_addr(raw_addr)?;
                let (value, v_len) = parse_m68k_z80_hex(rhs)?;
                let width = infer_width_from_hex_len(v_len)?;
                return Ok(CheatKind::RamWrite {
                    region_id: C64_CHEAT_REGION_RAM,
                    addr,
                    value,
                    width,
                    compare: None,
                });
            }

            // Contiguous 6-hex C64 Action Replay / Raw shorthand `AAAAVV`.
            if trimmed.len() == 6 && trimmed.chars().all(|c| c.is_ascii_hexdigit()) {
                let raw = u32::from_str_radix(trimmed, 16).map_err(|_| {
                    CheatDecodeError::InvalidSyntax(format!("invalid C64 hex '{code}'"))
                })?;
                let addr = (raw >> 8) & C64_RAM_MAX_ADDR;
                let value = raw & 0xFF;
                return Ok(CheatKind::RamWrite {
                    region_id: C64_CHEAT_REGION_RAM,
                    addr,
                    value,
                    width: CheatWidth::U8,
                    compare: None,
                });
            }

            return Err(CheatDecodeError::UnsupportedFormat(trimmed.to_string()));
        }

        // 3. Colon-delimited forms with optional `=CMP` suffix.
        let (main_part, eq_compare) = if let Some((lhs, rhs)) = trimmed.split_once('=') {
            if rhs.contains('=') || rhs.contains(':') {
                return Err(CheatDecodeError::InvalidSyntax(format!(
                    "invalid compare suffix in C64 cheat '{code}'"
                )));
            }
            (lhs, Some(parse_m68k_z80_hex(rhs)?))
        } else {
            (trimmed, None)
        };

        let decode_mid_last = |addr: u32, mid: &str, last: &str| {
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
                    region_id: C64_CHEAT_REGION_RAM,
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
                    region_id: C64_CHEAT_REGION_RAM,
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
            [tag, a] if tag.eq_ignore_ascii_case("ram") => {
                let Some((value, v_len)) = eq_compare else {
                    return Err(CheatDecodeError::InvalidSyntax(format!(
                        "missing value in C64 RAM cheat '{code}'"
                    )));
                };
                let (raw_addr, _) = parse_m68k_z80_hex(a)?;
                let addr = validate_addr(raw_addr)?;
                let width = infer_width_from_hex_len(v_len)?;
                Ok(CheatKind::RamWrite {
                    region_id: C64_CHEAT_REGION_RAM,
                    addr,
                    value,
                    width,
                    compare: None,
                })
            }
            [tag, a, v] if tag.eq_ignore_ascii_case("ram") => {
                let (raw_addr, _) = parse_m68k_z80_hex(a)?;
                let addr = validate_addr(raw_addr)?;
                let (value, v_len) = parse_m68k_z80_hex(v)?;
                let (width, compare) = match eq_compare {
                    Some((cmp, c_len)) => (infer_width_from_hex_len(v_len.max(c_len))?, Some(cmp)),
                    None => (infer_width_from_hex_len(v_len)?, None),
                };
                Ok(CheatKind::RamWrite {
                    region_id: C64_CHEAT_REGION_RAM,
                    addr,
                    value,
                    width,
                    compare,
                })
            }
            [tag, a, mid, last] if tag.eq_ignore_ascii_case("ram") => {
                let (raw_addr, _) = parse_m68k_z80_hex(a)?;
                let addr = validate_addr(raw_addr)?;
                decode_mid_last(addr, mid, last)
            }
            [a, v] => {
                let (raw_addr, _) = parse_m68k_z80_hex(a)?;
                let addr = validate_addr(raw_addr)?;
                let (value, v_len) = parse_m68k_z80_hex(v)?;
                let (width, compare) = match eq_compare {
                    Some((cmp, c_len)) => (infer_width_from_hex_len(v_len.max(c_len))?, Some(cmp)),
                    None => (infer_width_from_hex_len(v_len)?, None),
                };
                Ok(CheatKind::RamWrite {
                    region_id: C64_CHEAT_REGION_RAM,
                    addr,
                    value,
                    width,
                    compare,
                })
            }
            [r, a, v] if *r == "0" && parse_explicit_cheat_width(a).is_none() => {
                let (raw_addr, _) = parse_m68k_z80_hex(a)?;
                let addr = validate_addr(raw_addr)?;
                let (value, v_len) = parse_m68k_z80_hex(v)?;
                let (width, compare) = match eq_compare {
                    Some((cmp, c_len)) => (infer_width_from_hex_len(v_len.max(c_len))?, Some(cmp)),
                    None => (infer_width_from_hex_len(v_len)?, None),
                };
                Ok(CheatKind::RamWrite {
                    region_id: C64_CHEAT_REGION_RAM,
                    addr,
                    value,
                    width,
                    compare,
                })
            }
            [a, mid, last] => {
                let (raw_addr, _) = parse_m68k_z80_hex(a)?;
                let addr = validate_addr(raw_addr)?;
                decode_mid_last(addr, mid, last)
            }
            [r, a, mid, last] => {
                let (reg_u32, _) = parse_m68k_z80_hex(r)?;
                let region_id = u8::try_from(reg_u32).map_err(|_| {
                    CheatDecodeError::InvalidSyntax(String::from("region_id must fit in u8"))
                })?;
                if region_id != C64_CHEAT_REGION_RAM {
                    return Err(CheatDecodeError::InvalidSyntax(format!(
                        "unsupported C64 cheat region {region_id} (expected 0 = 64 KiB Main RAM)"
                    )));
                }
                let (raw_addr, _) = parse_m68k_z80_hex(a)?;
                let addr = validate_addr(raw_addr)?;
                decode_mid_last(addr, mid, last)
            }
            _ => Err(CheatDecodeError::InvalidSyntax(format!(
                "invalid C64 cheat syntax '{code}' (expected POKE <dec_addr>,<dec_val>, AAAAVV, AAAA:VV[=CMP], AAAA=VV, AAAA-VV, AAAA:VV:CMP, RAM:AAAA:VV, or 0:AAAA:SIZE:VV[=CMP])"
            ))),
        }
    }
}

/// Clean-room Commodore Amiga (500 / 1200) cheat decoder targeting Big-Endian 68k memory regions:
/// - **Chip RAM** (`region_id = 0 = AMIGA_CHEAT_REGION_CHIP_RAM`): `0x000000..=0x1FFFFF` (2 MiB max,
///   normalized to 0-based offset `0x000000..=0x1FFFFF`)
/// - **Fast RAM** (`region_id = 1 = AMIGA_CHEAT_REGION_FAST_RAM`): `0x200000..=0x9FFFFF` (8 MiB max,
///   normalized to 0-based offset `0x000000..=0x7FFFFF`; explicit `FAST:` / `1:` also accepts
///   0-based offsets `0x000000..=0x1FFFFF`)
/// - **Slow / Ranger RAM** (`region_id = 2 = AMIGA_CHEAT_REGION_SLOW_RAM`): `0xC00000..=0xD7FFFF`
///   (1.5 MiB max, normalized to 0-based offset `0x000000..=0x17FFFF`; explicit `SLOW:` / `2:` also
///   accepts 0-based offsets `0x000000..=0x17FFFF`)
///
/// Supported syntaxes (case-insensitive):
/// - Region tags `CHIP:`, `FAST:`, `SLOW:`, `RAM:`, `0:`, `1:`, `2:`
/// - Raw RAM `ADDR:VAL[=CMP]`, `ADDR:SIZE:VAL[=CMP]`, `ADDR:VAL:CMP`, `ADDR=VAL`, `ADDR-VAL`,
///   and 8-hex `AAAAAAVV`
/// - 24-bit Amiga Action Replay `AAAAAA:VVVV` (16-bit) and `AAAAAA:VV` (8-bit), routed
///   automatically to Chip (`0`), Fast (`1`), or Slow (`2`) RAM by physical bus address.
#[derive(Copy, Clone, Debug, Default)]
pub struct AmigaCheatDecoder;

impl AmigaCheatDecoder {
    /// Resolves an Amiga Chip RAM address (`0x000000..=0x1FFFFF`) into a 0-based Chip RAM offset.
    #[inline]
    pub const fn resolve_chip_ram_address(raw_addr: u32) -> Option<u32> {
        if raw_addr <= AMIGA_CHIP_RAM_END {
            Some(raw_addr)
        } else {
            None
        }
    }

    /// Resolves an Amiga Fast RAM bus address (`0x200000..=0x9FFFFF`) or 0-based offset
    /// (`0x000000..=0x1FFFFF`) into a 0-based Fast RAM offset (`0x000000..=0x7FFFFF`).
    #[inline]
    pub const fn resolve_fast_ram_address(raw_addr: u32) -> Option<u32> {
        if raw_addr >= AMIGA_FAST_RAM_BASE && raw_addr <= AMIGA_FAST_RAM_END {
            Some(raw_addr - AMIGA_FAST_RAM_BASE)
        } else if raw_addr < AMIGA_FAST_RAM_BASE {
            Some(raw_addr)
        } else {
            None
        }
    }

    /// Resolves an Amiga Slow / Ranger RAM bus address (`0xC00000..=0xD7FFFF`) or 0-based offset
    /// (`0x000000..=0x17FFFF`) into a 0-based Slow RAM offset (`0x000000..=0x17FFFF`).
    #[inline]
    pub const fn resolve_slow_ram_address(raw_addr: u32) -> Option<u32> {
        if raw_addr >= AMIGA_SLOW_RAM_BASE && raw_addr <= AMIGA_SLOW_RAM_END {
            Some(raw_addr - AMIGA_SLOW_RAM_BASE)
        } else if raw_addr <= AMIGA_SLOW_RAM_MAX_OFFSET {
            Some(raw_addr)
        } else {
            None
        }
    }

    /// Routes a 24-bit Amiga physical bus address automatically into `(region_id, offset)`:
    /// - `0x000000..=0x1FFFFF` -> `(AMIGA_CHEAT_REGION_CHIP_RAM, raw_addr)`
    /// - `0x200000..=0x9FFFFF` -> `(AMIGA_CHEAT_REGION_FAST_RAM, raw_addr - 0x200000)`
    /// - `0xC00000..=0xD7FFFF` -> `(AMIGA_CHEAT_REGION_SLOW_RAM, raw_addr - 0xC00000)`
    #[inline]
    pub const fn resolve_bus_address(raw_addr: u32) -> Option<(u8, u32)> {
        if raw_addr <= AMIGA_CHIP_RAM_END {
            Some((AMIGA_CHEAT_REGION_CHIP_RAM, raw_addr))
        } else if raw_addr >= AMIGA_FAST_RAM_BASE && raw_addr <= AMIGA_FAST_RAM_END {
            Some((AMIGA_CHEAT_REGION_FAST_RAM, raw_addr - AMIGA_FAST_RAM_BASE))
        } else if raw_addr >= AMIGA_SLOW_RAM_BASE && raw_addr <= AMIGA_SLOW_RAM_END {
            Some((AMIGA_CHEAT_REGION_SLOW_RAM, raw_addr - AMIGA_SLOW_RAM_BASE))
        } else {
            None
        }
    }

    fn resolve_for_region(region_id: u8, raw_addr: u32) -> Result<(u8, u32), CheatDecodeError> {
        match region_id {
            AMIGA_CHEAT_REGION_CHIP_RAM => Self::resolve_chip_ram_address(raw_addr)
                .map(|off| (AMIGA_CHEAT_REGION_CHIP_RAM, off))
                .ok_or_else(|| {
                    CheatDecodeError::InvalidSyntax(format!(
                        "Amiga Chip RAM address 0x{raw_addr:06X} out of range (0x000000..=0x1FFFFF)"
                    ))
                }),
            AMIGA_CHEAT_REGION_FAST_RAM => Self::resolve_fast_ram_address(raw_addr)
                .map(|off| (AMIGA_CHEAT_REGION_FAST_RAM, off))
                .ok_or_else(|| {
                    CheatDecodeError::InvalidSyntax(format!(
                        "Amiga Fast RAM address 0x{raw_addr:06X} out of range (0x200000..=0x9FFFFF or 0x000000..=0x1FFFFF)"
                    ))
                }),
            AMIGA_CHEAT_REGION_SLOW_RAM => Self::resolve_slow_ram_address(raw_addr)
                .map(|off| (AMIGA_CHEAT_REGION_SLOW_RAM, off))
                .ok_or_else(|| {
                    CheatDecodeError::InvalidSyntax(format!(
                        "Amiga Slow RAM address 0x{raw_addr:06X} out of range (0xC00000..=0xD7FFFF or 0x000000..=0x17FFFF)"
                    ))
                }),
            other => Err(CheatDecodeError::InvalidSyntax(format!(
                "unsupported Amiga cheat region {other} (expected 0 = Chip RAM, 1 = Fast RAM, or 2 = Slow RAM)"
            ))),
        }
    }

    fn resolve_tagged(tag: &str, raw_addr: u32) -> Result<(u8, u32), CheatDecodeError> {
        if tag.eq_ignore_ascii_case("chip") {
            Self::resolve_for_region(AMIGA_CHEAT_REGION_CHIP_RAM, raw_addr)
        } else if tag.eq_ignore_ascii_case("fast") {
            Self::resolve_for_region(AMIGA_CHEAT_REGION_FAST_RAM, raw_addr)
        } else if tag.eq_ignore_ascii_case("slow") {
            Self::resolve_for_region(AMIGA_CHEAT_REGION_SLOW_RAM, raw_addr)
        } else if tag.eq_ignore_ascii_case("ram") {
            Self::resolve_bus_address(raw_addr).ok_or_else(|| {
                CheatDecodeError::InvalidSyntax(format!(
                    "Amiga RAM address 0x{raw_addr:06X} out of Chip (0x000000..=0x1FFFFF), Fast (0x200000..=0x9FFFFF), and Slow (0xC00000..=0xD7FFFF) ranges"
                ))
            })
        } else {
            Err(CheatDecodeError::InvalidSyntax(format!(
                "unsupported Amiga cheat tag '{tag}' (expected CHIP, FAST, SLOW, or RAM)"
            )))
        }
    }

    fn is_named_tag(tag: &str) -> bool {
        tag.eq_ignore_ascii_case("chip")
            || tag.eq_ignore_ascii_case("fast")
            || tag.eq_ignore_ascii_case("slow")
            || tag.eq_ignore_ascii_case("ram")
    }

    fn parse_short_region_tag(tag: &str) -> Option<u8> {
        match tag {
            "0" => Some(AMIGA_CHEAT_REGION_CHIP_RAM),
            "1" => Some(AMIGA_CHEAT_REGION_FAST_RAM),
            "2" => Some(AMIGA_CHEAT_REGION_SLOW_RAM),
            _ => None,
        }
    }
}

impl CheatCodeDecoder for AmigaCheatDecoder {
    fn format_name(&self) -> &'static str {
        "Amiga Raw RAM / Action Replay"
    }

    fn decode(&self, code: &str) -> Result<CheatKind, CheatDecodeError> {
        let trimmed = code.trim();
        if trimmed.is_empty() {
            return Err(CheatDecodeError::EmptyCode);
        }

        let resolve_bus = |raw_addr: u32| -> Result<(u8, u32), CheatDecodeError> {
            Self::resolve_bus_address(raw_addr).ok_or_else(|| {
                CheatDecodeError::InvalidSyntax(format!(
                    "Amiga bus address 0x{raw_addr:06X} out of Chip (0x000000..=0x1FFFFF), Fast (0x200000..=0x9FFFFF), and Slow (0xC00000..=0xD7FFFF) ranges"
                ))
            })
        };

        // 1. Non-colon forms: `ADDR=VAL`, `ADDR-VAL`, or 8-hex `AAAAAAVV`.
        if !trimmed.contains(':') {
            if let Some((lhs, rhs)) = trimmed.split_once('=') {
                if rhs.contains('=') {
                    return Err(CheatDecodeError::InvalidSyntax(format!(
                        "invalid Amiga cheat '{code}': unexpected multiple '=' separators"
                    )));
                }
                let (raw_addr, _) = parse_m68k_z80_hex(lhs)?;
                let (region_id, addr) = resolve_bus(raw_addr)?;
                let (value, v_len) = parse_m68k_z80_hex(rhs)?;
                let width = infer_width_from_hex_len(v_len)?;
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
                let (region_id, addr) = resolve_bus(raw_addr)?;
                let (value, v_len) = parse_m68k_z80_hex(rhs)?;
                let width = infer_width_from_hex_len(v_len)?;
                return Ok(CheatKind::RamWrite {
                    region_id,
                    addr,
                    value,
                    width,
                    compare: None,
                });
            }

            // Contiguous 8-hex `AAAAAAVV` (24-bit bus address + 8-bit value).
            if trimmed.len() == 8 && trimmed.chars().all(|c| c.is_ascii_hexdigit()) {
                let raw = u32::from_str_radix(trimmed, 16).map_err(|_| {
                    CheatDecodeError::InvalidSyntax(format!("invalid Amiga hex '{code}'"))
                })?;
                let raw_addr = (raw >> 8) & 0x00FF_FFFF;
                let (region_id, addr) = resolve_bus(raw_addr)?;
                let value = raw & 0xFF;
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

        // 2. Colon-delimited forms with optional `=CMP` suffix.
        let (main_part, eq_compare) = if let Some((lhs, rhs)) = trimmed.split_once('=') {
            if rhs.contains('=') || rhs.contains(':') {
                return Err(CheatDecodeError::InvalidSyntax(format!(
                    "invalid compare suffix in Amiga cheat '{code}'"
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
            [tag, a] if Self::is_named_tag(tag) => {
                let Some((value, v_len)) = eq_compare else {
                    return Err(CheatDecodeError::InvalidSyntax(format!(
                        "missing value in Amiga {tag} cheat '{code}'"
                    )));
                };
                let (raw_addr, _) = parse_m68k_z80_hex(a)?;
                let (region_id, addr) = Self::resolve_tagged(tag, raw_addr)?;
                let width = infer_width_from_hex_len(v_len)?;
                Ok(CheatKind::RamWrite {
                    region_id,
                    addr,
                    value,
                    width,
                    compare: None,
                })
            }
            [tag, a, v] if Self::is_named_tag(tag) => {
                let (raw_addr, _) = parse_m68k_z80_hex(a)?;
                let (region_id, addr) = Self::resolve_tagged(tag, raw_addr)?;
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
            [tag, a, mid, last] if Self::is_named_tag(tag) => {
                let (raw_addr, _) = parse_m68k_z80_hex(a)?;
                let (region_id, addr) = Self::resolve_tagged(tag, raw_addr)?;
                decode_mid_last(region_id, addr, mid, last)
            }
            [a, v] => {
                let (raw_addr, _) = parse_m68k_z80_hex(a)?;
                let (region_id, addr) = resolve_bus(raw_addr)?;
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
            [r, a, v]
                if Self::parse_short_region_tag(r).is_some()
                    && parse_explicit_cheat_width(a).is_none() =>
            {
                let reg = Self::parse_short_region_tag(r).unwrap();
                let (raw_addr, _) = parse_m68k_z80_hex(a)?;
                let (region_id, addr) = Self::resolve_for_region(reg, raw_addr)?;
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
                let (region_id, addr) = resolve_bus(raw_addr)?;
                decode_mid_last(region_id, addr, mid, last)
            }
            [r, a, mid, last] => {
                let (reg_u32, _) = parse_m68k_z80_hex(r)?;
                let reg = u8::try_from(reg_u32).map_err(|_| {
                    CheatDecodeError::InvalidSyntax(String::from("region_id must fit in u8"))
                })?;
                let (raw_addr, _) = parse_m68k_z80_hex(a)?;
                let (region_id, addr) = Self::resolve_for_region(reg, raw_addr)?;
                decode_mid_last(region_id, addr, mid, last)
            }
            _ => Err(CheatDecodeError::InvalidSyntax(format!(
                "invalid Amiga cheat syntax '{code}' (expected AAAAAA:VVVV, AAAAAA:VV, ADDR=VAL, ADDR-VAL, ADDR:SIZE:VAL[=CMP], CHIP:/FAST:/SLOW:/RAM:/0:/1:/2: tagged forms)"
            ))),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn c64_cheat_decoder_poke_action_replay_and_raw_ram() {
        assert_eq!(
            C64CheatDecoder.format_name(),
            "C64 Raw RAM / POKE / Action Replay"
        );
        assert_eq!(
            C64CheatDecoder::resolve_ram_address(0x0000),
            Some((C64_CHEAT_REGION_RAM, 0x0000))
        );
        assert_eq!(
            C64CheatDecoder::resolve_ram_address(0xFFFF),
            Some((C64_CHEAT_REGION_RAM, 0xFFFF))
        );
        assert_eq!(C64CheatDecoder::resolve_ram_address(0x1_0000), None);

        // 1. Classic C64 BASIC POKE (decimal address 0..=65535, decimal value 0..=255).
        assert_eq!(
            C64CheatDecoder.decode("POKE 49152,234").unwrap(),
            CheatKind::RamWrite {
                region_id: C64_CHEAT_REGION_RAM,
                addr: 0xC000,
                value: 0xEA,
                width: CheatWidth::U8,
                compare: None,
            }
        );
        assert_eq!(
            C64CheatDecoder.decode("  poke   53280 , 0  ").unwrap(),
            CheatKind::RamWrite {
                region_id: C64_CHEAT_REGION_RAM,
                addr: 0xD020,
                value: 0x00,
                width: CheatWidth::U8,
                compare: None,
            }
        );
        assert_eq!(
            C64CheatDecoder.decode("Poke 65535,255").unwrap(),
            CheatKind::RamWrite {
                region_id: C64_CHEAT_REGION_RAM,
                addr: 0xFFFF,
                value: 0xFF,
                width: CheatWidth::U8,
                compare: None,
            }
        );

        // 2. C64 Action Replay (`AAAAVV` and `AAAA:VV`) + Raw RAM forms.
        assert_eq!(
            C64CheatDecoder.decode("C000EA").unwrap(),
            CheatKind::RamWrite {
                region_id: C64_CHEAT_REGION_RAM,
                addr: 0xC000,
                value: 0xEA,
                width: CheatWidth::U8,
                compare: None,
            }
        );
        assert_eq!(
            C64CheatDecoder.decode("C000:EA").unwrap(),
            CheatKind::RamWrite {
                region_id: C64_CHEAT_REGION_RAM,
                addr: 0xC000,
                value: 0xEA,
                width: CheatWidth::U8,
                compare: None,
            }
        );
        assert_eq!(
            C64CheatDecoder.decode("RAM:0328:00").unwrap(),
            CheatKind::RamWrite {
                region_id: C64_CHEAT_REGION_RAM,
                addr: 0x0328,
                value: 0x00,
                width: CheatWidth::U8,
                compare: None,
            }
        );
        assert_eq!(
            C64CheatDecoder.decode("0:0400:8:01=20").unwrap(),
            CheatKind::RamWrite {
                region_id: C64_CHEAT_REGION_RAM,
                addr: 0x0400,
                value: 0x01,
                width: CheatWidth::U8,
                compare: Some(0x20),
            }
        );
        assert_eq!(
            C64CheatDecoder.decode("0:0400:05").unwrap(),
            CheatKind::RamWrite {
                region_id: C64_CHEAT_REGION_RAM,
                addr: 0x0400,
                value: 0x05,
                width: CheatWidth::U8,
                compare: None,
            }
        );
        assert_eq!(
            C64CheatDecoder.decode("$0801=42").unwrap(),
            CheatKind::RamWrite {
                region_id: C64_CHEAT_REGION_RAM,
                addr: 0x0801,
                value: 0x42,
                width: CheatWidth::U8,
                compare: None,
            }
        );
        assert_eq!(
            C64CheatDecoder.decode("0x1000-1234").unwrap(),
            CheatKind::RamWrite {
                region_id: C64_CHEAT_REGION_RAM,
                addr: 0x1000,
                value: 0x1234,
                width: CheatWidth::U16,
                compare: None,
            }
        );
        assert_eq!(
            C64CheatDecoder.decode("C000:EA:60").unwrap(),
            CheatKind::RamWrite {
                region_id: C64_CHEAT_REGION_RAM,
                addr: 0xC000,
                value: 0xEA,
                width: CheatWidth::U8,
                compare: Some(0x60),
            }
        );
        assert_eq!(
            C64CheatDecoder.decode("RAM:00FB:16:CAFE=BEEF").unwrap(),
            CheatKind::RamWrite {
                region_id: C64_CHEAT_REGION_RAM,
                addr: 0x00FB,
                value: 0xCAFE,
                width: CheatWidth::U16,
                compare: Some(0xBEEF),
            }
        );

        // 3. CheatEngine integration & 6502 little-endian RAM application.
        let mut engine = CheatEngine::new();
        engine
            .parse_and_add(SystemId::C64, "Lives POKE", "POKE 1024,9")
            .unwrap();
        engine
            .parse_and_add(SystemId::C64, "AR Patch", "0401EA")
            .unwrap();
        engine
            .parse_and_add(SystemId::C64, "Score Guard", "0:0402:16:03E7=0005")
            .unwrap();
        assert_ne!(engine.active_table_hash(), [0u8; 32]);

        let mut ram = vec![0u8; 0x10000];
        ram[0x0402..0x0404].copy_from_slice(&5u16.to_le_bytes());
        let applied = engine.apply_frame_ram_cheats(
            &mut ram,
            |buf, reg, addr, width| {
                if reg != C64_CHEAT_REGION_RAM {
                    return None;
                }
                let off = addr as usize;
                let n = width.byte_len();
                let mut raw = [0u8; 4];
                raw[..n].copy_from_slice(buf.get(off..off + n)?);
                Some(u32::from_le_bytes(raw))
            },
            |buf, reg, addr, val, width| {
                if reg == C64_CHEAT_REGION_RAM {
                    let off = addr as usize;
                    let n = width.byte_len();
                    if off + n <= buf.len() {
                        buf[off..off + n].copy_from_slice(&val.to_le_bytes()[..n]);
                    }
                }
            },
        );
        assert_eq!(applied, 3);
        assert_eq!(ram[0x0400], 9);
        assert_eq!(ram[0x0401], 0xEA);
        assert_eq!(&ram[0x0402..0x0404], &0x03E7u16.to_le_bytes());

        // 4. Error & boundary checks.
        assert_eq!(
            CheatEngine::decode_for_system(SystemId::C64, "   "),
            Err(CheatDecodeError::EmptyCode)
        );
        assert!(CheatEngine::decode_for_system(SystemId::C64, "POKE 65536,0").is_err());
        assert!(CheatEngine::decode_for_system(SystemId::C64, "POKE 1024,256").is_err());
        assert!(CheatEngine::decode_for_system(SystemId::C64, "POKE 1024").is_err());
        assert!(CheatEngine::decode_for_system(SystemId::C64, "POKE $C000,1").is_err());
        assert!(CheatEngine::decode_for_system(SystemId::C64, "10000:FF").is_err());
        assert!(CheatEngine::decode_for_system(SystemId::C64, "1:0400:8:FF").is_err());
        assert!(CheatEngine::decode_for_system(SystemId::C64, "0400:8:1FF").is_err());
        assert!(CheatEngine::decode_for_system(SystemId::C64, "INVALID").is_err());
    }

    #[test]
    fn amiga_cheat_decoder_bus_routing_tags_and_be_application() {
        assert_eq!(
            AmigaCheatDecoder.format_name(),
            "Amiga Raw RAM / Action Replay"
        );
        // Physical bus routing across Chip / Fast / Slow RAM.
        assert_eq!(
            AmigaCheatDecoder::resolve_bus_address(0x00_0000),
            Some((AMIGA_CHEAT_REGION_CHIP_RAM, 0x00_0000))
        );
        assert_eq!(
            AmigaCheatDecoder::resolve_bus_address(0x1F_FFFF),
            Some((AMIGA_CHEAT_REGION_CHIP_RAM, 0x1F_FFFF))
        );
        assert_eq!(
            AmigaCheatDecoder::resolve_bus_address(0x20_0000),
            Some((AMIGA_CHEAT_REGION_FAST_RAM, 0x00_0000))
        );
        assert_eq!(
            AmigaCheatDecoder::resolve_bus_address(0x9F_FFFF),
            Some((AMIGA_CHEAT_REGION_FAST_RAM, 0x7F_FFFF))
        );
        assert_eq!(
            AmigaCheatDecoder::resolve_bus_address(0xC0_0000),
            Some((AMIGA_CHEAT_REGION_SLOW_RAM, 0x00_0000))
        );
        assert_eq!(
            AmigaCheatDecoder::resolve_bus_address(0xD7_FFFF),
            Some((AMIGA_CHEAT_REGION_SLOW_RAM, 0x17_FFFF))
        );
        // Non-RAM gaps (CIA / custom chips / Kickstart ROM) rejected.
        assert_eq!(AmigaCheatDecoder::resolve_bus_address(0xA0_0000), None);
        assert_eq!(AmigaCheatDecoder::resolve_bus_address(0xBF_E001), None);
        assert_eq!(AmigaCheatDecoder::resolve_bus_address(0xDF_F096), None);
        assert_eq!(AmigaCheatDecoder::resolve_bus_address(0xFC_0000), None);

        // 1. 24-bit Amiga Action Replay `AAAAAA:VVVV` / `AAAAAA:VV` auto-routed by bus address.
        assert_eq!(
            AmigaCheatDecoder.decode("001234:4E71").unwrap(),
            CheatKind::RamWrite {
                region_id: AMIGA_CHEAT_REGION_CHIP_RAM,
                addr: 0x00_1234,
                value: 0x4E71,
                width: CheatWidth::U16,
                compare: None,
            }
        );
        assert_eq!(
            AmigaCheatDecoder.decode("201000:0063").unwrap(),
            CheatKind::RamWrite {
                region_id: AMIGA_CHEAT_REGION_FAST_RAM,
                addr: 0x00_1000,
                value: 0x0063,
                width: CheatWidth::U16,
                compare: None,
            }
        );
        assert_eq!(
            AmigaCheatDecoder.decode("C00400:99").unwrap(),
            CheatKind::RamWrite {
                region_id: AMIGA_CHEAT_REGION_SLOW_RAM,
                addr: 0x00_0400,
                value: 0x99,
                width: CheatWidth::U8,
                compare: None,
            }
        );

        // 2. Named (`CHIP:`, `FAST:`, `SLOW:`, `RAM:`) and numeric (`0:`, `1:`, `2:`) tags.
        assert_eq!(
            AmigaCheatDecoder
                .decode("CHIP:004000:16:CAFE=BEEF")
                .unwrap(),
            CheatKind::RamWrite {
                region_id: AMIGA_CHEAT_REGION_CHIP_RAM,
                addr: 0x00_4000,
                value: 0xCAFE,
                width: CheatWidth::U16,
                compare: Some(0xBEEF),
            }
        );
        assert_eq!(
            AmigaCheatDecoder.decode("FAST:000200:FF").unwrap(),
            CheatKind::RamWrite {
                region_id: AMIGA_CHEAT_REGION_FAST_RAM,
                addr: 0x00_0200,
                value: 0xFF,
                width: CheatWidth::U8,
                compare: None,
            }
        );
        assert_eq!(
            AmigaCheatDecoder.decode("FAST:200200=DEADBEEF").unwrap(),
            CheatKind::RamWrite {
                region_id: AMIGA_CHEAT_REGION_FAST_RAM,
                addr: 0x00_0200,
                value: 0xDEAD_BEEF,
                width: CheatWidth::U32,
                compare: None,
            }
        );
        assert_eq!(
            AmigaCheatDecoder.decode("SLOW:010000:8:7F=01").unwrap(),
            CheatKind::RamWrite {
                region_id: AMIGA_CHEAT_REGION_SLOW_RAM,
                addr: 0x01_0000,
                value: 0x7F,
                width: CheatWidth::U8,
                compare: Some(0x01),
            }
        );
        assert_eq!(
            AmigaCheatDecoder.decode("RAM:C10000:1234").unwrap(),
            CheatKind::RamWrite {
                region_id: AMIGA_CHEAT_REGION_SLOW_RAM,
                addr: 0x01_0000,
                value: 0x1234,
                width: CheatWidth::U16,
                compare: None,
            }
        );
        assert_eq!(
            AmigaCheatDecoder.decode("0:000100:16:1234").unwrap(),
            CheatKind::RamWrite {
                region_id: AMIGA_CHEAT_REGION_CHIP_RAM,
                addr: 0x00_0100,
                value: 0x1234,
                width: CheatWidth::U16,
                compare: None,
            }
        );
        assert_eq!(
            AmigaCheatDecoder.decode("1:000100:99").unwrap(),
            CheatKind::RamWrite {
                region_id: AMIGA_CHEAT_REGION_FAST_RAM,
                addr: 0x00_0100,
                value: 0x99,
                width: CheatWidth::U8,
                compare: None,
            }
        );
        assert_eq!(
            AmigaCheatDecoder
                .decode("2:C00100:32:01020304=00000001")
                .unwrap(),
            CheatKind::RamWrite {
                region_id: AMIGA_CHEAT_REGION_SLOW_RAM,
                addr: 0x00_0100,
                value: 0x0102_0304,
                width: CheatWidth::U32,
                compare: Some(1),
            }
        );
        assert_eq!(
            AmigaCheatDecoder.decode("$200500=AA").unwrap(),
            CheatKind::RamWrite {
                region_id: AMIGA_CHEAT_REGION_FAST_RAM,
                addr: 0x00_0500,
                value: 0xAA,
                width: CheatWidth::U8,
                compare: None,
            }
        );
        assert_eq!(
            AmigaCheatDecoder.decode("0xC00500-BEEF").unwrap(),
            CheatKind::RamWrite {
                region_id: AMIGA_CHEAT_REGION_SLOW_RAM,
                addr: 0x00_0500,
                value: 0xBEEF,
                width: CheatWidth::U16,
                compare: None,
            }
        );
        assert_eq!(
            AmigaCheatDecoder.decode("20010055").unwrap(),
            CheatKind::RamWrite {
                region_id: AMIGA_CHEAT_REGION_FAST_RAM,
                addr: 0x00_0100,
                value: 0x55,
                width: CheatWidth::U8,
                compare: None,
            }
        );

        // 3. CheatEngine integration & 68k Big-Endian application across Chip / Fast / Slow RAM.
        let mut engine = CheatEngine::new();
        engine
            .parse_and_add(SystemId::Amiga, "Chip NOP", "000010:4E71")
            .unwrap();
        engine
            .parse_and_add(SystemId::Amiga, "Fast Gold", "200020:32:000F4240=00000005")
            .unwrap();
        engine
            .parse_and_add(SystemId::Amiga, "Slow Lives", "SLOW:000030:09")
            .unwrap();
        assert_ne!(engine.active_table_hash(), [0u8; 32]);

        let mut banks = (vec![0u8; 0x100], vec![0u8; 0x100], vec![0u8; 0x100]);
        banks.1[0x20..0x24].copy_from_slice(&5u32.to_be_bytes());
        let applied = engine.apply_frame_ram_cheats(
            &mut banks,
            |(chip, fast, slow), reg, addr, width| {
                let buf: &[u8] = match reg {
                    AMIGA_CHEAT_REGION_CHIP_RAM => chip,
                    AMIGA_CHEAT_REGION_FAST_RAM => fast,
                    AMIGA_CHEAT_REGION_SLOW_RAM => slow,
                    _ => return None,
                };
                read_slice_be(buf, addr, width)
            },
            |(chip, fast, slow), reg, addr, val, width| {
                let buf: &mut [u8] = match reg {
                    AMIGA_CHEAT_REGION_CHIP_RAM => chip,
                    AMIGA_CHEAT_REGION_FAST_RAM => fast,
                    AMIGA_CHEAT_REGION_SLOW_RAM => slow,
                    _ => return,
                };
                let _ = write_slice_be(buf, addr, val, width);
            },
        );
        assert_eq!(applied, 3);
        assert_eq!(&banks.0[0x10..0x12], &0x4E71u16.to_be_bytes());
        assert_eq!(&banks.1[0x20..0x24], &0x000F_4240u32.to_be_bytes());
        assert_eq!(banks.2[0x30], 9);

        // 4. Error & boundary checks.
        assert_eq!(
            CheatEngine::decode_for_system(SystemId::Amiga, ""),
            Err(CheatDecodeError::EmptyCode)
        );
        assert!(CheatEngine::decode_for_system(SystemId::Amiga, "DFF096:0001").is_err());
        assert!(CheatEngine::decode_for_system(SystemId::Amiga, "FC0000:4E71").is_err());
        assert!(CheatEngine::decode_for_system(SystemId::Amiga, "CHIP:200000:FF").is_err());
        assert!(CheatEngine::decode_for_system(SystemId::Amiga, "FAST:A00000:FF").is_err());
        assert!(CheatEngine::decode_for_system(SystemId::Amiga, "SLOW:180000:FF").is_err());
        assert!(CheatEngine::decode_for_system(SystemId::Amiga, "3:000100:8:FF").is_err());
        assert!(CheatEngine::decode_for_system(SystemId::Amiga, "000100:8:1FF").is_err());
        assert!(CheatEngine::decode_for_system(SystemId::Amiga, "BADCODE").is_err());
    }
}
