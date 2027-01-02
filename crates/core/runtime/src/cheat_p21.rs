// SPDX-License-Identifier: MIT
//! Phase 21 clean-room cheat decoders:
//! - ColecoVision (`ColecoCheatDecoder`: Base 1 KiB Work RAM `$6000..=$7FFF` + Super Game Module
//!   32 KiB RAM `$0000..=$7FFF` on `region_id = 0`, `RAM:`/`SGM:`/`0:`, Raw RAM, 6-hex `AAAAVV`,
//!   8-hex `AAAAAAVV`, and `ROM:ADDR:VAL[=CMP]` CoW MegaCart ROM compare-and-replace patches)
//! - Atari 2600 (VCS) / Atari 7800 (ProSystem) (`AtariCheatDecoder`: Console Work RAM `region_id = 0`
//!   covering 2600 RIOT `$0080..=$00FF` and 7800 4 KiB Work RAM `$0000..=$2FFF` including the
//!   `$2800..=$2FFF` upper-2 KiB mirror, Cartridge Expansion
//!   RAM `region_id = 1` covering 7800 16 KiB SuperGame EXRAM `$4000..=$7FFF` and 2600 Superchip /
//!   CBS / E7 / DPC+ RAM, `RIOT:`/`RAM:`/`CART:`/`EXRAM:`/`0:`/`1:`, 4-hex `AAVV` 2600 RIOT
//!   shorthand, 6-hex `AAAAVV`, 8-hex `AAAAAAVV`, Raw RAM, and `ROM:ADDR:VAL[=CMP]` patches)
//! - Atari Lynx (`LynxCheatDecoder`: 64 KiB unified Main RAM `$0000..=$FFFF` on `region_id = 0`,
//!   `RAM:`/`0:`, Raw RAM, 6-hex `AAAAVV`, 8-hex `AAAAAAVV`, and `ROM:ADDR:VAL[=CMP]` patches).

use super::*;

/// ColecoVision Work RAM / Super Game Module 32 KiB RAM (`0x0000..=0x7FFF`) cheat region
/// (`region_id = 0`).
pub const COLECO_CHEAT_REGION_RAM: u8 = 0;

/// Base Z80 bus address of ColecoVision Base 1 KiB Work RAM (`$6000..=$7FFF`, mirrored 8×;
/// canonical window `$7000..=$73FF`).
pub const COLECO_BASE_RAM_BASE: u32 = 0x6000;

/// Upper inclusive Z80 bus address of ColecoVision Base 1 KiB Work RAM (`$7FFF`).
pub const COLECO_BASE_RAM_END: u32 = 0x7FFF;

/// Mask converting a ColecoVision Base Work RAM address into its 1 KiB byte offset
/// (`0x0000..=0x03FF`).
pub const COLECO_BASE_RAM_MASK: u32 = 0x03FF;

/// Upper inclusive Z80 RAM address for ColecoVision cheats (`0x0000..=0x7FFF`, covering both
/// base `$6000..=$7FFF` and Super Game Module 32 KiB expanded RAM).
pub const COLECO_RAM_MAX_ADDR: u32 = 0x7FFF;

/// Base Z80 bus address of ColecoVision Cartridge ROM (`$8000..=$FFFF`).
pub const COLECO_ROM_BASE: u32 = 0x8000;

/// Upper inclusive Cartridge ROM offset for ColecoVision CoW `ROM:` cheats (`1 MiB - 1` MegaCart).
pub const COLECO_ROM_MAX_ADDR: u32 = 0x000F_FFFF;

/// Atari 2600 RIOT (`$0080..=$00FF`) & Atari 7800 Console Work RAM (`$0000..=$2FFF`, including
/// `$2800..=$2FFF` upper-2 KiB Work RAM mirror) cheat region (`region_id = 0`).
pub const ATARI_CHEAT_REGION_RAM: u8 = 0;

/// Atari Cartridge Expansion RAM cheat region (`region_id = 1`: 7800 16 KiB SuperGame EXRAM
/// `$4000..=$7FFF` normalized to `0x0000..=0x3FFF`, and 2600 Superchip / CBS / E7 / DPC+ RAM).
pub const ATARI_CHEAT_REGION_CART_RAM: u8 = 1;

/// Base 6507 address of Atari 2600 MOS 6532 RIOT 128-byte internal RAM (`$0080..=$00FF`).
pub const ATARI_RIOT_RAM_BASE: u32 = 0x0080;

/// Upper inclusive 6507 address of Atari 2600 RIOT internal RAM (`$00FF`).
pub const ATARI_RIOT_RAM_END: u32 = 0x00FF;

/// Mask converting an Atari 2600 RIOT RAM address into a 128-byte offset (`0x00..=0x7F`).
pub const ATARI_RIOT_RAM_MASK: u32 = 0x007F;

/// Base 6502C SALLY address of Atari 7800 4 KiB Work RAM (`$1800..=$27FF`).
pub const ATARI_7800_WORK_RAM_BASE: u32 = 0x1800;

/// Upper inclusive 6502C SALLY address of Atari 7800 4 KiB Work RAM (`$27FF`).
pub const ATARI_7800_WORK_RAM_END: u32 = 0x27FF;

/// Upper inclusive Console Work RAM address for Atari 2600 / 7800 (`region_id = 0`),
/// covering the Atari 7800 `$2800..=$2FFF` upper-2 KiB Work RAM mirror.
pub const ATARI_WORK_RAM_MAX_ADDR: u32 = 0x2FFF;

/// Base 6502C SALLY address of Atari 7800 16 KiB SuperGame / EXRAM (`$4000..=$7FFF`).
pub const ATARI_CART_RAM_BASE: u32 = 0x4000;

/// Upper inclusive 6502C SALLY address of Atari 7800 16 KiB SuperGame / EXRAM (`$7FFF`).
pub const ATARI_CART_RAM_END: u32 = 0x7FFF;

/// Mask converting Atari Cartridge Expansion RAM addresses into 16 KiB offsets (`0x0000..=0x3FFF`).
pub const ATARI_CART_RAM_MASK: u32 = 0x3FFF;

/// Upper inclusive Cartridge ROM offset for Atari 2600 / 7800 CoW `ROM:` cheats (`512 KiB - 1`).
pub const ATARI_ROM_MAX_ADDR: u32 = 0x0007_FFFF;

/// Atari Lynx unified 64 KiB Main RAM (`0x0000..=0xFFFF`) cheat region (`region_id = 0`).
pub const LYNX_CHEAT_REGION_RAM: u8 = 0;

/// Upper inclusive 16-bit unified Main RAM address for Atari Lynx (`64 KiB - 1`).
pub const LYNX_RAM_MAX_ADDR: u32 = 0x0000_FFFF;

/// Upper inclusive Cartridge ROM offset for Atari Lynx CoW `ROM:` cheats (`2 MiB - 1`).
pub const LYNX_ROM_MAX_ADDR: u32 = 0x001F_FFFF;

fn decode_p21_rom_patch(
    system_name: &str,
    max_rom_addr: u32,
    addr_str: &str,
    val_str: &str,
    eq_compare: Option<(u32, usize)>,
) -> Result<CheatKind, CheatDecodeError> {
    let (addr, _) = parse_m68k_z80_hex(addr_str)?;
    if addr > max_rom_addr {
        return Err(CheatDecodeError::InvalidSyntax(format!(
            "{system_name} ROM address 0x{addr:06X} out of range (0x0000..=0x{max_rom_addr:06X})"
        )));
    }
    let (raw_val, _) = parse_m68k_z80_hex(val_str)?;
    let value = u8::try_from(raw_val).map_err(|_| {
        CheatDecodeError::InvalidSyntax(format!(
            "{system_name} ROM cheat replacement value must fit in u8 (00..=FF)"
        ))
    })?;
    let compare = match eq_compare {
        Some((raw_cmp, _)) => Some(u8::try_from(raw_cmp).map_err(|_| {
            CheatDecodeError::InvalidSyntax(format!(
                "{system_name} ROM cheat compare value must fit in u8 (00..=FF)"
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

/// Clean-room ColecoVision cheat decoder targeting Base 1 KiB Work RAM (`$6000..=$7FFF`) and
/// Super Game Module 32 KiB expanded RAM (`$0000..=$7FFF`) on `region_id = 0`
/// (`COLECO_CHEAT_REGION_RAM`), plus CoW Cartridge ROM patches (`ROM:ADDR:VAL[=CMP]`).
///
/// Supported syntaxes (case-insensitive):
/// - Raw RAM `ADDR:VAL[=CMP]`, `ADDR=VAL`, `ADDR-VAL`, `ADDR:VAL:CMP`, `ADDR:SIZE:VAL[=CMP]`
/// - Tagged RAM `RAM:ADDR:...`, `SGM:ADDR:...`, `0:ADDR:...`
/// - Contiguous 6-hex `AAAAVV` (16-bit address `0x0000..=0x7FFF` + 8-bit value) and 8-hex
///   `AAAAAAVV` (24-bit address `0x000000..=0x007FFF` + 8-bit value)
/// - Cartridge ROM compare-and-replace `ROM:ADDR:VAL[=CMP]` / `ROM:ADDR:8:VAL[=CMP]`.
#[derive(Copy, Clone, Debug, Default)]
pub struct ColecoCheatDecoder;

impl ColecoCheatDecoder {
    /// Resolves a ColecoVision Z80 RAM address (`0x0000..=0x7FFF`) into
    /// `(COLECO_CHEAT_REGION_RAM, addr)`.
    #[inline]
    pub const fn resolve_ram_address(raw_addr: u32) -> Option<(u8, u32)> {
        if raw_addr <= COLECO_RAM_MAX_ADDR {
            Some((COLECO_CHEAT_REGION_RAM, raw_addr))
        } else {
            None
        }
    }

    /// Converts a ColecoVision Base Work RAM address (`$6000..=$7FFF` or `0x0000..=0x03FF`) into
    /// its 1 KiB base RAM byte offset (`0x0000..=0x03FF`).
    #[inline]
    pub const fn base_ram_offset(addr: u32) -> u16 {
        (addr & COLECO_BASE_RAM_MASK) as u16
    }

    fn is_ram_tag(tag: &str) -> bool {
        tag.eq_ignore_ascii_case("ram") || tag.eq_ignore_ascii_case("sgm")
    }
}

impl CheatCodeDecoder for ColecoCheatDecoder {
    fn format_name(&self) -> &'static str {
        "ColecoVision Raw RAM / SGM / ROM"
    }

    fn decode(&self, code: &str) -> Result<CheatKind, CheatDecodeError> {
        let trimmed = code.trim();
        if trimmed.is_empty() {
            return Err(CheatDecodeError::EmptyCode);
        }

        let validate_addr = |raw_addr: u32| -> Result<u32, CheatDecodeError> {
            if raw_addr <= COLECO_RAM_MAX_ADDR {
                Ok(raw_addr)
            } else {
                Err(CheatDecodeError::InvalidSyntax(format!(
                    "ColecoVision RAM address 0x{raw_addr:04X} out of range (0x0000..=0x7FFF; use ROM:ADDR:VAL for cartridge ROM)"
                )))
            }
        };

        if !trimmed.contains(':') {
            if let Some((lhs, rhs)) = trimmed.split_once('=') {
                if rhs.contains('=') {
                    return Err(CheatDecodeError::InvalidSyntax(format!(
                        "invalid ColecoVision cheat '{code}': unexpected multiple '=' separators"
                    )));
                }
                let (raw_addr, _) = parse_m68k_z80_hex(lhs)?;
                let addr = validate_addr(raw_addr)?;
                let (value, v_len) = parse_m68k_z80_hex(rhs)?;
                let width = infer_width_from_hex_len(v_len)?;
                return Ok(CheatKind::RamWrite {
                    region_id: COLECO_CHEAT_REGION_RAM,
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
                    region_id: COLECO_CHEAT_REGION_RAM,
                    addr,
                    value,
                    width,
                    compare: None,
                });
            }

            if (trimmed.len() == 6 || trimmed.len() == 8)
                && trimmed.chars().all(|c| c.is_ascii_hexdigit())
            {
                let raw = u32::from_str_radix(trimmed, 16).map_err(|_| {
                    CheatDecodeError::InvalidSyntax(format!("invalid ColecoVision hex '{code}'"))
                })?;
                let raw_addr = (raw >> 8) & 0x00FF_FFFF;
                let addr = validate_addr(raw_addr)?;
                let value = raw & 0xFF;
                return Ok(CheatKind::RamWrite {
                    region_id: COLECO_CHEAT_REGION_RAM,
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
                    "invalid compare suffix in ColecoVision cheat '{code}'"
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
                    region_id: COLECO_CHEAT_REGION_RAM,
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
                    region_id: COLECO_CHEAT_REGION_RAM,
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
                decode_p21_rom_patch("ColecoVision", COLECO_ROM_MAX_ADDR, a, v, eq_compare)
            }
            [tag, a, mid, last] if tag.eq_ignore_ascii_case("rom") => {
                if let Some(width) = parse_explicit_cheat_width(mid) {
                    if width != CheatWidth::U8 {
                        return Err(CheatDecodeError::InvalidSyntax(String::from(
                            "ColecoVision ROM cheat width must be 8-bit (1/8/u8)",
                        )));
                    }
                    decode_p21_rom_patch("ColecoVision", COLECO_ROM_MAX_ADDR, a, last, eq_compare)
                } else if eq_compare.is_none() {
                    let cmp = parse_m68k_z80_hex(last)?;
                    decode_p21_rom_patch("ColecoVision", COLECO_ROM_MAX_ADDR, a, mid, Some(cmp))
                } else {
                    Err(CheatDecodeError::InvalidSyntax(format!(
                        "invalid width '{mid}' in ColecoVision ROM cheat (expected 8/1/u8)"
                    )))
                }
            }
            [tag, a] if Self::is_ram_tag(tag) => {
                let Some((value, v_len)) = eq_compare else {
                    return Err(CheatDecodeError::InvalidSyntax(format!(
                        "missing value in ColecoVision {tag} cheat '{code}'"
                    )));
                };
                let (raw_addr, _) = parse_m68k_z80_hex(a)?;
                let addr = validate_addr(raw_addr)?;
                let width = infer_width_from_hex_len(v_len)?;
                Ok(CheatKind::RamWrite {
                    region_id: COLECO_CHEAT_REGION_RAM,
                    addr,
                    value,
                    width,
                    compare: None,
                })
            }
            [tag, a, v] if Self::is_ram_tag(tag) => {
                let (raw_addr, _) = parse_m68k_z80_hex(a)?;
                let addr = validate_addr(raw_addr)?;
                let (value, v_len) = parse_m68k_z80_hex(v)?;
                let (width, compare) = match eq_compare {
                    Some((cmp, c_len)) => (infer_width_from_hex_len(v_len.max(c_len))?, Some(cmp)),
                    None => (infer_width_from_hex_len(v_len)?, None),
                };
                Ok(CheatKind::RamWrite {
                    region_id: COLECO_CHEAT_REGION_RAM,
                    addr,
                    value,
                    width,
                    compare,
                })
            }
            [tag, a, mid, last] if Self::is_ram_tag(tag) => {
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
                    region_id: COLECO_CHEAT_REGION_RAM,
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
                    region_id: COLECO_CHEAT_REGION_RAM,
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
                if region_id != COLECO_CHEAT_REGION_RAM {
                    return Err(CheatDecodeError::InvalidSyntax(format!(
                        "unsupported ColecoVision cheat region {region_id} (expected 0 = Work/SGM RAM)"
                    )));
                }
                let (raw_addr, _) = parse_m68k_z80_hex(a)?;
                let addr = validate_addr(raw_addr)?;
                decode_mid_last(addr, mid, last)
            }
            _ => Err(CheatDecodeError::InvalidSyntax(format!(
                "invalid ColecoVision cheat syntax '{code}' (expected AAAAVV, AAAA:VV[=CMP], AAAA=VV, AAAA-VV, AAAA:VV:CMP, RAM:/SGM:/0:AAAA:SIZE:VV[=CMP], or ROM:ADDR:VV[=CMP])"
            ))),
        }
    }
}

/// Clean-room Atari 2600 (VCS) & Atari 7800 (ProSystem) cheat decoder supporting:
/// - **Console Work RAM** (`region_id = 0 = ATARI_CHEAT_REGION_RAM`):
///   - Atari 2600 MOS 6532 RIOT 128-byte RAM (`$0080..=$00FF`, stack mirror `$0180..=$01FF`)
///   - Atari 7800 4 KiB Work RAM (`$1800..=$27FF`, upper mirror `$2800..=$2FFF`, zero-page/stack mirrors `$0040..=$01FF`)
/// - **Cartridge Expansion RAM** (`region_id = 1 = ATARI_CHEAT_REGION_CART_RAM`):
///   - Atari 7800 16 KiB SuperGame EXRAM (`$4000..=$7FFF`, normalized to `0x0000..=0x3FFF`)
///   - Atari 2600 Superchip / CBS FA / E7 / DPC+ Cart RAM (`0x0000..=0x3FFF` via `CART:`/`EXRAM:`/`1:`)
/// - **Cartridge ROM Compare-and-Replace** (`ROM:ADDR:VAL[=CMP]` up to 512 KiB).
///
/// Supported syntaxes (case-insensitive):
/// - 4-hex `AAVV` (Atari 2600 RIOT shorthand when `AA` is in `0x80..=0xFF`)
/// - 6-hex `AAAAVV` and 8-hex `AAAAAAVV` (auto-routed across Work RAM / Cart EXRAM)
/// - Raw RAM `ADDR:VAL[=CMP]`, `ADDR=VAL`, `ADDR-VAL`, `ADDR:VAL:CMP`, `ADDR:SIZE:VAL[=CMP]`
/// - Tagged forms `RIOT:`, `RAM:`, `CART:`, `EXRAM:`, `0:`, `1:`, and `ROM:`.
#[derive(Copy, Clone, Debug, Default)]
pub struct AtariCheatDecoder;

impl AtariCheatDecoder {
    /// Routes a 6507 / 6502C physical bus address into `(region_id, addr)`:
    /// - `0x0000..=0x2FFF` -> `(ATARI_CHEAT_REGION_RAM, raw_addr)`
    /// - `0x4000..=0x7FFF` -> `(ATARI_CHEAT_REGION_CART_RAM, raw_addr - 0x4000)`
    #[inline]
    pub const fn resolve_bus_address(raw_addr: u32) -> Option<(u8, u32)> {
        if raw_addr <= ATARI_WORK_RAM_MAX_ADDR {
            Some((ATARI_CHEAT_REGION_RAM, raw_addr))
        } else if raw_addr >= ATARI_CART_RAM_BASE && raw_addr <= ATARI_CART_RAM_END {
            Some((ATARI_CHEAT_REGION_CART_RAM, raw_addr - ATARI_CART_RAM_BASE))
        } else {
            None
        }
    }

    /// Resolves an Atari 2600 RIOT RAM address (`$0080..=$00FF`, stack mirror `$0180..=$01FF`,
    /// or 0-based 128-byte offset `$00..=$7F`) into canonical RIOT address `$0080..=$00FF`.
    #[inline]
    pub const fn resolve_riot_address(raw_addr: u32) -> Option<u32> {
        if raw_addr >= ATARI_RIOT_RAM_BASE && raw_addr <= ATARI_RIOT_RAM_END {
            Some(raw_addr)
        } else if raw_addr >= 0x0180 && raw_addr <= 0x01FF {
            Some(raw_addr - 0x0100)
        } else if raw_addr <= ATARI_RIOT_RAM_MASK {
            Some(ATARI_RIOT_RAM_BASE + raw_addr)
        } else {
            None
        }
    }

    /// Resolves an Atari Cartridge Expansion RAM bus address (`$4000..=$7FFF`) or 0-based offset
    /// (`$0000..=$3FFF`) into a 0-based offset (`0x0000..=0x3FFF`).
    #[inline]
    pub const fn resolve_cart_ram_address(raw_addr: u32) -> Option<u32> {
        if raw_addr >= ATARI_CART_RAM_BASE && raw_addr <= ATARI_CART_RAM_END {
            Some(raw_addr - ATARI_CART_RAM_BASE)
        } else if raw_addr <= ATARI_CART_RAM_MASK {
            Some(raw_addr)
        } else {
            None
        }
    }

    fn resolve_for_region(region_id: u8, raw_addr: u32) -> Result<(u8, u32), CheatDecodeError> {
        match region_id {
            ATARI_CHEAT_REGION_RAM => {
                if raw_addr <= ATARI_WORK_RAM_MAX_ADDR {
                    Ok((ATARI_CHEAT_REGION_RAM, raw_addr))
                } else {
                    Err(CheatDecodeError::InvalidSyntax(format!(
                        "Atari Work RAM address 0x{raw_addr:04X} out of range (0x0000..=0x2FFF)"
                    )))
                }
            }
            ATARI_CHEAT_REGION_CART_RAM => Self::resolve_cart_ram_address(raw_addr)
                .map(|off| (ATARI_CHEAT_REGION_CART_RAM, off))
                .ok_or_else(|| {
                    CheatDecodeError::InvalidSyntax(format!(
                        "Atari Cart RAM address 0x{raw_addr:04X} out of range (0x4000..=0x7FFF or 0x0000..=0x3FFF)"
                    ))
                }),
            other => Err(CheatDecodeError::InvalidSyntax(format!(
                "unsupported Atari cheat region {other} (expected 0 = Work/RIOT RAM or 1 = Cart EXRAM)"
            ))),
        }
    }

    fn is_named_ram_tag(tag: &str) -> bool {
        tag.eq_ignore_ascii_case("ram")
            || tag.eq_ignore_ascii_case("riot")
            || tag.eq_ignore_ascii_case("cart")
            || tag.eq_ignore_ascii_case("exram")
    }

    fn resolve_named_tag(tag: &str, raw_addr: u32) -> Result<(u8, u32), CheatDecodeError> {
        if tag.eq_ignore_ascii_case("riot") {
            Self::resolve_riot_address(raw_addr)
                .map(|a| (ATARI_CHEAT_REGION_RAM, a))
                .ok_or_else(|| {
                    CheatDecodeError::InvalidSyntax(format!(
                        "Atari 2600 RIOT RAM address 0x{raw_addr:04X} out of range (0x0080..=0x00FF, 0x0180..=0x01FF, or 0x00..=0x7F)"
                    ))
                })
        } else if tag.eq_ignore_ascii_case("cart") || tag.eq_ignore_ascii_case("exram") {
            Self::resolve_for_region(ATARI_CHEAT_REGION_CART_RAM, raw_addr)
        } else if tag.eq_ignore_ascii_case("ram") {
            Self::resolve_bus_address(raw_addr).ok_or_else(|| {
                CheatDecodeError::InvalidSyntax(format!(
                    "Atari RAM address 0x{raw_addr:04X} out of Work RAM (0x0000..=0x2FFF) and Cart EXRAM (0x4000..=0x7FFF) ranges"
                ))
            })
        } else {
            Err(CheatDecodeError::InvalidSyntax(format!(
                "unsupported Atari cheat tag '{tag}' (expected RAM, RIOT, CART, EXRAM, or ROM)"
            )))
        }
    }

    fn parse_short_region_tag(tag: &str) -> Option<u8> {
        match tag {
            "0" => Some(ATARI_CHEAT_REGION_RAM),
            "1" => Some(ATARI_CHEAT_REGION_CART_RAM),
            _ => None,
        }
    }
}

impl CheatCodeDecoder for AtariCheatDecoder {
    fn format_name(&self) -> &'static str {
        "Atari 2600/7800 Raw RAM / RIOT / Cart EXRAM / ROM"
    }

    fn decode(&self, code: &str) -> Result<CheatKind, CheatDecodeError> {
        let trimmed = code.trim();
        if trimmed.is_empty() {
            return Err(CheatDecodeError::EmptyCode);
        }

        let resolve_bus = |raw_addr: u32| -> Result<(u8, u32), CheatDecodeError> {
            Self::resolve_bus_address(raw_addr).ok_or_else(|| {
                CheatDecodeError::InvalidSyntax(format!(
                    "Atari bus address 0x{raw_addr:04X} out of Work RAM (0x0000..=0x2FFF) and Cart EXRAM (0x4000..=0x7FFF) ranges (use ROM:ADDR:VAL for cartridge ROM)"
                ))
            })
        };

        if !trimmed.contains(':') {
            if let Some((lhs, rhs)) = trimmed.split_once('=') {
                if rhs.contains('=') {
                    return Err(CheatDecodeError::InvalidSyntax(format!(
                        "invalid Atari cheat '{code}': unexpected multiple '=' separators"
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

            // 4-hex Atari 2600 RIOT shorthand `AAVV` (`AA` in `0x80..=0xFF`).
            if trimmed.len() == 4 && trimmed.chars().all(|c| c.is_ascii_hexdigit()) {
                let raw = u32::from_str_radix(trimmed, 16).map_err(|_| {
                    CheatDecodeError::InvalidSyntax(format!("invalid Atari hex '{code}'"))
                })?;
                let raw_addr = (raw >> 8) & 0xFF;
                if !(ATARI_RIOT_RAM_BASE..=ATARI_RIOT_RAM_END).contains(&raw_addr) {
                    return Err(CheatDecodeError::InvalidSyntax(format!(
                        "Atari 2600 4-hex RIOT address 0x{raw_addr:02X} out of range (0x80..=0xFF)"
                    )));
                }
                let value = raw & 0xFF;
                return Ok(CheatKind::RamWrite {
                    region_id: ATARI_CHEAT_REGION_RAM,
                    addr: raw_addr,
                    value,
                    width: CheatWidth::U8,
                    compare: None,
                });
            }

            // 6-hex `AAAAVV` or 8-hex `AAAAAAVV` shorthand auto-routed across Work / Cart RAM.
            if (trimmed.len() == 6 || trimmed.len() == 8)
                && trimmed.chars().all(|c| c.is_ascii_hexdigit())
            {
                let raw = u32::from_str_radix(trimmed, 16).map_err(|_| {
                    CheatDecodeError::InvalidSyntax(format!("invalid Atari hex '{code}'"))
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

        let (main_part, eq_compare) = if let Some((lhs, rhs)) = trimmed.split_once('=') {
            if rhs.contains('=') || rhs.contains(':') {
                return Err(CheatDecodeError::InvalidSyntax(format!(
                    "invalid compare suffix in Atari cheat '{code}'"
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
                decode_p21_rom_patch("Atari", ATARI_ROM_MAX_ADDR, a, v, eq_compare)
            }
            [tag, a, mid, last] if tag.eq_ignore_ascii_case("rom") => {
                if let Some(width) = parse_explicit_cheat_width(mid) {
                    if width != CheatWidth::U8 {
                        return Err(CheatDecodeError::InvalidSyntax(String::from(
                            "Atari ROM cheat width must be 8-bit (1/8/u8)",
                        )));
                    }
                    decode_p21_rom_patch("Atari", ATARI_ROM_MAX_ADDR, a, last, eq_compare)
                } else if eq_compare.is_none() {
                    let cmp = parse_m68k_z80_hex(last)?;
                    decode_p21_rom_patch("Atari", ATARI_ROM_MAX_ADDR, a, mid, Some(cmp))
                } else {
                    Err(CheatDecodeError::InvalidSyntax(format!(
                        "invalid width '{mid}' in Atari ROM cheat (expected 8/1/u8)"
                    )))
                }
            }
            [tag, a] if Self::is_named_ram_tag(tag) => {
                let Some((value, v_len)) = eq_compare else {
                    return Err(CheatDecodeError::InvalidSyntax(format!(
                        "missing value in Atari {tag} cheat '{code}'"
                    )));
                };
                let (raw_addr, _) = parse_m68k_z80_hex(a)?;
                let (region_id, addr) = Self::resolve_named_tag(tag, raw_addr)?;
                let width = infer_width_from_hex_len(v_len)?;
                Ok(CheatKind::RamWrite {
                    region_id,
                    addr,
                    value,
                    width,
                    compare: None,
                })
            }
            [tag, a, v] if Self::is_named_ram_tag(tag) => {
                let (raw_addr, _) = parse_m68k_z80_hex(a)?;
                let (region_id, addr) = Self::resolve_named_tag(tag, raw_addr)?;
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
            [tag, a, mid, last] if Self::is_named_ram_tag(tag) => {
                let (raw_addr, _) = parse_m68k_z80_hex(a)?;
                let (region_id, addr) = Self::resolve_named_tag(tag, raw_addr)?;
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
                "invalid Atari cheat syntax '{code}' (expected AAVV, AAAAVV, ADDR:VAL[=CMP], ADDR=VAL, ADDR-VAL, RIOT:/RAM:/CART:/EXRAM:/0:/1: tagged forms, or ROM:ADDR:VAL[=CMP])"
            ))),
        }
    }
}

/// Clean-room Atari Lynx cheat decoder targeting unified 64 KiB Main RAM (`$0000..=$FFFF`,
/// `region_id = 0 = LYNX_CHEAT_REGION_RAM`), plus CoW Cartridge ROM compare-and-replace patches
/// (`ROM:ADDR:VAL[=CMP]` up to 2 MiB).
///
/// Supported syntaxes (case-insensitive):
/// - Contiguous 6-hex `AAAAVV` (16-bit RAM address + 8-bit value) and 8-hex `AAAAAAVV`
/// - Raw RAM `ADDR:VAL[=CMP]`, `ADDR=VAL`, `ADDR-VAL`, `ADDR:VAL:CMP`, `ADDR:SIZE:VAL[=CMP]`
/// - Tagged RAM `RAM:ADDR:...`, `0:ADDR:...`
/// - Cartridge ROM `ROM:ADDR:VAL[=CMP]` / `ROM:ADDR:8:VAL[=CMP]`.
#[derive(Copy, Clone, Debug, Default)]
pub struct LynxCheatDecoder;

impl LynxCheatDecoder {
    /// Resolves an Atari Lynx 16-bit unified RAM address (`0x0000..=0xFFFF`) into
    /// `(LYNX_CHEAT_REGION_RAM, addr)`.
    #[inline]
    pub const fn resolve_ram_address(raw_addr: u32) -> Option<(u8, u32)> {
        if raw_addr <= LYNX_RAM_MAX_ADDR {
            Some((LYNX_CHEAT_REGION_RAM, raw_addr))
        } else {
            None
        }
    }
}

impl CheatCodeDecoder for LynxCheatDecoder {
    fn format_name(&self) -> &'static str {
        "Atari Lynx Raw RAM / ROM"
    }

    fn decode(&self, code: &str) -> Result<CheatKind, CheatDecodeError> {
        let trimmed = code.trim();
        if trimmed.is_empty() {
            return Err(CheatDecodeError::EmptyCode);
        }

        let validate_addr = |raw_addr: u32| -> Result<u32, CheatDecodeError> {
            if raw_addr <= LYNX_RAM_MAX_ADDR {
                Ok(raw_addr)
            } else {
                Err(CheatDecodeError::InvalidSyntax(format!(
                    "Atari Lynx RAM address 0x{raw_addr:04X} out of range (0x0000..=0xFFFF, 64 KiB unified RAM)"
                )))
            }
        };

        if !trimmed.contains(':') {
            if let Some((lhs, rhs)) = trimmed.split_once('=') {
                if rhs.contains('=') {
                    return Err(CheatDecodeError::InvalidSyntax(format!(
                        "invalid Atari Lynx cheat '{code}': unexpected multiple '=' separators"
                    )));
                }
                let (raw_addr, _) = parse_m68k_z80_hex(lhs)?;
                let addr = validate_addr(raw_addr)?;
                let (value, v_len) = parse_m68k_z80_hex(rhs)?;
                let width = infer_width_from_hex_len(v_len)?;
                return Ok(CheatKind::RamWrite {
                    region_id: LYNX_CHEAT_REGION_RAM,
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
                    region_id: LYNX_CHEAT_REGION_RAM,
                    addr,
                    value,
                    width,
                    compare: None,
                });
            }

            if (trimmed.len() == 6 || trimmed.len() == 8)
                && trimmed.chars().all(|c| c.is_ascii_hexdigit())
            {
                let raw = u32::from_str_radix(trimmed, 16).map_err(|_| {
                    CheatDecodeError::InvalidSyntax(format!("invalid Atari Lynx hex '{code}'"))
                })?;
                let raw_addr = (raw >> 8) & 0x00FF_FFFF;
                let addr = validate_addr(raw_addr)?;
                let value = raw & 0xFF;
                return Ok(CheatKind::RamWrite {
                    region_id: LYNX_CHEAT_REGION_RAM,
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
                    "invalid compare suffix in Atari Lynx cheat '{code}'"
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
                    region_id: LYNX_CHEAT_REGION_RAM,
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
                    region_id: LYNX_CHEAT_REGION_RAM,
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
                decode_p21_rom_patch("Atari Lynx", LYNX_ROM_MAX_ADDR, a, v, eq_compare)
            }
            [tag, a, mid, last] if tag.eq_ignore_ascii_case("rom") => {
                if let Some(width) = parse_explicit_cheat_width(mid) {
                    if width != CheatWidth::U8 {
                        return Err(CheatDecodeError::InvalidSyntax(String::from(
                            "Atari Lynx ROM cheat width must be 8-bit (1/8/u8)",
                        )));
                    }
                    decode_p21_rom_patch("Atari Lynx", LYNX_ROM_MAX_ADDR, a, last, eq_compare)
                } else if eq_compare.is_none() {
                    let cmp = parse_m68k_z80_hex(last)?;
                    decode_p21_rom_patch("Atari Lynx", LYNX_ROM_MAX_ADDR, a, mid, Some(cmp))
                } else {
                    Err(CheatDecodeError::InvalidSyntax(format!(
                        "invalid width '{mid}' in Atari Lynx ROM cheat (expected 8/1/u8)"
                    )))
                }
            }
            [tag, a] if tag.eq_ignore_ascii_case("ram") => {
                let Some((value, v_len)) = eq_compare else {
                    return Err(CheatDecodeError::InvalidSyntax(format!(
                        "missing value in Atari Lynx RAM cheat '{code}'"
                    )));
                };
                let (raw_addr, _) = parse_m68k_z80_hex(a)?;
                let addr = validate_addr(raw_addr)?;
                let width = infer_width_from_hex_len(v_len)?;
                Ok(CheatKind::RamWrite {
                    region_id: LYNX_CHEAT_REGION_RAM,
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
                    region_id: LYNX_CHEAT_REGION_RAM,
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
                    region_id: LYNX_CHEAT_REGION_RAM,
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
                    region_id: LYNX_CHEAT_REGION_RAM,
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
                if region_id != LYNX_CHEAT_REGION_RAM {
                    return Err(CheatDecodeError::InvalidSyntax(format!(
                        "unsupported Atari Lynx cheat region {region_id} (expected 0 = 64 KiB Main RAM)"
                    )));
                }
                let (raw_addr, _) = parse_m68k_z80_hex(a)?;
                let addr = validate_addr(raw_addr)?;
                decode_mid_last(addr, mid, last)
            }
            _ => Err(CheatDecodeError::InvalidSyntax(format!(
                "invalid Atari Lynx cheat syntax '{code}' (expected AAAAVV, AAAA:VV[=CMP], AAAA=VV, AAAA-VV, AAAA:VV:CMP, RAM:/0:AAAA:SIZE:VV[=CMP], or ROM:ADDR:VV[=CMP])"
            ))),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn coleco_cheat_decoder_base_sgm_rom_and_engine_application() {
        assert_eq!(
            ColecoCheatDecoder.format_name(),
            "ColecoVision Raw RAM / SGM / ROM"
        );
        assert_eq!(
            ColecoCheatDecoder::resolve_ram_address(0x0000),
            Some((COLECO_CHEAT_REGION_RAM, 0x0000))
        );
        assert_eq!(
            ColecoCheatDecoder::resolve_ram_address(0x73FF),
            Some((COLECO_CHEAT_REGION_RAM, 0x73FF))
        );
        assert_eq!(
            ColecoCheatDecoder::resolve_ram_address(0x7FFF),
            Some((COLECO_CHEAT_REGION_RAM, 0x7FFF))
        );
        assert_eq!(ColecoCheatDecoder::resolve_ram_address(0x8000), None);
        assert_eq!(ColecoCheatDecoder::base_ram_offset(0x702A), 0x002A);
        assert_eq!(ColecoCheatDecoder::base_ram_offset(0x642A), 0x002A);

        // 1. Base RAM, SGM RAM, 6-hex/8-hex, tagged, and ROM compare-and-replace.
        assert_eq!(
            ColecoCheatDecoder.decode("7020:09").unwrap(),
            CheatKind::RamWrite {
                region_id: COLECO_CHEAT_REGION_RAM,
                addr: 0x7020,
                value: 0x09,
                width: CheatWidth::U8,
                compare: None,
            }
        );
        assert_eq!(
            ColecoCheatDecoder.decode("702009").unwrap(),
            CheatKind::RamWrite {
                region_id: COLECO_CHEAT_REGION_RAM,
                addr: 0x7020,
                value: 0x09,
                width: CheatWidth::U8,
                compare: None,
            }
        );
        assert_eq!(
            ColecoCheatDecoder.decode("00702005").unwrap(),
            CheatKind::RamWrite {
                region_id: COLECO_CHEAT_REGION_RAM,
                addr: 0x7020,
                value: 0x05,
                width: CheatWidth::U8,
                compare: None,
            }
        );
        assert_eq!(
            ColecoCheatDecoder.decode("SGM:2040:16:03E7=0005").unwrap(),
            CheatKind::RamWrite {
                region_id: COLECO_CHEAT_REGION_RAM,
                addr: 0x2040,
                value: 0x03E7,
                width: CheatWidth::U16,
                compare: Some(0x0005),
            }
        );
        assert_eq!(
            ColecoCheatDecoder.decode("RAM:$7100=42").unwrap(),
            CheatKind::RamWrite {
                region_id: COLECO_CHEAT_REGION_RAM,
                addr: 0x7100,
                value: 0x42,
                width: CheatWidth::U8,
                compare: None,
            }
        );
        assert_eq!(
            ColecoCheatDecoder.decode("0:7050:8:FF=01").unwrap(),
            CheatKind::RamWrite {
                region_id: COLECO_CHEAT_REGION_RAM,
                addr: 0x7050,
                value: 0xFF,
                width: CheatWidth::U8,
                compare: Some(0x01),
            }
        );
        assert_eq!(
            ColecoCheatDecoder.decode("7050-1234").unwrap(),
            CheatKind::RamWrite {
                region_id: COLECO_CHEAT_REGION_RAM,
                addr: 0x7050,
                value: 0x1234,
                width: CheatWidth::U16,
                compare: None,
            }
        );
        assert_eq!(
            ColecoCheatDecoder.decode("7050:AA:55").unwrap(),
            CheatKind::RamWrite {
                region_id: COLECO_CHEAT_REGION_RAM,
                addr: 0x7050,
                value: 0xAA,
                width: CheatWidth::U8,
                compare: Some(0x55),
            }
        );
        assert_eq!(
            ColecoCheatDecoder.decode("ROM:8123:00=3D").unwrap(),
            CheatKind::RomCompareReplace {
                addr: 0x8123,
                value: 0x00,
                compare: Some(0x3D),
            }
        );
        assert_eq!(
            ColecoCheatDecoder.decode("ROM:014000:8:C9").unwrap(),
            CheatKind::RomCompareReplace {
                addr: 0x01_4000,
                value: 0xC9,
                compare: None,
            }
        );

        // 2. CheatEngine integration & Z80 little-endian RAM application.
        let mut engine = CheatEngine::new();
        engine
            .parse_and_add(SystemId::Coleco, "Lives", "702009")
            .unwrap();
        engine
            .parse_and_add(SystemId::Coleco, "SGM Score", "SGM:2040:16:270F=000A")
            .unwrap();
        engine
            .parse_and_add(SystemId::Coleco, "ROM NOP", "ROM:8010:00=3D")
            .unwrap();
        assert_ne!(engine.active_table_hash(), [0u8; 32]);

        let mut sgm_ram = vec![0u8; 0x8000];
        sgm_ram[0x2040..0x2042].copy_from_slice(&10u16.to_le_bytes());
        let applied = engine.apply_frame_ram_cheats(
            &mut sgm_ram,
            |buf, reg, addr, width| {
                if reg != COLECO_CHEAT_REGION_RAM {
                    return None;
                }
                let off = addr as usize;
                let n = width.byte_len();
                let mut raw = [0u8; 4];
                raw[..n].copy_from_slice(buf.get(off..off + n)?);
                Some(u32::from_le_bytes(raw))
            },
            |buf, reg, addr, val, width| {
                if reg == COLECO_CHEAT_REGION_RAM {
                    let off = addr as usize;
                    let n = width.byte_len();
                    if off + n <= buf.len() {
                        buf[off..off + n].copy_from_slice(&val.to_le_bytes()[..n]);
                    }
                }
            },
        );
        assert_eq!(applied, 2);
        assert_eq!(sgm_ram[0x7020], 9);
        assert_eq!(&sgm_ram[0x2040..0x2042], &0x270Fu16.to_le_bytes());

        // 3. Error & boundary checks.
        assert_eq!(
            CheatEngine::decode_for_system(SystemId::Coleco, "   "),
            Err(CheatDecodeError::EmptyCode)
        );
        assert!(CheatEngine::decode_for_system(SystemId::Coleco, "8000:FF").is_err());
        assert!(CheatEngine::decode_for_system(SystemId::Coleco, "1:7000:8:FF").is_err());
        assert!(CheatEngine::decode_for_system(SystemId::Coleco, "ROM:8000:16:1234").is_err());
        assert!(CheatEngine::decode_for_system(SystemId::Coleco, "ROM:100000:00").is_err());
        assert!(CheatEngine::decode_for_system(SystemId::Coleco, "BAD").is_err());
    }

    #[test]
    fn atari_cheat_decoder_2600_riot_7800_work_cart_rom_and_engine_application() {
        assert_eq!(
            AtariCheatDecoder.format_name(),
            "Atari 2600/7800 Raw RAM / RIOT / Cart EXRAM / ROM"
        );
        assert_eq!(
            AtariCheatDecoder::resolve_bus_address(0x0080),
            Some((ATARI_CHEAT_REGION_RAM, 0x0080))
        );
        assert_eq!(
            AtariCheatDecoder::resolve_bus_address(0x27FF),
            Some((ATARI_CHEAT_REGION_RAM, 0x27FF))
        );
        // P21C-06: Atari 7800 upper Work RAM mirror `$2800..=$2FFF` is valid in Region 0.
        assert_eq!(
            AtariCheatDecoder::resolve_bus_address(0x2800),
            Some((ATARI_CHEAT_REGION_RAM, 0x2800))
        );
        assert_eq!(
            AtariCheatDecoder::resolve_bus_address(0x2FFF),
            Some((ATARI_CHEAT_REGION_RAM, 0x2FFF))
        );
        assert_eq!(AtariCheatDecoder::resolve_bus_address(0x3000), None);
        assert_eq!(AtariCheatDecoder::resolve_bus_address(0x3FFF), None);
        assert_eq!(
            AtariCheatDecoder::resolve_bus_address(0x4000),
            Some((ATARI_CHEAT_REGION_CART_RAM, 0x0000))
        );
        assert_eq!(
            AtariCheatDecoder::resolve_bus_address(0x7FFF),
            Some((ATARI_CHEAT_REGION_CART_RAM, 0x3FFF))
        );
        assert_eq!(AtariCheatDecoder::resolve_bus_address(0x8000), None);

        assert_eq!(
            AtariCheatDecoder::resolve_riot_address(0x0080),
            Some(0x0080)
        );
        assert_eq!(
            AtariCheatDecoder::resolve_riot_address(0x01A4),
            Some(0x00A4)
        );
        assert_eq!(
            AtariCheatDecoder::resolve_riot_address(0x0024),
            Some(0x00A4)
        );
        assert_eq!(AtariCheatDecoder::resolve_riot_address(0x0200), None);

        // 1. Atari 2600 4-hex RIOT shorthand, RIOT: tag, 6-hex/8-hex, 7800 Work & Cart EXRAM.
        assert_eq!(
            AtariCheatDecoder.decode("A409").unwrap(),
            CheatKind::RamWrite {
                region_id: ATARI_CHEAT_REGION_RAM,
                addr: 0x00A4,
                value: 0x09,
                width: CheatWidth::U8,
                compare: None,
            }
        );
        assert_eq!(
            AtariCheatDecoder.decode("RIOT:01A4:05").unwrap(),
            CheatKind::RamWrite {
                region_id: ATARI_CHEAT_REGION_RAM,
                addr: 0x00A4,
                value: 0x05,
                width: CheatWidth::U8,
                compare: None,
            }
        );
        assert_eq!(
            AtariCheatDecoder.decode("182003").unwrap(),
            CheatKind::RamWrite {
                region_id: ATARI_CHEAT_REGION_RAM,
                addr: 0x1820,
                value: 0x03,
                width: CheatWidth::U8,
                compare: None,
            }
        );
        assert_eq!(
            AtariCheatDecoder.decode("004050FF").unwrap(),
            CheatKind::RamWrite {
                region_id: ATARI_CHEAT_REGION_CART_RAM,
                addr: 0x0050,
                value: 0xFF,
                width: CheatWidth::U8,
                compare: None,
            }
        );
        assert_eq!(
            AtariCheatDecoder.decode("EXRAM:0100:16:1234=0001").unwrap(),
            CheatKind::RamWrite {
                region_id: ATARI_CHEAT_REGION_CART_RAM,
                addr: 0x0100,
                value: 0x1234,
                width: CheatWidth::U16,
                compare: Some(0x0001),
            }
        );
        assert_eq!(
            AtariCheatDecoder.decode("CART:4010=99").unwrap(),
            CheatKind::RamWrite {
                region_id: ATARI_CHEAT_REGION_CART_RAM,
                addr: 0x0010,
                value: 0x99,
                width: CheatWidth::U8,
                compare: None,
            }
        );
        assert_eq!(
            AtariCheatDecoder.decode("1:0010:8:77=11").unwrap(),
            CheatKind::RamWrite {
                region_id: ATARI_CHEAT_REGION_CART_RAM,
                addr: 0x0010,
                value: 0x77,
                width: CheatWidth::U8,
                compare: Some(0x11),
            }
        );
        assert_eq!(
            AtariCheatDecoder.decode("$1900-CAFE").unwrap(),
            CheatKind::RamWrite {
                region_id: ATARI_CHEAT_REGION_RAM,
                addr: 0x1900,
                value: 0xCAFE,
                width: CheatWidth::U16,
                compare: None,
            }
        );
        assert_eq!(
            AtariCheatDecoder.decode("ROM:F012:EA=C6").unwrap(),
            CheatKind::RomCompareReplace {
                addr: 0xF012,
                value: 0xEA,
                compare: Some(0xC6),
            }
        );
        // P21C-06: Atari 7800 Work RAM mirror `$2800..=$2FFF` accepted across all syntaxes.
        assert_eq!(
            AtariCheatDecoder.decode("2800:42").unwrap(),
            CheatKind::RamWrite {
                region_id: ATARI_CHEAT_REGION_RAM,
                addr: 0x2800,
                value: 0x42,
                width: CheatWidth::U8,
                compare: None,
            }
        );
        assert_eq!(
            AtariCheatDecoder.decode("2FFF:AA=55").unwrap(),
            CheatKind::RamWrite {
                region_id: ATARI_CHEAT_REGION_RAM,
                addr: 0x2FFF,
                value: 0xAA,
                width: CheatWidth::U8,
                compare: Some(0x55),
            }
        );
        assert_eq!(
            AtariCheatDecoder.decode("281042").unwrap(),
            CheatKind::RamWrite {
                region_id: ATARI_CHEAT_REGION_RAM,
                addr: 0x2810,
                value: 0x42,
                width: CheatWidth::U8,
                compare: None,
            }
        );
        assert_eq!(
            AtariCheatDecoder.decode("RAM:2800:16:1234").unwrap(),
            CheatKind::RamWrite {
                region_id: ATARI_CHEAT_REGION_RAM,
                addr: 0x2800,
                value: 0x1234,
                width: CheatWidth::U16,
                compare: None,
            }
        );
        assert_eq!(
            AtariCheatDecoder.decode("0:2FFF:8:7F").unwrap(),
            CheatKind::RamWrite {
                region_id: ATARI_CHEAT_REGION_RAM,
                addr: 0x2FFF,
                value: 0x7F,
                width: CheatWidth::U8,
                compare: None,
            }
        );

        // 2. CheatEngine integration across Work/RIOT RAM (incl. $2800..=$2FFF mirror) + Cart EXRAM.
        let mut engine = CheatEngine::new();
        engine
            .parse_and_add(SystemId::Atari, "2600 Lives", "8005")
            .unwrap();
        engine
            .parse_and_add(SystemId::Atari, "7800 Work", "1804:16:03E7=0002")
            .unwrap();
        engine
            .parse_and_add(SystemId::Atari, "7800 Work Mirror", "2800:42")
            .unwrap();
        engine
            .parse_and_add(SystemId::Atari, "7800 EXRAM", "4020:AA")
            .unwrap();
        assert_ne!(engine.active_table_hash(), [0u8; 32]);

        let mut mem = (vec![0u8; 0x3000], vec![0u8; 0x4000]);
        mem.0[0x1804..0x1806].copy_from_slice(&2u16.to_le_bytes());
        let applied = engine.apply_frame_ram_cheats(
            &mut mem,
            |(work, cart), reg, addr, width| {
                let buf = match reg {
                    ATARI_CHEAT_REGION_RAM => work.as_slice(),
                    ATARI_CHEAT_REGION_CART_RAM => cart.as_slice(),
                    _ => return None,
                };
                let off = addr as usize;
                let n = width.byte_len();
                let mut raw = [0u8; 4];
                raw[..n].copy_from_slice(buf.get(off..off + n)?);
                Some(u32::from_le_bytes(raw))
            },
            |(work, cart), reg, addr, val, width| {
                let buf = match reg {
                    ATARI_CHEAT_REGION_RAM => work.as_mut_slice(),
                    ATARI_CHEAT_REGION_CART_RAM => cart.as_mut_slice(),
                    _ => return,
                };
                let off = addr as usize;
                let n = width.byte_len();
                if off + n <= buf.len() {
                    buf[off..off + n].copy_from_slice(&val.to_le_bytes()[..n]);
                }
            },
        );
        assert_eq!(applied, 4);
        assert_eq!(mem.0[0x0080], 5);
        assert_eq!(&mem.0[0x1804..0x1806], &0x03E7u16.to_le_bytes());
        assert_eq!(mem.0[0x2800], 0x42);
        assert_eq!(mem.1[0x0020], 0xAA);

        // 3. Error & boundary checks.
        assert_eq!(
            CheatEngine::decode_for_system(SystemId::Atari, ""),
            Err(CheatDecodeError::EmptyCode)
        );
        assert!(CheatEngine::decode_for_system(SystemId::Atari, "0005").is_err());
        assert!(CheatEngine::decode_for_system(SystemId::Atari, "3000:FF").is_err());
        assert!(CheatEngine::decode_for_system(SystemId::Atari, "RAM:3000:42").is_err());
        assert!(CheatEngine::decode_for_system(SystemId::Atari, "0:3000:8:42").is_err());
        assert!(CheatEngine::decode_for_system(SystemId::Atari, "8000:FF").is_err());
        assert!(CheatEngine::decode_for_system(SystemId::Atari, "RIOT:0200:FF").is_err());
        assert!(CheatEngine::decode_for_system(SystemId::Atari, "CART:8000:FF").is_err());
        assert!(CheatEngine::decode_for_system(SystemId::Atari, "2:0080:8:FF").is_err());
        assert!(CheatEngine::decode_for_system(SystemId::Atari, "ROM:080000:EA").is_err());
    }

    #[test]
    fn lynx_cheat_decoder_unified_ram_rom_and_engine_application() {
        assert_eq!(LynxCheatDecoder.format_name(), "Atari Lynx Raw RAM / ROM");
        assert_eq!(
            LynxCheatDecoder::resolve_ram_address(0x0000),
            Some((LYNX_CHEAT_REGION_RAM, 0x0000))
        );
        assert_eq!(
            LynxCheatDecoder::resolve_ram_address(0xFFFF),
            Some((LYNX_CHEAT_REGION_RAM, 0xFFFF))
        );
        assert_eq!(LynxCheatDecoder::resolve_ram_address(0x1_0000), None);

        // 1. 6-hex/8-hex, Raw RAM, RAM:/0:, and ROM compare-and-replace.
        assert_eq!(
            LynxCheatDecoder.decode("020009").unwrap(),
            CheatKind::RamWrite {
                region_id: LYNX_CHEAT_REGION_RAM,
                addr: 0x0200,
                value: 0x09,
                width: CheatWidth::U8,
                compare: None,
            }
        );
        assert_eq!(
            LynxCheatDecoder.decode("002400FF").unwrap(),
            CheatKind::RamWrite {
                region_id: LYNX_CHEAT_REGION_RAM,
                addr: 0x2400,
                value: 0xFF,
                width: CheatWidth::U8,
                compare: None,
            }
        );
        assert_eq!(
            LynxCheatDecoder.decode("RAM:0300:16:1388=0064").unwrap(),
            CheatKind::RamWrite {
                region_id: LYNX_CHEAT_REGION_RAM,
                addr: 0x0300,
                value: 0x1388,
                width: CheatWidth::U16,
                compare: Some(0x0064),
            }
        );
        assert_eq!(
            LynxCheatDecoder.decode("0:0400:8:EA=CE").unwrap(),
            CheatKind::RamWrite {
                region_id: LYNX_CHEAT_REGION_RAM,
                addr: 0x0400,
                value: 0xEA,
                width: CheatWidth::U8,
                compare: Some(0xCE),
            }
        );
        assert_eq!(
            LynxCheatDecoder.decode("$0500=7F").unwrap(),
            CheatKind::RamWrite {
                region_id: LYNX_CHEAT_REGION_RAM,
                addr: 0x0500,
                value: 0x7F,
                width: CheatWidth::U8,
                compare: None,
            }
        );
        assert_eq!(
            LynxCheatDecoder.decode("0x0600-CAFE").unwrap(),
            CheatKind::RamWrite {
                region_id: LYNX_CHEAT_REGION_RAM,
                addr: 0x0600,
                value: 0xCAFE,
                width: CheatWidth::U16,
                compare: None,
            }
        );
        assert_eq!(
            LynxCheatDecoder.decode("0700:AA:55").unwrap(),
            CheatKind::RamWrite {
                region_id: LYNX_CHEAT_REGION_RAM,
                addr: 0x0700,
                value: 0xAA,
                width: CheatWidth::U8,
                compare: Some(0x55),
            }
        );
        assert_eq!(
            LynxCheatDecoder.decode("ROM:010200:EA=CE").unwrap(),
            CheatKind::RomCompareReplace {
                addr: 0x01_0200,
                value: 0xEA,
                compare: Some(0xCE),
            }
        );

        // 2. CheatEngine integration & 65SC02 little-endian 64 KiB RAM application.
        let mut engine = CheatEngine::new();
        engine
            .parse_and_add(SystemId::Lynx, "Energy", "020063")
            .unwrap();
        engine
            .parse_and_add(SystemId::Lynx, "Score", "0:0300:16:270F=0001")
            .unwrap();
        assert_ne!(engine.active_table_hash(), [0u8; 32]);

        let mut ram = vec![0u8; 0x10000];
        ram[0x0300..0x0302].copy_from_slice(&1u16.to_le_bytes());
        let applied = engine.apply_frame_ram_cheats(
            &mut ram,
            |buf, reg, addr, width| {
                if reg != LYNX_CHEAT_REGION_RAM {
                    return None;
                }
                let off = addr as usize;
                let n = width.byte_len();
                let mut raw = [0u8; 4];
                raw[..n].copy_from_slice(buf.get(off..off + n)?);
                Some(u32::from_le_bytes(raw))
            },
            |buf, reg, addr, val, width| {
                if reg == LYNX_CHEAT_REGION_RAM {
                    let off = addr as usize;
                    let n = width.byte_len();
                    if off + n <= buf.len() {
                        buf[off..off + n].copy_from_slice(&val.to_le_bytes()[..n]);
                    }
                }
            },
        );
        assert_eq!(applied, 2);
        assert_eq!(ram[0x0200], 0x63);
        assert_eq!(&ram[0x0300..0x0302], &0x270Fu16.to_le_bytes());

        // 3. Error & boundary checks.
        assert_eq!(
            CheatEngine::decode_for_system(SystemId::Lynx, "  "),
            Err(CheatDecodeError::EmptyCode)
        );
        assert!(CheatEngine::decode_for_system(SystemId::Lynx, "10000:FF").is_err());
        assert!(CheatEngine::decode_for_system(SystemId::Lynx, "1:0200:8:FF").is_err());
        assert!(CheatEngine::decode_for_system(SystemId::Lynx, "ROM:200000:EA").is_err());
        assert!(CheatEngine::decode_for_system(SystemId::Lynx, "ROM:0200:16:1234").is_err());
        assert!(CheatEngine::decode_for_system(SystemId::Lynx, "INVALID").is_err());
    }
}
