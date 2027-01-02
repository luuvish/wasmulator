// SPDX-License-Identifier: MIT
//! Phase 19 clean-room cheat decoders:
//! - IBM PC / MS-DOS (`DosCheatDecoder`, raw 64 MiB linear physical RAM)
//! - Fujitsu FM Towns (`FmTownsCheatDecoder`, raw 32 MiB linear physical RAM)
//! - Sega Mega-CD / Sega CD (`McdActionReplayDecoder` & `McdActionReplayProgram`,
//!   Big-Endian Action Replay / PAR / Raw Main WRAM, Sub PRG-RAM, and Shared Word RAM).

use super::*;

struct SingleRegionRawSpec {
    system_name: &'static str,
    region_id: u8,
    max_addr: u32,
    range_desc: &'static str,
}

fn decode_single_region_raw_cheat(
    code: &str,
    spec: &SingleRegionRawSpec,
) -> Result<CheatKind, CheatDecodeError> {
    let trimmed = code.trim();
    if trimmed.is_empty() {
        return Err(CheatDecodeError::EmptyCode);
    }

    let system_name = spec.system_name;
    let range_desc = spec.range_desc;

    let validate_addr = |raw_addr: u32| -> Result<u32, CheatDecodeError> {
        if raw_addr <= spec.max_addr {
            Ok(raw_addr)
        } else {
            Err(CheatDecodeError::InvalidSyntax(format!(
                "{system_name} RAM address 0x{raw_addr:08X} out of range ({range_desc})"
            )))
        }
    };

    if !trimmed.contains(':') {
        if let Some((lhs, rhs)) = trimmed.split_once('=') {
            if rhs.contains('=') {
                return Err(CheatDecodeError::InvalidSyntax(format!(
                    "invalid {system_name} cheat '{code}': unexpected multiple '=' separators"
                )));
            }
            let (raw_addr, _) = parse_m68k_z80_hex(lhs)?;
            let addr = validate_addr(raw_addr)?;
            let (value, v_len) = parse_m68k_z80_hex(rhs)?;
            let width = infer_width_from_hex_len(v_len)?;
            return Ok(CheatKind::RamWrite {
                region_id: spec.region_id,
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
                region_id: spec.region_id,
                addr,
                value,
                width,
                compare: None,
            });
        }

        // Contiguous 8-hex `AAAAAAVV` shorthand (24-bit physical address + 8-bit value).
        if trimmed.len() == 8 && trimmed.chars().all(|c| c.is_ascii_hexdigit()) {
            let raw = u32::from_str_radix(trimmed, 16).map_err(|_| {
                CheatDecodeError::InvalidSyntax(format!("invalid {system_name} hex '{code}'"))
            })?;
            let addr = validate_addr((raw >> 8) & 0x00FF_FFFF)?;
            let value = raw & 0xFF;
            return Ok(CheatKind::RamWrite {
                region_id: spec.region_id,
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
                region_id: spec.region_id,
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
                region_id: spec.region_id,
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
                    "missing value in {system_name} RAM cheat '{code}'"
                )));
            };
            let (raw_addr, _) = parse_m68k_z80_hex(a)?;
            let addr = validate_addr(raw_addr)?;
            let width = infer_width_from_hex_len(v_len)?;
            Ok(CheatKind::RamWrite {
                region_id: spec.region_id,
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
                region_id: spec.region_id,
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
                region_id: spec.region_id,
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
            if region_id != spec.region_id {
                return Err(CheatDecodeError::InvalidSyntax(format!(
                    "unsupported {system_name} cheat region {region_id} (expected {} = Main RAM)",
                    spec.region_id
                )));
            }
            let (raw_addr, _) = parse_m68k_z80_hex(a)?;
            let addr = validate_addr(raw_addr)?;
            decode_mid_last(addr, mid, last)
        }
        _ => Err(CheatDecodeError::InvalidSyntax(format!(
            "invalid {system_name} cheat syntax '{code}' (expected ADDR:VAL, ADDR=VAL, ADDR-VAL, ADDR:VAL:CMP, ADDR:SIZE:VAL[=CMP], RAM:ADDR:VAL[=CMP], or 0:ADDR:SIZE:VAL[=CMP])"
        ))),
    }
}

/// Clean-room IBM PC / MS-DOS cheat decoder for x86 linear physical Main RAM
/// (`region_id = 0`, `0x0000_0000..=0x03FF_FFFF`, up to 64 MiB Conventional + Extended RAM,
/// little-endian).
///
/// Supported raw syntaxes:
/// - `ADDR:VAL`, `ADDR=VAL`, `ADDR-VAL` (width inferred from value hex digits: 1..=2 -> `U8`,
///   3..=4 -> `U16`, 5..=8 -> `U32`; optional `$`/`0x` prefix)
/// - `ADDR:VAL:CMP` or `ADDR:VAL=CMP` (compare-guarded write)
/// - `ADDR:SIZE:VAL[=CMP]` (`SIZE` in `1`/`8`/`u8`, `2`/`16`/`u16`, `4`/`32`/`u32`)
/// - `RAM:ADDR:VAL[=CMP]`, `RAM:ADDR:SIZE:VAL[=CMP]`, `0:ADDR:SIZE:VAL[=CMP]`
/// - Contiguous 8-hex `AAAAAAVV` (24-bit physical address + 8-bit value)
#[derive(Copy, Clone, Debug, Default)]
pub struct DosCheatDecoder;

impl DosCheatDecoder {
    /// Resolves a DOS physical linear RAM address (`0x0000_0000..=0x03FF_FFFF`) into
    /// `(DOS_CHEAT_REGION_RAM, addr)`.
    #[inline]
    pub const fn resolve_ram_address(raw_addr: u32) -> Option<(u8, u32)> {
        if raw_addr <= DOS_RAM_MAX_ADDR {
            Some((DOS_CHEAT_REGION_RAM, raw_addr))
        } else {
            None
        }
    }

    /// Computes a 20/21-bit real-mode linear physical address `((seg as u32) << 4) + (off as u32)`.
    #[inline]
    pub const fn real_mode_linear(seg: u16, off: u16) -> u32 {
        ((seg as u32) << 4) + (off as u32)
    }
}

impl CheatCodeDecoder for DosCheatDecoder {
    fn format_name(&self) -> &'static str {
        "DOS Raw RAM"
    }

    fn decode(&self, code: &str) -> Result<CheatKind, CheatDecodeError> {
        const SPEC: SingleRegionRawSpec = SingleRegionRawSpec {
            system_name: "DOS",
            region_id: DOS_CHEAT_REGION_RAM,
            max_addr: DOS_RAM_MAX_ADDR,
            range_desc: "0x00000000..=0x03FFFFFF (64 MiB Main RAM)",
        };
        decode_single_region_raw_cheat(code, &SPEC)
    }
}

/// Clean-room Fujitsu FM Towns cheat decoder for 80386DX linear physical Main RAM
/// (`region_id = 0`, `0x0000_0000..=0x01FF_FFFF`, up to 32 MiB Main + Extended RAM,
/// little-endian).
///
/// Supported raw syntaxes:
/// - `ADDR:VAL`, `ADDR=VAL`, `ADDR-VAL` (width inferred from value hex digits: 1..=2 -> `U8`,
///   3..=4 -> `U16`, 5..=8 -> `U32`; optional `$`/`0x` prefix)
/// - `ADDR:VAL:CMP` or `ADDR:VAL=CMP` (compare-guarded write)
/// - `ADDR:SIZE:VAL[=CMP]` (`SIZE` in `1`/`8`/`u8`, `2`/`16`/`u16`, `4`/`32`/`u32`)
/// - `RAM:ADDR:VAL[=CMP]`, `RAM:ADDR:SIZE:VAL[=CMP]`, `0:ADDR:SIZE:VAL[=CMP]`
/// - Contiguous 8-hex `AAAAAAVV` (24-bit physical address + 8-bit value)
#[derive(Copy, Clone, Debug, Default)]
pub struct FmTownsCheatDecoder;

impl FmTownsCheatDecoder {
    /// Resolves an FM Towns physical linear RAM address (`0x0000_0000..=0x01FF_FFFF`) into
    /// `(FMTOWNS_CHEAT_REGION_RAM, addr)`.
    #[inline]
    pub const fn resolve_ram_address(raw_addr: u32) -> Option<(u8, u32)> {
        if raw_addr <= FMTOWNS_RAM_MAX_ADDR {
            Some((FMTOWNS_CHEAT_REGION_RAM, raw_addr))
        } else {
            None
        }
    }
}

impl CheatCodeDecoder for FmTownsCheatDecoder {
    fn format_name(&self) -> &'static str {
        "FM Towns Raw RAM"
    }

    fn decode(&self, code: &str) -> Result<CheatKind, CheatDecodeError> {
        const SPEC: SingleRegionRawSpec = SingleRegionRawSpec {
            system_name: "FM Towns",
            region_id: FMTOWNS_CHEAT_REGION_RAM,
            max_addr: FMTOWNS_RAM_MAX_ADDR,
            range_desc: "0x00000000..=0x01FFFFFF (32 MiB Main RAM)",
        };
        decode_single_region_raw_cheat(code, &SPEC)
    }
}

/// Comparison predicate used by Sega Mega-CD / Sega CD Action Replay conditionals
/// (`D0`..`D3`, `E0`/`E1`).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum McdActionReplayCondOp {
    Equal,
    NotEqual,
    LessThan,
    GreaterThan,
}

impl McdActionReplayCondOp {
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

/// One compiled Sega Mega-CD / Sega CD Action Replay operation targeting Big-Endian:
/// - Main 68000 64 KiB Work RAM (`region_id = 0`, `$FF0000..=$FFFFFF`)
/// - Sub 68000 512 KiB PRG-RAM (`region_id = 1`, `$000000..=$07FFFF`)
/// - Shared 256 KiB Word RAM (`region_id = 2`, `$200000..=$23FFFF` / `$080000..=$0BFFFF` / `$0C0000..=$0DFFFF`)
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum McdActionReplayOp {
    /// Constant 8-bit, 16-bit BE, or 32-bit BE RAM write targeting Main WRAM, PRG-RAM, or Word RAM.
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
        op: McdActionReplayCondOp,
        expected: u32,
        skip_to_op: usize,
    },
}

/// Compiled Sega Mega-CD / Sega CD Action Replay program evaluated once per frame with zero heap
/// allocations in Big-Endian 68000 byte order across Main WRAM, Sub PRG-RAM, and Word RAM.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct McdActionReplayProgram {
    ops: Vec<McdActionReplayOp>,
}

impl McdActionReplayProgram {
    /// Inspect compiled Mega-CD Action Replay operations.
    #[inline]
    pub fn ops(&self) -> &[McdActionReplayOp] {
        &self.ops
    }

    /// Builds a single-entry Big-Endian Mega-CD program from a decoded RAM write.
    pub fn from_ram_write(
        region_id: u8,
        addr: u32,
        value: u32,
        width: CheatWidth,
        compare: Option<u32>,
    ) -> Self {
        let mut ops = Vec::with_capacity(if compare.is_some() { 2 } else { 1 });
        if let Some(expected) = compare {
            ops.push(McdActionReplayOp::Conditional {
                region_id,
                addr,
                width,
                op: McdActionReplayCondOp::Equal,
                expected,
                skip_to_op: 2,
            });
        }
        ops.push(McdActionReplayOp::Write {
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
                McdActionReplayOp::Write {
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
                McdActionReplayOp::Conditional {
                    region_id,
                    addr,
                    width,
                    op: McdActionReplayCondOp::Equal,
                    expected,
                    skip_to_op,
                } if *skip_to_op == i + 2 => {
                    if let Some(McdActionReplayOp::Write {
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
    pub(super) fn is_pure_unconditional_u8(&self) -> bool {
        !self.ops.is_empty()
            && self.ops.iter().all(|op| {
                matches!(
                    op,
                    McdActionReplayOp::Write {
                        width: CheatWidth::U8,
                        ..
                    }
                )
            })
    }

    /// Executes this compiled Mega-CD Action Replay program once per frame via Big-Endian
    /// `(read, write)` callbacks (`region_id = 0` Main WRAM, `1` PRG-RAM, `2` Word RAM).
    pub fn apply<T: ?Sized, R, W>(&self, target: &mut T, mut read: R, mut write: W) -> usize
    where
        R: FnMut(&T, u8, u32, CheatWidth) -> Option<u32>,
        W: FnMut(&mut T, u8, u32, u32, CheatWidth),
    {
        let mut applied = 0usize;
        let mut idx = 0usize;
        while idx < self.ops.len() {
            match &self.ops[idx] {
                McdActionReplayOp::Write {
                    region_id,
                    addr,
                    value,
                    width,
                } => {
                    write(target, *region_id, *addr, *value, *width);
                    applied += 1;
                    idx += 1;
                }
                McdActionReplayOp::Conditional {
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

    /// Executes this compiled Mega-CD Action Replay program directly against Big-Endian Main 68k
    /// Work RAM (`region_id = 0`), Sub 68k PRG-RAM (`region_id = 1`), and Shared Word RAM
    /// (`region_id = 2`) byte buffers.
    pub fn apply_to_ram(
        &self,
        main_wram: &mut [u8],
        prg_ram: &mut [u8],
        word_ram: &mut [u8],
    ) -> usize {
        if main_wram.is_empty() && prg_ram.is_empty() && word_ram.is_empty() {
            return 0;
        }
        let mut banks = (main_wram, prg_ram, word_ram);
        let mut written = 0usize;
        let _ = self.apply(
            &mut banks,
            |(main, prg, word), region_id, addr, width| {
                let buf: &[u8] = match region_id {
                    MCD_CHEAT_REGION_MAIN_WRAM => main,
                    MCD_CHEAT_REGION_PRG_RAM => prg,
                    MCD_CHEAT_REGION_WORD_RAM => word,
                    _ => return None,
                };
                read_slice_be(buf, addr, width)
            },
            |(main, prg, word), region_id, addr, val, width| {
                let buf: &mut [u8] = match region_id {
                    MCD_CHEAT_REGION_MAIN_WRAM => main,
                    MCD_CHEAT_REGION_PRG_RAM => prg,
                    MCD_CHEAT_REGION_WORD_RAM => word,
                    _ => return,
                };
                if write_slice_be(buf, addr, val, width) {
                    written += 1;
                }
            },
        );
        written
    }

    pub(super) fn primary_addr(&self) -> u32 {
        match self.ops.first() {
            Some(
                McdActionReplayOp::Write { addr, .. } | McdActionReplayOp::Conditional { addr, .. },
            ) => *addr,
            None => 0,
        }
    }
}

/// Clean-room Sega Mega-CD / Sega CD Action Replay & Raw RAM decoder targeting Big-Endian:
/// - **Main 68000 Work RAM** (`region_id = 0`, 64 KiB, `$FF0000..=$FFFFFF`):
///   - 6-hex PAR `FFXXXX:VVVV` / `FFXXXX:VV` (or `-` separator)
///   - 12-hex AR `10FFXXXX YYYY` / `00FFXXXX YYYY` (16-bit BE), `30FFXXXX 00YY` (8-bit)
///   - Raw `MAIN:XXXX:VAL[=CMP]`, `0:XXXX:SIZE:VAL[=CMP]`, `FFXXXX:SIZE:VAL[=CMP]`, or 0-based `XXXX:VAL` (`0x0000..=0xFFFF`)
/// - **Sub 68000 PRG-RAM** (`region_id = 1`, 512 KiB, `$000000..=$07FFFF`):
///   - 6-hex PAR `00XXXX..07XXXX:VVVV` / `:VV` (or `-` separator)
///   - 12-hex AR `11XXXXXX YYYY` / `01XXXXXX YYYY` / `10XXXXXX YYYY` (16-bit BE), `31XXXXXX 00YY` / `30XXXXXX 00YY` (8-bit)
///   - Raw `PRG:XXXXXX:VAL[=CMP]`, `1:XXXXXX:SIZE:VAL[=CMP]`, or unprefixed `$010000..=$07FFFF`
/// - **Shared Word RAM** (`region_id = 2`, 256 KiB, Main `$200000..=$23FFFF`, Sub 2M `$080000..=$0BFFFF`, Sub 1M `$0C0000..=$0DFFFF`):
///   - 6-hex PAR `20XXXX..23XXXX:VVVV` / `08XXXX..0BXXXX:VVVV` / `0CXXXX..0DXXXX:VVVV` (or `:VV` / `-`)
///   - 12-hex AR `12XXXXXX YYYY` / `02XXXXXX YYYY` / `1020XXXX YYYY` (16-bit BE), `32XXXXXX 00YY` / `3020XXXX 00YY` (8-bit)
///   - Raw `WORD:XXXXX:VAL[=CMP]`, `2:XXXXX:SIZE:VAL[=CMP]`, or unprefixed `$200000..=$23FFFF` / `$080000..=$0DFFFF`
/// - **Conditionals** (12-hex AR): `D0` (`==`), `D1` (`!=`), `D2` (`<`), `D3` (`>`) 16-bit BE; `E0` (`==`), `E1` (`!=`) 8-bit.
#[derive(Copy, Clone, Debug, Default)]
pub struct McdActionReplayDecoder;

impl McdActionReplayDecoder {
    /// Resolves a Mega-CD Main 68k WRAM bus address (`0xFF0000..=0xFFFFFF`) or 16-bit offset
    /// (`0x0000..=0xFFFF`) into a 64 KiB Main WRAM offset (`0x0000..=0xFFFF`).
    #[inline]
    pub const fn resolve_main_wram_address(raw_addr: u32) -> Option<u32> {
        if raw_addr >= MD_WORK_RAM_BASE && raw_addr <= 0x00FF_FFFF {
            Some(raw_addr & MD_WORK_RAM_MASK)
        } else if raw_addr <= MD_WORK_RAM_MASK {
            Some(raw_addr)
        } else {
            None
        }
    }

    /// Resolves a Mega-CD Sub 68k PRG-RAM address (`0x000000..=0x07FFFF`) into a 512 KiB offset.
    #[inline]
    pub const fn resolve_prg_ram_address(raw_addr: u32) -> Option<u32> {
        if raw_addr <= MCD_PRG_RAM_END {
            Some(raw_addr & MCD_PRG_RAM_MASK)
        } else {
            None
        }
    }

    /// Resolves a Mega-CD Word RAM bus address (`0x200000..=0x23FFFF` Main 68k,
    /// `0x080000..=0x0BFFFF` Sub 68k 2M, `0x0C0000..=0x0DFFFF` Sub 68k 1M, or 0-based
    /// `0x00000..=0x3FFFF`) into a 256 KiB Word RAM offset (`0x00000..=0x3FFFF`).
    #[inline]
    pub const fn resolve_word_ram_address(raw_addr: u32) -> Option<u32> {
        if (raw_addr >= MCD_WORD_RAM_MAIN_BASE && raw_addr <= MCD_WORD_RAM_MAIN_END)
            || (raw_addr >= MCD_WORD_RAM_SUB_BASE && raw_addr <= MCD_WORD_RAM_SUB_END)
        {
            Some(raw_addr & MCD_WORD_RAM_MASK)
        } else if raw_addr >= MCD_WORD_RAM_SUB_1M_BASE && raw_addr <= MCD_WORD_RAM_SUB_1M_END {
            Some(raw_addr & 0x0001_FFFF)
        } else if raw_addr <= MCD_WORD_RAM_MASK {
            Some(raw_addr)
        } else {
            None
        }
    }

    /// Resolves an unprefixed raw Mega-CD RAM address into `(region_id, offset)`:
    /// - `0xFF0000..=0xFFFFFF` or `0x0000..=0xFFFF` -> Main 68k WRAM (`region_id = 0`)
    /// - `0x010000..=0x07FFFF` -> Sub 68k PRG-RAM (`region_id = 1`)
    /// - `0x200000..=0x23FFFF` / `0x080000..=0x0BFFFF` / `0x0C0000..=0x0DFFFF` -> Word RAM (`region_id = 2`)
    #[inline]
    pub const fn resolve_ram_address(raw_addr: u32) -> Option<(u8, u32)> {
        if raw_addr >= MD_WORK_RAM_BASE && raw_addr <= 0x00FF_FFFF {
            Some((MCD_CHEAT_REGION_MAIN_WRAM, raw_addr & MD_WORK_RAM_MASK))
        } else if (raw_addr >= MCD_WORD_RAM_MAIN_BASE && raw_addr <= MCD_WORD_RAM_MAIN_END)
            || (raw_addr >= MCD_WORD_RAM_SUB_BASE && raw_addr <= MCD_WORD_RAM_SUB_END)
        {
            Some((MCD_CHEAT_REGION_WORD_RAM, raw_addr & MCD_WORD_RAM_MASK))
        } else if raw_addr >= MCD_WORD_RAM_SUB_1M_BASE && raw_addr <= MCD_WORD_RAM_SUB_1M_END {
            Some((MCD_CHEAT_REGION_WORD_RAM, raw_addr & 0x0001_FFFF))
        } else if raw_addr > MD_WORK_RAM_MASK && raw_addr <= MCD_PRG_RAM_END {
            Some((MCD_CHEAT_REGION_PRG_RAM, raw_addr & MCD_PRG_RAM_MASK))
        } else if raw_addr <= MD_WORK_RAM_MASK {
            Some((MCD_CHEAT_REGION_MAIN_WRAM, raw_addr))
        } else {
            None
        }
    }

    /// Resolves a full 24-bit Mega-CD PAR / Action Replay bus address into `(region_id, offset)`:
    /// - `0xFF0000..=0xFFFFFF` -> Main 68k WRAM (`region_id = 0`)
    /// - `0x000000..=0x07FFFF` -> Sub 68k PRG-RAM (`region_id = 1`)
    /// - `0x200000..=0x23FFFF` / `0x080000..=0x0BFFFF` / `0x0C0000..=0x0DFFFF` -> Word RAM (`region_id = 2`)
    #[inline]
    pub const fn resolve_bus_addr24(addr24: u32) -> Option<(u8, u32)> {
        if addr24 >= MD_WORK_RAM_BASE && addr24 <= 0x00FF_FFFF {
            Some((MCD_CHEAT_REGION_MAIN_WRAM, addr24 & MD_WORK_RAM_MASK))
        } else if addr24 <= MCD_PRG_RAM_END {
            Some((MCD_CHEAT_REGION_PRG_RAM, addr24 & MCD_PRG_RAM_MASK))
        } else if (addr24 >= MCD_WORD_RAM_MAIN_BASE && addr24 <= MCD_WORD_RAM_MAIN_END)
            || (addr24 >= MCD_WORD_RAM_SUB_BASE && addr24 <= MCD_WORD_RAM_SUB_END)
        {
            Some((MCD_CHEAT_REGION_WORD_RAM, addr24 & MCD_WORD_RAM_MASK))
        } else if addr24 >= MCD_WORD_RAM_SUB_1M_BASE && addr24 <= MCD_WORD_RAM_SUB_1M_END {
            Some((MCD_CHEAT_REGION_WORD_RAM, addr24 & 0x0001_FFFF))
        } else {
            None
        }
    }

    /// Returns `true` when `code` matches strict 6-hex or 8-hex Mega-CD PAR syntax
    /// (`AAAAAA:VV[VV]` / `AAAAAAAA:VV[VV[VVVV]]`, or `-` separator, no `=`, single line).
    pub(crate) fn looks_like_mcd_par(code: &str) -> bool {
        let trimmed = code.trim();
        if trimmed.contains('=') || trimmed.contains('\n') || trimmed.contains(';') {
            return false;
        }
        let split = trimmed.split_once(':').or_else(|| trimmed.split_once('-'));
        let Some((lhs, rhs)) = split else {
            return false;
        };
        let lhs = lhs.trim();
        let rhs = rhs.trim();
        let valid_pair = (lhs.len() == 6 && matches!(rhs.len(), 2 | 4))
            || (lhs.len() == 8 && matches!(rhs.len(), 2 | 4 | 8));
        valid_pair
            && lhs.chars().all(|c| c.is_ascii_hexdigit())
            && rhs.chars().all(|c| c.is_ascii_hexdigit())
    }

    fn decode_mcd_par(code: &str) -> Result<CheatKind, CheatDecodeError> {
        let trimmed = code.trim();
        let (lhs, rhs) = trimmed
            .split_once(':')
            .or_else(|| trimmed.split_once('-'))
            .ok_or_else(|| {
                CheatDecodeError::InvalidSyntax(format!(
                    "invalid Mega-CD PAR code '{code}' (expected AAAAAA:VVVV or AAAAAA:VV)"
                ))
            })?;
        let lhs = lhs.trim();
        let rhs = rhs.trim();
        let raw_addr = u32::from_str_radix(lhs, 16).map_err(|_| {
            CheatDecodeError::InvalidSyntax(format!("invalid Mega-CD PAR address '{lhs}'"))
        })?;
        let value = u32::from_str_radix(rhs, 16).map_err(|_| {
            CheatDecodeError::InvalidSyntax(format!("invalid Mega-CD PAR value '{rhs}'"))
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
        let Some((region_id, offset)) = Self::resolve_bus_addr24(raw_addr) else {
            return Err(CheatDecodeError::InvalidSyntax(format!(
                "Mega-CD PAR address 0x{raw_addr:06X} out of Main WRAM (0xFF0000..=0xFFFFFF), PRG-RAM (0x000000..=0x07FFFF), and Word RAM (0x200000..=0x23FFFF / 0x080000..=0x0DFFFF) ranges"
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
        let (main_part, eq_compare) = if let Some((lhs, rhs)) = trimmed.split_once('=') {
            if rhs.contains('=') || rhs.contains(':') {
                return Err(CheatDecodeError::InvalidSyntax(format!(
                    "invalid compare suffix in Mega-CD cheat '{code}'"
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

        let resolve_tagged = |tag: &str, raw_addr: u32| -> Result<(u8, u32), CheatDecodeError> {
            if tag.eq_ignore_ascii_case("main") || tag.eq_ignore_ascii_case("wram") {
                Self::resolve_main_wram_address(raw_addr)
                    .map(|off| (MCD_CHEAT_REGION_MAIN_WRAM, off))
                    .ok_or_else(|| {
                        CheatDecodeError::InvalidSyntax(format!(
                            "Mega-CD Main WRAM address 0x{raw_addr:06X} out of range (0xFF0000..=0xFFFFFF or 0x0000..=0xFFFF)"
                        ))
                    })
            } else if tag.eq_ignore_ascii_case("prg") {
                Self::resolve_prg_ram_address(raw_addr)
                    .map(|off| (MCD_CHEAT_REGION_PRG_RAM, off))
                    .ok_or_else(|| {
                        CheatDecodeError::InvalidSyntax(format!(
                            "Mega-CD PRG-RAM address 0x{raw_addr:06X} out of range (0x000000..=0x07FFFF)"
                        ))
                    })
            } else if tag.eq_ignore_ascii_case("word") {
                Self::resolve_word_ram_address(raw_addr)
                    .map(|off| (MCD_CHEAT_REGION_WORD_RAM, off))
                    .ok_or_else(|| {
                        CheatDecodeError::InvalidSyntax(format!(
                            "Mega-CD Word RAM address 0x{raw_addr:06X} out of range (0x200000..=0x23FFFF, 0x080000..=0x0DFFFF, or 0x00000..=0x3FFFF)"
                        ))
                    })
            } else {
                Err(CheatDecodeError::InvalidSyntax(format!(
                    "unsupported Mega-CD cheat tag '{tag}' (expected MAIN, PRG, or WORD)"
                )))
            }
        };

        let is_region_tag = |t: &str| {
            t.eq_ignore_ascii_case("main")
                || t.eq_ignore_ascii_case("wram")
                || t.eq_ignore_ascii_case("prg")
                || t.eq_ignore_ascii_case("word")
        };

        let parts: Vec<&str> = main_part.split(':').map(str::trim).collect();
        match parts.as_slice() {
            [tag, a] if is_region_tag(tag) => {
                let Some((value, v_len)) = eq_compare else {
                    return Err(CheatDecodeError::InvalidSyntax(format!(
                        "missing value in Mega-CD {tag} cheat '{code}'"
                    )));
                };
                let (raw_addr, _) = parse_m68k_z80_hex(a)?;
                let (region_id, addr) = resolve_tagged(tag, raw_addr)?;
                let width = infer_width_from_hex_len(v_len)?;
                Ok(CheatKind::RamWrite {
                    region_id,
                    addr,
                    value,
                    width,
                    compare: None,
                })
            }
            [tag, a, v] if is_region_tag(tag) => {
                let (raw_addr, _) = parse_m68k_z80_hex(a)?;
                let (region_id, addr) = resolve_tagged(tag, raw_addr)?;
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
            [tag, a, mid, last] if is_region_tag(tag) => {
                let (raw_addr, _) = parse_m68k_z80_hex(a)?;
                let (region_id, addr) = resolve_tagged(tag, raw_addr)?;
                decode_mid_last(region_id, addr, mid, last)
            }
            [a, v] => {
                let (raw_addr, _) = parse_m68k_z80_hex(a)?;
                let Some((region_id, addr)) = Self::resolve_ram_address(raw_addr) else {
                    return Err(CheatDecodeError::InvalidSyntax(format!(
                        "Mega-CD RAM address 0x{raw_addr:06X} out of Main WRAM / PRG-RAM / Word RAM ranges"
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
                let Some((region_id, addr)) = Self::resolve_ram_address(raw_addr) else {
                    return Err(CheatDecodeError::InvalidSyntax(format!(
                        "Mega-CD RAM address 0x{raw_addr:06X} out of Main WRAM / PRG-RAM / Word RAM ranges"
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
                    MCD_CHEAT_REGION_MAIN_WRAM => {
                        Self::resolve_main_wram_address(raw_addr).ok_or_else(|| {
                            CheatDecodeError::InvalidSyntax(format!(
                                "Mega-CD Main WRAM address 0x{raw_addr:06X} out of range (0xFF0000..=0xFFFFFF or 0x0000..=0xFFFF)"
                            ))
                        })?
                    }
                    MCD_CHEAT_REGION_PRG_RAM => {
                        Self::resolve_prg_ram_address(raw_addr).ok_or_else(|| {
                            CheatDecodeError::InvalidSyntax(format!(
                                "Mega-CD PRG-RAM address 0x{raw_addr:06X} out of range (0x000000..=0x07FFFF)"
                            ))
                        })?
                    }
                    MCD_CHEAT_REGION_WORD_RAM => {
                        Self::resolve_word_ram_address(raw_addr).ok_or_else(|| {
                            CheatDecodeError::InvalidSyntax(format!(
                                "Mega-CD Word RAM address 0x{raw_addr:06X} out of range (0x200000..=0x23FFFF, 0x080000..=0x0DFFFF, or 0x00000..=0x3FFFF)"
                            ))
                        })?
                    }
                    other => {
                        return Err(CheatDecodeError::InvalidSyntax(format!(
                            "unsupported Mega-CD cheat region {other} (expected 0 = Main WRAM, 1 = PRG-RAM, or 2 = Word RAM)"
                        )));
                    }
                };
                decode_mid_last(region_id, addr, mid, last)
            }
            _ => Err(CheatDecodeError::InvalidSyntax(format!(
                "invalid Mega-CD cheat syntax '{code}'"
            ))),
        }
    }

    /// Parses a Mega-CD Action Replay script, 6/8-hex PAR, or Raw Main/PRG/Word RAM cheat into an
    /// executable Big-Endian [`McdActionReplayProgram`].
    pub fn parse_program(code: &str) -> Result<McdActionReplayProgram, CheatDecodeError> {
        let trimmed = code.trim();
        if trimmed.is_empty() {
            return Err(CheatDecodeError::EmptyCode);
        }
        if Self::looks_like_mcd_par(trimmed) {
            if let CheatKind::RamWrite {
                region_id,
                addr,
                value,
                width,
                compare,
            } = Self::decode_mcd_par(trimmed)?
            {
                return Ok(McdActionReplayProgram::from_ram_write(
                    region_id, addr, value, width, compare,
                ));
            }
        }
        if trimmed.contains(':') {
            if let CheatKind::RamWrite {
                region_id,
                addr,
                value,
                width,
                compare,
            } = Self::decode_raw_colon(trimmed)?
            {
                return Ok(McdActionReplayProgram::from_ram_write(
                    region_id, addr, value, width, compare,
                ));
            }
        }

        let lines = PsxGameSharkDecoder::parse_lines(trimmed, GameShark12HexSystem::Mcd)?;
        let mut ops: Vec<McdActionReplayOp> = Vec::with_capacity(lines.len());
        let mut pending_conds: Vec<usize> = Vec::new();

        for &(w0, w1) in &lines {
            let tt = (w0 >> 24) & 0xFF;
            let addr24 = w0 & 0x00FF_FFFF;

            match tt {
                0x10 | 0x00 => {
                    let Some((region_id, off)) = Self::resolve_bus_addr24(addr24) else {
                        return Err(CheatDecodeError::InvalidSyntax(format!(
                            "Mega-CD Action Replay address '{w0:08X} {w1:04X}' out of Main WRAM / PRG-RAM / Word RAM range"
                        )));
                    };
                    let action_idx = ops.len();
                    ops.push(McdActionReplayOp::Write {
                        region_id,
                        addr: off & !1,
                        value: u32::from(w1),
                        width: CheatWidth::U16,
                    });
                    for c_idx in pending_conds.drain(..) {
                        if let McdActionReplayOp::Conditional { skip_to_op, .. } = &mut ops[c_idx] {
                            *skip_to_op = action_idx + 1;
                        }
                    }
                }
                0x30 => {
                    let Some((region_id, off)) = Self::resolve_bus_addr24(addr24) else {
                        return Err(CheatDecodeError::InvalidSyntax(format!(
                            "Mega-CD Action Replay address '{w0:08X} {w1:04X}' out of Main WRAM / PRG-RAM / Word RAM range"
                        )));
                    };
                    let action_idx = ops.len();
                    ops.push(McdActionReplayOp::Write {
                        region_id,
                        addr: off,
                        value: u32::from(w1 & 0xFF),
                        width: CheatWidth::U8,
                    });
                    for c_idx in pending_conds.drain(..) {
                        if let McdActionReplayOp::Conditional { skip_to_op, .. } = &mut ops[c_idx] {
                            *skip_to_op = action_idx + 1;
                        }
                    }
                }
                0x11 | 0x01 => {
                    let Some(off) = Self::resolve_prg_ram_address(addr24) else {
                        return Err(CheatDecodeError::InvalidSyntax(format!(
                            "Mega-CD Action Replay PRG-RAM address '{w0:08X} {w1:04X}' out of 512 KiB range (0x000000..=0x07FFFF)"
                        )));
                    };
                    let action_idx = ops.len();
                    ops.push(McdActionReplayOp::Write {
                        region_id: MCD_CHEAT_REGION_PRG_RAM,
                        addr: off & !1,
                        value: u32::from(w1),
                        width: CheatWidth::U16,
                    });
                    for c_idx in pending_conds.drain(..) {
                        if let McdActionReplayOp::Conditional { skip_to_op, .. } = &mut ops[c_idx] {
                            *skip_to_op = action_idx + 1;
                        }
                    }
                }
                0x31 => {
                    let Some(off) = Self::resolve_prg_ram_address(addr24) else {
                        return Err(CheatDecodeError::InvalidSyntax(format!(
                            "Mega-CD Action Replay PRG-RAM address '{w0:08X} {w1:04X}' out of 512 KiB range (0x000000..=0x07FFFF)"
                        )));
                    };
                    let action_idx = ops.len();
                    ops.push(McdActionReplayOp::Write {
                        region_id: MCD_CHEAT_REGION_PRG_RAM,
                        addr: off,
                        value: u32::from(w1 & 0xFF),
                        width: CheatWidth::U8,
                    });
                    for c_idx in pending_conds.drain(..) {
                        if let McdActionReplayOp::Conditional { skip_to_op, .. } = &mut ops[c_idx] {
                            *skip_to_op = action_idx + 1;
                        }
                    }
                }
                0x12 | 0x02 => {
                    let Some(off) = Self::resolve_word_ram_address(addr24) else {
                        return Err(CheatDecodeError::InvalidSyntax(format!(
                            "Mega-CD Action Replay Word RAM address '{w0:08X} {w1:04X}' out of 256 KiB range"
                        )));
                    };
                    let action_idx = ops.len();
                    ops.push(McdActionReplayOp::Write {
                        region_id: MCD_CHEAT_REGION_WORD_RAM,
                        addr: off & !1,
                        value: u32::from(w1),
                        width: CheatWidth::U16,
                    });
                    for c_idx in pending_conds.drain(..) {
                        if let McdActionReplayOp::Conditional { skip_to_op, .. } = &mut ops[c_idx] {
                            *skip_to_op = action_idx + 1;
                        }
                    }
                }
                0x32 => {
                    let Some(off) = Self::resolve_word_ram_address(addr24) else {
                        return Err(CheatDecodeError::InvalidSyntax(format!(
                            "Mega-CD Action Replay Word RAM address '{w0:08X} {w1:04X}' out of 256 KiB range"
                        )));
                    };
                    let action_idx = ops.len();
                    ops.push(McdActionReplayOp::Write {
                        region_id: MCD_CHEAT_REGION_WORD_RAM,
                        addr: off,
                        value: u32::from(w1 & 0xFF),
                        width: CheatWidth::U8,
                    });
                    for c_idx in pending_conds.drain(..) {
                        if let McdActionReplayOp::Conditional { skip_to_op, .. } = &mut ops[c_idx] {
                            *skip_to_op = action_idx + 1;
                        }
                    }
                }
                0xD0..=0xD3 => {
                    let Some((region_id, off)) = Self::resolve_bus_addr24(addr24) else {
                        return Err(CheatDecodeError::InvalidSyntax(format!(
                            "Mega-CD Action Replay conditional address '{w0:08X} {w1:04X}' out of Main WRAM / PRG-RAM / Word RAM range"
                        )));
                    };
                    let op = match tt {
                        0xD0 => McdActionReplayCondOp::Equal,
                        0xD1 => McdActionReplayCondOp::NotEqual,
                        0xD2 => McdActionReplayCondOp::LessThan,
                        _ => McdActionReplayCondOp::GreaterThan,
                    };
                    let cond_idx = ops.len();
                    ops.push(McdActionReplayOp::Conditional {
                        region_id,
                        addr: off & !1,
                        width: CheatWidth::U16,
                        op,
                        expected: u32::from(w1),
                        skip_to_op: 0,
                    });
                    pending_conds.push(cond_idx);
                }
                0xE0 | 0xE1 => {
                    let Some((region_id, off)) = Self::resolve_bus_addr24(addr24) else {
                        return Err(CheatDecodeError::InvalidSyntax(format!(
                            "Mega-CD Action Replay conditional address '{w0:08X} {w1:04X}' out of Main WRAM / PRG-RAM / Word RAM range"
                        )));
                    };
                    let op = if tt == 0xE0 {
                        McdActionReplayCondOp::Equal
                    } else {
                        McdActionReplayCondOp::NotEqual
                    };
                    let cond_idx = ops.len();
                    ops.push(McdActionReplayOp::Conditional {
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
                        "unsupported Mega-CD Action Replay opcode 0x{other:02X} in '{w0:08X} {w1:04X}'"
                    )));
                }
            }
        }

        if !pending_conds.is_empty() {
            return Err(CheatDecodeError::InvalidSyntax(String::from(
                "Mega-CD Action Replay conditional code has no following write operation",
            )));
        }
        if ops.is_empty() {
            return Err(CheatDecodeError::InvalidSyntax(String::from(
                "Mega-CD Action Replay script produced no write operations",
            )));
        }

        Ok(McdActionReplayProgram { ops })
    }

    /// Decodes a Mega-CD Action Replay, Pro Action Replay, or Raw Main/PRG/Word RAM cheat into
    /// static [`CheatKind::RamWrite`] entries when lossless.
    pub fn decode_entries(code: &str) -> Result<Vec<CheatKind>, CheatDecodeError> {
        let trimmed = code.trim();
        if trimmed.is_empty() {
            return Err(CheatDecodeError::EmptyCode);
        }
        if Self::looks_like_mcd_par(trimmed) {
            return Ok(vec![Self::decode_mcd_par(trimmed)?]);
        }
        if trimmed.contains(':') {
            return Ok(vec![Self::decode_raw_colon(trimmed)?]);
        }
        let program = Self::parse_program(trimmed)?;
        program.to_static_ram_writes().ok_or_else(|| {
            CheatDecodeError::UnsupportedFormat(String::from(
                "Mega-CD Action Replay script requires dynamic evaluation; use McdActionReplayDecoder::parse_program or CheatEngine::parse_and_add",
            ))
        })
    }
}

impl CheatCodeDecoder for McdActionReplayDecoder {
    fn format_name(&self) -> &'static str {
        "Mega-CD Action Replay"
    }

    fn decode(&self, code: &str) -> Result<CheatKind, CheatDecodeError> {
        let entries = Self::decode_entries(code)?;
        match entries.as_slice() {
            [single] => Ok(*single),
            [] => Err(CheatDecodeError::InvalidSyntax(String::from(
                "Mega-CD Action Replay code produced no operations",
            ))),
            many => Err(CheatDecodeError::InvalidSyntax(format!(
                "Mega-CD Action Replay code produced {} entries; use McdActionReplayDecoder::decode_entries or CheatEngine::parse_and_add",
                many.len()
            ))),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn read_slice_le(buf: &[u8], addr: u32, width: CheatWidth) -> Option<u32> {
        let off = addr as usize;
        let n = width.byte_len();
        if off + n > buf.len() {
            return None;
        }
        let mut raw = [0u8; 4];
        raw[..n].copy_from_slice(&buf[off..off + n]);
        Some(u32::from_le_bytes(raw))
    }

    fn write_slice_le(buf: &mut [u8], addr: u32, val: u32, width: CheatWidth) {
        let off = addr as usize;
        let n = width.byte_len();
        if off + n <= buf.len() {
            buf[off..off + n].copy_from_slice(&val.to_le_bytes()[..n]);
        }
    }

    #[test]
    fn dos_cheat_decoder_and_engine_le_application() {
        assert_eq!(DosCheatDecoder.format_name(), "DOS Raw RAM");
        assert_eq!(DosCheatDecoder::real_mode_linear(0x1000, 0x0100), 0x10100);
        assert_eq!(
            DosCheatDecoder::resolve_ram_address(0x0000_0400),
            Some((DOS_CHEAT_REGION_RAM, 0x0000_0400))
        );
        assert_eq!(
            DosCheatDecoder::resolve_ram_address(DOS_RAM_MAX_ADDR),
            Some((DOS_CHEAT_REGION_RAM, DOS_RAM_MAX_ADDR))
        );
        assert_eq!(DosCheatDecoder::resolve_ram_address(0x0400_0000), None);

        // 1. Raw colon / equals / dash / 8-hex syntaxes across 8/16/32-bit widths.
        assert_eq!(
            DosCheatDecoder.decode("000100:FF").unwrap(),
            CheatKind::RamWrite {
                region_id: DOS_CHEAT_REGION_RAM,
                addr: 0x000100,
                value: 0xFF,
                width: CheatWidth::U8,
                compare: None,
            }
        );
        assert_eq!(
            DosCheatDecoder.decode("0x00100000=1234").unwrap(),
            CheatKind::RamWrite {
                region_id: DOS_CHEAT_REGION_RAM,
                addr: 0x0010_0000,
                value: 0x1234,
                width: CheatWidth::U16,
                compare: None,
            }
        );
        assert_eq!(
            DosCheatDecoder.decode("$03FFFFFC-DEADBEEF").unwrap(),
            CheatKind::RamWrite {
                region_id: DOS_CHEAT_REGION_RAM,
                addr: 0x03FF_FFFC,
                value: 0xDEAD_BEEF,
                width: CheatWidth::U32,
                compare: None,
            }
        );
        assert_eq!(
            DosCheatDecoder.decode("00123499").unwrap(),
            CheatKind::RamWrite {
                region_id: DOS_CHEAT_REGION_RAM,
                addr: 0x001234,
                value: 0x99,
                width: CheatWidth::U8,
                compare: None,
            }
        );
        assert_eq!(
            DosCheatDecoder.decode("RAM:000500:16:03E7=0005").unwrap(),
            CheatKind::RamWrite {
                region_id: DOS_CHEAT_REGION_RAM,
                addr: 0x000500,
                value: 0x03E7,
                width: CheatWidth::U16,
                compare: Some(0x0005),
            }
        );
        assert_eq!(
            DosCheatDecoder
                .decode("0:00000200:32:00010000=00000002")
                .unwrap(),
            CheatKind::RamWrite {
                region_id: DOS_CHEAT_REGION_RAM,
                addr: 0x000200,
                value: 0x0001_0000,
                width: CheatWidth::U32,
                compare: Some(2),
            }
        );
        assert_eq!(
            DosCheatDecoder.decode("000300:63:01").unwrap(),
            CheatKind::RamWrite {
                region_id: DOS_CHEAT_REGION_RAM,
                addr: 0x000300,
                value: 0x63,
                width: CheatWidth::U8,
                compare: Some(0x01),
            }
        );

        // 2. CheatEngine routing & little-endian RAM application.
        let mut engine = CheatEngine::new();
        engine
            .parse_and_add(SystemId::Dos, "Ammo", "000010:63")
            .unwrap();
        engine
            .parse_and_add(SystemId::Dos, "Health", "000012:16:03E7")
            .unwrap();
        engine
            .parse_and_add(SystemId::Dos, "Gold", "000014:32:000F4240=00000005")
            .unwrap();
        assert_ne!(engine.active_table_hash(), [0u8; 32]);

        let mut ram = vec![0u8; 0x100];
        ram[0x14..0x18].copy_from_slice(&5u32.to_le_bytes());
        let applied = engine.apply_frame_ram_cheats(
            &mut ram,
            |buf, reg, addr, width| {
                (reg == DOS_CHEAT_REGION_RAM)
                    .then(|| read_slice_le(buf, addr, width))
                    .flatten()
            },
            |buf, reg, addr, val, width| {
                if reg == DOS_CHEAT_REGION_RAM {
                    write_slice_le(buf, addr, val, width);
                }
            },
        );
        assert_eq!(applied, 3);
        assert_eq!(ram[0x10], 0x63);
        assert_eq!(&ram[0x12..0x14], &0x03E7u16.to_le_bytes());
        assert_eq!(&ram[0x14..0x18], &0x000F_4240u32.to_le_bytes());

        // 3. Validation & error cases.
        assert_eq!(
            CheatEngine::decode_for_system(SystemId::Dos, "   "),
            Err(CheatDecodeError::EmptyCode)
        );
        assert!(CheatEngine::decode_for_system(SystemId::Dos, "04000000:FF").is_err());
        assert!(CheatEngine::decode_for_system(SystemId::Dos, "1:000100:8:FF").is_err());
        assert!(CheatEngine::decode_for_system(SystemId::Dos, "000100:8:100").is_err());
        assert!(CheatEngine::decode_for_system(SystemId::Dos, "000100:16:10000").is_err());
        assert!(CheatEngine::decode_for_system(SystemId::Dos, "000100=1=2").is_err());
        assert!(CheatEngine::decode_for_system(SystemId::Dos, "INVALID").is_err());
    }

    #[test]
    fn fmtowns_cheat_decoder_and_engine_le_application() {
        assert_eq!(FmTownsCheatDecoder.format_name(), "FM Towns Raw RAM");
        assert_eq!(
            FmTownsCheatDecoder::resolve_ram_address(0x0010_0000),
            Some((FMTOWNS_CHEAT_REGION_RAM, 0x0010_0000))
        );
        assert_eq!(
            FmTownsCheatDecoder::resolve_ram_address(FMTOWNS_RAM_MAX_ADDR),
            Some((FMTOWNS_CHEAT_REGION_RAM, FMTOWNS_RAM_MAX_ADDR))
        );
        assert_eq!(FmTownsCheatDecoder::resolve_ram_address(0x0200_0000), None);

        assert_eq!(
            FmTownsCheatDecoder.decode("000200:7F").unwrap(),
            CheatKind::RamWrite {
                region_id: FMTOWNS_CHEAT_REGION_RAM,
                addr: 0x000200,
                value: 0x7F,
                width: CheatWidth::U8,
                compare: None,
            }
        );
        assert_eq!(
            FmTownsCheatDecoder.decode("RAM:01FFFFFF=99").unwrap(),
            CheatKind::RamWrite {
                region_id: FMTOWNS_CHEAT_REGION_RAM,
                addr: 0x01FF_FFFF,
                value: 0x99,
                width: CheatWidth::U8,
                compare: None,
            }
        );
        assert_eq!(
            FmTownsCheatDecoder
                .decode("0:00200000:16:270F=000A")
                .unwrap(),
            CheatKind::RamWrite {
                region_id: FMTOWNS_CHEAT_REGION_RAM,
                addr: 0x0020_0000,
                value: 0x270F,
                width: CheatWidth::U16,
                compare: Some(0x000A),
            }
        );
        assert_eq!(
            FmTownsCheatDecoder.decode("004000AA").unwrap(),
            CheatKind::RamWrite {
                region_id: FMTOWNS_CHEAT_REGION_RAM,
                addr: 0x004000,
                value: 0xAA,
                width: CheatWidth::U8,
                compare: None,
            }
        );

        let mut engine = CheatEngine::new();
        engine
            .parse_and_add(SystemId::FmTowns, "Lives", "000020:09")
            .unwrap();
        engine
            .parse_and_add(SystemId::FmTowns, "Score", "000024=000186A0")
            .unwrap();
        assert_ne!(engine.active_table_hash(), [0u8; 32]);

        let mut ram = vec![0u8; 0x100];
        let applied = engine.apply_frame_ram_cheats(
            &mut ram,
            |buf, reg, addr, width| {
                (reg == FMTOWNS_CHEAT_REGION_RAM)
                    .then(|| read_slice_le(buf, addr, width))
                    .flatten()
            },
            |buf, reg, addr, val, width| {
                if reg == FMTOWNS_CHEAT_REGION_RAM {
                    write_slice_le(buf, addr, val, width);
                }
            },
        );
        assert_eq!(applied, 2);
        assert_eq!(ram[0x20], 0x09);
        assert_eq!(&ram[0x24..0x28], &100_000u32.to_le_bytes());

        // Validation & bounds (32 MiB ceiling).
        assert_eq!(
            CheatEngine::decode_for_system(SystemId::FmTowns, ""),
            Err(CheatDecodeError::EmptyCode)
        );
        assert!(CheatEngine::decode_for_system(SystemId::FmTowns, "02000000:FF").is_err());
        assert!(CheatEngine::decode_for_system(SystemId::FmTowns, "1:000100:8:FF").is_err());
        assert!(CheatEngine::decode_for_system(SystemId::FmTowns, "000100:8:1FF").is_err());
        assert!(CheatEngine::decode_for_system(SystemId::FmTowns, "BADCODE").is_err());
    }

    #[test]
    fn mcd_action_replay_and_raw_main_prg_word_ram_be_application() {
        assert_eq!(
            McdActionReplayDecoder.format_name(),
            "Mega-CD Action Replay"
        );

        // 1. 6-hex & 8-hex PAR codes across Main 68k WRAM, Sub 68k PRG-RAM, and Word RAM.
        assert_eq!(
            McdActionReplayDecoder.decode("FF0100:0063").unwrap(),
            CheatKind::RamWrite {
                region_id: MCD_CHEAT_REGION_MAIN_WRAM,
                addr: 0x0100,
                value: 0x0063,
                width: CheatWidth::U16,
                compare: None,
            }
        );
        assert_eq!(
            McdActionReplayDecoder.decode("FF0102-99").unwrap(),
            CheatKind::RamWrite {
                region_id: MCD_CHEAT_REGION_MAIN_WRAM,
                addr: 0x0102,
                value: 0x99,
                width: CheatWidth::U8,
                compare: None,
            }
        );
        assert_eq!(
            McdActionReplayDecoder.decode("006000:4E71").unwrap(),
            CheatKind::RamWrite {
                region_id: MCD_CHEAT_REGION_PRG_RAM,
                addr: 0x00_6000,
                value: 0x4E71,
                width: CheatWidth::U16,
                compare: None,
            }
        );
        assert_eq!(
            McdActionReplayDecoder.decode("201000:CAFE").unwrap(),
            CheatKind::RamWrite {
                region_id: MCD_CHEAT_REGION_WORD_RAM,
                addr: 0x00_1000,
                value: 0xCAFE,
                width: CheatWidth::U16,
                compare: None,
            }
        );
        assert_eq!(
            McdActionReplayDecoder.decode("081234:AB").unwrap(),
            CheatKind::RamWrite {
                region_id: MCD_CHEAT_REGION_WORD_RAM,
                addr: 0x00_1234,
                value: 0xAB,
                width: CheatWidth::U8,
                compare: None,
            }
        );
        assert_eq!(
            McdActionReplayDecoder.decode("0C0100:55").unwrap(),
            CheatKind::RamWrite {
                region_id: MCD_CHEAT_REGION_WORD_RAM,
                addr: 0x00_0100,
                value: 0x55,
                width: CheatWidth::U8,
                compare: None,
            }
        );
        assert_eq!(
            McdActionReplayDecoder.decode("00201004:DEADBEEF").unwrap(),
            CheatKind::RamWrite {
                region_id: MCD_CHEAT_REGION_WORD_RAM,
                addr: 0x00_1004,
                value: 0xDEAD_BEEF,
                width: CheatWidth::U32,
                compare: None,
            }
        );

        // 2. Raw tagged & numeric region syntax (MAIN, PRG, WORD, 0/1/2).
        assert_eq!(
            McdActionReplayDecoder
                .decode("MAIN:0040:16:1234=0001")
                .unwrap(),
            CheatKind::RamWrite {
                region_id: MCD_CHEAT_REGION_MAIN_WRAM,
                addr: 0x0040,
                value: 0x1234,
                width: CheatWidth::U16,
                compare: Some(0x0001),
            }
        );
        assert_eq!(
            McdActionReplayDecoder.decode("PRG:006020:8:77").unwrap(),
            CheatKind::RamWrite {
                region_id: MCD_CHEAT_REGION_PRG_RAM,
                addr: 0x00_6020,
                value: 0x77,
                width: CheatWidth::U8,
                compare: None,
            }
        );
        assert_eq!(
            McdActionReplayDecoder
                .decode("WORD:03FFFE:16:BEEF")
                .unwrap(),
            CheatKind::RamWrite {
                region_id: MCD_CHEAT_REGION_WORD_RAM,
                addr: 0x03_FFFE,
                value: 0xBEEF,
                width: CheatWidth::U16,
                compare: None,
            }
        );
        assert_eq!(
            McdActionReplayDecoder.decode("1:07FF00:8:AA=55").unwrap(),
            CheatKind::RamWrite {
                region_id: MCD_CHEAT_REGION_PRG_RAM,
                addr: 0x07_FF00,
                value: 0xAA,
                width: CheatWidth::U8,
                compare: Some(0x55),
            }
        );
        assert_eq!(
            McdActionReplayDecoder.decode("0044:2A").unwrap(),
            CheatKind::RamWrite {
                region_id: MCD_CHEAT_REGION_MAIN_WRAM,
                addr: 0x0044,
                value: 0x2A,
                width: CheatWidth::U8,
                compare: None,
            }
        );

        // 3. Multi-line 12-hex Action Replay script with Big-Endian conditionals across all 3 RAMs.
        let script = "\
            D0FF0010 0005\n\
            10FF0012 1234\n\
            E0200020 00AA\n\
            11006000 4E71\n\
            12000030 BEEF\n\
            32000032 00CC";
        let prog = McdActionReplayDecoder::parse_program(script).unwrap();
        let mut main_wram = vec![0u8; 0x100];
        let mut prg_ram = vec![0u8; 0x8000];
        let mut word_ram = vec![0u8; 0x100];

        // Conditions initially false: only unconditional Word RAM writes fire.
        let written1 = prog.apply_to_ram(&mut main_wram, &mut prg_ram, &mut word_ram);
        assert_eq!(written1, 2);
        assert_eq!(&main_wram[0x12..0x14], &[0x00, 0x00]);
        assert_eq!(&prg_ram[0x6000..0x6002], &[0x00, 0x00]);
        assert_eq!(&word_ram[0x30..0x33], &[0xBE, 0xEF, 0xCC]); // Big-Endian!

        // Satisfy both conditionals (Big-Endian 0x0005 in Main WRAM, 0xAA in Word RAM).
        main_wram[0x10] = 0x00;
        main_wram[0x11] = 0x05;
        word_ram[0x20] = 0xAA;
        let written2 = prog.apply_to_ram(&mut main_wram, &mut prg_ram, &mut word_ram);
        assert_eq!(written2, 4);
        assert_eq!(&main_wram[0x12..0x14], &[0x12, 0x34]); // Big-Endian!
        assert_eq!(&prg_ram[0x6000..0x6002], &[0x4E, 0x71]); // Big-Endian!

        // 4. CheatEngine routing, Big-Endian DebugInspector application, and replace_table reload.
        struct MockMcdInspector {
            main_wram: Vec<u8>,
            prg_ram: Vec<u8>,
            word_ram: Vec<u8>,
        }
        impl DebugInspector for MockMcdInspector {
            fn cpu_count(&self) -> u8 {
                2
            }
            fn read_registers(&self, _cpu: u8) -> Vec<wasmulator_core_api::RegisterEntry> {
                Vec::new()
            }
            fn memory_regions(&self) -> &'static [wasmulator_core_api::MemoryRegionDesc] {
                &[]
            }
            fn read_memory(&self, region_id: u8, offset: u32, out: &mut [u8]) -> usize {
                let buf: &[u8] = match region_id {
                    MCD_CHEAT_REGION_MAIN_WRAM => &self.main_wram,
                    MCD_CHEAT_REGION_PRG_RAM => &self.prg_ram,
                    MCD_CHEAT_REGION_WORD_RAM => &self.word_ram,
                    _ => return 0,
                };
                let start = offset as usize;
                if start >= buf.len() {
                    return 0;
                }
                let n = out.len().min(buf.len() - start);
                out[..n].copy_from_slice(&buf[start..start + n]);
                n
            }
            fn write_memory(&mut self, region_id: u8, offset: u32, data: &[u8]) -> usize {
                let buf: &mut [u8] = match region_id {
                    MCD_CHEAT_REGION_MAIN_WRAM => &mut self.main_wram,
                    MCD_CHEAT_REGION_PRG_RAM => &mut self.prg_ram,
                    MCD_CHEAT_REGION_WORD_RAM => &mut self.word_ram,
                    _ => return 0,
                };
                let start = offset as usize;
                if start >= buf.len() {
                    return 0;
                }
                let n = data.len().min(buf.len() - start);
                buf[start..start + n].copy_from_slice(&data[..n]);
                n
            }
            fn disassemble(
                &self,
                _cpu: u8,
                _addr: u32,
                _count: usize,
            ) -> Vec<wasmulator_core_api::DisasmLine> {
                Vec::new()
            }
            fn inspect_video_state(&self) -> wasmulator_core_api::VideoDebugSnapshot {
                wasmulator_core_api::VideoDebugSnapshot::default()
            }
            fn set_breakpoint(
                &mut self,
                _cpu_id: u8,
                _addr: u32,
                _kind: wasmulator_core_api::BreakpointKind,
            ) -> u32 {
                0
            }
            fn clear_breakpoint(&mut self, _id: u32) {}
        }

        let mut engine = CheatEngine::new();
        engine
            .parse_and_add(SystemId::Mcd, "MainLives", "FF0020:09")
            .unwrap();
        engine
            .parse_and_add(SystemId::Mcd, "MainHp16", "FF0022:03E7")
            .unwrap();
        engine
            .parse_and_add(SystemId::Mcd, "PrgPatch", "006010:4E71")
            .unwrap();
        engine
            .parse_and_add(SystemId::Mcd, "WordCond", "D0200040 0007\n12000042 CAFE")
            .unwrap();
        let hash_before = engine.active_table_hash();
        assert_ne!(hash_before, [0u8; 32]);

        // Rebuilding engine via `replace_table` re-compiles all dynamic MCD programs identically.
        let mut engine2 = CheatEngine::new();
        engine2.replace_table(engine.table().clone());
        assert_eq!(engine2.active_table_hash(), hash_before);

        let mut insp = MockMcdInspector {
            main_wram: vec![0u8; 0x100],
            prg_ram: vec![0u8; 0x8000],
            word_ram: vec![0u8; 0x100],
        };
        insp.word_ram[0x40] = 0x00;
        insp.word_ram[0x41] = 0x07;
        let applied = engine2.apply_frame_to_inspector(&mut insp);
        assert_eq!(applied, 4);
        assert_eq!(insp.main_wram[0x20], 0x09);
        assert_eq!(&insp.main_wram[0x22..0x24], &[0x03, 0xE7]); // Big-Endian!
        assert_eq!(&insp.prg_ram[0x6010..0x6012], &[0x4E, 0x71]); // Big-Endian!
        assert_eq!(&insp.word_ram[0x42..0x44], &[0xCA, 0xFE]); // Big-Endian!

        // 5. Validation & error cases.
        assert_eq!(
            CheatEngine::decode_for_system(SystemId::Mcd, " "),
            Err(CheatDecodeError::EmptyCode)
        );
        assert!(CheatEngine::decode_for_system(SystemId::Mcd, "400000:1234").is_err());
        assert!(CheatEngine::decode_for_system(SystemId::Mcd, "PRG:080000:FF").is_err());
        assert!(CheatEngine::decode_for_system(SystemId::Mcd, "WORD:240000:FF").is_err());
        assert!(CheatEngine::decode_for_system(SystemId::Mcd, "3:0010:8:FF").is_err());
        assert!(CheatEngine::decode_for_system(SystemId::Mcd, "D0FF0010 0001").is_err());
        assert!(CheatEngine::decode_for_system(SystemId::Mcd, "99FF0010 0001").is_err());
    }
}
