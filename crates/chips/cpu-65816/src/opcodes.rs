// SPDX-License-Identifier: MIT
//! Complete 256-entry WDC 65C816 opcode metadata table.

/// WDC 65C816 addressing modes.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum AddressingMode {
    /// Implied (1 byte).
    Implied,
    /// Accumulator `A` (1 byte).
    Accumulator,
    /// Fixed 8-bit immediate `#$nn` (2 bytes; e.g. `REP`, `SEP`, `BRK`, `COP`, `WDM`).
    Immediate8,
    /// Accumulator-width immediate `#$nn` or `#$nnnn` (2 bytes if `M=1`, 3 bytes if `M=0`).
    ImmediateM,
    /// Index-width immediate `#$nn` or `#$nnnn` (2 bytes if `X=1`, 3 bytes if `X=0`).
    ImmediateX,
    /// Direct Page `$nn` (2 bytes).
    DirectPage,
    /// Direct Page indexed by X `$nn,X` (2 bytes).
    DirectPageX,
    /// Direct Page indexed by Y `$nn,Y` (2 bytes).
    DirectPageY,
    /// Direct Page Indirect `($nn)` (2 bytes).
    DirectPageIndirect,
    /// Direct Page Indexed Indirect `($nn,X)` (2 bytes).
    DirectPageIndirectX,
    /// Direct Page Indirect Indexed `($nn),Y` (2 bytes).
    DirectPageIndirectY,
    /// Direct Page Indirect Long `[$nn]` (2 bytes).
    DirectPageIndirectLong,
    /// Direct Page Indirect Long Indexed `[$nn],Y` (2 bytes).
    DirectPageIndirectLongY,
    /// Stack Relative `$nn,S` (2 bytes).
    StackRelative,
    /// Stack Relative Indirect Indexed `($nn,S),Y` (2 bytes).
    StackRelativeIndirectY,
    /// Absolute `$nnnn` (3 bytes).
    Absolute,
    /// Absolute indexed by X `$nnnn,X` (3 bytes).
    AbsoluteX,
    /// Absolute indexed by Y `$nnnn,Y` (3 bytes).
    AbsoluteY,
    /// Absolute Long `$nnnnnn` (4 bytes).
    AbsoluteLong,
    /// Absolute Long indexed by X `$nnnnnn,X` (4 bytes).
    AbsoluteLongX,
    /// Absolute Indirect `($nnnn)` (3 bytes; `JMP ($nnnn)`).
    AbsoluteIndirect,
    /// Absolute Indirect Long `[$nnnn]` (3 bytes; `JML [$nnnn]`).
    AbsoluteIndirectLong,
    /// Absolute Indexed Indirect `($nnnn,X)` (3 bytes; `JMP`/`JSR ($nnnn,X)`).
    AbsoluteIndexedIndirect,
    /// Program Counter Relative 8-bit signed branch (2 bytes).
    Relative8,
    /// Program Counter Relative 16-bit signed branch/push (3 bytes; `BRL`, `PER`).
    Relative16,
    /// Block move `$src,$dst` (3 bytes; machine order: opcode, dst_bank, src_bank).
    BlockMove,
}

impl AddressingMode {
    /// Return the encoded length in bytes of an instruction using this addressing mode,
    /// given the current effective `M` (accumulator 8-bit) and `X` (index 8-bit) flags.
    #[inline]
    pub const fn instruction_len(self, flag_m: bool, flag_x: bool) -> u8 {
        match self {
            Self::Implied | Self::Accumulator => 1,
            Self::Immediate8
            | Self::DirectPage
            | Self::DirectPageX
            | Self::DirectPageY
            | Self::DirectPageIndirect
            | Self::DirectPageIndirectX
            | Self::DirectPageIndirectY
            | Self::DirectPageIndirectLong
            | Self::DirectPageIndirectLongY
            | Self::StackRelative
            | Self::StackRelativeIndirectY
            | Self::Relative8 => 2,
            Self::ImmediateM => {
                if flag_m {
                    2
                } else {
                    3
                }
            }
            Self::ImmediateX => {
                if flag_x {
                    2
                } else {
                    3
                }
            }
            Self::Absolute
            | Self::AbsoluteX
            | Self::AbsoluteY
            | Self::AbsoluteIndirect
            | Self::AbsoluteIndirectLong
            | Self::AbsoluteIndexedIndirect
            | Self::Relative16
            | Self::BlockMove => 3,
            Self::AbsoluteLong | Self::AbsoluteLongX => 4,
        }
    }
}

/// Static metadata describing one WDC 65C816 opcode byte.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct OpcodeInfo {
    /// Three-letter assembly mnemonic (e.g., `"LDA"`, `"JSL"`, `"MVN"`).
    pub mnemonic: &'static str,
    /// Addressing mode.
    pub mode: AddressingMode,
    /// Minimum cycle count in 8-bit native mode with `DL == 0` and no page cross.
    pub base_cycles: u8,
}

const fn op(mnemonic: &'static str, mode: AddressingMode, base_cycles: u8) -> OpcodeInfo {
    OpcodeInfo {
        mnemonic,
        mode,
        base_cycles,
    }
}

use AddressingMode::{
    Absolute as Abs, AbsoluteIndexedIndirect as AbsIdxInd, AbsoluteIndirect as AbsInd,
    AbsoluteIndirectLong as AbsIndL, AbsoluteLong as AbsL, AbsoluteLongX as AbsLX,
    AbsoluteX as AbsX, AbsoluteY as AbsY, Accumulator as Acc, BlockMove as Blk, DirectPage as Dp,
    DirectPageIndirect as DpInd, DirectPageIndirectLong as DpIndL,
    DirectPageIndirectLongY as DpIndLY, DirectPageIndirectX as DpIndX,
    DirectPageIndirectY as DpIndY, DirectPageX as DpX, DirectPageY as DpY, Immediate8 as Imm8,
    ImmediateM as ImmM, ImmediateX as ImmX, Implied as Imp, Relative16 as Rel16, Relative8 as Rel8,
    StackRelative as Sr, StackRelativeIndirectY as SrY,
};

/// Complete 256-entry WDC 65C816 opcode table indexed by opcode byte (`0x00..=0xFF`).
pub const OPCODE_TABLE: [OpcodeInfo; 256] = [
    // 0x00..=0x0F
    op("BRK", Imm8, 7),
    op("ORA", DpIndX, 6),
    op("COP", Imm8, 7),
    op("ORA", Sr, 4),
    op("TSB", Dp, 5),
    op("ORA", Dp, 3),
    op("ASL", Dp, 5),
    op("ORA", DpIndL, 6),
    op("PHP", Imp, 3),
    op("ORA", ImmM, 2),
    op("ASL", Acc, 2),
    op("PHD", Imp, 4),
    op("TSB", Abs, 6),
    op("ORA", Abs, 4),
    op("ASL", Abs, 6),
    op("ORA", AbsL, 5),
    // 0x10..=0x1F
    op("BPL", Rel8, 2),
    op("ORA", DpIndY, 5),
    op("ORA", DpInd, 5),
    op("ORA", SrY, 7),
    op("TRB", Dp, 5),
    op("ORA", DpX, 4),
    op("ASL", DpX, 6),
    op("ORA", DpIndLY, 6),
    op("CLC", Imp, 2),
    op("ORA", AbsY, 4),
    op("INC", Acc, 2),
    op("TCS", Imp, 2),
    op("TRB", Abs, 6),
    op("ORA", AbsX, 4),
    op("ASL", AbsX, 7),
    op("ORA", AbsLX, 5),
    // 0x20..=0x2F
    op("JSR", Abs, 6),
    op("AND", DpIndX, 6),
    op("JSL", AbsL, 8),
    op("AND", Sr, 4),
    op("BIT", Dp, 3),
    op("AND", Dp, 3),
    op("ROL", Dp, 5),
    op("AND", DpIndL, 6),
    op("PLP", Imp, 4),
    op("AND", ImmM, 2),
    op("ROL", Acc, 2),
    op("PLD", Imp, 5),
    op("BIT", Abs, 4),
    op("AND", Abs, 4),
    op("ROL", Abs, 6),
    op("AND", AbsL, 5),
    // 0x30..=0x3F
    op("BMI", Rel8, 2),
    op("AND", DpIndY, 5),
    op("AND", DpInd, 5),
    op("AND", SrY, 7),
    op("BIT", DpX, 4),
    op("AND", DpX, 4),
    op("ROL", DpX, 6),
    op("AND", DpIndLY, 6),
    op("SEC", Imp, 2),
    op("AND", AbsY, 4),
    op("DEC", Acc, 2),
    op("TSC", Imp, 2),
    op("BIT", AbsX, 4),
    op("AND", AbsX, 4),
    op("ROL", AbsX, 7),
    op("AND", AbsLX, 5),
    // 0x40..=0x4F
    op("RTI", Imp, 6),
    op("EOR", DpIndX, 6),
    op("WDM", Imm8, 2),
    op("EOR", Sr, 4),
    op("MVP", Blk, 7),
    op("EOR", Dp, 3),
    op("LSR", Dp, 5),
    op("EOR", DpIndL, 6),
    op("PHA", Imp, 3),
    op("EOR", ImmM, 2),
    op("LSR", Acc, 2),
    op("PHK", Imp, 3),
    op("JMP", Abs, 3),
    op("EOR", Abs, 4),
    op("LSR", Abs, 6),
    op("EOR", AbsL, 5),
    // 0x50..=0x5F
    op("BVC", Rel8, 2),
    op("EOR", DpIndY, 5),
    op("EOR", DpInd, 5),
    op("EOR", SrY, 7),
    op("MVN", Blk, 7),
    op("EOR", DpX, 4),
    op("LSR", DpX, 6),
    op("EOR", DpIndLY, 6),
    op("CLI", Imp, 2),
    op("EOR", AbsY, 4),
    op("PHY", Imp, 3),
    op("TCD", Imp, 2),
    op("JML", AbsL, 4),
    op("EOR", AbsX, 4),
    op("LSR", AbsX, 7),
    op("EOR", AbsLX, 5),
    // 0x60..=0x6F
    op("RTS", Imp, 6),
    op("ADC", DpIndX, 6),
    op("PER", Rel16, 6),
    op("ADC", Sr, 4),
    op("STZ", Dp, 3),
    op("ADC", Dp, 3),
    op("ROR", Dp, 5),
    op("ADC", DpIndL, 6),
    op("PLA", Imp, 4),
    op("ADC", ImmM, 2),
    op("ROR", Acc, 2),
    op("RTL", Imp, 6),
    op("JMP", AbsInd, 5),
    op("ADC", Abs, 4),
    op("ROR", Abs, 6),
    op("ADC", AbsL, 5),
    // 0x70..=0x7F
    op("BVS", Rel8, 2),
    op("ADC", DpIndY, 5),
    op("ADC", DpInd, 5),
    op("ADC", SrY, 7),
    op("STZ", DpX, 4),
    op("ADC", DpX, 4),
    op("ROR", DpX, 6),
    op("ADC", DpIndLY, 6),
    op("SEI", Imp, 2),
    op("ADC", AbsY, 4),
    op("PLY", Imp, 4),
    op("TDC", Imp, 2),
    op("JMP", AbsIdxInd, 6),
    op("ADC", AbsX, 4),
    op("ROR", AbsX, 7),
    op("ADC", AbsLX, 5),
    // 0x80..=0x8F
    op("BRA", Rel8, 3),
    op("STA", DpIndX, 6),
    op("BRL", Rel16, 4),
    op("STA", Sr, 4),
    op("STY", Dp, 3),
    op("STA", Dp, 3),
    op("STX", Dp, 3),
    op("STA", DpIndL, 6),
    op("DEY", Imp, 2),
    op("BIT", ImmM, 2),
    op("TXA", Imp, 2),
    op("PHB", Imp, 3),
    op("STY", Abs, 4),
    op("STA", Abs, 4),
    op("STX", Abs, 4),
    op("STA", AbsL, 5),
    // 0x90..=0x9F
    op("BCC", Rel8, 2),
    op("STA", DpIndY, 6),
    op("STA", DpInd, 5),
    op("STA", SrY, 7),
    op("STY", DpX, 4),
    op("STA", DpX, 4),
    op("STX", DpY, 4),
    op("STA", DpIndLY, 6),
    op("TYA", Imp, 2),
    op("STA", AbsY, 5),
    op("TXS", Imp, 2),
    op("TXY", Imp, 2),
    op("STZ", Abs, 4),
    op("STA", AbsX, 5),
    op("STZ", AbsX, 5),
    op("STA", AbsLX, 5),
    // 0xA0..=0xAF
    op("LDY", ImmX, 2),
    op("LDA", DpIndX, 6),
    op("LDX", ImmX, 2),
    op("LDA", Sr, 4),
    op("LDY", Dp, 3),
    op("LDA", Dp, 3),
    op("LDX", Dp, 3),
    op("LDA", DpIndL, 6),
    op("TAY", Imp, 2),
    op("LDA", ImmM, 2),
    op("TAX", Imp, 2),
    op("PLB", Imp, 4),
    op("LDY", Abs, 4),
    op("LDA", Abs, 4),
    op("LDX", Abs, 4),
    op("LDA", AbsL, 5),
    // 0xB0..=0xBF
    op("BCS", Rel8, 2),
    op("LDA", DpIndY, 5),
    op("LDA", DpInd, 5),
    op("LDA", SrY, 7),
    op("LDY", DpX, 4),
    op("LDA", DpX, 4),
    op("LDX", DpY, 4),
    op("LDA", DpIndLY, 6),
    op("CLV", Imp, 2),
    op("LDA", AbsY, 4),
    op("TSX", Imp, 2),
    op("TYX", Imp, 2),
    op("LDY", AbsX, 4),
    op("LDA", AbsX, 4),
    op("LDX", AbsY, 4),
    op("LDA", AbsLX, 5),
    // 0xC0..=0xCF
    op("CPY", ImmX, 2),
    op("CMP", DpIndX, 6),
    op("REP", Imm8, 3),
    op("CMP", Sr, 4),
    op("CPY", Dp, 3),
    op("CMP", Dp, 3),
    op("DEC", Dp, 5),
    op("CMP", DpIndL, 6),
    op("INY", Imp, 2),
    op("CMP", ImmM, 2),
    op("DEX", Imp, 2),
    op("WAI", Imp, 3),
    op("CPY", Abs, 4),
    op("CMP", Abs, 4),
    op("DEC", Abs, 6),
    op("CMP", AbsL, 5),
    // 0xD0..=0xDF
    op("BNE", Rel8, 2),
    op("CMP", DpIndY, 5),
    op("CMP", DpInd, 5),
    op("CMP", SrY, 7),
    op("PEI", DpInd, 6),
    op("CMP", DpX, 4),
    op("DEC", DpX, 6),
    op("CMP", DpIndLY, 6),
    op("CLD", Imp, 2),
    op("CMP", AbsY, 4),
    op("PHX", Imp, 3),
    op("STP", Imp, 3),
    op("JML", AbsIndL, 6),
    op("CMP", AbsX, 4),
    op("DEC", AbsX, 7),
    op("CMP", AbsLX, 5),
    // 0xE0..=0xEF
    op("CPX", ImmX, 2),
    op("SBC", DpIndX, 6),
    op("SEP", Imm8, 3),
    op("SBC", Sr, 4),
    op("CPX", Dp, 3),
    op("SBC", Dp, 3),
    op("INC", Dp, 5),
    op("SBC", DpIndL, 6),
    op("INX", Imp, 2),
    op("SBC", ImmM, 2),
    op("NOP", Imp, 2),
    op("XBA", Imp, 3),
    op("CPX", Abs, 4),
    op("SBC", Abs, 4),
    op("INC", Abs, 6),
    op("SBC", AbsL, 5),
    // 0xF0..=0xFF
    op("BEQ", Rel8, 2),
    op("SBC", DpIndY, 5),
    op("SBC", DpInd, 5),
    op("SBC", SrY, 7),
    op("PEA", Abs, 5),
    op("SBC", DpX, 4),
    op("INC", DpX, 6),
    op("SBC", DpIndLY, 6),
    op("SED", Imp, 2),
    op("SBC", AbsY, 4),
    op("PLX", Imp, 4),
    op("XCE", Imp, 2),
    op("JSR", AbsIdxInd, 8),
    op("SBC", AbsX, 4),
    op("INC", AbsX, 7),
    op("SBC", AbsLX, 5),
];
