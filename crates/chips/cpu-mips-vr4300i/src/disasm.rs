// SPDX-License-Identifier: MIT
//! Complete clean-room NEC VR4300i (64-bit MIPS III + COP0/TLB + COP1 FPU)
//! disassembler for TUI debugging, GDB-stub inspection, and trace logs.

#[cfg(feature = "alloc")]
use alloc::format;
#[cfg(feature = "alloc")]
use alloc::string::String;
#[cfg(feature = "alloc")]
use alloc::vec::Vec;

#[cfg(feature = "alloc")]
use crate::mips::sext32;
use crate::BusVr4300;

/// Canonical MIPS III GPR register names.
pub const GPR_NAMES: [&str; 32] = [
    "$zero", "$at", "$v0", "$v1", "$a0", "$a1", "$a2", "$a3", "$t0", "$t1", "$t2", "$t3", "$t4",
    "$t5", "$t6", "$t7", "$s0", "$s1", "$s2", "$s3", "$s4", "$s5", "$s6", "$s7", "$t8", "$t9",
    "$k0", "$k1", "$gp", "$sp", "$fp", "$ra",
];

/// Canonical NEC VR4300i COP0 register names (`$0..=$31`).
pub const COP0_NAMES: [&str; 32] = [
    "Index", "Random", "EntryLo0", "EntryLo1", "Context", "PageMask", "Wired", "$7", "BadVAddr",
    "Count", "EntryHi", "Compare", "Status", "Cause", "EPC", "PRId", "Config", "LLAddr", "WatchLo",
    "WatchHi", "XContext", "$21", "$22", "$23", "$24", "$25", "PErr", "CacheErr", "TagLo", "TagHi",
    "ErrorEPC", "$31",
];

#[cfg(feature = "alloc")]
const FPU_COND_NAMES: [&str; 16] = [
    "f", "un", "eq", "ueq", "olt", "ult", "ole", "ule", "sf", "ngle", "seq", "ngl", "lt", "nge",
    "le", "ngt",
];

/// One disassembled VR4300i instruction.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DisassembledInstruction {
    /// 64-bit virtual address of the instruction.
    pub pc: u64,
    /// Raw 32-bit Big-Endian instruction word.
    pub raw: u32,
    /// Formatted MIPS III assembly mnemonic and operands.
    #[cfg(feature = "alloc")]
    pub text: String,
    /// Static mnemonic slice (always available even without `alloc`).
    pub mnemonic: &'static str,
}

#[cfg(feature = "alloc")]
#[inline]
const fn gpr(r: usize) -> &'static str {
    GPR_NAMES[r & 31]
}

#[cfg(feature = "alloc")]
#[inline]
const fn cop0(r: usize) -> &'static str {
    COP0_NAMES[r & 31]
}

/// Disassemble one raw 32-bit VR4300i instruction at `pc`.
pub fn disassemble_word(pc: u64, raw: u32) -> DisassembledInstruction {
    let mnemonic = static_mnemonic(raw);

    #[cfg(feature = "alloc")]
    let text = if raw == 0 {
        String::from("nop")
    } else {
        let op = (raw >> 26) as u8;
        let rs = ((raw >> 21) & 0x1F) as usize;
        let rt = ((raw >> 16) & 0x1F) as usize;
        let rd = ((raw >> 11) & 0x1F) as usize;
        let sa = ((raw >> 6) & 0x1F) as usize;
        let funct = (raw & 0x3F) as u8;
        let imm16 = (raw & 0xFFFF) as u16;
        let simm = imm16 as i16;
        let branch_target = pc
            .wrapping_add(4)
            .wrapping_add(sext32(((simm as i32) << 2) as u32));
        let jump_target =
            (pc.wrapping_add(4) & 0xFFFF_FFFF_F000_0000) | u64::from((raw & 0x03FF_FFFF) << 2);
        match op {
            0x00 => match funct {
                0x00 => format!("sll {}, {}, {}", gpr(rd), gpr(rt), sa),
                0x02 => format!("srl {}, {}, {}", gpr(rd), gpr(rt), sa),
                0x03 => format!("sra {}, {}, {}", gpr(rd), gpr(rt), sa),
                0x04 => format!("sllv {}, {}, {}", gpr(rd), gpr(rt), gpr(rs)),
                0x06 => format!("srlv {}, {}, {}", gpr(rd), gpr(rt), gpr(rs)),
                0x07 => format!("srav {}, {}, {}", gpr(rd), gpr(rt), gpr(rs)),
                0x08 => format!("jr {}", gpr(rs)),
                0x09 => {
                    if rd == 31 {
                        format!("jalr {}", gpr(rs))
                    } else {
                        format!("jalr {}, {}", gpr(rd), gpr(rs))
                    }
                }
                0x0C => format!("syscall 0x{:05X}", (raw >> 6) & 0xFFFFF),
                0x0D => format!("break 0x{:05X}", (raw >> 6) & 0xFFFFF),
                0x0F => String::from("sync"),
                0x10 => format!("mfhi {}", gpr(rd)),
                0x11 => format!("mthi {}", gpr(rs)),
                0x12 => format!("mflo {}", gpr(rd)),
                0x13 => format!("mtlo {}", gpr(rs)),
                0x14 => format!("dsllv {}, {}, {}", gpr(rd), gpr(rt), gpr(rs)),
                0x16 => format!("dsrlv {}, {}, {}", gpr(rd), gpr(rt), gpr(rs)),
                0x17 => format!("dsrav {}, {}, {}", gpr(rd), gpr(rt), gpr(rs)),
                0x18 => format!("mult {}, {}", gpr(rs), gpr(rt)),
                0x19 => format!("multu {}, {}", gpr(rs), gpr(rt)),
                0x1A => format!("div {}, {}", gpr(rs), gpr(rt)),
                0x1B => format!("divu {}, {}", gpr(rs), gpr(rt)),
                0x1C => format!("dmult {}, {}", gpr(rs), gpr(rt)),
                0x1D => format!("dmultu {}, {}", gpr(rs), gpr(rt)),
                0x1E => format!("ddiv {}, {}", gpr(rs), gpr(rt)),
                0x1F => format!("ddivu {}, {}", gpr(rs), gpr(rt)),
                0x20 | 0x21 | 0x22 | 0x23 | 0x24 | 0x25 | 0x26 | 0x27 | 0x2A | 0x2B | 0x2C
                | 0x2D | 0x2E | 0x2F => {
                    format!("{mnemonic} {}, {}, {}", gpr(rd), gpr(rs), gpr(rt))
                }
                0x30 | 0x31 | 0x32 | 0x33 | 0x34 | 0x36 => {
                    format!("{mnemonic} {}, {}", gpr(rs), gpr(rt))
                }
                0x38 | 0x3A | 0x3B | 0x3C | 0x3E | 0x3F => {
                    format!("{mnemonic} {}, {}, {}", gpr(rd), gpr(rt), sa)
                }
                _ => format!(".word 0x{raw:08X}"),
            },
            0x01 => match rt as u8 {
                0x00 | 0x01 | 0x02 | 0x03 | 0x10 | 0x11 | 0x12 | 0x13 => {
                    format!("{mnemonic} {}, 0x{:08X}", gpr(rs), branch_target as u32)
                }
                0x08 | 0x09 | 0x0A | 0x0B | 0x0C | 0x0E => {
                    format!("{mnemonic} {}, {simm}", gpr(rs))
                }
                _ => format!(".word 0x{raw:08X}"),
            },
            0x02 | 0x03 => format!("{mnemonic} 0x{:08X}", jump_target as u32),
            0x04 | 0x05 | 0x14 | 0x15 => {
                format!(
                    "{mnemonic} {}, {}, 0x{:08X}",
                    gpr(rs),
                    gpr(rt),
                    branch_target as u32
                )
            }
            0x06 | 0x07 | 0x16 | 0x17 => {
                format!("{mnemonic} {}, 0x{:08X}", gpr(rs), branch_target as u32)
            }
            0x08 | 0x09 | 0x0A | 0x0B | 0x18 | 0x19 => {
                format!("{mnemonic} {}, {}, {simm}", gpr(rt), gpr(rs))
            }
            0x0C..=0x0E => format!("{mnemonic} {}, {}, 0x{imm16:04X}", gpr(rt), gpr(rs)),
            0x0F => format!("lui {}, 0x{imm16:04X}", gpr(rt)),
            0x10 => {
                if (rs & 0x10) != 0 {
                    String::from(mnemonic)
                } else {
                    match rs as u8 {
                        0x00 | 0x01 | 0x04 | 0x05 => {
                            format!("{mnemonic} {}, {}", gpr(rt), cop0(rd))
                        }
                        _ => format!(".word 0x{raw:08X}"),
                    }
                }
            }
            0x11 => match rs as u8 {
                0x00 | 0x01 | 0x04 | 0x05 => format!("{mnemonic} {}, $f{rd}", gpr(rt)),
                0x02 | 0x06 => format!("{mnemonic} {}, $fcr{rd}", gpr(rt)),
                0x08 => format!("{mnemonic} 0x{:08X}", branch_target as u32),
                0x10 | 0x11 => {
                    let suffix = if rs == 0x10 { "s" } else { "d" };
                    match funct {
                        0x00..=0x03 => format!("{mnemonic} $f{sa}, $f{rd}, $f{rt}"),
                        0x04..=0x0F | 0x20 | 0x21 | 0x24 | 0x25 => {
                            format!("{mnemonic} $f{sa}, $f{rd}")
                        }
                        0x30..=0x3F => format!(
                            "c.{}.{suffix} $f{rd}, $f{rt}",
                            FPU_COND_NAMES[(funct & 0x0F) as usize]
                        ),
                        _ => format!(".word 0x{raw:08X}"),
                    }
                }
                0x14 | 0x15 => format!("{mnemonic} $f{sa}, $f{rd}"),
                _ => format!(".word 0x{raw:08X}"),
            },
            0x1A | 0x1B | 0x20..=0x2E | 0x30 | 0x34 | 0x37 | 0x38 | 0x3C | 0x3F => {
                format!("{mnemonic} {}, {simm}({})", gpr(rt), gpr(rs))
            }
            0x2F => format!("cache 0x{rt:02X}, {simm}({})", gpr(rs)),
            0x31 | 0x35 | 0x39 | 0x3D => format!("{mnemonic} $f{rt}, {simm}({})", gpr(rs)),
            _ => format!(".word 0x{raw:08X}"),
        }
    };

    DisassembledInstruction {
        pc,
        raw,
        #[cfg(feature = "alloc")]
        text,
        mnemonic,
    }
}

/// Disassemble one instruction at physical address `paddr` (displaying virtual address `vaddr`).
pub fn disassemble_at<B: BusVr4300>(bus: &B, paddr: u32, vaddr: u64) -> DisassembledInstruction {
    let raw = bus.peek32(paddr & !3);
    disassemble_word(vaddr, raw)
}

/// Disassemble `count` consecutive instructions starting at `(paddr, vaddr)`.
#[cfg(feature = "alloc")]
pub fn disassemble<B: BusVr4300>(
    bus: &B,
    start_paddr: u32,
    start_vaddr: u64,
    count: usize,
) -> Vec<DisassembledInstruction> {
    let mut out = Vec::with_capacity(count);
    for i in 0..count {
        let off = (i as u32) * 4;
        out.push(disassemble_at(
            bus,
            start_paddr.wrapping_add(off),
            start_vaddr.wrapping_add(u64::from(off)),
        ));
    }
    out
}

/// Return static mnemonic string for any VR4300i opcode word.
pub const fn static_mnemonic(raw: u32) -> &'static str {
    if raw == 0 {
        return "nop";
    }
    let op = (raw >> 26) as u8;
    let rs = ((raw >> 21) & 0x1F) as u8;
    let rt = ((raw >> 16) & 0x1F) as u8;
    let funct = (raw & 0x3F) as u8;

    match op {
        0x00 => match funct {
            0x00 => "sll",
            0x02 => "srl",
            0x03 => "sra",
            0x04 => "sllv",
            0x06 => "srlv",
            0x07 => "srav",
            0x08 => "jr",
            0x09 => "jalr",
            0x0C => "syscall",
            0x0D => "break",
            0x0F => "sync",
            0x10 => "mfhi",
            0x11 => "mthi",
            0x12 => "mflo",
            0x13 => "mtlo",
            0x14 => "dsllv",
            0x16 => "dsrlv",
            0x17 => "dsrav",
            0x18 => "mult",
            0x19 => "multu",
            0x1A => "div",
            0x1B => "divu",
            0x1C => "dmult",
            0x1D => "dmultu",
            0x1E => "ddiv",
            0x1F => "ddivu",
            0x20 => "add",
            0x21 => "addu",
            0x22 => "sub",
            0x23 => "subu",
            0x24 => "and",
            0x25 => "or",
            0x26 => "xor",
            0x27 => "nor",
            0x2A => "slt",
            0x2B => "sltu",
            0x2C => "dadd",
            0x2D => "daddu",
            0x2E => "dsub",
            0x2F => "dsubu",
            0x30 => "tge",
            0x31 => "tgeu",
            0x32 => "tlt",
            0x33 => "tltu",
            0x34 => "teq",
            0x36 => "tne",
            0x38 => "dsll",
            0x3A => "dsrl",
            0x3B => "dsra",
            0x3C => "dsll32",
            0x3E => "dsrl32",
            0x3F => "dsra32",
            _ => ".word",
        },
        0x01 => match rt {
            0x00 => "bltz",
            0x01 => "bgez",
            0x02 => "bltzl",
            0x03 => "bgezl",
            0x08 => "tgei",
            0x09 => "tgeiu",
            0x0A => "tlti",
            0x0B => "tltiu",
            0x0C => "teqi",
            0x0E => "tnei",
            0x10 => "bltzal",
            0x11 => "bgezal",
            0x12 => "bltzall",
            0x13 => "bgezall",
            _ => ".word",
        },
        0x02 => "j",
        0x03 => "jal",
        0x04 => "beq",
        0x05 => "bne",
        0x06 => "blez",
        0x07 => "bgtz",
        0x08 => "addi",
        0x09 => "addiu",
        0x0A => "slti",
        0x0B => "sltiu",
        0x0C => "andi",
        0x0D => "ori",
        0x0E => "xori",
        0x0F => "lui",
        0x10 => {
            if (rs & 0x10) != 0 {
                match funct {
                    0x01 => "tlbr",
                    0x02 => "tlbwi",
                    0x06 => "tlbwr",
                    0x08 => "tlbp",
                    0x18 => "eret",
                    _ => ".word",
                }
            } else {
                match rs {
                    0x00 => "mfc0",
                    0x01 => "dmfc0",
                    0x04 => "mtc0",
                    0x05 => "dmtc0",
                    _ => ".word",
                }
            }
        }
        0x11 => match rs {
            0x00 => "mfc1",
            0x01 => "dmfc1",
            0x02 => "cfc1",
            0x04 => "mtc1",
            0x05 => "dmtc1",
            0x06 => "ctc1",
            0x08 => match rt & 3 {
                0 => "bc1f",
                1 => "bc1t",
                2 => "bc1fl",
                _ => "bc1tl",
            },
            0x10 => match funct {
                0x00 => "add.s",
                0x01 => "sub.s",
                0x02 => "mul.s",
                0x03 => "div.s",
                0x04 => "sqrt.s",
                0x05 => "abs.s",
                0x06 => "mov.s",
                0x07 => "neg.s",
                0x08 => "round.l.s",
                0x09 => "trunc.l.s",
                0x0A => "ceil.l.s",
                0x0B => "floor.l.s",
                0x0C => "round.w.s",
                0x0D => "trunc.w.s",
                0x0E => "ceil.w.s",
                0x0F => "floor.w.s",
                0x21 => "cvt.d.s",
                0x24 => "cvt.w.s",
                0x25 => "cvt.l.s",
                0x30..=0x3F => "c.cond.s",
                _ => ".word",
            },
            0x11 => match funct {
                0x00 => "add.d",
                0x01 => "sub.d",
                0x02 => "mul.d",
                0x03 => "div.d",
                0x04 => "sqrt.d",
                0x05 => "abs.d",
                0x06 => "mov.d",
                0x07 => "neg.d",
                0x08 => "round.l.d",
                0x09 => "trunc.l.d",
                0x0A => "ceil.l.d",
                0x0B => "floor.l.d",
                0x0C => "round.w.d",
                0x0D => "trunc.w.d",
                0x0E => "ceil.w.d",
                0x0F => "floor.w.d",
                0x20 => "cvt.s.d",
                0x24 => "cvt.w.d",
                0x25 => "cvt.l.d",
                0x30..=0x3F => "c.cond.d",
                _ => ".word",
            },
            0x14 => match funct {
                0x20 => "cvt.s.w",
                0x21 => "cvt.d.w",
                _ => ".word",
            },
            0x15 => match funct {
                0x20 => "cvt.s.l",
                0x21 => "cvt.d.l",
                _ => ".word",
            },
            _ => ".word",
        },
        0x14 => "beql",
        0x15 => "bnel",
        0x16 => "blezl",
        0x17 => "bgtzl",
        0x18 => "daddi",
        0x19 => "daddiu",
        0x1A => "ldl",
        0x1B => "ldr",
        0x20 => "lb",
        0x21 => "lh",
        0x22 => "lwl",
        0x23 => "lw",
        0x24 => "lbu",
        0x25 => "lhu",
        0x26 => "lwr",
        0x27 => "lwu",
        0x28 => "sb",
        0x29 => "sh",
        0x2A => "swl",
        0x2B => "sw",
        0x2C => "sdl",
        0x2D => "sdr",
        0x2E => "swr",
        0x2F => "cache",
        0x30 => "ll",
        0x31 => "lwc1",
        0x34 => "lld",
        0x35 => "ldc1",
        0x37 => "ld",
        0x38 => "sc",
        0x39 => "swc1",
        0x3C => "scd",
        0x3D => "sdc1",
        0x3F => "sd",
        _ => ".word",
    }
}
