// SPDX-License-Identifier: MIT
//! Side-effect-free 16-bit and 32-bit x86 (8086/V30/286/386) + 80387 x87
//! disassembler for `DebugInspector` and GDB RSP.

use core::fmt;

#[cfg(feature = "alloc")]
use alloc::string::{String, ToString};

use crate::bus::X86Bus;
use crate::decode::{decode_insn, pfx, DecodedInsn};
use crate::mmu::X86Fault;
use crate::state::{seg, CpuModel, X86State};

const REG8: [&str; 8] = ["al", "cl", "dl", "bl", "ah", "ch", "dh", "bh"];
const REG16: [&str; 8] = ["ax", "cx", "dx", "bx", "sp", "bp", "si", "di"];
const REG32: [&str; 8] = ["eax", "ecx", "edx", "ebx", "esp", "ebp", "esi", "edi"];
const SEGS: [&str; 6] = ["es", "cs", "ss", "ds", "fs", "gs"];
const ALU_OPS: [&str; 8] = ["add", "or", "adc", "sbb", "and", "sub", "xor", "cmp"];
const SHIFT_OPS: [&str; 8] = ["rol", "ror", "rcl", "rcr", "shl", "shr", "sal", "sar"];
const CC_NAMES: [&str; 16] = [
    "o", "no", "b", "ae", "e", "ne", "be", "a", "s", "ns", "p", "np", "l", "ge", "le", "g",
];
const RM16_BASES: [&str; 8] = ["bx+si", "bx+di", "bp+si", "bp+di", "si", "di", "bp", "bx"];

/// Disassembled x86 instruction with address, decoded record, and byte length.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct DisassembledInsn {
    pub addr: u32,
    pub model: CpuModel,
    pub insn: DecodedInsn,
    pub len: u8,
}

impl DisassembledInsn {
    #[cfg(feature = "alloc")]
    pub fn format_text(&self) -> String {
        self.to_string()
    }
}

impl fmt::Display for DisassembledInsn {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt_insn(f, self.addr, self.model, self.insn)
    }
}

/// Disassemble one instruction directly from a byte slice at logical offset `addr`.
pub fn disassemble_bytes(
    bytes: &[u8],
    addr: u32,
    model: CpuModel,
    default_32: bool,
) -> Option<DisassembledInsn> {
    let insn = decode_insn(model, default_32, addr, |off| {
        let idx = if default_32 {
            off.wrapping_sub(addr) as usize
        } else {
            (off.wrapping_sub(addr) & 0xFFFF) as usize
        };
        bytes
            .get(idx)
            .copied()
            .ok_or(X86Fault::GeneralProtection(0))
    })
    .ok()?;
    Some(DisassembledInsn {
        addr,
        model,
        len: insn.len,
        insn,
    })
}

/// Disassemble one instruction at `(state.segs[CS], state.eip)` via side-effect-free `peek8`.
pub fn disassemble_at<B: X86Bus>(state: &X86State, bus: &B, eip: u32) -> Option<DisassembledInsn> {
    let default_32 = state.cs_is_32();
    let model = state.model;
    let insn = decode_insn(model, default_32, eip, |off| {
        let lin = state.segs[seg::CS].base.wrapping_add(off);
        let phys = state
            .translate_linear_peek(bus, lin)
            .ok_or(X86Fault::GeneralProtection(0))?;
        Ok(bus.peek8(phys))
    })
    .ok()?;
    Some(DisassembledInsn {
        addr: eip,
        model,
        len: insn.len,
        insn,
    })
}

#[inline]
fn reg_name(idx: usize, op32: bool) -> &'static str {
    if op32 {
        REG32[idx & 7]
    } else {
        REG16[idx & 7]
    }
}

fn fmt_mem(f: &mut fmt::Formatter<'_>, insn: DecodedInsn, size_hint: Option<&str>) -> fmt::Result {
    if let Some(sz) = size_hint {
        write!(f, "{sz} ")?;
    }
    if let Some(s) = insn.seg_override_opt() {
        write!(f, "{}:", SEGS[s % 6])?;
    }
    write!(f, "[")?;
    let m = insn.modrm >> 6;
    let rm = (insn.modrm & 7) as usize;
    if insn.addr32 {
        if rm == 4 {
            let scale = 1u8 << (insn.sib >> 6);
            let index = ((insn.sib >> 3) & 7) as usize;
            let base = (insn.sib & 7) as usize;
            let mut printed = false;
            if !(base == 5 && m == 0) {
                write!(f, "{}", REG32[base])?;
                printed = true;
            }
            if index != 4 {
                if printed {
                    write!(f, "+")?;
                }
                if scale > 1 {
                    write!(f, "{}*{}", REG32[index], scale)?;
                } else {
                    write!(f, "{}", REG32[index])?;
                }
                printed = true;
            }
            if m == 1 || m == 2 || (m == 0 && base == 5) {
                fmt_disp(f, insn.disp, m == 1, printed)?;
            }
        } else if m == 0 && rm == 5 {
            write!(f, "0x{:08x}", insn.disp)?;
        } else {
            write!(f, "{}", REG32[rm])?;
            if m == 1 || m == 2 {
                fmt_disp(f, insn.disp, m == 1, true)?;
            }
        }
    } else if m == 0 && rm == 6 {
        write!(f, "0x{:04x}", insn.disp as u16)?;
    } else {
        write!(f, "{}", RM16_BASES[rm])?;
        if m == 1 || m == 2 {
            fmt_disp(f, insn.disp, m == 1, true)?;
        }
    }
    write!(f, "]")
}

fn fmt_disp(f: &mut fmt::Formatter<'_>, disp: u32, signed8: bool, has_base: bool) -> fmt::Result {
    if !has_base {
        return write!(f, "0x{disp:x}");
    }
    if signed8 {
        let d = disp as i32;
        if d < 0 {
            write!(f, "-0x{:x}", d.unsigned_abs())
        } else if d > 0 {
            write!(f, "+0x{d:x}")
        } else {
            Ok(())
        }
    } else if disp != 0 {
        write!(f, "+0x{disp:x}")
    } else {
        Ok(())
    }
}

fn fmt_rm(f: &mut fmt::Formatter<'_>, insn: DecodedInsn, size: u8, hint: bool) -> fmt::Result {
    if (insn.modrm >> 6) == 3 {
        let rm = (insn.modrm & 7) as usize;
        match size {
            1 => write!(f, "{}", REG8[rm]),
            2 => write!(f, "{}", REG16[rm]),
            _ => write!(f, "{}", REG32[rm]),
        }
    } else {
        let h = if hint {
            Some(match size {
                1 => "byte ptr",
                2 => "word ptr",
                4 => "dword ptr",
                8 => "qword ptr",
                10 => "tbyte ptr",
                _ => "ptr",
            })
        } else {
            None
        };
        fmt_mem(f, insn, h)
    }
}

fn fmt_insn(
    f: &mut fmt::Formatter<'_>,
    addr: u32,
    model: CpuModel,
    insn: DecodedInsn,
) -> fmt::Result {
    if (insn.prefixes & pfx::LOCK) != 0 {
        write!(f, "lock ")?;
    }
    if (insn.prefixes & pfx::REPE) != 0 {
        write!(f, "rep ")?;
    } else if (insn.prefixes & pfx::REPNE) != 0 {
        write!(f, "repne ")?;
    } else if (insn.prefixes & pfx::V30_REPC) != 0 {
        write!(f, "repc ")?;
    } else if (insn.prefixes & pfx::V30_REPNC) != 0 {
        write!(f, "repnc ")?;
    }

    let next = if insn.op32 {
        addr.wrapping_add(u32::from(insn.len))
    } else {
        addr.wrapping_add(u32::from(insn.len)) & 0xFFFF
    };
    let sz: u8 = if insn.op32 { 4 } else { 2 };
    let r = ((insn.modrm >> 3) & 7) as usize;

    if insn.is_0f() {
        return fmt_0f(f, next, model, insn);
    }

    let op = insn.opcode;
    match op {
        0x00 | 0x08 | 0x10 | 0x18 | 0x20 | 0x28 | 0x30 | 0x38 => {
            write!(f, "{} ", ALU_OPS[((op >> 3) & 7) as usize])?;
            fmt_rm(f, insn, 1, false)?;
            write!(f, ", {}", REG8[r])
        }
        0x01 | 0x09 | 0x11 | 0x19 | 0x21 | 0x29 | 0x31 | 0x39 => {
            write!(f, "{} ", ALU_OPS[((op >> 3) & 7) as usize])?;
            fmt_rm(f, insn, sz, false)?;
            write!(f, ", {}", reg_name(r, insn.op32))
        }
        0x02 | 0x0A | 0x12 | 0x1A | 0x22 | 0x2A | 0x32 | 0x3A => {
            write!(f, "{} {}, ", ALU_OPS[((op >> 3) & 7) as usize], REG8[r])?;
            fmt_rm(f, insn, 1, false)
        }
        0x03 | 0x0B | 0x13 | 0x1B | 0x23 | 0x2B | 0x33 | 0x3B => {
            write!(
                f,
                "{} {}, ",
                ALU_OPS[((op >> 3) & 7) as usize],
                reg_name(r, insn.op32)
            )?;
            fmt_rm(f, insn, sz, false)
        }
        0x04 | 0x0C | 0x14 | 0x1C | 0x24 | 0x2C | 0x34 | 0x3C => {
            write!(
                f,
                "{} al, 0x{:02x}",
                ALU_OPS[((op >> 3) & 7) as usize],
                insn.imm as u8
            )
        }
        0x05 | 0x0D | 0x15 | 0x1D | 0x25 | 0x2D | 0x35 | 0x3D => {
            write!(
                f,
                "{} {}, 0x{:x}",
                ALU_OPS[((op >> 3) & 7) as usize],
                reg_name(0, insn.op32),
                insn.imm
            )
        }
        0x06 | 0x0E | 0x16 | 0x1E => write!(f, "push {}", SEGS[((op >> 3) & 3) as usize]),
        0x07 | 0x17 | 0x1F => write!(f, "pop {}", SEGS[((op >> 3) & 3) as usize]),
        0x0F if model.is_8086_class() => write!(f, "pop cs"),
        0x0F => write!(f, "db 0x0f"),
        0x27 => write!(f, "daa"),
        0x2F => write!(f, "das"),
        0x37 => write!(f, "aaa"),
        0x3F => write!(f, "aas"),
        0x40..=0x47 => write!(f, "inc {}", reg_name((op & 7) as usize, insn.op32)),
        0x48..=0x4F => write!(f, "dec {}", reg_name((op & 7) as usize, insn.op32)),
        0x50..=0x57 => write!(f, "push {}", reg_name((op & 7) as usize, insn.op32)),
        0x58..=0x5F => write!(f, "pop {}", reg_name((op & 7) as usize, insn.op32)),
        0x60..=0x6F if model.is_8086_class() => {
            let t = next.wrapping_add(insn.imm) & 0xFFFF;
            write!(f, "j{} 0x{:04x}", CC_NAMES[(op & 0xF) as usize], t)
        }
        0x60 => write!(f, "{}", if insn.op32 { "pushad" } else { "pusha" }),
        0x61 => write!(f, "{}", if insn.op32 { "popad" } else { "popa" }),
        0x62 => {
            write!(f, "bound {}, ", reg_name(r, insn.op32))?;
            fmt_rm(f, insn, sz, false)
        }
        0x63..=0x67 if model.is_v30mz() => write!(f, "nop"),
        0x63 => {
            write!(f, "arpl ")?;
            fmt_rm(f, insn, 2, false)?;
            write!(f, ", {}", REG16[r])
        }
        0x68 | 0x6A => write!(f, "push 0x{:x}", insn.imm),
        0x69 | 0x6B => {
            write!(f, "imul {}, ", reg_name(r, insn.op32))?;
            fmt_rm(f, insn, sz, false)?;
            write!(f, ", 0x{:x}", insn.imm)
        }
        0x6C => write!(f, "insb"),
        0x6D => write!(f, "{}", if insn.op32 { "insd" } else { "insw" }),
        0x6E => write!(f, "outsb"),
        0x6F => write!(f, "{}", if insn.op32 { "outsd" } else { "outsw" }),
        0x70..=0x7F => {
            let t = if insn.op32 {
                next.wrapping_add(insn.imm)
            } else {
                next.wrapping_add(insn.imm) & 0xFFFF
            };
            write!(f, "j{} 0x{t:x}", CC_NAMES[(op & 0xF) as usize])
        }
        0x80..=0x83 => {
            write!(f, "{} ", ALU_OPS[r])?;
            fmt_rm(f, insn, if op == 0x80 || op == 0x82 { 1 } else { sz }, true)?;
            write!(f, ", 0x{:x}", insn.imm)
        }
        0x84 => {
            write!(f, "test ")?;
            fmt_rm(f, insn, 1, false)?;
            write!(f, ", {}", REG8[r])
        }
        0x85 => {
            write!(f, "test ")?;
            fmt_rm(f, insn, sz, false)?;
            write!(f, ", {}", reg_name(r, insn.op32))
        }
        0x86 => {
            write!(f, "xchg ")?;
            fmt_rm(f, insn, 1, false)?;
            write!(f, ", {}", REG8[r])
        }
        0x87 => {
            write!(f, "xchg ")?;
            fmt_rm(f, insn, sz, false)?;
            write!(f, ", {}", reg_name(r, insn.op32))
        }
        0x88 => {
            write!(f, "mov ")?;
            fmt_rm(f, insn, 1, false)?;
            write!(f, ", {}", REG8[r])
        }
        0x89 => {
            write!(f, "mov ")?;
            fmt_rm(f, insn, sz, false)?;
            write!(f, ", {}", reg_name(r, insn.op32))
        }
        0x8A => {
            write!(f, "mov {}, ", REG8[r])?;
            fmt_rm(f, insn, 1, false)
        }
        0x8B => {
            write!(f, "mov {}, ", reg_name(r, insn.op32))?;
            fmt_rm(f, insn, sz, false)
        }
        0x8C => {
            write!(f, "mov ")?;
            fmt_rm(f, insn, 2, false)?;
            write!(f, ", {}", SEGS[r % 6])
        }
        0x8D => {
            write!(f, "lea {}, ", reg_name(r, insn.op32))?;
            fmt_mem(f, insn, None)
        }
        0x8E => {
            write!(f, "mov {}, ", SEGS[r % 6])?;
            fmt_rm(f, insn, 2, false)
        }
        0x8F => {
            write!(f, "pop ")?;
            fmt_rm(f, insn, sz, true)
        }
        0x90 => write!(f, "nop"),
        0x91..=0x97 => write!(
            f,
            "xchg {}, {}",
            reg_name(0, insn.op32),
            reg_name((op & 7) as usize, insn.op32)
        ),
        0x98 => write!(f, "{}", if insn.op32 { "cwde" } else { "cbw" }),
        0x99 => write!(f, "{}", if insn.op32 { "cdq" } else { "cwd" }),
        0x9A => write!(f, "call far 0x{:04x}:0x{:x}", insn.imm2, insn.imm),
        0x9B => write!(f, "wait"),
        0x9C => write!(f, "{}", if insn.op32 { "pushfd" } else { "pushf" }),
        0x9D => write!(f, "{}", if insn.op32 { "popfd" } else { "popf" }),
        0x9E => write!(f, "sahf"),
        0x9F => write!(f, "lahf"),
        0xA0 => write!(f, "mov al, [0x{:x}]", insn.disp),
        0xA1 => write!(f, "mov {}, [0x{:x}]", reg_name(0, insn.op32), insn.disp),
        0xA2 => write!(f, "mov [0x{:x}], al", insn.disp),
        0xA3 => write!(f, "mov [0x{:x}], {}", insn.disp, reg_name(0, insn.op32)),
        0xA4 => write!(f, "movsb"),
        0xA5 => write!(f, "{}", if insn.op32 { "movsd" } else { "movsw" }),
        0xA6 => write!(f, "cmpsb"),
        0xA7 => write!(f, "{}", if insn.op32 { "cmpsd" } else { "cmpsw" }),
        0xA8 => write!(f, "test al, 0x{:02x}", insn.imm as u8),
        0xA9 => write!(f, "test {}, 0x{:x}", reg_name(0, insn.op32), insn.imm),
        0xAA => write!(f, "stosb"),
        0xAB => write!(f, "{}", if insn.op32 { "stosd" } else { "stosw" }),
        0xAC => write!(f, "lodsb"),
        0xAD => write!(f, "{}", if insn.op32 { "lodsd" } else { "lodsw" }),
        0xAE => write!(f, "scasb"),
        0xAF => write!(f, "{}", if insn.op32 { "scasd" } else { "scasw" }),
        0xB0..=0xB7 => write!(
            f,
            "mov {}, 0x{:02x}",
            REG8[(op & 7) as usize],
            insn.imm as u8
        ),
        0xB8..=0xBF => write!(
            f,
            "mov {}, 0x{:x}",
            reg_name((op & 7) as usize, insn.op32),
            insn.imm
        ),
        0xC0 | 0xC1 if !model.is_8086_class() => {
            write!(f, "{} ", SHIFT_OPS[r])?;
            fmt_rm(f, insn, if op == 0xC0 { 1 } else { sz }, true)?;
            write!(f, ", 0x{:02x}", insn.imm as u8)
        }
        0xC2 => write!(f, "ret 0x{:04x}", insn.imm as u16),
        0xC3 => write!(f, "ret"),
        0xC4 => {
            write!(f, "les {}, ", reg_name(r, insn.op32))?;
            fmt_mem(f, insn, None)
        }
        0xC5 => {
            write!(f, "lds {}, ", reg_name(r, insn.op32))?;
            fmt_mem(f, insn, None)
        }
        0xC6 => {
            write!(f, "mov ")?;
            fmt_rm(f, insn, 1, true)?;
            write!(f, ", 0x{:02x}", insn.imm as u8)
        }
        0xC7 => {
            write!(f, "mov ")?;
            fmt_rm(f, insn, sz, true)?;
            write!(f, ", 0x{:x}", insn.imm)
        }
        0xC8 if !model.is_8086_class() => {
            write!(f, "enter 0x{:04x}, 0x{:02x}", insn.imm, insn.imm2)
        }
        0xC9 if !model.is_8086_class() => write!(f, "leave"),
        0xCA => write!(f, "retf 0x{:04x}", insn.imm as u16),
        0xCB => write!(f, "retf"),
        0xCC => write!(f, "int3"),
        0xCD => write!(f, "int 0x{:02x}", insn.imm as u8),
        0xCE => write!(f, "into"),
        0xCF => write!(f, "{}", if insn.op32 { "iretd" } else { "iret" }),
        0xD0..=0xD3 => {
            let cnt = if (op & 2) == 0 { "1" } else { "cl" };
            write!(f, "{} ", SHIFT_OPS[r])?;
            fmt_rm(f, insn, if (op & 1) == 0 { 1 } else { sz }, true)?;
            write!(f, ", {cnt}")
        }
        0xD4 => write!(f, "aam 0x{:02x}", insn.imm as u8),
        0xD5 => write!(f, "aad 0x{:02x}", insn.imm as u8),
        0xD6 => write!(f, "salc"),
        0xD7 => write!(f, "xlat"),
        0xD8..=0xDF => fmt_x87(f, insn),
        0xE0..=0xE3 => {
            let mnem = [
                "loopne",
                "loope",
                "loop",
                if insn.addr32 { "jecxz" } else { "jcxz" },
            ][(op - 0xE0) as usize];
            let t = if insn.op32 {
                next.wrapping_add(insn.imm)
            } else {
                next.wrapping_add(insn.imm) & 0xFFFF
            };
            write!(f, "{mnem} 0x{t:x}")
        }
        0xE4 => write!(f, "in al, 0x{:02x}", insn.imm as u8),
        0xE5 => write!(f, "in {}, 0x{:02x}", reg_name(0, insn.op32), insn.imm as u8),
        0xE6 => write!(f, "out 0x{:02x}, al", insn.imm as u8),
        0xE7 => write!(
            f,
            "out 0x{:02x}, {}",
            insn.imm as u8,
            reg_name(0, insn.op32)
        ),
        0xE8 => {
            let t = if insn.op32 {
                next.wrapping_add(insn.imm)
            } else {
                next.wrapping_add(insn.imm) & 0xFFFF
            };
            write!(f, "call 0x{t:x}")
        }
        0xE9 | 0xEB => {
            let t = if insn.op32 {
                next.wrapping_add(insn.imm)
            } else {
                next.wrapping_add(insn.imm) & 0xFFFF
            };
            write!(f, "jmp 0x{t:x}")
        }
        0xEA => write!(f, "jmp far 0x{:04x}:0x{:x}", insn.imm2, insn.imm),
        0xEC => write!(f, "in al, dx"),
        0xED => write!(f, "in {}, dx", reg_name(0, insn.op32)),
        0xEE => write!(f, "out dx, al"),
        0xEF => write!(f, "out dx, {}", reg_name(0, insn.op32)),
        0xF1 => write!(f, "icebp"),
        0xF4 => write!(f, "hlt"),
        0xF5 => write!(f, "cmc"),
        0xF6 | 0xF7 => {
            let w = if op == 0xF6 { 1 } else { sz };
            let ops = ["test", "test", "not", "neg", "mul", "imul", "div", "idiv"];
            write!(f, "{} ", ops[r])?;
            fmt_rm(f, insn, w, true)?;
            if r <= 1 {
                write!(f, ", 0x{:x}", insn.imm)?;
            }
            Ok(())
        }
        0xF8 => write!(f, "clc"),
        0xF9 => write!(f, "stc"),
        0xFA => write!(f, "cli"),
        0xFB => write!(f, "sti"),
        0xFC => write!(f, "cld"),
        0xFD => write!(f, "std"),
        0xFE => {
            let mnem = if r == 0 {
                "inc"
            } else if r == 1 {
                "dec"
            } else {
                "db 0xfe"
            };
            write!(f, "{mnem} ")?;
            fmt_rm(f, insn, 1, true)
        }
        0xFF => {
            let ops = [
                "inc", "dec", "call", "call far", "jmp", "jmp far", "push", "ud",
            ];
            write!(f, "{} ", ops[r])?;
            fmt_rm(f, insn, sz, true)
        }
        _ => write!(f, "db 0x{op:02x}"),
    }
}

fn fmt_0f(
    f: &mut fmt::Formatter<'_>,
    next: u32,
    model: CpuModel,
    insn: DecodedInsn,
) -> fmt::Result {
    let op2 = insn.opcode;
    let r = ((insn.modrm >> 3) & 7) as usize;
    let rm = (insn.modrm & 7) as usize;
    let sz: u8 = if insn.op32 { 4 } else { 2 };

    if model.is_v30() {
        return match op2 {
            0x10..=0x17 => {
                let name = ["test1", "clr1", "set1", "not1"][((op2 - 0x10) >> 1) as usize];
                write!(f, "{name} ")?;
                fmt_rm(f, insn, if (op2 & 1) == 0 { 1 } else { 2 }, true)?;
                write!(f, ", cl")
            }
            0x18..=0x1F => {
                let name = ["test1", "clr1", "set1", "not1"][((op2 - 0x18) >> 1) as usize];
                write!(f, "{name} ")?;
                fmt_rm(f, insn, if (op2 & 1) == 0 { 1 } else { 2 }, true)?;
                write!(f, ", 0x{:02x}", insn.imm as u8)
            }
            0x20 => write!(f, "add4s"),
            0x22 => write!(f, "sub4s"),
            0x26 => write!(f, "cmp4s"),
            0x28 => {
                write!(f, "rol4 ")?;
                fmt_rm(f, insn, 1, true)
            }
            0x2A => {
                write!(f, "ror4 ")?;
                fmt_rm(f, insn, 1, true)
            }
            0x31 => write!(f, "ins {}, {}", REG8[rm], REG8[r]),
            0x33 => write!(f, "ext {}, {}", REG8[rm], REG8[r]),
            0x39 => write!(f, "ins {}, 0x{:x}", REG8[rm], insn.imm & 0xF),
            0x3B => write!(f, "ext {}, 0x{:x}", REG8[rm], insn.imm & 0xF),
            0xFF => write!(f, "brkem 0x{:02x}", insn.imm as u8),
            _ => write!(f, "db 0x0f, 0x{op2:02x}"),
        };
    }

    match op2 {
        0x00 => {
            let names = ["sldt", "str", "lldt", "ltr", "verr", "verw", "ud", "ud"];
            write!(f, "{} ", names[r])?;
            fmt_rm(f, insn, 2, false)
        }
        0x01 => {
            let names = [
                "sgdt", "sidt", "lgdt", "lidt", "smsw", "ud", "lmsw", "invlpg",
            ];
            write!(f, "{} ", names[r])?;
            fmt_rm(f, insn, 2, false)
        }
        0x02 => {
            write!(f, "lar {}, ", reg_name(r, insn.op32))?;
            fmt_rm(f, insn, 2, false)
        }
        0x03 => {
            write!(f, "lsl {}, ", reg_name(r, insn.op32))?;
            fmt_rm(f, insn, 2, false)
        }
        0x05 => write!(f, "loadall"),
        0x06 => write!(f, "clts"),
        0x20 => write!(f, "mov {}, cr{r}", REG32[rm]),
        0x21 => write!(f, "mov {}, dr{r}", REG32[rm]),
        0x22 => write!(f, "mov cr{r}, {}", REG32[rm]),
        0x23 => write!(f, "mov dr{r}, {}", REG32[rm]),
        0x24 => write!(f, "mov {}, tr{r}", REG32[rm]),
        0x26 => write!(f, "mov tr{r}, {}", REG32[rm]),
        0x80..=0x8F => {
            let t = if insn.op32 {
                next.wrapping_add(insn.imm)
            } else {
                next.wrapping_add(insn.imm) & 0xFFFF
            };
            write!(f, "j{} 0x{t:x}", CC_NAMES[(op2 & 0xF) as usize])
        }
        0x90..=0x9F => {
            write!(f, "set{} ", CC_NAMES[(op2 & 0xF) as usize])?;
            fmt_rm(f, insn, 1, false)
        }
        0xA0 => write!(f, "push fs"),
        0xA1 => write!(f, "pop fs"),
        0xA8 => write!(f, "push gs"),
        0xA9 => write!(f, "pop gs"),
        0xA3 | 0xAB | 0xB3 | 0xBB => {
            let name = match op2 {
                0xA3 => "bt",
                0xAB => "bts",
                0xB3 => "btr",
                _ => "btc",
            };
            write!(f, "{name} ")?;
            fmt_rm(f, insn, sz, false)?;
            write!(f, ", {}", reg_name(r, insn.op32))
        }
        0xA4 | 0xA5 | 0xAC | 0xAD => {
            let name = if op2 == 0xA4 || op2 == 0xA5 {
                "shld"
            } else {
                "shrd"
            };
            write!(f, "{name} ")?;
            fmt_rm(f, insn, sz, false)?;
            if op2 == 0xA4 || op2 == 0xAC {
                write!(f, ", {}, 0x{:02x}", reg_name(r, insn.op32), insn.imm as u8)
            } else {
                write!(f, ", {}, cl", reg_name(r, insn.op32))
            }
        }
        0xAF => {
            write!(f, "imul {}, ", reg_name(r, insn.op32))?;
            fmt_rm(f, insn, sz, false)
        }
        0xB0 | 0xB1 => {
            write!(f, "cmpxchg ")?;
            fmt_rm(f, insn, if op2 == 0xB0 { 1 } else { sz }, false)?;
            write!(
                f,
                ", {}",
                if op2 == 0xB0 {
                    REG8[r]
                } else {
                    reg_name(r, insn.op32)
                }
            )
        }
        0xB2 | 0xB4 | 0xB5 => {
            let name = match op2 {
                0xB2 => "lss",
                0xB4 => "lfs",
                _ => "lgs",
            };
            write!(f, "{name} {}, ", reg_name(r, insn.op32))?;
            fmt_mem(f, insn, None)
        }
        0xB6 | 0xB7 | 0xBE | 0xBF => {
            let name = if op2 < 0xB8 { "movzx" } else { "movsx" };
            let src_sz = if (op2 & 1) == 0 { 1 } else { 2 };
            write!(f, "{name} {}, ", reg_name(r, insn.op32))?;
            fmt_rm(f, insn, src_sz, true)
        }
        0xBA => {
            let name = match r {
                4 => "bt",
                5 => "bts",
                6 => "btr",
                7 => "btc",
                _ => "ud",
            };
            write!(f, "{name} ")?;
            fmt_rm(f, insn, sz, true)?;
            write!(f, ", 0x{:02x}", insn.imm as u8)
        }
        0xBC | 0xBD => {
            let name = if op2 == 0xBC { "bsf" } else { "bsr" };
            write!(f, "{name} {}, ", reg_name(r, insn.op32))?;
            fmt_rm(f, insn, sz, false)
        }
        0xC0 | 0xC1 => {
            write!(f, "xadd ")?;
            fmt_rm(f, insn, if op2 == 0xC0 { 1 } else { sz }, false)?;
            write!(
                f,
                ", {}",
                if op2 == 0xC0 {
                    REG8[r]
                } else {
                    reg_name(r, insn.op32)
                }
            )
        }
        0xC8..=0xCF => write!(f, "bswap {}", REG32[(op2 & 7) as usize]),
        _ => write!(f, "db 0x0f, 0x{op2:02x}"),
    }
}

fn fmt_x87(f: &mut fmt::Formatter<'_>, insn: DecodedInsn) -> fmt::Result {
    let op = insn.opcode;
    let m = insn.modrm >> 6;
    let r = ((insn.modrm >> 3) & 7) as usize;
    let rm = insn.modrm & 7;
    let arith = [
        "fadd", "fmul", "fcom", "fcomp", "fsub", "fsubr", "fdiv", "fdivr",
    ];
    let iarith = [
        "fiadd", "fimul", "ficom", "ficomp", "fisub", "fisubr", "fidiv", "fidivr",
    ];

    if m != 3 {
        match op {
            0xD8 => {
                write!(f, "{} ", arith[r])?;
                fmt_mem(f, insn, Some("dword ptr"))
            }
            0xD9 => {
                let names = [
                    "fld", "ud", "fst", "fstp", "fldenv", "fldcw", "fnstenv", "fnstcw",
                ];
                write!(f, "{} ", names[r])?;
                fmt_mem(f, insn, if r <= 3 { Some("dword ptr") } else { None })
            }
            0xDA => {
                write!(f, "{} ", iarith[r])?;
                fmt_mem(f, insn, Some("dword ptr"))
            }
            0xDB => {
                let names = ["fild", "ud", "fist", "fistp", "ud", "fld", "ud", "fstp"];
                let hint = if r >= 5 {
                    Some("tbyte ptr")
                } else {
                    Some("dword ptr")
                };
                write!(f, "{} ", names[r])?;
                fmt_mem(f, insn, hint)
            }
            0xDC => {
                write!(f, "{} ", arith[r])?;
                fmt_mem(f, insn, Some("qword ptr"))
            }
            0xDD => {
                let names = [
                    "fld", "ud", "fst", "fstp", "frstor", "ud", "fnsave", "fnstsw",
                ];
                write!(f, "{} ", names[r])?;
                fmt_mem(f, insn, if r <= 3 { Some("qword ptr") } else { None })
            }
            0xDE => {
                write!(f, "{} ", iarith[r])?;
                fmt_mem(f, insn, Some("word ptr"))
            }
            _ => {
                let names = [
                    "fild", "ud", "fist", "fistp", "fbld", "fild", "fbstp", "fistp",
                ];
                let hint = match r {
                    4 | 6 => Some("tbyte ptr"),
                    5 | 7 => Some("qword ptr"),
                    _ => Some("word ptr"),
                };
                write!(f, "{} ", names[r])?;
                fmt_mem(f, insn, hint)
            }
        }
    } else {
        match (op, insn.modrm) {
            (0xD8, _) => write!(f, "{} st(0), st({rm})", arith[r]),
            (0xD9, 0xC0..=0xC7) => write!(f, "fld st({rm})"),
            (0xD9, 0xC8..=0xCF) => write!(f, "fxch st({rm})"),
            (0xD9, 0xD0) => write!(f, "fnop"),
            (0xD9, 0xE0) => write!(f, "fchs"),
            (0xD9, 0xE1) => write!(f, "fabs"),
            (0xD9, 0xE4) => write!(f, "ftst"),
            (0xD9, 0xE5) => write!(f, "fxam"),
            (0xD9, 0xE8) => write!(f, "fld1"),
            (0xD9, 0xE9) => write!(f, "fldl2t"),
            (0xD9, 0xEA) => write!(f, "fldl2e"),
            (0xD9, 0xEB) => write!(f, "fldpi"),
            (0xD9, 0xEC) => write!(f, "fldlg2"),
            (0xD9, 0xED) => write!(f, "fldln2"),
            (0xD9, 0xEE) => write!(f, "fldz"),
            (0xD9, 0xF0) => write!(f, "f2xm1"),
            (0xD9, 0xF1) => write!(f, "fyl2x"),
            (0xD9, 0xF2) => write!(f, "fptan"),
            (0xD9, 0xF3) => write!(f, "fpatan"),
            (0xD9, 0xF4) => write!(f, "fxtract"),
            (0xD9, 0xF5) => write!(f, "fprem1"),
            (0xD9, 0xF6) => write!(f, "fdecstp"),
            (0xD9, 0xF7) => write!(f, "fincstp"),
            (0xD9, 0xF8) => write!(f, "fprem"),
            (0xD9, 0xF9) => write!(f, "fyl2xp1"),
            (0xD9, 0xFA) => write!(f, "fsqrt"),
            (0xD9, 0xFB) => write!(f, "fsincos"),
            (0xD9, 0xFC) => write!(f, "frndint"),
            (0xD9, 0xFD) => write!(f, "fscale"),
            (0xD9, 0xFE) => write!(f, "fsin"),
            (0xD9, 0xFF) => write!(f, "fcos"),
            (0xDA, 0xE9) => write!(f, "fucompp"),
            (0xDB, 0xE2) => write!(f, "fnclex"),
            (0xDB, 0xE3) => write!(f, "fninit"),
            (0xDC, _) => {
                let dc_ops = [
                    "fadd", "fmul", "fcom", "fcomp", "fsubr", "fsub", "fdivr", "fdiv",
                ];
                write!(f, "{} st({rm}), st(0)", dc_ops[r])
            }
            (0xDD, 0xC0..=0xC7) => write!(f, "ffree st({rm})"),
            (0xDD, 0xD0..=0xD7) => write!(f, "fst st({rm})"),
            (0xDD, 0xD8..=0xDF) => write!(f, "fstp st({rm})"),
            (0xDD, 0xE0..=0xE7) => write!(f, "fucom st({rm})"),
            (0xDD, 0xE8..=0xEF) => write!(f, "fucomp st({rm})"),
            (0xDE, 0xD9) => write!(f, "fcompp"),
            (0xDE, _) => {
                let de_ops = [
                    "faddp", "fmulp", "fcomp", "fcompp", "fsubrp", "fsubp", "fdivrp", "fdivp",
                ];
                write!(f, "{} st({rm}), st(0)", de_ops[r])
            }
            (0xDF, 0xE0) => write!(f, "fnstsw ax"),
            _ => write!(f, "fpu 0x{op:02x} 0x{:02x}", insn.modrm),
        }
    }
}
