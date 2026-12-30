// SPDX-License-Identifier: MIT
//! Clean-room RSP (scalar + COP0 + COP2 VU + LWC2/SWC2) and RDP 64-bit command disassembler
//! & debug state formatting helpers (`no_std` + `alloc`).

use alloc::format;
use alloc::string::String;

use crate::rdp::rdp_cmd;

/// Standard MIPS register names (`$zero..$ra`).
pub const GPR_NAMES: [&str; 32] = [
    "$zero", "$at", "$v0", "$v1", "$a0", "$a1", "$a2", "$a3", "$t0", "$t1", "$t2", "$t3", "$t4",
    "$t5", "$t6", "$t7", "$s0", "$s1", "$s2", "$s3", "$s4", "$s5", "$s6", "$s7", "$t8", "$t9",
    "$k0", "$k1", "$gp", "$sp", "$fp", "$ra",
];

/// COP0 SP/DP register names (`c0..c15`).
pub const COP0_NAMES: [&str; 16] = [
    "SP_MEM_ADDR",
    "SP_DRAM_ADDR",
    "SP_RD_LEN",
    "SP_WR_LEN",
    "SP_STATUS",
    "SP_DMA_FULL",
    "SP_DMA_BUSY",
    "SP_SEMAPHORE",
    "DP_START",
    "DP_END",
    "DP_CURRENT",
    "DP_STATUS",
    "DP_CLOCK",
    "DP_BUSY",
    "DP_PIPE_BUSY",
    "DP_TMEM_BUSY",
];

/// VU element broadcast suffix strings (`0..=15`).
const VU_ELEM_SUFFIX: [&str; 16] = [
    "", "", "[0q]", "[1q]", "[0h]", "[1h]", "[2h]", "[3h]", "[0]", "[1]", "[2]", "[3]", "[4]",
    "[5]", "[6]", "[7]",
];

/// Disassembles one 32-bit RSP instruction (`word`) located at 12-bit byte address `pc`.
pub fn disassemble_rsp(word: u32, pc: u16) -> String {
    if word == 0 {
        return String::from("nop");
    }
    let op = (word >> 26) & 0x3F;
    let rs = ((word >> 21) & 0x1F) as usize;
    let rt = ((word >> 16) & 0x1F) as usize;
    let rd = ((word >> 11) & 0x1F) as usize;
    let sa = (word >> 6) & 0x1F;
    let funct = word & 0x3F;
    let imm16 = (word & 0xFFFF) as u16;
    let simm = imm16 as i16;
    let target = (pc.wrapping_add(4).wrapping_add((simm as i32 * 4) as u16)) & 0x0FFC;

    match op {
        0x00 => match funct {
            0x00 => format!("sll {}, {}, {}", GPR_NAMES[rd], GPR_NAMES[rt], sa),
            0x02 => format!("srl {}, {}, {}", GPR_NAMES[rd], GPR_NAMES[rt], sa),
            0x03 => format!("sra {}, {}, {}", GPR_NAMES[rd], GPR_NAMES[rt], sa),
            0x04 => format!(
                "sllv {}, {}, {}",
                GPR_NAMES[rd], GPR_NAMES[rt], GPR_NAMES[rs]
            ),
            0x06 => format!(
                "srlv {}, {}, {}",
                GPR_NAMES[rd], GPR_NAMES[rt], GPR_NAMES[rs]
            ),
            0x07 => format!(
                "srav {}, {}, {}",
                GPR_NAMES[rd], GPR_NAMES[rt], GPR_NAMES[rs]
            ),
            0x08 => format!("jr {}", GPR_NAMES[rs]),
            0x09 => format!("jalr {}, {}", GPR_NAMES[rd], GPR_NAMES[rs]),
            0x0D => String::from("break"),
            0x20 => format!("add {}, {}, {}", GPR_NAMES[rd], GPR_NAMES[rs], GPR_NAMES[rt]),
            0x21 => format!("addu {}, {}, {}", GPR_NAMES[rd], GPR_NAMES[rs], GPR_NAMES[rt]),
            0x22 => format!("sub {}, {}, {}", GPR_NAMES[rd], GPR_NAMES[rs], GPR_NAMES[rt]),
            0x23 => format!("subu {}, {}, {}", GPR_NAMES[rd], GPR_NAMES[rs], GPR_NAMES[rt]),
            0x24 => format!("and {}, {}, {}", GPR_NAMES[rd], GPR_NAMES[rs], GPR_NAMES[rt]),
            0x25 => format!("or {}, {}, {}", GPR_NAMES[rd], GPR_NAMES[rs], GPR_NAMES[rt]),
            0x26 => format!("xor {}, {}, {}", GPR_NAMES[rd], GPR_NAMES[rs], GPR_NAMES[rt]),
            0x27 => format!("nor {}, {}, {}", GPR_NAMES[rd], GPR_NAMES[rs], GPR_NAMES[rt]),
            0x2A => format!("slt {}, {}, {}", GPR_NAMES[rd], GPR_NAMES[rs], GPR_NAMES[rt]),
            0x2B => format!("sltu {}, {}, {}", GPR_NAMES[rd], GPR_NAMES[rs], GPR_NAMES[rt]),
            _ => format!(".word 0x{word:08X}"),
        },
        0x01 => match rt {
            0x00 => format!("bltz {}, 0x{target:03X}", GPR_NAMES[rs]),
            0x01 => format!("bgez {}, 0x{target:03X}", GPR_NAMES[rs]),
            0x10 => format!("bltzal {}, 0x{target:03X}", GPR_NAMES[rs]),
            0x11 => format!("bgezal {}, 0x{target:03X}", GPR_NAMES[rs]),
            _ => format!(".word 0x{word:08X}"),
        },
        0x02 => format!("j 0x{:03X}", ((word & 0x03FF_FFFF) << 2) & 0x0FFC),
        0x03 => format!("jal 0x{:03X}", ((word & 0x03FF_FFFF) << 2) & 0x0FFC),
        0x04 => format!("beq {}, {}, 0x{target:03X}", GPR_NAMES[rs], GPR_NAMES[rt]),
        0x05 => format!("bne {}, {}, 0x{target:03X}", GPR_NAMES[rs], GPR_NAMES[rt]),
        0x06 => format!("blez {}, 0x{target:03X}", GPR_NAMES[rs]),
        0x07 => format!("bgtz {}, 0x{target:03X}", GPR_NAMES[rs]),
        0x08 => format!("addi {}, {}, {simm}", GPR_NAMES[rt], GPR_NAMES[rs]),
        0x09 => format!("addiu {}, {}, {simm}", GPR_NAMES[rt], GPR_NAMES[rs]),
        0x0A => format!("slti {}, {}, {simm}", GPR_NAMES[rt], GPR_NAMES[rs]),
        0x0B => format!("sltiu {}, {}, {simm}", GPR_NAMES[rt], GPR_NAMES[rs]),
        0x0C => format!("andi {}, {}, 0x{imm16:04X}", GPR_NAMES[rt], GPR_NAMES[rs]),
        0x0D => format!("ori {}, {}, 0x{imm16:04X}", GPR_NAMES[rt], GPR_NAMES[rs]),
        0x0E => format!("xori {}, {}, 0x{imm16:04X}", GPR_NAMES[rt], GPR_NAMES[rs]),
        0x0F => format!("lui {}, 0x{imm16:04X}", GPR_NAMES[rt]),
        0x10 => match rs {
            0x00 => format!("mfc0 {}, {}", GPR_NAMES[rt], COP0_NAMES[rd & 0xF]),
            0x04 => format!("mtc0 {}, {}", GPR_NAMES[rt], COP0_NAMES[rd & 0xF]),
            _ => format!(".word 0x{word:08X}"),
        },
        0x12 => {
            if (word & (1 << 25)) != 0 {
                disassemble_vu(word)
            } else {
                let el = (word >> 7) & 0xF;
                match rs {
                    0x00 => format!("mfc2 {}, $v{rd}[{el}]", GPR_NAMES[rt]),
                    0x02 => format!("cfc2 {}, $vc{}", GPR_NAMES[rt], rd & 3),
                    0x04 => format!("mtc2 {}, $v{rd}[{el}]", GPR_NAMES[rt]),
                    0x06 => format!("ctc2 {}, $vc{}", GPR_NAMES[rt], rd & 3),
                    _ => format!(".word 0x{word:08X}"),
                }
            }
        }
        0x20 => format!("lb {}, {simm}({})", GPR_NAMES[rt], GPR_NAMES[rs]),
        0x21 => format!("lh {}, {simm}({})", GPR_NAMES[rt], GPR_NAMES[rs]),
        0x23 => format!("lw {}, {simm}({})", GPR_NAMES[rt], GPR_NAMES[rs]),
        0x24 => format!("lbu {}, {simm}({})", GPR_NAMES[rt], GPR_NAMES[rs]),
        0x25 => format!("lhu {}, {simm}({})", GPR_NAMES[rt], GPR_NAMES[rs]),
        0x28 => format!("sb {}, {simm}({})", GPR_NAMES[rt], GPR_NAMES[rs]),
        0x29 => format!("sh {}, {simm}({})", GPR_NAMES[rt], GPR_NAMES[rs]),
        0x2B => format!("sw {}, {simm}({})", GPR_NAMES[rt], GPR_NAMES[rs]),
        0x32 => disassemble_lwc2_swc2(word, false),
        0x3A => disassemble_lwc2_swc2(word, true),
        _ => format!(".word 0x{word:08X}"),
    }
}

fn disassemble_lwc2_swc2(word: u32, is_store: bool) -> String {
    let base = ((word >> 21) & 0x1F) as usize;
    let vt = (word >> 16) & 0x1F;
    let subop = (word >> 11) & 0x1F;
    let el = (word >> 7) & 0xF;
    let off = (((word & 0x7F) as i32) << 25) >> 25;
    let mnem = match (is_store, subop) {
        (false, 0x00) => "lbv",
        (false, 0x01) => "lsv",
        (false, 0x02) => "llv",
        (false, 0x03) => "ldv",
        (false, 0x04) => "lqv",
        (false, 0x05) => "lrv",
        (false, 0x06) => "lpv",
        (false, 0x07) => "luv",
        (false, 0x08) => "lhv",
        (false, 0x09) => "lfv",
        (false, 0x0A) => "lwv",
        (false, 0x0B) => "ltv",
        (true, 0x00) => "sbv",
        (true, 0x01) => "ssv",
        (true, 0x02) => "slv",
        (true, 0x03) => "sdv",
        (true, 0x04) => "sqv",
        (true, 0x05) => "srv",
        (true, 0x06) => "spv",
        (true, 0x07) => "suv",
        (true, 0x08) => "shv",
        (true, 0x09) => "sfv",
        (true, 0x0A) => "swv",
        (true, 0x0B) => "stv",
        _ => return format!(".word 0x{word:08X}"),
    };
    format!("{mnem} $v{vt}[{el}], {off}({})", GPR_NAMES[base])
}

fn disassemble_vu(word: u32) -> String {
    let e = ((word >> 21) & 0xF) as usize;
    let vt = (word >> 16) & 0x1F;
    let vs = (word >> 11) & 0x1F;
    let vd = (word >> 6) & 0x1F;
    let func = word & 0x3F;
    let mnem = match func {
        0x00 => "vmulf",
        0x01 => "vmulu",
        0x02 => "vrndp",
        0x03 => "vmulq",
        0x04 => "vmudl",
        0x05 => "vmudm",
        0x06 => "vmudn",
        0x07 => "vmudh",
        0x08 => "vmacf",
        0x09 => "vmacu",
        0x0A => "vrndn",
        0x0B => "vmacq",
        0x0C => "vmadl",
        0x0D => "vmadm",
        0x0E => "vmadn",
        0x0F => "vmadh",
        0x10 => "vadd",
        0x11 => "vsub",
        0x13 => "vabs",
        0x14 => "vaddc",
        0x15 => "vsubc",
        0x1D => "vsar",
        0x20 => "vlt",
        0x21 => "veq",
        0x22 => "vne",
        0x23 => "vge",
        0x24 => "vcl",
        0x25 => "vch",
        0x26 => "vcr",
        0x27 => "vmrg",
        0x28 => "vand",
        0x29 => "vnand",
        0x2A => "vor",
        0x2B => "vnor",
        0x2C => "vxor",
        0x2D => "vnxor",
        0x30 => "vrcp",
        0x31 => "vrcpl",
        0x32 => "vrcph",
        0x33 => "vmov",
        0x34 => "vrsq",
        0x35 => "vrsql",
        0x36 => "vrsqh",
        0x37 => return String::from("vnop"),
        _ => return format!(".vu 0x{word:08X}"),
    };
    if (0x30..=0x36).contains(&func) {
        format!("{mnem} $v{vd}[{}], $v{vt}[{}]", vs & 7, e & 7)
    } else {
        format!("{mnem} $v{vd}, $v{vs}, $v{vt}{}", VU_ELEM_SUFFIX[e])
    }
}

/// Disassembles one 64-bit RDP command (`words[0]` + optional trailing words).
pub fn disassemble_rdp(words: &[u64]) -> String {
    if words.is_empty() {
        return String::from("<empty>");
    }
    let w0 = words[0];
    let op = ((w0 >> 56) & 0x3F) as u8;
    let name = match op {
        rdp_cmd::NOP => "NOP",
        rdp_cmd::FILL_TRIANGLE => "FILL_TRIANGLE",
        rdp_cmd::FILL_ZBUF_TRIANGLE => "FILL_ZBUF_TRIANGLE",
        rdp_cmd::TEXTURE_TRIANGLE => "TEXTURE_TRIANGLE",
        rdp_cmd::TEXTURE_ZBUF_TRIANGLE => "TEXTURE_ZBUF_TRIANGLE",
        rdp_cmd::SHADE_TRIANGLE => "SHADE_TRIANGLE",
        rdp_cmd::SHADE_ZBUF_TRIANGLE => "SHADE_ZBUF_TRIANGLE",
        rdp_cmd::SHADE_TEXTURE_TRIANGLE => "SHADE_TEXTURE_TRIANGLE",
        rdp_cmd::SHADE_ZBUF_TEXTURE_TRIANGLE => "SHADE_ZBUF_TEXTURE_TRIANGLE",
        rdp_cmd::TEXTURE_RECTANGLE => "TEXTURE_RECTANGLE",
        rdp_cmd::TEXTURE_RECTANGLE_FLIP => "TEXTURE_RECTANGLE_FLIP",
        rdp_cmd::SYNC_LOAD => "SYNC_LOAD",
        rdp_cmd::SYNC_PIPE => "SYNC_PIPE",
        rdp_cmd::SYNC_TILE => "SYNC_TILE",
        rdp_cmd::SYNC_FULL => "SYNC_FULL",
        rdp_cmd::SET_KEY_GB => "SET_KEY_GB",
        rdp_cmd::SET_KEY_R => "SET_KEY_R",
        rdp_cmd::SET_CONVERT => "SET_CONVERT",
        rdp_cmd::SET_SCISSOR => "SET_SCISSOR",
        rdp_cmd::SET_PRIM_DEPTH => "SET_PRIM_DEPTH",
        rdp_cmd::SET_OTHER_MODES => "SET_OTHER_MODES",
        rdp_cmd::LOAD_TLUT => "LOAD_TLUT",
        rdp_cmd::SET_TILE_SIZE => "SET_TILE_SIZE",
        rdp_cmd::LOAD_BLOCK => "LOAD_BLOCK",
        rdp_cmd::LOAD_TILE => "LOAD_TILE",
        rdp_cmd::SET_TILE => "SET_TILE",
        rdp_cmd::FILL_RECTANGLE => "FILL_RECTANGLE",
        rdp_cmd::SET_FILL_COLOR => "SET_FILL_COLOR",
        rdp_cmd::SET_FOG_COLOR => "SET_FOG_COLOR",
        rdp_cmd::SET_BLEND_COLOR => "SET_BLEND_COLOR",
        rdp_cmd::SET_PRIM_COLOR => "SET_PRIM_COLOR",
        rdp_cmd::SET_ENV_COLOR => "SET_ENV_COLOR",
        rdp_cmd::SET_COMBINE => "SET_COMBINE",
        rdp_cmd::SET_TEXTURE_IMAGE => "SET_TEXTURE_IMAGE",
        rdp_cmd::SET_Z_IMAGE => "SET_Z_IMAGE",
        rdp_cmd::SET_COLOR_IMAGE => "SET_COLOR_IMAGE",
        _ => "UNKNOWN_RDP",
    };

    match op {
        rdp_cmd::SET_COLOR_IMAGE => {
            let fmt = (w0 >> 53) & 7;
            let siz = (w0 >> 51) & 3;
            let w = ((w0 >> 32) & 0x3FF) + 1;
            let addr = (w0 as u32) & 0x00FF_FFFF;
            format!("{name} fmt={fmt} siz={siz} width={w} addr=0x{addr:06X}")
        }
        rdp_cmd::SET_Z_IMAGE => {
            let addr = (w0 as u32) & 0x00FF_FFFF;
            format!("{name} addr=0x{addr:06X}")
        }
        rdp_cmd::SET_SCISSOR | rdp_cmd::FILL_RECTANGLE => {
            let xl = ((w0 >> 44) & 0xFFF) >> 2;
            let yl = ((w0 >> 32) & 0xFFF) >> 2;
            let xh = ((w0 >> 12) & 0xFFF) >> 2;
            let yh = (w0 & 0xFFF) >> 2;
            format!("{name} ({xh},{yh})..({xl},{yl})")
        }
        rdp_cmd::SET_FILL_COLOR
        | rdp_cmd::SET_FOG_COLOR
        | rdp_cmd::SET_BLEND_COLOR
        | rdp_cmd::SET_PRIM_COLOR
        | rdp_cmd::SET_ENV_COLOR => {
            format!("{name} rgba=0x{:08X}", w0 as u32)
        }
        _ => format!("{name} 0x{w0:016X} (words={})", words.len()),
    }
}
