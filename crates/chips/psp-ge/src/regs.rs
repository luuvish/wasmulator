// SPDX-License-Identifier: MIT
//! Complete PSP GE/GU register file, 256 command opcodes (`0x00..=0xFF`),
//! matrix upload cursors, lighting/material/fog/blend/test state, and guest-only `serde` snapshots.

use serde::{Deserialize, Deserializer, Serialize, Serializer};

/// PSP native display width in pixels (`16:9`).
pub const PSP_SCREEN_WIDTH: u16 = 480;
/// PSP native display height in pixels (`16:9`).
pub const PSP_SCREEN_HEIGHT: u16 = 272;
/// PSP EDRAM base physical/virtual address (2 MiB on-chip VRAM).
pub const PSP_EDRAM_BASE: u32 = 0x0400_0000;
/// PSP EDRAM size in bytes (2 MiB).
pub const PSP_EDRAM_SIZE: u32 = 0x0020_0000;
/// Maximum number of tracked Virtual EDRAM RTT targets (`render_target_id = 1..=8`).
pub const MAX_VIRTUAL_RTTS: usize = 8;
/// Size of on-chip GE CLUT RAM in bytes (256 × 32-bit or 512 × 16-bit entries).
pub const GE_CLUT_RAM_BYTES: usize = 1024;
/// Maximum depth of the GE display-list `CALL`/`RET` stack.
pub const GE_CALL_STACK_DEPTH: usize = 16;

/// All 256 PSP GE command opcodes (`0x00..=0xFF`).
pub mod cmd {
    pub const NOP: u8 = 0x00;
    pub const VADDR: u8 = 0x01;
    pub const IADDR: u8 = 0x02;
    pub const PRIM: u8 = 0x04;
    pub const BEZIER: u8 = 0x05;
    pub const SPLINE: u8 = 0x06;
    pub const BBOX: u8 = 0x07;
    pub const JUMP: u8 = 0x08;
    pub const BJUMP: u8 = 0x09;
    pub const CALL: u8 = 0x0A;
    pub const RET: u8 = 0x0B;
    pub const END: u8 = 0x0C;
    pub const SIGNAL: u8 = 0x0E;
    pub const FINISH: u8 = 0x0F;
    pub const BASE: u8 = 0x10;
    pub const VTYPE: u8 = 0x12;
    pub const OFFSETADDR: u8 = 0x13;
    pub const ORIGIN: u8 = 0x14;
    pub const REGION1: u8 = 0x15;
    pub const REGION2: u8 = 0x16;
    pub const LTE: u8 = 0x17;
    pub const LTE0: u8 = 0x18;
    pub const LTE1: u8 = 0x19;
    pub const LTE2: u8 = 0x1A;
    pub const LTE3: u8 = 0x1B;
    pub const CPE: u8 = 0x1C;
    pub const BCE: u8 = 0x1D;
    pub const TME: u8 = 0x1E;
    pub const FGE: u8 = 0x1F;
    pub const DTE: u8 = 0x20;
    pub const ABE: u8 = 0x21;
    pub const ATE: u8 = 0x22;
    pub const ZTE: u8 = 0x23;
    pub const STE: u8 = 0x24;
    pub const AAE: u8 = 0x25;
    pub const PCE: u8 = 0x26;
    pub const CTE: u8 = 0x27;
    pub const LOE: u8 = 0x28;
    pub const BOFS: u8 = 0x2A;
    pub const BONE: u8 = 0x2B;
    pub const MW0: u8 = 0x2C;
    pub const MW1: u8 = 0x2D;
    pub const MW2: u8 = 0x2E;
    pub const MW3: u8 = 0x2F;
    pub const MW4: u8 = 0x30;
    pub const MW5: u8 = 0x31;
    pub const MW6: u8 = 0x32;
    pub const MW7: u8 = 0x33;
    pub const PSUB: u8 = 0x36;
    pub const PPRIM: u8 = 0x37;
    pub const PFACE: u8 = 0x38;
    pub const WMS: u8 = 0x3A;
    pub const WORLD: u8 = 0x3B;
    pub const VMS: u8 = 0x3C;
    pub const VIEW: u8 = 0x3D;
    pub const PMS: u8 = 0x3E;
    pub const PROJ: u8 = 0x3F;
    pub const TMS: u8 = 0x40;
    pub const TGEN: u8 = 0x41;
    pub const XSCALE: u8 = 0x42;
    pub const YSCALE: u8 = 0x43;
    pub const ZSCALE: u8 = 0x44;
    pub const XPOS: u8 = 0x45;
    pub const YPOS: u8 = 0x46;
    pub const ZPOS: u8 = 0x47;
    pub const USCALE: u8 = 0x48;
    pub const VSCALE: u8 = 0x49;
    pub const UOFFSET: u8 = 0x4A;
    pub const VOFFSET: u8 = 0x4B;
    pub const OFFSETX: u8 = 0x4C;
    pub const OFFSETY: u8 = 0x4D;
    pub const SHADE: u8 = 0x50;
    pub const RNORM: u8 = 0x51;
    pub const CMAT: u8 = 0x53;
    pub const EMC: u8 = 0x54;
    pub const AMC: u8 = 0x55;
    pub const DMC: u8 = 0x56;
    pub const SMC: u8 = 0x57;
    pub const AMA: u8 = 0x58;
    pub const SPOW: u8 = 0x5B;
    pub const ALC: u8 = 0x5C;
    pub const ALA: u8 = 0x5D;
    pub const LMODE: u8 = 0x5E;
    pub const LT0: u8 = 0x5F;
    pub const LT1: u8 = 0x60;
    pub const LT2: u8 = 0x61;
    pub const LT3: u8 = 0x62;
    pub const LXP0: u8 = 0x63;
    pub const LYP0: u8 = 0x64;
    pub const LZP0: u8 = 0x65;
    pub const LXP1: u8 = 0x66;
    pub const LYP1: u8 = 0x67;
    pub const LZP1: u8 = 0x68;
    pub const LXP2: u8 = 0x69;
    pub const LYP2: u8 = 0x6A;
    pub const LZP2: u8 = 0x6B;
    pub const LXP3: u8 = 0x6C;
    pub const LYP3: u8 = 0x6D;
    pub const LZP3: u8 = 0x6E;
    pub const LXD0: u8 = 0x6F;
    pub const LYD0: u8 = 0x70;
    pub const LZD0: u8 = 0x71;
    pub const LXD1: u8 = 0x72;
    pub const LYD1: u8 = 0x73;
    pub const LZD1: u8 = 0x74;
    pub const LXD2: u8 = 0x75;
    pub const LYD2: u8 = 0x76;
    pub const LZD2: u8 = 0x77;
    pub const LXD3: u8 = 0x78;
    pub const LYD3: u8 = 0x79;
    pub const LZD3: u8 = 0x7A;
    pub const LCA0: u8 = 0x7B;
    pub const LLA0: u8 = 0x7C;
    pub const LQA0: u8 = 0x7D;
    pub const LCA1: u8 = 0x7E;
    pub const LLA1: u8 = 0x7F;
    pub const LQA1: u8 = 0x80;
    pub const LCA2: u8 = 0x81;
    pub const LLA2: u8 = 0x82;
    pub const LQA2: u8 = 0x83;
    pub const LCA3: u8 = 0x84;
    pub const LLA3: u8 = 0x85;
    pub const LQA3: u8 = 0x86;
    pub const SPOTEXP0: u8 = 0x87;
    pub const SPOTEXP1: u8 = 0x88;
    pub const SPOTEXP2: u8 = 0x89;
    pub const SPOTEXP3: u8 = 0x8A;
    pub const SPOTCUT0: u8 = 0x8B;
    pub const SPOTCUT1: u8 = 0x8C;
    pub const SPOTCUT2: u8 = 0x8D;
    pub const SPOTCUT3: u8 = 0x8E;
    pub const ALC0: u8 = 0x8F;
    pub const DLC0: u8 = 0x90;
    pub const SLC0: u8 = 0x91;
    pub const ALC1: u8 = 0x92;
    pub const DLC1: u8 = 0x93;
    pub const SLC1: u8 = 0x94;
    pub const ALC2: u8 = 0x95;
    pub const DLC2: u8 = 0x96;
    pub const SLC2: u8 = 0x97;
    pub const ALC3: u8 = 0x98;
    pub const DLC3: u8 = 0x99;
    pub const SLC3: u8 = 0x9A;
    pub const FFACE: u8 = 0x9B;
    pub const FBP: u8 = 0x9C;
    pub const FBW: u8 = 0x9D;
    pub const ZBP: u8 = 0x9E;
    pub const ZBW: u8 = 0x9F;
    pub const TBP0: u8 = 0xA0;
    pub const TBP1: u8 = 0xA1;
    pub const TBP2: u8 = 0xA2;
    pub const TBP3: u8 = 0xA3;
    pub const TBP4: u8 = 0xA4;
    pub const TBP5: u8 = 0xA5;
    pub const TBP6: u8 = 0xA6;
    pub const TBP7: u8 = 0xA7;
    pub const TBW0: u8 = 0xA8;
    pub const TBW1: u8 = 0xA9;
    pub const TBW2: u8 = 0xAA;
    pub const TBW3: u8 = 0xAB;
    pub const TBW4: u8 = 0xAC;
    pub const TBW5: u8 = 0xAD;
    pub const TBW6: u8 = 0xAE;
    pub const TBW7: u8 = 0xAF;
    pub const CBP: u8 = 0xB0;
    pub const CBPH: u8 = 0xB1;
    pub const TRXSBP: u8 = 0xB2;
    pub const TRXSBW: u8 = 0xB3;
    pub const TRXDBP: u8 = 0xB4;
    pub const TRXDBW: u8 = 0xB5;
    pub const TSIZE0: u8 = 0xB8;
    pub const TSIZE1: u8 = 0xB9;
    pub const TSIZE2: u8 = 0xBA;
    pub const TSIZE3: u8 = 0xBB;
    pub const TSIZE4: u8 = 0xBC;
    pub const TSIZE5: u8 = 0xBD;
    pub const TSIZE6: u8 = 0xBE;
    pub const TSIZE7: u8 = 0xBF;
    pub const TMAP: u8 = 0xC0;
    pub const TSHADE: u8 = 0xC1;
    pub const TMODE: u8 = 0xC2;
    pub const TPSM: u8 = 0xC3;
    pub const CLOAD: u8 = 0xC4;
    pub const CMODE: u8 = 0xC5;
    pub const TFLT: u8 = 0xC6;
    pub const TWRAP: u8 = 0xC7;
    pub const TBIAS: u8 = 0xC8;
    pub const TFUNC: u8 = 0xC9;
    pub const TEC: u8 = 0xCA;
    pub const TFLUSH: u8 = 0xCB;
    pub const TSYNC: u8 = 0xCC;
    pub const FFAR: u8 = 0xCD;
    pub const FDIST: u8 = 0xCE;
    pub const FCOL: u8 = 0xCF;
    pub const TSLOPE: u8 = 0xD0;
    pub const PSM: u8 = 0xD2;
    pub const CLEAR: u8 = 0xD3;
    pub const SCISSOR1: u8 = 0xD4;
    pub const SCISSOR2: u8 = 0xD5;
    pub const MINZ: u8 = 0xD6;
    pub const MAXZ: u8 = 0xD7;
    pub const CTEST: u8 = 0xD8;
    pub const CREF: u8 = 0xD9;
    pub const CMSK: u8 = 0xDA;
    pub const ATEST: u8 = 0xDB;
    pub const STEST: u8 = 0xDC;
    pub const SOP: u8 = 0xDD;
    pub const ZTEST: u8 = 0xDE;
    pub const ALPHA: u8 = 0xDF;
    pub const SFIX: u8 = 0xE0;
    pub const DFIX: u8 = 0xE1;
    pub const DITH0: u8 = 0xE2;
    pub const DITH1: u8 = 0xE3;
    pub const DITH2: u8 = 0xE4;
    pub const DITH3: u8 = 0xE5;
    pub const LOP: u8 = 0xE6;
    pub const ZMSK: u8 = 0xE7;
    pub const PMSKC: u8 = 0xE8;
    pub const PMSKA: u8 = 0xE9;
    pub const TRXKICK: u8 = 0xEA;
    pub const TRXSPOS: u8 = 0xEB;
    pub const TRXDPOS: u8 = 0xEC;
    pub const TRXSIZE: u8 = 0xEE;
    pub const VSCX: u8 = 0xF0;
    pub const VSCY: u8 = 0xF1;
    pub const VSCZ: u8 = 0xF2;
    pub const VTCS: u8 = 0xF3;
    pub const VTCT: u8 = 0xF4;
    pub const VTCQ: u8 = 0xF5;
    pub const VCV: u8 = 0xF6;
    pub const VAP: u8 = 0xF7;
    pub const VFC: u8 = 0xF8;
    pub const VSCV: u8 = 0xF9;
}

/// Converts a 24-bit PSP GE float command argument into IEEE-754 `f32` (`arg << 8`).
#[inline]
pub const fn ge_float24(arg: u32) -> f32 {
    f32::from_bits((arg & 0x00FF_FFFF) << 8)
}

/// Encodes an IEEE-754 `f32` into a 24-bit PSP GE command argument (`bits >> 8`).
#[inline]
pub const fn encode_ge_float24(val: f32) -> u32 {
    val.to_bits() >> 8
}

/// Packs an opcode `0x00..=0xFF` and 24-bit argument into a 32-bit GE command word.
#[inline]
pub const fn pack_ge_cmd(opcode: u8, arg: u32) -> u32 {
    ((opcode as u32) << 24) | (arg & 0x00FF_FFFF)
}

/// Unpacks a 24-bit GE `0x00BBGGRR` color register into normalized `[r, g, b]` in `[0.0, 1.0]`.
#[inline]
pub fn unpack_rgb24(bgr: u32) -> [f32; 3] {
    [
        (bgr & 0xFF) as f32 / 255.0,
        ((bgr >> 8) & 0xFF) as f32 / 255.0,
        ((bgr >> 16) & 0xFF) as f32 / 255.0,
    ]
}

/// Normalizes a PSP EDRAM/RAM address (masking uncached/mirror prefixes and resolving
/// low `< 2 MiB` EDRAM-relative frame/depth buffer offsets to `0x0400_0000..0x0420_0000`).
#[inline]
pub const fn normalize_edram_or_ram_addr(raw: u32, treat_low_as_edram: bool) -> u32 {
    let phys = raw & 0x1FFF_FFFF;
    if treat_low_as_edram && phys < PSP_EDRAM_SIZE {
        PSP_EDRAM_BASE | phys
    } else if phys >= PSP_EDRAM_BASE && phys < (PSP_EDRAM_BASE + 0x0080_0000) {
        PSP_EDRAM_BASE | (phys & (PSP_EDRAM_SIZE - 1))
    } else {
        phys
    }
}

/// Returns `true` if `addr` points inside the 2 MiB PSP EDRAM window.
#[inline]
pub const fn is_edram_addr(addr: u32) -> bool {
    let phys = addr & 0x1FFF_FFFF;
    phys >= PSP_EDRAM_BASE && phys < (PSP_EDRAM_BASE + 0x0080_0000)
}

/// GE primitive topology (`PRIM` command bits `16..18`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum PrimType {
    Points = 0,
    Lines = 1,
    LineStrip = 2,
    #[default]
    Triangles = 3,
    TriangleStrip = 4,
    TriangleFan = 5,
    Sprites = 6,
}

impl PrimType {
    #[inline]
    pub const fn from_u8(raw: u8) -> Option<Self> {
        match raw & 7 {
            0 => Some(Self::Points),
            1 => Some(Self::Lines),
            2 => Some(Self::LineStrip),
            3 => Some(Self::Triangles),
            4 => Some(Self::TriangleStrip),
            5 => Some(Self::TriangleFan),
            6 => Some(Self::Sprites),
            _ => None,
        }
    }
}

/// Bezier/Spline patch output primitive (`PPRIM` command `0x37`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum PatchPrimType {
    #[default]
    Triangles = 0,
    Lines = 1,
    Points = 2,
}

impl PatchPrimType {
    #[inline]
    pub const fn from_u8(raw: u8) -> Self {
        match raw & 3 {
            1 => Self::Lines,
            2 => Self::Points,
            _ => Self::Triangles,
        }
    }
}

/// Texture pixel storage mode (`TPSM` command `0xC3`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum TexturePixelFormat {
    Psm5650 = 0,
    Psm5551 = 1,
    Psm4444 = 2,
    #[default]
    Psm8888 = 3,
    T4 = 4,
    T8 = 5,
    T16 = 6,
    T32 = 7,
    Dxt1 = 8,
    Dxt3 = 9,
    Dxt5 = 10,
}

impl TexturePixelFormat {
    #[inline]
    pub const fn from_u8(raw: u8) -> Self {
        match raw & 0x0F {
            0 => Self::Psm5650,
            1 => Self::Psm5551,
            2 => Self::Psm4444,
            3 => Self::Psm8888,
            4 => Self::T4,
            5 => Self::T8,
            6 => Self::T16,
            7 => Self::T32,
            8 => Self::Dxt1,
            9 => Self::Dxt3,
            10 => Self::Dxt5,
            _ => Self::Psm8888,
        }
    }
}

/// Framebuffer pixel storage mode (`PSM` command `0xD2`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum FrameBufferPixelFormat {
    Psm5650 = 0,
    Psm5551 = 1,
    Psm4444 = 2,
    #[default]
    Psm8888 = 3,
}

impl FrameBufferPixelFormat {
    #[inline]
    pub const fn from_u8(raw: u8) -> Self {
        match raw & 3 {
            0 => Self::Psm5650,
            1 => Self::Psm5551,
            2 => Self::Psm4444,
            _ => Self::Psm8888,
        }
    }

    #[inline]
    pub const fn bytes_per_pixel(self) -> usize {
        match self {
            Self::Psm8888 => 4,
            _ => 2,
        }
    }
}

/// CLUT palette entry pixel format (`CMODE` bits `0..1`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ClutPixelFormat {
    Psm5650 = 0,
    Psm5551 = 1,
    Psm4444 = 2,
    #[default]
    Psm8888 = 3,
}

impl ClutPixelFormat {
    #[inline]
    pub const fn from_u8(raw: u8) -> Self {
        match raw & 3 {
            0 => Self::Psm5650,
            1 => Self::Psm5551,
            2 => Self::Psm4444,
            _ => Self::Psm8888,
        }
    }
}

/// Texture environment function (`TFUNC` bits `0..2`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum TexFunc {
    #[default]
    Modulate = 0,
    Decal = 1,
    Blend = 2,
    Replace = 3,
    Add = 4,
}

impl TexFunc {
    #[inline]
    pub const fn from_u8(raw: u8) -> Self {
        match raw & 7 {
            0 => Self::Modulate,
            1 => Self::Decal,
            2 => Self::Blend,
            3 => Self::Replace,
            4 => Self::Add,
            _ => Self::Modulate,
        }
    }
}

/// Comparison function shared by Alpha Test (`ATEST`), Depth Test (`ZTEST`), and Stencil Test (`STEST`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum CompareFunc {
    Never = 0,
    #[default]
    Always = 1,
    Equal = 2,
    NotEqual = 3,
    Less = 4,
    LessEqual = 5,
    Greater = 6,
    GreaterEqual = 7,
}

impl CompareFunc {
    #[inline]
    pub const fn from_u8(raw: u8) -> Self {
        match raw & 7 {
            0 => Self::Never,
            1 => Self::Always,
            2 => Self::Equal,
            3 => Self::NotEqual,
            4 => Self::Less,
            5 => Self::LessEqual,
            6 => Self::Greater,
            _ => Self::GreaterEqual,
        }
    }

    #[inline]
    pub const fn eval_u8(self, lhs: u8, rhs: u8) -> bool {
        match self {
            Self::Never => false,
            Self::Always => true,
            Self::Equal => lhs == rhs,
            Self::NotEqual => lhs != rhs,
            Self::Less => lhs < rhs,
            Self::LessEqual => lhs <= rhs,
            Self::Greater => lhs > rhs,
            Self::GreaterEqual => lhs >= rhs,
        }
    }

    #[inline]
    pub fn eval_f32(self, lhs: f32, rhs: f32) -> bool {
        match self {
            Self::Never => false,
            Self::Always => true,
            Self::Equal => (lhs - rhs).abs() <= 1e-5,
            Self::NotEqual => (lhs - rhs).abs() > 1e-5,
            Self::Less => lhs < rhs,
            Self::LessEqual => lhs <= rhs,
            Self::Greater => lhs > rhs,
            Self::GreaterEqual => lhs >= rhs,
        }
    }

    /// Reverses `Less`/`Greater` inequalities for reversed-depth (`ZSCALE < 0`) mapping.
    #[inline]
    pub const fn reverse_depth(self) -> Self {
        match self {
            Self::Less => Self::Greater,
            Self::LessEqual => Self::GreaterEqual,
            Self::Greater => Self::Less,
            Self::GreaterEqual => Self::LessEqual,
            other => other,
        }
    }
}

/// Color test comparison function (`CTEST` command `0xD8`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ColorTestFunc {
    Never = 0,
    #[default]
    Always = 1,
    Equal = 2,
    NotEqual = 3,
}

impl ColorTestFunc {
    #[inline]
    pub const fn from_u8(raw: u8) -> Self {
        match raw & 3 {
            0 => Self::Never,
            1 => Self::Always,
            2 => Self::Equal,
            _ => Self::NotEqual,
        }
    }

    #[inline]
    pub const fn eval(self, color_bgr: u32, reference: u32, mask: u32) -> bool {
        let masked_c = color_bgr & mask & 0x00FF_FFFF;
        let masked_r = reference & mask & 0x00FF_FFFF;
        match self {
            Self::Never => false,
            Self::Always => true,
            Self::Equal => masked_c == masked_r,
            Self::NotEqual => masked_c != masked_r,
        }
    }
}

/// Stencil update operation (`SOP` command `0xDD`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum StencilOp {
    #[default]
    Keep = 0,
    Zero = 1,
    Replace = 2,
    Invert = 3,
    Incr = 4,
    Decr = 5,
}

impl StencilOp {
    #[inline]
    pub const fn from_u8(raw: u8) -> Self {
        match raw & 7 {
            0 => Self::Keep,
            1 => Self::Zero,
            2 => Self::Replace,
            3 => Self::Invert,
            4 => Self::Incr,
            5 => Self::Decr,
            _ => Self::Keep,
        }
    }

    #[inline]
    pub const fn apply(self, current: u8, reference: u8) -> u8 {
        match self {
            Self::Keep => current,
            Self::Zero => 0,
            Self::Replace => reference,
            Self::Invert => !current,
            Self::Incr => current.saturating_add(1),
            Self::Decr => current.saturating_sub(1),
        }
    }
}

/// Alpha blending equation (`ALPHA` bits `8..10`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum BlendOp {
    #[default]
    Add = 0,
    Subtract = 1,
    ReverseSubtract = 2,
    Min = 3,
    Max = 4,
    Abs = 5,
}

impl BlendOp {
    #[inline]
    pub const fn from_u8(raw: u8) -> Self {
        match raw & 7 {
            0 => Self::Add,
            1 => Self::Subtract,
            2 => Self::ReverseSubtract,
            3 => Self::Min,
            4 => Self::Max,
            5 => Self::Abs,
            _ => Self::Add,
        }
    }
}

/// Hardware light kind (`LT0..3` bits `0..1`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum LightKind {
    #[default]
    Diffuse = 0,
    DiffuseSpecular = 1,
    PoweredDiffuseSpecular = 2,
}

impl LightKind {
    #[inline]
    pub const fn from_u8(raw: u8) -> Self {
        match raw & 3 {
            1 => Self::DiffuseSpecular,
            2 => Self::PoweredDiffuseSpecular,
            _ => Self::Diffuse,
        }
    }
}

/// Hardware light geometry (`LT0..3` bits `8..9`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum LightType {
    #[default]
    Directional = 0,
    Point = 1,
    Spot = 2,
}

impl LightType {
    #[inline]
    pub const fn from_u8(raw: u8) -> Self {
        match raw & 3 {
            1 => Self::Point,
            2 => Self::Spot,
            _ => Self::Directional,
        }
    }
}

/// Texture coordinate mapping mode (`TMAP` bits `0..1`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum TexMapMode {
    #[default]
    Uv = 0,
    Matrix = 1,
    EnvMap = 2,
}

impl TexMapMode {
    #[inline]
    pub const fn from_u8(raw: u8) -> Self {
        match raw & 3 {
            1 => Self::Matrix,
            2 => Self::EnvMap,
            _ => Self::Uv,
        }
    }
}

/// Texture projection input source (`TMAP` bits `8..9`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum TexProjMode {
    #[default]
    Position = 0,
    Uv = 1,
    NormalizedNormal = 2,
    Normal = 3,
}

impl TexProjMode {
    #[inline]
    pub const fn from_u8(raw: u8) -> Self {
        match raw & 3 {
            1 => Self::Uv,
            2 => Self::NormalizedNormal,
            3 => Self::Normal,
            _ => Self::Position,
        }
    }
}

/// Per-light hardware register state (4 lights: `0..=3`).
#[derive(Copy, Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct GeLight {
    pub enabled: bool,
    pub kind: LightKind,
    pub light_type: LightType,
    pub pos: [f32; 3],
    pub dir: [f32; 3],
    pub attenuation: [f32; 3],
    pub spot_exp: f32,
    pub spot_cutoff: f32,
    pub ambient: [f32; 3],
    pub diffuse: [f32; 3],
    pub specular: [f32; 3],
}

impl Default for GeLight {
    fn default() -> Self {
        Self {
            enabled: false,
            kind: LightKind::Diffuse,
            light_type: LightType::Directional,
            pos: [0.0, 0.0, 1.0],
            dir: [0.0, 0.0, -1.0],
            attenuation: [1.0, 0.0, 0.0],
            spot_exp: 0.0,
            spot_cutoff: 0.0,
            ambient: [0.0, 0.0, 0.0],
            diffuse: [1.0, 1.0, 1.0],
            specular: [0.0, 0.0, 0.0],
        }
    }
}

/// Identity 4×3 column-major affine matrix (12 floats: 4 columns × 3 rows).
pub const MAT4X3_IDENTITY: [f32; 12] = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0];

/// Identity 4×4 column-major projection matrix (16 floats: 4 columns × 4 rows).
pub const MAT4X4_IDENTITY: [f32; 16] = [
    1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0,
];

mod serde_cmd_regs {
    use super::*;

    pub fn serialize<S: Serializer>(arr: &[u32; 256], serializer: S) -> Result<S::Ok, S::Error> {
        arr.as_slice().serialize(serializer)
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(deserializer: D) -> Result<[u32; 256], D::Error> {
        let v = Vec::<u32>::deserialize(deserializer)?;
        let mut out = [0u32; 256];
        let n = v.len().min(256);
        out[..n].copy_from_slice(&v[..n]);
        Ok(out)
    }
}

mod serde_clut_ram {
    use super::*;

    pub fn serialize<S: Serializer>(
        arr: &[u8; GE_CLUT_RAM_BYTES],
        serializer: S,
    ) -> Result<S::Ok, S::Error> {
        arr.as_slice().serialize(serializer)
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(
        deserializer: D,
    ) -> Result<[u8; GE_CLUT_RAM_BYTES], D::Error> {
        let v = Vec::<u8>::deserialize(deserializer)?;
        let mut out = [0u8; GE_CLUT_RAM_BYTES];
        let n = v.len().min(GE_CLUT_RAM_BYTES);
        out[..n].copy_from_slice(&v[..n]);
        Ok(out)
    }
}

/// Complete guest-serializable PSP GE register, matrix, light, and CLUT state.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct GeState {
    /// Raw 24-bit argument word for all 256 GE commands (`0x00..=0xFF`).
    #[serde(with = "serde_cmd_regs")]
    pub cmd_regs: [u32; 256],

    // Addressing & vertex format
    pub base: u32,
    pub offset: u32,
    pub vaddr: u32,
    pub iaddr: u32,
    pub vtype: u32,
    pub bbox_result: bool,

    // Pipeline enable toggles (`0x17..=0x28`)
    pub lighting_enable: bool,
    pub clip_enable: bool,
    pub cull_enable: bool,
    pub texture_enable: bool,
    pub fog_enable: bool,
    pub dither_enable: bool,
    pub alpha_blend_enable: bool,
    pub alpha_test_enable: bool,
    pub depth_test_enable: bool,
    pub stencil_test_enable: bool,
    pub aa_enable: bool,
    pub patch_cull_enable: bool,
    pub color_test_enable: bool,
    pub logic_op_enable: bool,

    // Transformation matrices & upload cursors
    pub world_mtx: [f32; 12],
    pub view_mtx: [f32; 12],
    pub proj_mtx: [f32; 16],
    pub tex_mtx: [f32; 12],
    pub bone_mtx: [[f32; 12]; 8],
    pub world_idx: u8,
    pub view_idx: u8,
    pub proj_idx: u8,
    pub tex_idx: u8,
    pub bone_idx: u8,

    // Morph weights (`0x2C..=0x33`) & Bezier/Spline patch controls
    pub morph_weights: [f32; 8],
    pub patch_div_u: u8,
    pub patch_div_v: u8,
    pub patch_prim: PatchPrimType,
    pub patch_cull_face: bool,

    // Viewport, screen offset, drawing region, scissor, depth range
    pub viewport_scale: [f32; 3],
    pub viewport_pos: [f32; 3],
    pub screen_offset: [f32; 2],
    pub region: [u16; 4],
    pub scissor: [u16; 4],
    pub min_z: u16,
    pub max_z: u16,

    // Texture UV scale/offset
    pub uv_scale: [f32; 2],
    pub uv_offset: [f32; 2],

    // Shading, materials & 4 lights
    pub shade_gouraud: bool,
    pub reverse_normals: bool,
    pub color_material: u8,
    pub mat_emissive: [f32; 3],
    pub mat_ambient: [f32; 4],
    pub mat_diffuse: [f32; 3],
    pub mat_specular: [f32; 3],
    pub specular_power: f32,
    pub ambient_light: [f32; 4],
    pub separate_specular: bool,
    pub lights: [GeLight; 4],

    // Culling (`FFACE`: false = GU_CW culls CW / keeps CCW; true = GU_CCW culls CCW / keeps CW)
    pub front_face_ccw: bool,

    // Framebuffer & depth buffer addresses/strides/format
    pub fbp: u32,
    pub fbw: u16,
    pub zbp: u32,
    pub zbw: u16,
    pub fb_psm: FrameBufferPixelFormat,

    // Texture buffers, sizes, filtering, wrapping, TFX & CLUT
    pub tbp: [u32; 8],
    pub tbw: [u16; 8],
    pub tex_width_exp: [u8; 8],
    pub tex_height_exp: [u8; 8],
    pub tex_map_mode: TexMapMode,
    pub tex_proj_mode: TexProjMode,
    pub tex_shade_cols: [u8; 2],
    pub tex_swizzle: bool,
    pub tex_clut_shared: bool,
    pub tex_max_level: u8,
    pub tex_psm: TexturePixelFormat,
    pub tex_min_filter: u8,
    pub tex_mag_filter: u8,
    pub tex_clamp_u: bool,
    pub tex_clamp_v: bool,
    pub tex_level_mode: u8,
    pub tex_level_bias: i8,
    pub tex_slope: f32,
    pub tex_func: TexFunc,
    pub tex_alpha_enable: bool,
    pub tex_color_double: bool,
    pub tex_env_color: [f32; 3],
    pub cbp: u32,
    pub clut_format: ClutPixelFormat,
    pub clut_shift: u8,
    pub clut_mask: u8,
    pub clut_start: u16,
    #[serde(with = "serde_clut_ram")]
    pub clut_ram: [u8; GE_CLUT_RAM_BYTES],
    pub clut_version: u64,
    pub tex_flush_epoch: u64,

    // Fog (`FFAR`, `FDIST`, `FCOL`)
    pub fog_end: f32,
    pub fog_dist: f32,
    pub fog_color: [f32; 3],

    // Clear mode (`CLEAR`)
    pub clear_mode: bool,
    pub clear_color_enable: bool,
    pub clear_alpha_enable: bool,
    pub clear_depth_enable: bool,
    pub last_clear_color: [f32; 4],
    pub last_clear_depth: f32,

    // Color / Alpha / Stencil / Depth tests, Blending, Dither, Logic-Op & Write Masks
    pub color_test_func: ColorTestFunc,
    pub color_test_ref: u32,
    pub color_test_mask: u32,
    pub alpha_test_func: CompareFunc,
    pub alpha_test_ref: u8,
    pub alpha_test_mask: u8,
    pub stencil_test_func: CompareFunc,
    pub stencil_test_ref: u8,
    pub stencil_test_mask: u8,
    pub stencil_sfail: StencilOp,
    pub stencil_zfail: StencilOp,
    pub stencil_zpass: StencilOp,
    pub depth_test_func: CompareFunc,
    pub depth_write_mask: bool,
    pub blend_op: BlendOp,
    pub blend_src_factor: u8,
    pub blend_dst_factor: u8,
    pub blend_fix_a: [f32; 3],
    pub blend_fix_b: [f32; 3],
    pub dither_matrix: [u32; 4],
    pub logic_op: u8,
    pub pixel_mask_rgb: u32,
    pub pixel_mask_alpha: u8,

    // VRAM/RAM DMA block transfer (`TRXSBP..TRXSIZE`)
    pub trx_sbp: u32,
    pub trx_sbw: u16,
    pub trx_dbp: u32,
    pub trx_dbw: u16,
    pub trx_sx: u16,
    pub trx_sy: u16,
    pub trx_dx: u16,
    pub trx_dy: u16,
    pub trx_w: u16,
    pub trx_h: u16,
}

impl Default for GeState {
    fn default() -> Self {
        Self::new()
    }
}

impl GeState {
    /// Creates a cleanly initialized PSP GE register state at power-on defaults.
    pub fn new() -> Self {
        Self {
            cmd_regs: [0u32; 256],
            base: 0,
            offset: 0,
            vaddr: 0,
            iaddr: 0,
            vtype: 0,
            bbox_result: true,
            lighting_enable: false,
            clip_enable: false,
            cull_enable: false,
            texture_enable: false,
            fog_enable: false,
            dither_enable: false,
            alpha_blend_enable: false,
            alpha_test_enable: false,
            depth_test_enable: false,
            stencil_test_enable: false,
            aa_enable: false,
            patch_cull_enable: false,
            color_test_enable: false,
            logic_op_enable: false,
            world_mtx: MAT4X3_IDENTITY,
            view_mtx: MAT4X3_IDENTITY,
            proj_mtx: MAT4X4_IDENTITY,
            tex_mtx: MAT4X3_IDENTITY,
            bone_mtx: [MAT4X3_IDENTITY; 8],
            world_idx: 0,
            view_idx: 0,
            proj_idx: 0,
            tex_idx: 0,
            bone_idx: 0,
            morph_weights: [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            patch_div_u: 1,
            patch_div_v: 1,
            patch_prim: PatchPrimType::Triangles,
            patch_cull_face: false,
            viewport_scale: [240.0, -136.0, 32767.5],
            viewport_pos: [2048.0, 2048.0, 32767.5],
            screen_offset: [1808.0, 1912.0],
            region: [0, 0, PSP_SCREEN_WIDTH - 1, PSP_SCREEN_HEIGHT - 1],
            scissor: [0, 0, PSP_SCREEN_WIDTH - 1, PSP_SCREEN_HEIGHT - 1],
            min_z: 0,
            max_z: 65535,
            uv_scale: [1.0, 1.0],
            uv_offset: [0.0, 0.0],
            shade_gouraud: true,
            reverse_normals: false,
            color_material: 0,
            mat_emissive: [0.0, 0.0, 0.0],
            mat_ambient: [1.0, 1.0, 1.0, 1.0],
            mat_diffuse: [1.0, 1.0, 1.0],
            mat_specular: [0.0, 0.0, 0.0],
            specular_power: 1.0,
            ambient_light: [1.0, 1.0, 1.0, 1.0],
            separate_specular: false,
            lights: [GeLight::default(); 4],
            front_face_ccw: false,
            fbp: PSP_EDRAM_BASE,
            fbw: 512,
            zbp: PSP_EDRAM_BASE + 0x0008_8000,
            zbw: 512,
            fb_psm: FrameBufferPixelFormat::Psm8888,
            tbp: [0; 8],
            tbw: [0; 8],
            tex_width_exp: [0; 8],
            tex_height_exp: [0; 8],
            tex_map_mode: TexMapMode::Uv,
            tex_proj_mode: TexProjMode::Position,
            tex_shade_cols: [0, 1],
            tex_swizzle: false,
            tex_clut_shared: false,
            tex_max_level: 0,
            tex_psm: TexturePixelFormat::Psm8888,
            tex_min_filter: 0,
            tex_mag_filter: 0,
            tex_clamp_u: false,
            tex_clamp_v: false,
            tex_level_mode: 0,
            tex_level_bias: 0,
            tex_slope: 0.0,
            tex_func: TexFunc::Modulate,
            tex_alpha_enable: true,
            tex_color_double: false,
            tex_env_color: [0.0, 0.0, 0.0],
            cbp: 0,
            clut_format: ClutPixelFormat::Psm8888,
            clut_shift: 0,
            clut_mask: 0xFF,
            clut_start: 0,
            clut_ram: [0u8; GE_CLUT_RAM_BYTES],
            clut_version: 0,
            tex_flush_epoch: 0,
            fog_end: 0.0,
            fog_dist: 0.0,
            fog_color: [0.0, 0.0, 0.0],
            clear_mode: false,
            clear_color_enable: false,
            clear_alpha_enable: false,
            clear_depth_enable: false,
            last_clear_color: [0.0, 0.0, 0.0, 1.0],
            last_clear_depth: 1.0,
            color_test_func: ColorTestFunc::Always,
            color_test_ref: 0,
            color_test_mask: 0x00FF_FFFF,
            alpha_test_func: CompareFunc::Always,
            alpha_test_ref: 0,
            alpha_test_mask: 0xFF,
            stencil_test_func: CompareFunc::Always,
            stencil_test_ref: 0,
            stencil_test_mask: 0xFF,
            stencil_sfail: StencilOp::Keep,
            stencil_zfail: StencilOp::Keep,
            stencil_zpass: StencilOp::Keep,
            depth_test_func: CompareFunc::LessEqual,
            depth_write_mask: false,
            blend_op: BlendOp::Add,
            blend_src_factor: 2, // SRC_ALPHA
            blend_dst_factor: 3, // ONE_MINUS_SRC_ALPHA
            blend_fix_a: [0.0, 0.0, 0.0],
            blend_fix_b: [0.0, 0.0, 0.0],
            dither_matrix: [0; 4],
            logic_op: 3, // COPY
            pixel_mask_rgb: 0,
            pixel_mask_alpha: 0,
            trx_sbp: 0,
            trx_sbw: 0,
            trx_dbp: 0,
            trx_dbw: 0,
            trx_sx: 0,
            trx_sy: 0,
            trx_dx: 0,
            trx_dy: 0,
            trx_w: 1,
            trx_h: 1,
        }
    }

    /// Resets the GE state back to power-on defaults.
    pub fn reset(&mut self) {
        *self = Self::new();
    }

    /// Returns the raw 24-bit register value for command `op` (`0x00..=0xFF`).
    #[inline]
    pub const fn cmd_reg(&self, op: u8) -> u32 {
        self.cmd_regs[op as usize]
    }

    /// Resolves a 24-bit address relative to `BASE` and `OFFSETADDR`/`ORIGIN`.
    #[inline]
    pub const fn resolve_addr(&self, arg24: u32) -> u32 {
        (self.base | (arg24 & 0x00FF_FFFF)).wrapping_add(self.offset)
    }

    /// Active framebuffer address normalized into EDRAM/RAM space.
    #[inline]
    pub const fn resolved_fbp(&self) -> u32 {
        normalize_edram_or_ram_addr(self.fbp, true)
    }

    /// Active depth buffer address normalized into EDRAM/RAM space.
    #[inline]
    pub const fn resolved_zbp(&self) -> u32 {
        normalize_edram_or_ram_addr(self.zbp, true)
    }

    /// Returns `true` when level-0 texture base `TBP0` points inside the active EDRAM depth
    /// buffer (`ZBP`) span (e.g. PSP depth-buffer fog / post-processing passes).
    #[inline]
    pub const fn tbp0_overlaps_zbp(&self) -> bool {
        let zbp = self.resolved_zbp();
        if !is_edram_addr(zbp) {
            return false;
        }
        let tbp = normalize_edram_or_ram_addr(self.tbp[0], false);
        if !is_edram_addr(tbp) {
            return false;
        }
        let stride = if (self.zbw as u32) > (PSP_SCREEN_WIDTH as u32) {
            self.zbw as u32
        } else {
            PSP_SCREEN_WIDTH as u32
        };
        let z_bytes = stride
            .saturating_mul(PSP_SCREEN_HEIGHT as u32)
            .saturating_mul(2);
        tbp >= zbp && tbp < zbp.saturating_add(z_bytes)
    }

    /// Active level-`lvl` texture dimensions `(width, height)` clamped to `1..=512`.
    #[inline]
    pub const fn tex_size(&self, lvl: usize) -> (u16, u16) {
        let idx = if lvl < 8 { lvl } else { 0 };
        let w = 1u16 << (self.tex_width_exp[idx] & 0x0F);
        let h = 1u16 << (self.tex_height_exp[idx] & 0x0F);
        (w, h)
    }

    /// Returns whether nearest filtering is active (mag or min filter is nearest).
    #[inline]
    pub const fn is_nearest_filter(&self) -> bool {
        (self.tex_mag_filter & 1) == 0 && (self.tex_min_filter & 1) == 0
    }

    /// Returns active viewport `(x, y, width, height)` in native `480×272` screen pixels.
    #[inline]
    pub fn screen_viewport(&self) -> [f32; 4] {
        let cx = self.viewport_pos[0] - self.screen_offset[0];
        let cy = self.viewport_pos[1] - self.screen_offset[1];
        let hw = self.viewport_scale[0].abs();
        let hh = self.viewport_scale[1].abs();
        let x = (cx - hw).clamp(0.0, PSP_SCREEN_WIDTH as f32);
        let y = (cy - hh).clamp(0.0, PSP_SCREEN_HEIGHT as f32);
        let max_w = (PSP_SCREEN_WIDTH as f32 - x).max(1.0);
        let max_h = (PSP_SCREEN_HEIGHT as f32 - y).max(1.0);
        let w = if hw > 0.0 {
            (hw * 2.0).min(max_w)
        } else {
            max_w
        };
        let h = if hh > 0.0 {
            (hh * 2.0).min(max_h)
        } else {
            max_h
        };
        [x, y, w, h]
    }

    /// Returns active scissor rectangle `(x, y, width, height)` intersected with drawing region
    /// and clamped to native `480×272`.
    #[inline]
    pub fn screen_scissor(&self) -> [u16; 4] {
        let x1 = self.scissor[0]
            .max(self.region[0])
            .min(PSP_SCREEN_WIDTH - 1);
        let y1 = self.scissor[1]
            .max(self.region[1])
            .min(PSP_SCREEN_HEIGHT - 1);
        let x2 = self.scissor[2]
            .min(self.region[2])
            .min(PSP_SCREEN_WIDTH - 1);
        let y2 = self.scissor[3]
            .min(self.region[3])
            .min(PSP_SCREEN_HEIGHT - 1);
        if x2 < x1 || y2 < y1 {
            [x1, y1, 0, 0]
        } else {
            [x1, y1, x2 - x1 + 1, y2 - y1 + 1]
        }
    }

    /// Returns normalized `(min_depth, max_depth)` in `[0.0, 1.0]`.
    #[inline]
    pub fn depth_bounds_norm(&self) -> (f32, f32) {
        let lo = (self.min_z as f32 / 65535.0).clamp(0.0, 1.0);
        let hi = (self.max_z as f32 / 65535.0).clamp(0.0, 1.0);
        if lo <= hi {
            (lo, hi)
        } else {
            (hi, lo)
        }
    }

    /// Returns `true` when PSP reversed-depth range (`ZSCALE < 0`) is configured.
    #[inline]
    pub fn is_reversed_depth(&self) -> bool {
        self.viewport_scale[2] < 0.0
    }

    /// Applies any state-mutating GE register command (`0x00..=0xFF`).
    ///
    /// Display-list control flow (`JUMP`/`BJUMP`/`CALL`/`RET`/`END`/`SIGNAL`/`FINISH`),
    /// geometry draws (`PRIM`/`BEZIER`/`SPLINE`/`BBOX`), and memory DMA commands
    /// (`CLOAD`/`TRXKICK`) also record their raw value in `cmd_regs` and are handled by `dl.rs`.
    pub fn apply_register_cmd(&mut self, op: u8, arg24: u32, cmd_pc: u32) {
        let arg = arg24 & 0x00FF_FFFF;
        self.cmd_regs[op as usize] = arg;

        match op {
            cmd::NOP => {}
            cmd::VADDR => self.vaddr = self.resolve_addr(arg),
            cmd::IADDR => self.iaddr = self.resolve_addr(arg),
            cmd::BASE => self.base = (arg & 0x00FF_0000) << 8,
            cmd::VTYPE => self.vtype = arg,
            cmd::OFFSETADDR => self.offset = arg << 8,
            cmd::ORIGIN => self.offset = cmd_pc,
            cmd::REGION1 => {
                self.region[0] = (arg & 0x3FF) as u16;
                self.region[1] = ((arg >> 10) & 0x3FF) as u16;
            }
            cmd::REGION2 => {
                self.region[2] = (arg & 0x3FF) as u16;
                self.region[3] = ((arg >> 10) & 0x3FF) as u16;
            }
            cmd::LTE => self.lighting_enable = (arg & 1) != 0,
            cmd::LTE0..=cmd::LTE3 => {
                self.lights[(op - cmd::LTE0) as usize].enabled = (arg & 1) != 0;
            }
            cmd::CPE => self.clip_enable = (arg & 1) != 0,
            cmd::BCE => self.cull_enable = (arg & 1) != 0,
            cmd::TME => self.texture_enable = (arg & 1) != 0,
            cmd::FGE => self.fog_enable = (arg & 1) != 0,
            cmd::DTE => self.dither_enable = (arg & 1) != 0,
            cmd::ABE => self.alpha_blend_enable = (arg & 1) != 0,
            cmd::ATE => self.alpha_test_enable = (arg & 1) != 0,
            cmd::ZTE => self.depth_test_enable = (arg & 1) != 0,
            cmd::STE => self.stencil_test_enable = (arg & 1) != 0,
            cmd::AAE => self.aa_enable = (arg & 1) != 0,
            cmd::PCE => self.patch_cull_enable = (arg & 1) != 0,
            cmd::CTE => self.color_test_enable = (arg & 1) != 0,
            cmd::LOE => self.logic_op_enable = (arg & 1) != 0,

            cmd::BOFS => self.bone_idx = (arg as u8) % 96,
            cmd::BONE => {
                let idx = (self.bone_idx as usize) % 96;
                self.bone_mtx[idx / 12][idx % 12] = ge_float24(arg);
                self.bone_idx = ((idx + 1) % 96) as u8;
            }
            cmd::MW0..=cmd::MW7 => {
                self.morph_weights[(op - cmd::MW0) as usize] = ge_float24(arg);
            }
            cmd::PSUB => {
                self.patch_div_u = (arg & 0xFF) as u8;
                self.patch_div_v = ((arg >> 8) & 0xFF) as u8;
            }
            cmd::PPRIM => self.patch_prim = PatchPrimType::from_u8(arg as u8),
            cmd::PFACE => self.patch_cull_face = (arg & 1) != 0,

            cmd::WMS => self.world_idx = (arg as u8) % 12,
            cmd::WORLD => {
                let idx = (self.world_idx as usize) % 12;
                self.world_mtx[idx] = ge_float24(arg);
                self.world_idx = ((idx + 1) % 12) as u8;
            }
            cmd::VMS => self.view_idx = (arg as u8) % 12,
            cmd::VIEW => {
                let idx = (self.view_idx as usize) % 12;
                self.view_mtx[idx] = ge_float24(arg);
                self.view_idx = ((idx + 1) % 12) as u8;
            }
            cmd::PMS => self.proj_idx = (arg as u8) % 16,
            cmd::PROJ => {
                let idx = (self.proj_idx as usize) % 16;
                self.proj_mtx[idx] = ge_float24(arg);
                self.proj_idx = ((idx + 1) % 16) as u8;
            }
            cmd::TMS => self.tex_idx = (arg as u8) % 12,
            cmd::TGEN => {
                let idx = (self.tex_idx as usize) % 12;
                self.tex_mtx[idx] = ge_float24(arg);
                self.tex_idx = ((idx + 1) % 12) as u8;
            }

            cmd::XSCALE => self.viewport_scale[0] = ge_float24(arg),
            cmd::YSCALE => self.viewport_scale[1] = ge_float24(arg),
            cmd::ZSCALE => self.viewport_scale[2] = ge_float24(arg),
            cmd::XPOS => self.viewport_pos[0] = ge_float24(arg),
            cmd::YPOS => self.viewport_pos[1] = ge_float24(arg),
            cmd::ZPOS => self.viewport_pos[2] = ge_float24(arg),
            cmd::USCALE => self.uv_scale[0] = ge_float24(arg),
            cmd::VSCALE => self.uv_scale[1] = ge_float24(arg),
            cmd::UOFFSET => self.uv_offset[0] = ge_float24(arg),
            cmd::VOFFSET => self.uv_offset[1] = ge_float24(arg),
            cmd::OFFSETX => self.screen_offset[0] = (arg & 0xFFFF) as f32 / 16.0,
            cmd::OFFSETY => self.screen_offset[1] = (arg & 0xFFFF) as f32 / 16.0,

            cmd::SHADE => self.shade_gouraud = (arg & 1) != 0,
            cmd::RNORM => self.reverse_normals = (arg & 1) != 0,
            cmd::CMAT => self.color_material = (arg & 7) as u8,
            cmd::EMC => self.mat_emissive = unpack_rgb24(arg),
            cmd::AMC => {
                let rgb = unpack_rgb24(arg);
                self.mat_ambient[0] = rgb[0];
                self.mat_ambient[1] = rgb[1];
                self.mat_ambient[2] = rgb[2];
            }
            cmd::DMC => self.mat_diffuse = unpack_rgb24(arg),
            cmd::SMC => self.mat_specular = unpack_rgb24(arg),
            cmd::AMA => self.mat_ambient[3] = (arg & 0xFF) as f32 / 255.0,
            cmd::SPOW => self.specular_power = ge_float24(arg),
            cmd::ALC => {
                let rgb = unpack_rgb24(arg);
                self.ambient_light[0] = rgb[0];
                self.ambient_light[1] = rgb[1];
                self.ambient_light[2] = rgb[2];
            }
            cmd::ALA => self.ambient_light[3] = (arg & 0xFF) as f32 / 255.0,
            cmd::LMODE => self.separate_specular = (arg & 1) != 0,

            cmd::LT0..=cmd::LT3 => {
                let l = &mut self.lights[(op - cmd::LT0) as usize];
                l.kind = LightKind::from_u8(arg as u8);
                l.light_type = LightType::from_u8((arg >> 8) as u8);
            }
            cmd::LXP0..=cmd::LZP3 => {
                let rel = (op - cmd::LXP0) as usize;
                self.lights[rel / 3].pos[rel % 3] = ge_float24(arg);
            }
            cmd::LXD0..=cmd::LZD3 => {
                let rel = (op - cmd::LXD0) as usize;
                self.lights[rel / 3].dir[rel % 3] = ge_float24(arg);
            }
            cmd::LCA0..=cmd::LQA3 => {
                let rel = (op - cmd::LCA0) as usize;
                self.lights[rel / 3].attenuation[rel % 3] = ge_float24(arg);
            }
            cmd::SPOTEXP0..=cmd::SPOTEXP3 => {
                self.lights[(op - cmd::SPOTEXP0) as usize].spot_exp = ge_float24(arg);
            }
            cmd::SPOTCUT0..=cmd::SPOTCUT3 => {
                self.lights[(op - cmd::SPOTCUT0) as usize].spot_cutoff = ge_float24(arg);
            }
            cmd::ALC0..=cmd::SLC3 => {
                let rel = (op - cmd::ALC0) as usize;
                let rgb = unpack_rgb24(arg);
                let l = &mut self.lights[rel / 3];
                match rel % 3 {
                    0 => l.ambient = rgb,
                    1 => l.diffuse = rgb,
                    _ => l.specular = rgb,
                }
            }

            cmd::FFACE => self.front_face_ccw = (arg & 1) != 0,
            cmd::FBP => self.fbp = (self.fbp & 0xFF00_0000) | arg,
            cmd::FBW => {
                self.fbw = (arg & 0xFFFF) as u16;
                self.fbp = (self.fbp & 0x00FF_FFFF) | ((arg & 0x00FF_0000) << 8);
            }
            cmd::ZBP => self.zbp = (self.zbp & 0xFF00_0000) | arg,
            cmd::ZBW => {
                self.zbw = (arg & 0xFFFF) as u16;
                self.zbp = (self.zbp & 0x00FF_FFFF) | ((arg & 0x00FF_0000) << 8);
            }
            cmd::TBP0..=cmd::TBP7 => {
                let lvl = (op - cmd::TBP0) as usize;
                self.tbp[lvl] = (self.tbp[lvl] & 0xFF00_0000) | arg;
            }
            cmd::TBW0..=cmd::TBW7 => {
                let lvl = (op - cmd::TBW0) as usize;
                self.tbw[lvl] = (arg & 0xFFFF) as u16;
                self.tbp[lvl] = (self.tbp[lvl] & 0x00FF_FFFF) | ((arg & 0x00FF_0000) << 8);
            }
            cmd::CBP => self.cbp = (self.cbp & 0xFF00_0000) | arg,
            cmd::CBPH => self.cbp = (self.cbp & 0x00FF_FFFF) | ((arg & 0x00FF_0000) << 8),
            cmd::TRXSBP => self.trx_sbp = (self.trx_sbp & 0xFF00_0000) | arg,
            cmd::TRXSBW => {
                self.trx_sbw = (arg & 0xFFFF) as u16;
                self.trx_sbp = (self.trx_sbp & 0x00FF_FFFF) | ((arg & 0x00FF_0000) << 8);
            }
            cmd::TRXDBP => self.trx_dbp = (self.trx_dbp & 0xFF00_0000) | arg,
            cmd::TRXDBW => {
                self.trx_dbw = (arg & 0xFFFF) as u16;
                self.trx_dbp = (self.trx_dbp & 0x00FF_FFFF) | ((arg & 0x00FF_0000) << 8);
            }
            cmd::TSIZE0..=cmd::TSIZE7 => {
                let lvl = (op - cmd::TSIZE0) as usize;
                self.tex_width_exp[lvl] = ((arg & 0x0F) as u8).min(9);
                self.tex_height_exp[lvl] = (((arg >> 8) & 0x0F) as u8).min(9);
            }
            cmd::TMAP => {
                self.tex_map_mode = TexMapMode::from_u8(arg as u8);
                self.tex_proj_mode = TexProjMode::from_u8((arg >> 8) as u8);
            }
            cmd::TSHADE => {
                self.tex_shade_cols[0] = (arg & 3) as u8;
                self.tex_shade_cols[1] = ((arg >> 8) & 3) as u8;
            }
            cmd::TMODE => {
                self.tex_swizzle = (arg & 1) != 0;
                self.tex_clut_shared = (arg & (1 << 8)) != 0;
                self.tex_max_level = ((arg >> 16) & 7) as u8;
            }
            cmd::TPSM => self.tex_psm = TexturePixelFormat::from_u8(arg as u8),
            cmd::CMODE => {
                self.clut_format = ClutPixelFormat::from_u8(arg as u8);
                self.clut_shift = ((arg >> 2) & 0x1F) as u8;
                self.clut_mask = ((arg >> 8) & 0xFF) as u8;
                self.clut_start = (((arg >> 16) & 0x1F) as u16) << 4;
                self.clut_version = self.clut_version.wrapping_add(1);
            }
            cmd::TFLT => {
                self.tex_min_filter = (arg & 7) as u8;
                self.tex_mag_filter = ((arg >> 8) & 7) as u8;
            }
            cmd::TWRAP => {
                self.tex_clamp_u = (arg & 1) != 0;
                self.tex_clamp_v = ((arg >> 8) & 1) != 0;
            }
            cmd::TBIAS => {
                self.tex_level_mode = (arg & 3) as u8;
                self.tex_level_bias = ((arg >> 16) & 0xFF) as i8;
            }
            cmd::TFUNC => {
                self.tex_func = TexFunc::from_u8(arg as u8);
                self.tex_alpha_enable = ((arg >> 8) & 1) != 0;
                self.tex_color_double = ((arg >> 16) & 1) != 0;
            }
            cmd::TEC => self.tex_env_color = unpack_rgb24(arg),
            cmd::TFLUSH => self.tex_flush_epoch = self.tex_flush_epoch.wrapping_add(1),
            cmd::TSYNC => {}
            cmd::FFAR => self.fog_end = ge_float24(arg),
            cmd::FDIST => self.fog_dist = ge_float24(arg),
            cmd::FCOL => self.fog_color = unpack_rgb24(arg),
            cmd::TSLOPE => self.tex_slope = ge_float24(arg),
            cmd::PSM => self.fb_psm = FrameBufferPixelFormat::from_u8(arg as u8),
            cmd::CLEAR => {
                self.clear_mode = (arg & 1) != 0;
                self.clear_color_enable = (arg & (1 << 8)) != 0;
                self.clear_alpha_enable = (arg & (1 << 9)) != 0;
                self.clear_depth_enable = (arg & (1 << 10)) != 0;
            }
            cmd::SCISSOR1 => {
                self.scissor[0] = (arg & 0x3FF) as u16;
                self.scissor[1] = ((arg >> 10) & 0x3FF) as u16;
            }
            cmd::SCISSOR2 => {
                self.scissor[2] = (arg & 0x3FF) as u16;
                self.scissor[3] = ((arg >> 10) & 0x3FF) as u16;
            }
            cmd::MINZ => self.min_z = (arg & 0xFFFF) as u16,
            cmd::MAXZ => self.max_z = (arg & 0xFFFF) as u16,
            cmd::CTEST => self.color_test_func = ColorTestFunc::from_u8(arg as u8),
            cmd::CREF => self.color_test_ref = arg,
            cmd::CMSK => self.color_test_mask = arg,
            cmd::ATEST => {
                self.alpha_test_func = CompareFunc::from_u8(arg as u8);
                self.alpha_test_ref = ((arg >> 8) & 0xFF) as u8;
                self.alpha_test_mask = ((arg >> 16) & 0xFF) as u8;
            }
            cmd::STEST => {
                self.stencil_test_func = CompareFunc::from_u8(arg as u8);
                self.stencil_test_ref = ((arg >> 8) & 0xFF) as u8;
                self.stencil_test_mask = ((arg >> 16) & 0xFF) as u8;
            }
            cmd::SOP => {
                self.stencil_sfail = StencilOp::from_u8(arg as u8);
                self.stencil_zfail = StencilOp::from_u8((arg >> 8) as u8);
                self.stencil_zpass = StencilOp::from_u8((arg >> 16) as u8);
            }
            cmd::ZTEST => self.depth_test_func = CompareFunc::from_u8(arg as u8),
            cmd::ALPHA => {
                self.blend_src_factor = (arg & 0x0F) as u8;
                self.blend_dst_factor = ((arg >> 4) & 0x0F) as u8;
                self.blend_op = BlendOp::from_u8((arg >> 8) as u8);
            }
            cmd::SFIX => self.blend_fix_a = unpack_rgb24(arg),
            cmd::DFIX => self.blend_fix_b = unpack_rgb24(arg),
            cmd::DITH0..=cmd::DITH3 => {
                self.dither_matrix[(op - cmd::DITH0) as usize] = arg;
            }
            cmd::LOP => self.logic_op = (arg & 0x0F) as u8,
            cmd::ZMSK => self.depth_write_mask = (arg & 1) != 0,
            cmd::PMSKC => self.pixel_mask_rgb = arg,
            cmd::PMSKA => self.pixel_mask_alpha = (arg & 0xFF) as u8,
            cmd::TRXSPOS => {
                self.trx_sx = (arg & 0x3FF) as u16;
                self.trx_sy = ((arg >> 10) & 0x3FF) as u16;
            }
            cmd::TRXDPOS => {
                self.trx_dx = (arg & 0x3FF) as u16;
                self.trx_dy = ((arg >> 10) & 0x3FF) as u16;
            }
            cmd::TRXSIZE => {
                self.trx_w = ((arg & 0x3FF) as u16) + 1;
                self.trx_h = (((arg >> 10) & 0x3FF) as u16) + 1;
            }
            // Control flow, draw kicks, DMA kicks & pipeline readback registers are recorded in `cmd_regs`
            _ => {}
        }
    }
}
