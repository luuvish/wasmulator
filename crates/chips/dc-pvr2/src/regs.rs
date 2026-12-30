// SPDX-License-Identifier: MIT
//! PowerVR2 CLX2 Holly / SPG / Display / Fog / Palette / TA MMIO registers
//! (`0x005F_8000..=0x005F_9FFF`).

use alloc::vec;
use alloc::vec::Vec;

#[cfg(feature = "serde")]
use serde::{Deserialize, Serialize};

use crate::vram::{pow2_i32, PVR2_VRAM_MASK};

/// PowerVR2 CLX2 hardware ID constant returned by `ID` (`0x005F_8000`).
pub const PVR2_ID_VALUE: u32 = 0x17FD_11DB;
/// PowerVR2 CLX2 silicon revision constant returned by `REVISION` (`0x005F_8004`).
pub const PVR2_REVISION_VALUE: u32 = 0x0000_0011;
/// Number of 32-bit `FOG_TABLE` entries (`0x0200..=0x03FC`).
pub const FOG_TABLE_ENTRIES: usize = 128;
/// Number of 32-bit `PALETTE_RAM` entries (`0x1000..=0x1FFC`).
pub const PALETTE_RAM_ENTRIES: usize = 1024;

/// Canonical PowerVR2 MMIO register offsets relative to `0x005F_8000`.
pub mod reg {
    pub const PVR2_MMIO_BASE: u32 = 0x005F_8000;
    pub const PVR2_MMIO_END: u32 = 0x005F_9FFF;

    pub const ID: u32 = 0x0000;
    pub const REVISION: u32 = 0x0004;
    pub const SOFTRESET: u32 = 0x0008;
    pub const STARTRENDER: u32 = 0x0014;
    pub const TEST_SELECT: u32 = 0x0018;
    pub const PARAM_BASE: u32 = 0x0020;
    pub const REGION_BASE: u32 = 0x002C;
    pub const SPAN_SORT_CFG: u32 = 0x0030;
    pub const VO_BORDER_COL: u32 = 0x0040;
    pub const FB_R_CTRL: u32 = 0x0044;
    pub const FB_W_CTRL: u32 = 0x0048;
    pub const FB_W_LINESTRIDE: u32 = 0x004C;
    pub const FB_R_SOF1: u32 = 0x0050;
    pub const FB_R_SOF2: u32 = 0x0054;
    pub const FB_R_SIZE: u32 = 0x005C;
    pub const FB_W_SOF1: u32 = 0x0060;
    pub const FB_W_SOF2: u32 = 0x0064;
    pub const FB_X_CLIP: u32 = 0x0068;
    pub const FB_Y_CLIP: u32 = 0x006C;
    pub const FPU_SHAD_SCALE: u32 = 0x0074;
    pub const FPU_CULL_VAL: u32 = 0x0078;
    pub const FPU_PARAM_CFG: u32 = 0x007C;
    pub const HALF_OFFSET: u32 = 0x0080;
    pub const FPU_PERP_VAL: u32 = 0x0084;
    pub const ISP_BACKGND_D: u32 = 0x0088;
    pub const ISP_BACKGND_T: u32 = 0x008C;
    pub const ISP_FEED_CFG: u32 = 0x0098;
    pub const SDRAM_REFRESH: u32 = 0x00A0;
    pub const SDRAM_ARB_CFG: u32 = 0x00A4;
    pub const SDRAM_CFG: u32 = 0x00A8;
    pub const FOG_COL_RAM: u32 = 0x00B0;
    pub const FOG_COL_VERT: u32 = 0x00B4;
    pub const FOG_DENSITY: u32 = 0x00B8;
    pub const FOG_CLAMP_MAX: u32 = 0x00BC;
    pub const FOG_CLAMP_MIN: u32 = 0x00C0;
    pub const SPG_TRIGGER_POS: u32 = 0x00C4;
    pub const SPG_HBLANK_INT: u32 = 0x00C8;
    pub const SPG_VBLANK_INT: u32 = 0x00CC;
    pub const SPG_CONTROL: u32 = 0x00D0;
    pub const SPG_HBLANK: u32 = 0x00D4;
    pub const SPG_LOAD: u32 = 0x00D8;
    pub const SPG_VBLANK: u32 = 0x00DC;
    pub const SPG_WIDTH: u32 = 0x00E0;
    pub const TEXT_CONTROL: u32 = 0x00E4;
    pub const VO_CONTROL: u32 = 0x00E8;
    pub const VO_STARTX: u32 = 0x00EC;
    pub const VO_STARTY: u32 = 0x00F0;
    pub const SCALER_CTL: u32 = 0x00F4;
    pub const PAL_RAM_CTRL: u32 = 0x0108;
    pub const SPG_STATUS: u32 = 0x010C;
    pub const FB_BURSTCTRL: u32 = 0x0110;
    pub const FB_C_SOF: u32 = 0x0114;
    pub const Y_COEFF: u32 = 0x0118;
    pub const PT_ALPHA_REF: u32 = 0x011C;

    // Tile Accelerator (TA) Control Registers
    pub const TA_OL_BASE: u32 = 0x0124;
    pub const TA_ISP_BASE: u32 = 0x0128;
    pub const TA_OL_LIMIT: u32 = 0x012C;
    pub const TA_ISP_LIMIT: u32 = 0x0130;
    pub const TA_NEXT_OPB: u32 = 0x0134;
    pub const TA_ITP_CURRENT: u32 = 0x0138;
    pub const TA_GLOB_TILE_CLIP: u32 = 0x013C;
    pub const TA_ALLOC_CTRL: u32 = 0x0140;
    pub const TA_LIST_INIT: u32 = 0x0144;
    pub const TA_YUV_TEX_BASE: u32 = 0x0148;
    pub const TA_YUV_TEX_CTRL: u32 = 0x014C;
    pub const TA_YUV_TEX_CNT: u32 = 0x0150;
    pub const TA_LIST_CONT: u32 = 0x0160;
    pub const TA_NEXT_OPB_INIT: u32 = 0x0164;

    pub const FOG_TABLE_START: u32 = 0x0200;
    pub const FOG_TABLE_END: u32 = 0x03FC;
    pub const PALETTE_RAM_START: u32 = 0x1000;
    pub const PALETTE_RAM_END: u32 = 0x1FFC;
}

/// Framebuffer read display color format (`FB_R_CTRL` bits `3..=2`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub enum FbReadFormat {
    Rgb0555 = 0,
    #[default]
    Rgb565 = 1,
    Rgb888 = 2,
    Rgb0888 = 3,
}

impl FbReadFormat {
    #[inline]
    pub const fn from_bits(bits: u32) -> Self {
        match bits & 3 {
            0 => Self::Rgb0555,
            1 => Self::Rgb565,
            2 => Self::Rgb888,
            _ => Self::Rgb0888,
        }
    }

    #[inline]
    pub const fn bytes_per_pixel(self) -> usize {
        match self {
            Self::Rgb0555 | Self::Rgb565 => 2,
            Self::Rgb888 => 3,
            Self::Rgb0888 => 4,
        }
    }
}

/// Framebuffer write pack mode (`FB_W_CTRL` bits `2..=0`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub enum FbWriteFormat {
    Krgb0555 = 0,
    #[default]
    Rgb565 = 1,
    Argb4444 = 2,
    Argb1555 = 3,
    Rgb888 = 4,
    Krgb0888 = 5,
    Argb8888 = 6,
}

impl FbWriteFormat {
    #[inline]
    pub const fn from_bits(bits: u32) -> Self {
        match bits & 7 {
            0 => Self::Krgb0555,
            1 => Self::Rgb565,
            2 => Self::Argb4444,
            3 => Self::Argb1555,
            4 => Self::Rgb888,
            5 => Self::Krgb0888,
            _ => Self::Argb8888,
        }
    }

    #[inline]
    pub const fn bytes_per_pixel(self) -> usize {
        match self {
            Self::Krgb0555 | Self::Rgb565 | Self::Argb4444 | Self::Argb1555 => 2,
            Self::Rgb888 => 3,
            Self::Krgb0888 | Self::Argb8888 => 4,
        }
    }
}

/// Palette RAM entry format (`PAL_RAM_CTRL` bits `1..=0`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub enum PaletteFormat {
    #[default]
    Argb1555 = 0,
    Rgb565 = 1,
    Argb4444 = 2,
    Argb8888 = 3,
}

impl PaletteFormat {
    #[inline]
    pub const fn from_bits(bits: u32) -> Self {
        match bits & 3 {
            0 => Self::Argb1555,
            1 => Self::Rgb565,
            2 => Self::Argb4444,
            _ => Self::Argb8888,
        }
    }
}

/// Pending Holly / PowerVR2 interrupt events raised to the SH-4 INTC / Holly ASIC.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct Pvr2Interrupts {
    pub end_of_render_video: bool,
    pub end_of_render_isp: bool,
    pub end_of_render_tsp: bool,
    pub vblank_in: bool,
    pub vblank_out: bool,
    pub hblank_in: bool,
    pub end_of_opaque: bool,
    pub end_of_opaque_mv: bool,
    pub end_of_translucent: bool,
    pub end_of_translucent_mv: bool,
    pub end_of_punch_through: bool,
    pub end_of_yuv: bool,
}

impl Pvr2Interrupts {
    /// Returns true if any interrupt flag is asserted.
    #[inline]
    pub const fn any(&self) -> bool {
        self.end_of_render_video
            || self.end_of_render_isp
            || self.end_of_render_tsp
            || self.vblank_in
            || self.vblank_out
            || self.hblank_in
            || self.end_of_opaque
            || self.end_of_opaque_mv
            || self.end_of_translucent
            || self.end_of_translucent_mv
            || self.end_of_punch_through
            || self.end_of_yuv
    }

    /// Consumes and clears all pending interrupt flags.
    #[inline]
    pub fn take_all(&mut self) -> Self {
        let out = *self;
        *self = Self::default();
        out
    }
}

/// Side-effect returned by a register write so [`crate::Pvr2`] can dispatch TA/render triggers.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum RegWriteEffect {
    None,
    SoftReset(u32),
    StartRender,
    TaListInit,
    TaListContinue,
    PaletteDirty,
    FogDirty,
}

/// Complete PowerVR2 CLX2 Holly / SPG / Display / Fog / Palette / TA register bank.
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct Pvr2Regs {
    pub softreset: u32,
    pub test_select: u32,
    pub param_base: u32,
    pub region_base: u32,
    pub span_sort_cfg: u32,
    pub vo_border_col: u32,
    pub fb_r_ctrl: u32,
    pub fb_w_ctrl: u32,
    pub fb_w_linestride: u32,
    pub fb_r_sof1: u32,
    pub fb_r_sof2: u32,
    pub fb_r_size: u32,
    pub fb_w_sof1: u32,
    pub fb_w_sof2: u32,
    pub fb_x_clip: u32,
    pub fb_y_clip: u32,
    pub fpu_shad_scale: u32,
    pub fpu_cull_val: u32,
    pub fpu_param_cfg: u32,
    pub half_offset: u32,
    pub fpu_perp_val: u32,
    pub isp_backgnd_d: u32,
    pub isp_backgnd_t: u32,
    pub isp_feed_cfg: u32,
    pub sdram_refresh: u32,
    pub sdram_arb_cfg: u32,
    pub sdram_cfg: u32,
    pub fog_col_ram: u32,
    pub fog_col_vert: u32,
    pub fog_density: u32,
    pub fog_clamp_max: u32,
    pub fog_clamp_min: u32,
    pub spg_trigger_pos: u32,
    pub spg_hblank_int: u32,
    pub spg_vblank_int: u32,
    pub spg_control: u32,
    pub spg_hblank: u32,
    pub spg_load: u32,
    pub spg_vblank: u32,
    pub spg_width: u32,
    pub text_control: u32,
    pub vo_control: u32,
    pub vo_startx: u32,
    pub vo_starty: u32,
    pub scaler_ctl: u32,
    pub pal_ram_ctrl: u32,
    pub fb_burstctrl: u32,
    pub y_coeff: u32,
    pub pt_alpha_ref: u32,

    // Tile Accelerator registers
    pub ta_ol_base: u32,
    pub ta_isp_base: u32,
    pub ta_ol_limit: u32,
    pub ta_isp_limit: u32,
    pub ta_next_opb: u32,
    pub ta_itp_current: u32,
    pub ta_glob_tile_clip: u32,
    pub ta_alloc_ctrl: u32,
    pub ta_yuv_tex_base: u32,
    pub ta_yuv_tex_ctrl: u32,
    pub ta_yuv_tex_cnt: u32,
    pub ta_next_opb_init: u32,

    // SPG live beam counters
    pub spg_scanline: u16,
    pub spg_field: u8,
    pub spg_in_vblank: bool,
    pub spg_in_hblank: bool,
    pub spg_vsync: bool,

    /// 128-entry hardware fog LUT (`0x0200..=0x03FC`).
    pub fog_table: Vec<u32>,
    /// 1024-entry hardware palette RAM (`0x1000..=0x1FFC`).
    pub palette_ram: Vec<u32>,
    /// Monotonic generation bumped when `PALETTE_RAM` or `PAL_RAM_CTRL` changes.
    pub palette_epoch: u64,
}

impl Default for Pvr2Regs {
    fn default() -> Self {
        Self::new()
    }
}

impl Pvr2Regs {
    /// Initializes registers to standard Dreamcast `640×480` VGA progressive defaults.
    pub fn new() -> Self {
        Self {
            softreset: 0,
            test_select: 0,
            param_base: 0,
            region_base: 0,
            span_sort_cfg: 0,
            vo_border_col: 0,
            // FB enabled, RGB565 (1), vclk_div = 0 (VGA 27 MHz)
            fb_r_ctrl: 0x0000_0005,
            // RGB565 write pack mode
            fb_w_ctrl: 0x0000_0001,
            // 640 * 2 bytes / 8 = 160 qwords per line
            fb_w_linestride: 160,
            fb_r_sof1: 0,
            fb_r_sof2: 0,
            // 640 px in RGB565 = 320 dwords (minus 1 = 319); 480 lines (minus 1 = 479); modulus = 1
            fb_r_size: (1 << 20) | (479 << 10) | 319,
            fb_w_sof1: 0,
            fb_w_sof2: 0,
            fb_x_clip: 639 << 16,
            fb_y_clip: 479 << 16,
            // Simple shadow enabled (bit 8) with 0.5 intensity scale (128 / 256)
            fpu_shad_scale: 0x0000_0180,
            fpu_cull_val: 0x3F80_0000, // 1.0
            fpu_param_cfg: 0,
            half_offset: 0,
            fpu_perp_val: 0,
            isp_backgnd_d: 0x0000_0000, // 0.0 (farthest in 1/w depth)
            isp_backgnd_t: 0,
            isp_feed_cfg: 0,
            sdram_refresh: 0x0000_0020,
            sdram_arb_cfg: 0x0000_001F,
            sdram_cfg: 0x15F2_8997,
            fog_col_ram: 0x0000_0000,
            fog_col_vert: 0x0000_0000,
            // Default density = 1.0 (mantissa 0x80 = 1.0, exp = 0)
            fog_density: 0x0000_8000,
            fog_clamp_max: 0xFFFF_FFFF,
            fog_clamp_min: 0x0000_0000,
            spg_trigger_pos: 0,
            spg_hblank_int: 0x031D_0000,
            spg_vblank_int: (40 << 16) | 520,
            spg_control: 0x0000_0100, // VGA progressive
            spg_hblank: (126 << 16) | 766,
            spg_load: (524 << 16) | 857, // 525 lines, 858 pixel clocks (VGA 60 Hz)
            spg_vblank: (40 << 16) | 520,
            spg_width: 0x03F1_933F,
            text_control: 0,
            vo_control: 0x0016_0000,
            vo_startx: 168,
            vo_starty: (40 << 16) | 40,
            scaler_ctl: 0x0000_0400, // 1.0x vertical scale
            pal_ram_ctrl: 0,         // ARGB1555
            fb_burstctrl: 0x0009_0639,
            y_coeff: 0x0000_8040,
            pt_alpha_ref: 0x0000_0080,

            ta_ol_base: 0,
            ta_isp_base: 0,
            ta_ol_limit: 0,
            ta_isp_limit: 0,
            ta_next_opb: 0,
            ta_itp_current: 0,
            ta_glob_tile_clip: (14 << 16) | 19, // 20 x 15 tiles = 640 x 480
            ta_alloc_ctrl: 0,
            ta_yuv_tex_base: 0,
            ta_yuv_tex_ctrl: 0,
            ta_yuv_tex_cnt: 0,
            ta_next_opb_init: 0,

            spg_scanline: 0,
            spg_field: 0,
            spg_in_vblank: false,
            spg_in_hblank: false,
            spg_vsync: false,

            fog_table: vec![0u32; FOG_TABLE_ENTRIES],
            palette_ram: vec![0u32; PALETTE_RAM_ENTRIES],
            palette_epoch: 0,
        }
    }

    /// Restores vector lengths after `serde` deserialization.
    pub fn post_load_restore(&mut self) {
        if self.fog_table.len() != FOG_TABLE_ENTRIES {
            self.fog_table.resize(FOG_TABLE_ENTRIES, 0);
        }
        if self.palette_ram.len() != PALETTE_RAM_ENTRIES {
            self.palette_ram.resize(PALETTE_RAM_ENTRIES, 0);
        }
    }

    /// Reads a 32-bit PowerVR2 register by offset (`0x0000..=0x1FFC`) or full address (`0x005F_8000..=0x005F_9FFC`).
    pub fn read_u32(&self, addr: u32) -> u32 {
        let off = addr & 0x1FFC;
        if (reg::FOG_TABLE_START..=reg::FOG_TABLE_END).contains(&off) {
            let idx = ((off - reg::FOG_TABLE_START) >> 2) as usize;
            return self.fog_table[idx];
        }
        if (reg::PALETTE_RAM_START..=reg::PALETTE_RAM_END).contains(&off) {
            let idx = ((off - reg::PALETTE_RAM_START) >> 2) as usize;
            return self.palette_ram[idx];
        }
        match off {
            reg::ID => PVR2_ID_VALUE,
            reg::REVISION => PVR2_REVISION_VALUE,
            reg::SOFTRESET => self.softreset,
            reg::STARTRENDER => 0,
            reg::TEST_SELECT => self.test_select,
            reg::PARAM_BASE => self.param_base,
            reg::REGION_BASE => self.region_base,
            reg::SPAN_SORT_CFG => self.span_sort_cfg,
            reg::VO_BORDER_COL => self.vo_border_col,
            reg::FB_R_CTRL => self.fb_r_ctrl,
            reg::FB_W_CTRL => self.fb_w_ctrl,
            reg::FB_W_LINESTRIDE => self.fb_w_linestride,
            reg::FB_R_SOF1 => self.fb_r_sof1,
            reg::FB_R_SOF2 => self.fb_r_sof2,
            reg::FB_R_SIZE => self.fb_r_size,
            reg::FB_W_SOF1 => self.fb_w_sof1,
            reg::FB_W_SOF2 => self.fb_w_sof2,
            reg::FB_X_CLIP => self.fb_x_clip,
            reg::FB_Y_CLIP => self.fb_y_clip,
            reg::FPU_SHAD_SCALE => self.fpu_shad_scale,
            reg::FPU_CULL_VAL => self.fpu_cull_val,
            reg::FPU_PARAM_CFG => self.fpu_param_cfg,
            reg::HALF_OFFSET => self.half_offset,
            reg::FPU_PERP_VAL => self.fpu_perp_val,
            reg::ISP_BACKGND_D => self.isp_backgnd_d,
            reg::ISP_BACKGND_T => self.isp_backgnd_t,
            reg::ISP_FEED_CFG => self.isp_feed_cfg,
            reg::SDRAM_REFRESH => self.sdram_refresh,
            reg::SDRAM_ARB_CFG => self.sdram_arb_cfg,
            reg::SDRAM_CFG => self.sdram_cfg,
            reg::FOG_COL_RAM => self.fog_col_ram,
            reg::FOG_COL_VERT => self.fog_col_vert,
            reg::FOG_DENSITY => self.fog_density,
            reg::FOG_CLAMP_MAX => self.fog_clamp_max,
            reg::FOG_CLAMP_MIN => self.fog_clamp_min,
            reg::SPG_TRIGGER_POS => self.spg_trigger_pos,
            reg::SPG_HBLANK_INT => self.spg_hblank_int,
            reg::SPG_VBLANK_INT => self.spg_vblank_int,
            reg::SPG_CONTROL => self.spg_control,
            reg::SPG_HBLANK => self.spg_hblank,
            reg::SPG_LOAD => self.spg_load,
            reg::SPG_VBLANK => self.spg_vblank,
            reg::SPG_WIDTH => self.spg_width,
            reg::TEXT_CONTROL => self.text_control,
            reg::VO_CONTROL => self.vo_control,
            reg::VO_STARTX => self.vo_startx,
            reg::VO_STARTY => self.vo_starty,
            reg::SCALER_CTL => self.scaler_ctl,
            reg::PAL_RAM_CTRL => self.pal_ram_ctrl,
            reg::SPG_STATUS => self.spg_status(),
            reg::FB_BURSTCTRL => self.fb_burstctrl,
            reg::FB_C_SOF => {
                if self.spg_field == 0 {
                    self.fb_r_sof1
                } else {
                    self.fb_r_sof2
                }
            }
            reg::Y_COEFF => self.y_coeff,
            reg::PT_ALPHA_REF => self.pt_alpha_ref,
            reg::TA_OL_BASE => self.ta_ol_base,
            reg::TA_ISP_BASE => self.ta_isp_base,
            reg::TA_OL_LIMIT => self.ta_ol_limit,
            reg::TA_ISP_LIMIT => self.ta_isp_limit,
            reg::TA_NEXT_OPB => self.ta_next_opb,
            reg::TA_ITP_CURRENT => self.ta_itp_current,
            reg::TA_GLOB_TILE_CLIP => self.ta_glob_tile_clip,
            reg::TA_ALLOC_CTRL => self.ta_alloc_ctrl,
            reg::TA_YUV_TEX_BASE => self.ta_yuv_tex_base,
            reg::TA_YUV_TEX_CTRL => self.ta_yuv_tex_ctrl,
            reg::TA_YUV_TEX_CNT => self.ta_yuv_tex_cnt,
            reg::TA_NEXT_OPB_INIT => self.ta_next_opb_init,
            _ => 0,
        }
    }

    /// Writes a 32-bit PowerVR2 register and returns any triggered side-effect.
    pub fn write_u32(&mut self, addr: u32, val: u32) -> RegWriteEffect {
        let off = addr & 0x1FFC;
        if (reg::FOG_TABLE_START..=reg::FOG_TABLE_END).contains(&off) {
            let idx = ((off - reg::FOG_TABLE_START) >> 2) as usize;
            self.fog_table[idx] = val & 0x0000_FFFF;
            return RegWriteEffect::FogDirty;
        }
        if (reg::PALETTE_RAM_START..=reg::PALETTE_RAM_END).contains(&off) {
            let idx = ((off - reg::PALETTE_RAM_START) >> 2) as usize;
            self.palette_ram[idx] = val;
            self.palette_epoch = self.palette_epoch.wrapping_add(1);
            return RegWriteEffect::PaletteDirty;
        }
        match off {
            reg::ID | reg::REVISION | reg::SPG_STATUS | reg::FB_C_SOF => RegWriteEffect::None,
            reg::SOFTRESET => {
                self.softreset = val & 7;
                RegWriteEffect::SoftReset(self.softreset)
            }
            reg::STARTRENDER => RegWriteEffect::StartRender,
            reg::TEST_SELECT => {
                self.test_select = val;
                RegWriteEffect::None
            }
            reg::PARAM_BASE => {
                self.param_base = val & 0x00F0_0000;
                RegWriteEffect::None
            }
            reg::REGION_BASE => {
                self.region_base = val & 0x00FF_FFFC;
                RegWriteEffect::None
            }
            reg::SPAN_SORT_CFG => {
                self.span_sort_cfg = val;
                RegWriteEffect::None
            }
            reg::VO_BORDER_COL => {
                self.vo_border_col = val & 0x01FF_FFFF;
                RegWriteEffect::None
            }
            reg::FB_R_CTRL => {
                self.fb_r_ctrl = val;
                RegWriteEffect::None
            }
            reg::FB_W_CTRL => {
                self.fb_w_ctrl = val & 0x0000_FF0F;
                RegWriteEffect::None
            }
            reg::FB_W_LINESTRIDE => {
                self.fb_w_linestride = val & 0x0000_01FF;
                RegWriteEffect::None
            }
            reg::FB_R_SOF1 => {
                self.fb_r_sof1 = val & (PVR2_VRAM_MASK & !3);
                RegWriteEffect::None
            }
            reg::FB_R_SOF2 => {
                self.fb_r_sof2 = val & (PVR2_VRAM_MASK & !3);
                RegWriteEffect::None
            }
            reg::FB_R_SIZE => {
                self.fb_r_size = val & 0x3FFF_FFFF;
                RegWriteEffect::None
            }
            reg::FB_W_SOF1 => {
                self.fb_w_sof1 = val & (PVR2_VRAM_MASK & !3);
                RegWriteEffect::None
            }
            reg::FB_W_SOF2 => {
                self.fb_w_sof2 = val & (PVR2_VRAM_MASK & !3);
                RegWriteEffect::None
            }
            reg::FB_X_CLIP => {
                self.fb_x_clip = val & 0x07FF_07FF;
                RegWriteEffect::None
            }
            reg::FB_Y_CLIP => {
                self.fb_y_clip = val & 0x03FF_03FF;
                RegWriteEffect::None
            }
            reg::FPU_SHAD_SCALE => {
                self.fpu_shad_scale = val & 0x0000_01FF;
                RegWriteEffect::None
            }
            reg::FPU_CULL_VAL => {
                self.fpu_cull_val = val;
                RegWriteEffect::None
            }
            reg::FPU_PARAM_CFG => {
                self.fpu_param_cfg = val;
                RegWriteEffect::None
            }
            reg::HALF_OFFSET => {
                self.half_offset = val & 7;
                RegWriteEffect::None
            }
            reg::FPU_PERP_VAL => {
                self.fpu_perp_val = val;
                RegWriteEffect::None
            }
            reg::ISP_BACKGND_D => {
                self.isp_backgnd_d = val & 0xFFFF_FFF0;
                RegWriteEffect::None
            }
            reg::ISP_BACKGND_T => {
                self.isp_backgnd_t = val;
                RegWriteEffect::None
            }
            reg::ISP_FEED_CFG => {
                self.isp_feed_cfg = val;
                RegWriteEffect::None
            }
            reg::SDRAM_REFRESH => {
                self.sdram_refresh = val;
                RegWriteEffect::None
            }
            reg::SDRAM_ARB_CFG => {
                self.sdram_arb_cfg = val;
                RegWriteEffect::None
            }
            reg::SDRAM_CFG => {
                self.sdram_cfg = val;
                RegWriteEffect::None
            }
            reg::FOG_COL_RAM => {
                self.fog_col_ram = val & 0x00FF_FFFF;
                RegWriteEffect::FogDirty
            }
            reg::FOG_COL_VERT => {
                self.fog_col_vert = val & 0x00FF_FFFF;
                RegWriteEffect::FogDirty
            }
            reg::FOG_DENSITY => {
                self.fog_density = val & 0x0000_FFFF;
                RegWriteEffect::FogDirty
            }
            reg::FOG_CLAMP_MAX => {
                self.fog_clamp_max = val;
                RegWriteEffect::FogDirty
            }
            reg::FOG_CLAMP_MIN => {
                self.fog_clamp_min = val;
                RegWriteEffect::FogDirty
            }
            reg::SPG_TRIGGER_POS => {
                self.spg_trigger_pos = val;
                RegWriteEffect::None
            }
            reg::SPG_HBLANK_INT => {
                self.spg_hblank_int = val;
                RegWriteEffect::None
            }
            reg::SPG_VBLANK_INT => {
                self.spg_vblank_int = val;
                RegWriteEffect::None
            }
            reg::SPG_CONTROL => {
                self.spg_control = val;
                RegWriteEffect::None
            }
            reg::SPG_HBLANK => {
                self.spg_hblank = val;
                RegWriteEffect::None
            }
            reg::SPG_LOAD => {
                self.spg_load = val;
                RegWriteEffect::None
            }
            reg::SPG_VBLANK => {
                self.spg_vblank = val;
                RegWriteEffect::None
            }
            reg::SPG_WIDTH => {
                self.spg_width = val;
                RegWriteEffect::None
            }
            reg::TEXT_CONTROL => {
                self.text_control = val;
                RegWriteEffect::None
            }
            reg::VO_CONTROL => {
                self.vo_control = val;
                RegWriteEffect::None
            }
            reg::VO_STARTX => {
                self.vo_startx = val;
                RegWriteEffect::None
            }
            reg::VO_STARTY => {
                self.vo_starty = val;
                RegWriteEffect::None
            }
            reg::SCALER_CTL => {
                self.scaler_ctl = val & 0x0007_FFFF;
                RegWriteEffect::None
            }
            reg::PAL_RAM_CTRL => {
                self.pal_ram_ctrl = val & 3;
                self.palette_epoch = self.palette_epoch.wrapping_add(1);
                RegWriteEffect::PaletteDirty
            }
            reg::FB_BURSTCTRL => {
                self.fb_burstctrl = val;
                RegWriteEffect::None
            }
            reg::Y_COEFF => {
                self.y_coeff = val;
                RegWriteEffect::None
            }
            reg::PT_ALPHA_REF => {
                self.pt_alpha_ref = val & 0xFF;
                RegWriteEffect::None
            }
            reg::TA_OL_BASE => {
                self.ta_ol_base = val & 0x00FF_FFE0;
                RegWriteEffect::None
            }
            reg::TA_ISP_BASE => {
                self.ta_isp_base = val & 0x00FF_FFFC;
                RegWriteEffect::None
            }
            reg::TA_OL_LIMIT => {
                self.ta_ol_limit = val & 0x00FF_FFE0;
                RegWriteEffect::None
            }
            reg::TA_ISP_LIMIT => {
                self.ta_isp_limit = val & 0x00FF_FFFC;
                RegWriteEffect::None
            }
            reg::TA_NEXT_OPB => {
                self.ta_next_opb = val;
                RegWriteEffect::None
            }
            reg::TA_ITP_CURRENT => {
                self.ta_itp_current = val;
                RegWriteEffect::None
            }
            reg::TA_GLOB_TILE_CLIP => {
                self.ta_glob_tile_clip = val & 0x000F_003F;
                RegWriteEffect::None
            }
            reg::TA_ALLOC_CTRL => {
                self.ta_alloc_ctrl = val;
                RegWriteEffect::None
            }
            reg::TA_LIST_INIT => {
                if (val & 0x8000_0000) != 0 {
                    self.ta_itp_current = self.ta_isp_base;
                    self.ta_next_opb = self.ta_next_opb_init;
                    RegWriteEffect::TaListInit
                } else {
                    RegWriteEffect::None
                }
            }
            reg::TA_YUV_TEX_BASE => {
                self.ta_yuv_tex_base = val & 0x00FF_FFF8;
                self.ta_yuv_tex_cnt = 0;
                RegWriteEffect::None
            }
            reg::TA_YUV_TEX_CTRL => {
                self.ta_yuv_tex_ctrl = val;
                RegWriteEffect::None
            }
            reg::TA_LIST_CONT => {
                if (val & 0x8000_0000) != 0 {
                    RegWriteEffect::TaListContinue
                } else {
                    RegWriteEffect::None
                }
            }
            reg::TA_NEXT_OPB_INIT => {
                self.ta_next_opb_init = val & 0x00FF_FFE0;
                RegWriteEffect::None
            }
            _ => RegWriteEffect::None,
        }
    }

    // ---- Decoded Register Helpers ----

    #[inline]
    pub const fn fb_read_enabled(&self) -> bool {
        (self.fb_r_ctrl & 1) != 0
    }

    #[inline]
    pub const fn fb_read_format(&self) -> FbReadFormat {
        FbReadFormat::from_bits(self.fb_r_ctrl >> 2)
    }

    #[inline]
    pub const fn fb_write_format(&self) -> FbWriteFormat {
        FbWriteFormat::from_bits(self.fb_w_ctrl)
    }

    #[inline]
    pub const fn fb_write_kval(&self) -> u8 {
        ((self.fb_w_ctrl >> 8) & 0xFF) as u8
    }

    #[inline]
    pub const fn palette_format(&self) -> PaletteFormat {
        PaletteFormat::from_bits(self.pal_ram_ctrl)
    }

    /// Computes raw unscaled display `(width, height)` directly from `FB_R_SIZE` and `FB_R_CTRL`
    /// (before `fb_line_double`, `scaler_ctl` horizontal 2× scaling, or interlace field doubling).
    pub fn raw_display_dimensions(&self) -> (u16, u16) {
        let fmt = self.fb_read_format();
        let x_dwords = (self.fb_r_size & 0x3FF) + 1;
        let y_lines = ((self.fb_r_size >> 10) & 0x3FF) + 1;
        let width = match fmt {
            FbReadFormat::Rgb0555 | FbReadFormat::Rgb565 => x_dwords * 2,
            FbReadFormat::Rgb888 => (x_dwords * 4) / 3,
            FbReadFormat::Rgb0888 => x_dwords,
        };
        (width.clamp(16, 1024) as u16, y_lines.clamp(16, 1024) as u16)
    }

    /// Computes active display `(width, height)` from `FB_R_SIZE`, `FB_R_CTRL`, and `SCALER_CTL`.
    pub fn display_dimensions(&self) -> (u16, u16) {
        let fmt = self.fb_read_format();
        let x_dwords = (self.fb_r_size & 0x3FF) + 1;
        let y_lines = ((self.fb_r_size >> 10) & 0x3FF) + 1;
        let mut width = match fmt {
            FbReadFormat::Rgb0555 | FbReadFormat::Rgb565 => x_dwords * 2,
            FbReadFormat::Rgb888 => (x_dwords * 4) / 3,
            FbReadFormat::Rgb0888 => x_dwords,
        };
        let mut height = y_lines;
        if (self.fb_r_ctrl & 2) != 0 {
            // fb_line_double
            height = height.saturating_mul(2);
        }
        if (self.scaler_ctl & (1 << 16)) != 0 {
            // Horizontal 2x scale (e.g., 320 -> 640)
            width = width.saturating_mul(2);
        }
        if (self.spg_control & (1 << 4)) != 0 && (self.scaler_ctl & (1 << 17)) == 0 {
            // Interlaced fields
            height = height.saturating_mul(2);
        }
        (width.clamp(16, 1024) as u16, height.clamp(16, 1024) as u16)
    }

    /// Computes active render target `(width, height)` from `FB_X_CLIP`/`FB_Y_CLIP` or `FB_R_SIZE`.
    pub fn render_dimensions(&self) -> (u16, u16) {
        let max_x = ((self.fb_x_clip >> 16) & 0x7FF) + 1;
        let max_y = ((self.fb_y_clip >> 16) & 0x3FF) + 1;
        if max_x >= 16 && max_y >= 16 {
            (max_x.clamp(16, 1024) as u16, max_y.clamp(16, 1024) as u16)
        } else {
            self.display_dimensions()
        }
    }

    /// Returns `(min_x, max_x_exclusive, min_y, max_y_exclusive)` from `FB_X_CLIP`/`FB_Y_CLIP`.
    #[inline]
    pub fn fb_clip_rect(&self) -> (u16, u16, u16, u16) {
        let min_x = (self.fb_x_clip & 0x7FF) as u16;
        let max_x = (((self.fb_x_clip >> 16) & 0x7FF) + 1) as u16;
        let min_y = (self.fb_y_clip & 0x3FF) as u16;
        let max_y = (((self.fb_y_clip >> 16) & 0x3FF) + 1) as u16;
        (min_x, max_x.max(min_x + 1), min_y, max_y.max(min_y + 1))
    }

    /// Framebuffer write line stride in bytes (`FB_W_LINESTRIDE * 8`, fallback to `width * bpp`).
    #[inline]
    pub fn fb_write_stride_bytes(&self, width: u16) -> usize {
        if self.fb_w_linestride != 0 {
            (self.fb_w_linestride as usize) * 8
        } else {
            (width as usize) * self.fb_write_format().bytes_per_pixel()
        }
    }

    /// Decodes `FOG_COL_RAM` (`0x00RRGGBB`) to `[r, g, b, 1.0]`.
    #[inline]
    pub fn fog_color_ram_f32(&self) -> [f32; 4] {
        [
            ((self.fog_col_ram >> 16) & 0xFF) as f32 / 255.0,
            ((self.fog_col_ram >> 8) & 0xFF) as f32 / 255.0,
            (self.fog_col_ram & 0xFF) as f32 / 255.0,
            1.0,
        ]
    }

    /// Decodes `FOG_COL_VERT` (`0x00RRGGBB`) to `[r, g, b, 1.0]`.
    #[inline]
    pub fn fog_color_vert_f32(&self) -> [f32; 4] {
        [
            ((self.fog_col_vert >> 16) & 0xFF) as f32 / 255.0,
            ((self.fog_col_vert >> 8) & 0xFF) as f32 / 255.0,
            (self.fog_col_vert & 0xFF) as f32 / 255.0,
            1.0,
        ]
    }

    /// Decodes PowerVR2 `FOG_DENSITY` (`mantissa = bits 15..8 / 128.0`, `exp = bits 7..0 as i8`).
    #[inline]
    pub fn fog_density_f32(&self) -> f32 {
        let mantissa = ((self.fog_density >> 8) & 0xFF) as f32 / 128.0;
        let exp = (self.fog_density & 0xFF) as i8 as i32;
        mantissa * pow2_i32(exp)
    }

    /// Decodes normalized `[min, max]` fog clamp alpha range from `FOG_CLAMP_MIN`/`FOG_CLAMP_MAX`.
    #[inline]
    pub fn fog_clamp_range_f32(&self) -> (f32, f32) {
        let min_a = ((self.fog_clamp_min >> 24) & 0xFF) as f32 / 255.0;
        let max_a = ((self.fog_clamp_max >> 24) & 0xFF) as f32 / 255.0;
        (min_a, max_a)
    }

    /// Evaluates the 128-entry hardware `FOG_TABLE` at inverse-W depth `inv_w`.
    ///
    /// Maps `val = clamp(inv_w * fog_density, 1.0, 255.9999)` logarithmically across
    /// the 128 hardware bins (`exponent 0..7` × `4-bit mantissa 0..15`), linearly interpolating
    /// between each entry's high byte `a` (`bits 15..8`) and low byte `b` (`bits 7..0`).
    pub fn sample_fog_table(&self, inv_w: f32) -> f32 {
        let density = self.fog_density_f32();
        let val = (inv_w * density).clamp(1.0, 255.999_94);
        let bits = val.to_bits();
        let exp = (((bits >> 23) & 0xFF) as i32 - 127).clamp(0, 7) as usize;
        let mant = ((bits >> 19) & 0xF) as usize;
        let frac = ((bits >> 11) & 0xFF) as f32 / 256.0;
        let idx = ((exp << 4) | mant).min(FOG_TABLE_ENTRIES - 1);
        let raw = self.fog_table[idx];
        let a = ((raw >> 8) & 0xFF) as f32 / 255.0;
        let b = (raw & 0xFF) as f32 / 255.0;
        let f = a + (b - a) * frac;
        let (cmin, cmax) = self.fog_clamp_range_f32();
        if cmax >= cmin {
            f.clamp(cmin, cmax)
        } else {
            f.clamp(0.0, 1.0)
        }
    }

    /// Exports the 128-entry `FOG_TABLE` as `[f32; 128]` (high byte `/ 255.0`) for `WGP1` Slot 1.
    pub fn fog_table_f32(&self) -> [f32; FOG_TABLE_ENTRIES] {
        let mut out = [0.0f32; FOG_TABLE_ENTRIES];
        for (dst, &raw) in out.iter_mut().zip(self.fog_table.iter()) {
            *dst = ((raw >> 8) & 0xFF) as f32 / 255.0;
        }
        out
    }

    /// Convenience helper populating `FOG_TABLE` (`0x0200..=0x03FC`) from 128 normalized `[0..1]` floats.
    pub fn set_fog_table_f32(&mut self, values: &[f32; FOG_TABLE_ENTRIES]) {
        for i in 0..FOG_TABLE_ENTRIES {
            let a = (values[i].clamp(0.0, 1.0) * 255.0 + 0.5) as u32;
            let next = if i + 1 < FOG_TABLE_ENTRIES {
                values[i + 1]
            } else {
                values[i]
            };
            let b = (next.clamp(0.0, 1.0) * 255.0 + 0.5) as u32;
            self.fog_table[i] = ((a & 0xFF) << 8) | (b & 0xFF);
        }
    }

    /// Returns normalized punch-through alpha reference in `[0.0, 1.0]`.
    #[inline]
    pub fn pt_alpha_ref_f32(&self) -> f32 {
        (self.pt_alpha_ref & 0xFF) as f32 / 255.0
    }

    /// Returns true if cheap / simple shadow scaling (`FPU_SHAD_SCALE` bit 8) is enabled.
    #[inline]
    pub const fn simple_shadow_enabled(&self) -> bool {
        (self.fpu_shad_scale & 0x100) != 0
    }

    /// Returns the shadow scale factor (`(FPU_SHAD_SCALE & 0xFF) / 256.0`) in `[0.0, ~1.0]`.
    #[inline]
    pub fn shadow_scale_f32(&self) -> f32 {
        (self.fpu_shad_scale & 0xFF) as f32 / 256.0
    }

    /// Decodes background clear color from `VO_BORDER_COL` (`0x00RRGGBB`).
    #[inline]
    pub fn border_rgba8888(&self) -> [u8; 4] {
        [
            ((self.vo_border_col >> 16) & 0xFF) as u8,
            ((self.vo_border_col >> 8) & 0xFF) as u8,
            (self.vo_border_col & 0xFF) as u8,
            0xFF,
        ]
    }

    /// Returns the background clear depth (`1/w`) decoded from `ISP_BACKGND_D` (unbounded `>= 0.0`).
    #[inline]
    pub fn backgnd_depth(&self) -> f32 {
        let d = f32::from_bits(self.isp_backgnd_d);
        if d.is_finite() && d > 0.0 {
            d
        } else {
            0.0
        }
    }

    /// Returns texture stride in pixels from `TEXT_CONTROL` (`(bits 4..0) * 32`).
    #[inline]
    pub const fn texture_stride_pixels(&self) -> u16 {
        ((self.text_control & 0x1F) * 32) as u16
    }

    /// Decodes a `PALETTE_RAM` entry (`0..1024`) according to `PAL_RAM_CTRL` into RGBA8888.
    #[inline]
    pub fn decode_palette_entry(&self, index: usize) -> [u8; 4] {
        let raw = self.palette_ram[index & (PALETTE_RAM_ENTRIES - 1)];
        match self.palette_format() {
            PaletteFormat::Argb1555 => decode_argb1555(raw as u16),
            PaletteFormat::Rgb565 => decode_rgb565(raw as u16),
            PaletteFormat::Argb4444 => decode_argb4444(raw as u16),
            PaletteFormat::Argb8888 => [
                ((raw >> 16) & 0xFF) as u8,
                ((raw >> 8) & 0xFF) as u8,
                (raw & 0xFF) as u8,
                ((raw >> 24) & 0xFF) as u8,
            ],
        }
    }

    /// Assembles read-only `SPG_STATUS` (`0x010C`).
    #[inline]
    pub const fn spg_status(&self) -> u32 {
        (self.spg_scanline as u32 & 0x3FF)
            | ((self.spg_field as u32 & 1) << 10)
            | (if self.spg_in_vblank { 1 << 11 } else { 0 })
            | (if self.spg_in_hblank { 1 << 12 } else { 0 })
            | (if self.spg_vsync { 1 << 13 } else { 0 })
    }

    /// Total vertical scanlines per frame from `SPG_LOAD` (`vcount + 1`).
    #[inline]
    pub const fn total_scanlines(&self) -> u16 {
        let vcount = ((self.spg_load >> 16) & 0x3FF) as u16;
        if vcount < 64 {
            525
        } else {
            vcount + 1
        }
    }

    /// Returns true if VGA progressive mode is active (neither NTSC nor PAL bit set).
    #[inline]
    pub const fn is_vga(&self) -> bool {
        (self.spg_control & 0xC0) == 0
    }

    /// Advances the Sync Pulse Generator (SPG) by one scanline and raises any HBlank/VBlank IRQs.
    pub fn step_scanline(&mut self, irqs: &mut Pvr2Interrupts) {
        let total = self.total_scanlines();
        let next = self.spg_scanline.wrapping_add(1);
        if next >= total {
            self.spg_scanline = 0;
            if (self.spg_control & (1 << 4)) != 0 {
                self.spg_field ^= 1;
            } else {
                self.spg_field = 0;
            }
        } else {
            self.spg_scanline = next;
        }

        let vb_in_line = (self.spg_vblank_int & 0x3FF) as u16;
        let vb_out_line = ((self.spg_vblank_int >> 16) & 0x3FF) as u16;
        let vb_start = (self.spg_vblank & 0x3FF) as u16;
        let vb_end = ((self.spg_vblank >> 16) & 0x3FF) as u16;

        self.spg_in_vblank = if vb_start <= vb_end {
            self.spg_scanline >= vb_start && self.spg_scanline < vb_end
        } else {
            self.spg_scanline >= vb_start || self.spg_scanline < vb_end
        };
        self.spg_vsync = self.spg_scanline < 4;

        if self.spg_scanline == vb_in_line {
            irqs.vblank_in = true;
        }
        if self.spg_scanline == vb_out_line {
            irqs.vblank_out = true;
        }

        let hb_mode = (self.spg_hblank_int >> 12) & 3;
        let hb_line = (self.spg_hblank_int & 0x3FF) as u16;
        match hb_mode {
            0 => {
                if self.spg_scanline == hb_line {
                    irqs.hblank_in = true;
                }
            }
            1 => {
                if hb_line > 0 && self.spg_scanline.is_multiple_of(hb_line) {
                    irqs.hblank_in = true;
                }
            }
            2 => {
                irqs.hblank_in = true;
            }
            _ => {}
        }
    }
}

/// Decodes a 16-bit `ARGB1555` texel into RGBA8888.
#[inline]
pub const fn decode_argb1555(v: u16) -> [u8; 4] {
    let a = if (v & 0x8000) != 0 { 0xFF } else { 0x00 };
    let r5 = ((v >> 10) & 0x1F) as u8;
    let g5 = ((v >> 5) & 0x1F) as u8;
    let b5 = (v & 0x1F) as u8;
    [
        (r5 << 3) | (r5 >> 2),
        (g5 << 3) | (g5 >> 2),
        (b5 << 3) | (b5 >> 2),
        a,
    ]
}

/// Decodes a 16-bit `RGB565` texel into RGBA8888 (`alpha = 0xFF`).
#[inline]
pub const fn decode_rgb565(v: u16) -> [u8; 4] {
    let r5 = ((v >> 11) & 0x1F) as u8;
    let g6 = ((v >> 5) & 0x3F) as u8;
    let b5 = (v & 0x1F) as u8;
    [
        (r5 << 3) | (r5 >> 2),
        (g6 << 2) | (g6 >> 4),
        (b5 << 3) | (b5 >> 2),
        0xFF,
    ]
}

/// Decodes a 16-bit `ARGB4444` texel into RGBA8888.
#[inline]
pub const fn decode_argb4444(v: u16) -> [u8; 4] {
    let a4 = ((v >> 12) & 0x0F) as u8;
    let r4 = ((v >> 8) & 0x0F) as u8;
    let g4 = ((v >> 4) & 0x0F) as u8;
    let b4 = (v & 0x0F) as u8;
    [
        (r4 << 4) | r4,
        (g4 << 4) | g4,
        (b4 << 4) | b4,
        (a4 << 4) | a4,
    ]
}

/// Encodes RGBA8888 to 16-bit `RGB565`.
#[inline]
pub const fn encode_rgb565(rgba: [u8; 4]) -> u16 {
    (((rgba[0] as u16) & 0xF8) << 8)
        | (((rgba[1] as u16) & 0xFC) << 3)
        | ((rgba[2] as u16) >> 3)
}

/// Encodes RGBA8888 to 16-bit `ARGB1555`.
#[inline]
pub const fn encode_argb1555(rgba: [u8; 4]) -> u16 {
    (if rgba[3] >= 0x80 { 0x8000 } else { 0 })
        | (((rgba[0] as u16) & 0xF8) << 7)
        | (((rgba[1] as u16) & 0xF8) << 2)
        | ((rgba[2] as u16) >> 3)
}

/// Encodes RGBA8888 to 16-bit `ARGB4444`.
#[inline]
pub const fn encode_argb4444(rgba: [u8; 4]) -> u16 {
    (((rgba[3] as u16) & 0xF0) << 8)
        | (((rgba[0] as u16) & 0xF0) << 4)
        | ((rgba[1] as u16) & 0xF0)
        | ((rgba[2] as u16) >> 4)
}
