// SPDX-License-Identifier: MIT
//! Sega Saturn VDP1 (`512 KiB` VRAM, `2 × 256 KiB` Double-Buffered Framebuffers, Registers
//! `TVMR`..`MODR`, Command Table Decoder, and Per-Draw `WGP1` Primitive Snapshot).

use alloc::vec;
use alloc::vec::Vec;

#[cfg(feature = "serde")]
use serde::{Deserialize, Serialize};

use crate::util::sign_extend_11;

/// VDP1 VRAM size (`512 KiB = 0x8_0000` bytes, big-endian).
pub const VDP1_VRAM_BYTES: usize = 512 * 1024;
/// VDP1 VRAM byte address mask.
pub const VDP1_VRAM_MASK: u32 = (VDP1_VRAM_BYTES as u32) - 1;
/// Size of each VDP1 framebuffer bank (`256 KiB = 0x4_0000` bytes).
pub const VDP1_FB_BYTES: usize = 256 * 1024;
/// VDP1 framebuffer byte address mask.
pub const VDP1_FB_MASK: u32 = (VDP1_FB_BYTES as u32) - 1;
/// Safety cap on VDP1 command table iterations per frame to prevent infinite guest jump loops.
pub const VDP1_MAX_COMMANDS: usize = 4096;

/// VDP1 MMIO register byte offsets (`0x05D0_0000..=0x05D0_0017`).
pub mod vdp1_reg {
    pub const TVMR: u32 = 0x00;
    pub const FBCR: u32 = 0x02;
    pub const PTMR: u32 = 0x04;
    pub const EWDR: u32 = 0x06;
    pub const EWLR: u32 = 0x08;
    pub const EWRR: u32 = 0x0A;
    pub const ENDR: u32 = 0x0C;
    pub const EDSR: u32 = 0x10;
    pub const LOPR: u32 = 0x12;
    pub const COPR: u32 = 0x14;
    pub const MODR: u32 = 0x16;
}

/// Hardware side-effect returned from a VDP1 register write.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum Vdp1WriteEffect {
    None,
    /// `PTMR = 1`: execute command table immediately into the current draw framebuffer.
    StartDraw,
    /// `ENDR`: abort active command drawing.
    ForceStop,
    /// `FBCR` manual framebuffer change triggered.
    ManualChangePending,
}

/// VDP1 register bank (`TVMR`, `FBCR`, `PTMR`, `EWDR`, `EWLR`, `EWRR`, `ENDR`, `EDSR`, `LOPR`, `COPR`, `MODR`).
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct Vdp1Regs {
    pub tvmr: u16,
    pub fbcr: u16,
    pub ptmr: u16,
    pub ewdr: u16,
    pub ewlr: u16,
    pub ewrr: u16,
    pub edsr: u16,
    pub lopr: u16,
    pub copr: u16,
    /// Pending manual framebuffer change latched when `FCM=1` & `FCT=1`.
    pub manual_swap_pending: bool,
    /// Pending manual framebuffer erase latched when `FCM=1` & `FCT=0`.
    pub manual_erase_pending: bool,
}

impl Default for Vdp1Regs {
    fn default() -> Self {
        Self::new()
    }
}

impl Vdp1Regs {
    pub fn new() -> Self {
        Self {
            tvmr: 0,
            fbcr: 0,
            ptmr: 0,
            ewdr: 0,
            ewlr: 0,
            ewrr: 0,
            edsr: 0,
            lopr: 0,
            copr: 0,
            manual_swap_pending: false,
            manual_erase_pending: false,
        }
    }

    /// True if VDP1 framebuffer operates in 8bpp mode (`TVM = 1` hi-res or `TVM = 3` rotation-8).
    #[inline]
    pub const fn is_8bpp(&self) -> bool {
        let tvm = self.tvmr & 7;
        tvm == 1 || tvm == 3
    }

    /// True if VDP1 is in rotation-8 (`512×512` 8bpp) framebuffer layout (`TVM = 3`).
    #[inline]
    pub const fn is_rotation_8bpp(&self) -> bool {
        (self.tvmr & 7) == 3
    }

    /// True if V-Blank Erase (`TVMR.VBE`, bit 3) is enabled.
    #[inline]
    pub const fn vblank_erase_enabled(&self) -> bool {
        (self.tvmr & 0x0008) != 0
    }

    /// True if Framebuffer Change Mode (`FBCR.FCM`, bit 1) is manual.
    #[inline]
    pub const fn manual_change_mode(&self) -> bool {
        (self.fbcr & 0x0002) != 0
    }

    /// True if Double Interlace Enable (`FBCR.DIE`, bit 3) is set.
    #[inline]
    pub const fn double_interlace(&self) -> bool {
        (self.fbcr & 0x0008) != 0
    }

    /// Double Interlace Draw Line (`FBCR.DIL`, bit 2): 0 = even, 1 = odd.
    #[inline]
    pub const fn interlace_odd_line(&self) -> bool {
        (self.fbcr & 0x0004) != 0
    }

    /// Plot trigger mode (`PTMR` bits `1..0`: `0=idle, 1=immediate, 2=auto on swap`).
    #[inline]
    pub const fn plot_mode(&self) -> u16 {
        self.ptmr & 3
    }

    /// Horizontal pixel stride of the VDP1 framebuffer (`512` in 16bpp / rot-8, `1024` in hi-res 8bpp).
    #[inline]
    pub const fn fb_stride_pixels(&self) -> usize {
        match self.tvmr & 7 {
            1 => 1024,
            3 => 512,
            _ => 512,
        }
    }

    /// Maximum scanlines stored in a single `256 KiB` VDP1 framebuffer bank.
    #[inline]
    pub const fn fb_max_height(&self) -> usize {
        match self.tvmr & 7 {
            3 => 512,
            _ => 256,
        }
    }

    /// Composes the hardware read-only `MODR` register (`0x16`).
    #[inline]
    pub const fn modr(&self) -> u16 {
        let ver: u16 = 0x1000; // Retail Sega Saturn VDP1 version 1
        let ptm1 = if (self.ptmr & 2) != 0 { 1 << 8 } else { 0 };
        let eos = if (self.fbcr & 0x10) != 0 { 1 << 7 } else { 0 };
        let die = if (self.fbcr & 0x08) != 0 { 1 << 6 } else { 0 };
        let dil = if (self.fbcr & 0x04) != 0 { 1 << 5 } else { 0 };
        let fcm = if (self.fbcr & 0x02) != 0 { 1 << 4 } else { 0 };
        let vbe = self.tvmr & 0x0008;
        let tvm = self.tvmr & 0x0007;
        ver | ptm1 | eos | die | dil | fcm | vbe | tvm
    }

    /// Reads a 16-bit VDP1 MMIO register (`offset` masked to `0x1E`).
    pub fn read_u16(&self, addr: u32) -> u16 {
        match addr & 0x1E {
            vdp1_reg::EDSR => self.edsr,
            vdp1_reg::LOPR => self.lopr,
            vdp1_reg::COPR => self.copr,
            vdp1_reg::MODR => self.modr(),
            // Write-only registers return 0 on hardware; expose readable mirror only for status regs.
            _ => 0,
        }
    }

    /// Writes a 16-bit VDP1 MMIO register and returns any hardware side-effect.
    pub fn write_u16(&mut self, addr: u32, val: u16) -> Vdp1WriteEffect {
        match addr & 0x1E {
            vdp1_reg::TVMR => {
                self.tvmr = val & 0x000F;
                Vdp1WriteEffect::None
            }
            vdp1_reg::FBCR => {
                self.fbcr = val & 0x001F;
                if (val & 0x0002) != 0 {
                    if (val & 0x0001) != 0 {
                        self.manual_swap_pending = true;
                        return Vdp1WriteEffect::ManualChangePending;
                    } else {
                        self.manual_erase_pending = true;
                    }
                }
                Vdp1WriteEffect::None
            }
            vdp1_reg::PTMR => {
                self.ptmr = val & 0x0003;
                if self.ptmr == 1 {
                    Vdp1WriteEffect::StartDraw
                } else {
                    Vdp1WriteEffect::None
                }
            }
            vdp1_reg::EWDR => {
                self.ewdr = val;
                Vdp1WriteEffect::None
            }
            vdp1_reg::EWLR => {
                self.ewlr = val & 0x7FFF;
                Vdp1WriteEffect::None
            }
            vdp1_reg::EWRR => {
                self.ewrr = val;
                Vdp1WriteEffect::None
            }
            vdp1_reg::ENDR => {
                self.edsr &= !0x0002;
                Vdp1WriteEffect::ForceStop
            }
            _ => Vdp1WriteEffect::None,
        }
    }
}

/// Decoded 32-byte (`16 × u16`) VDP1 command table entry.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct Vdp1Command {
    pub cmdctrl: u16,
    pub cmdlink: u16,
    pub cmdpmod: u16,
    pub cmdcolr: u16,
    pub cmdsrca: u16,
    pub cmdsize: u16,
    pub cmdxa: i32,
    pub cmdya: i32,
    pub cmdxb: i32,
    pub cmdyb: i32,
    pub cmdxc: i32,
    pub cmdyc: i32,
    pub cmdxd: i32,
    pub cmdyd: i32,
    /// Raw unsigned coordinate words for System/User clipping commands (`0..1023`, `0..511`).
    pub raw_xa: u16,
    pub raw_ya: u16,
    pub raw_xc: u16,
    pub raw_yc: u16,
    pub cmdgrda: u16,
}

impl Vdp1Command {
    /// Decodes a 32-byte big-endian command table entry from VDP1 VRAM at `addr`.
    pub fn read_from_vram(vram: &[u8], addr: u32) -> Self {
        let base = (addr & VDP1_VRAM_MASK & !0x1F) as usize;
        let rw = |off: usize| -> u16 {
            let p = (base + off) & (VDP1_VRAM_BYTES - 1);
            let p1 = (p + 1) & (VDP1_VRAM_BYTES - 1);
            u16::from_be_bytes([vram[p], vram[p1]])
        };
        let raw_xa = rw(0x0C);
        let raw_ya = rw(0x0E);
        let raw_xb = rw(0x10);
        let raw_yb = rw(0x12);
        let raw_xc = rw(0x14);
        let raw_yc = rw(0x16);
        let raw_xd = rw(0x18);
        let raw_yd = rw(0x1A);
        Self {
            cmdctrl: rw(0x00),
            cmdlink: rw(0x02),
            cmdpmod: rw(0x04),
            cmdcolr: rw(0x06),
            cmdsrca: rw(0x08),
            cmdsize: rw(0x0A),
            cmdxa: sign_extend_11(raw_xa),
            cmdya: sign_extend_11(raw_ya),
            cmdxb: sign_extend_11(raw_xb),
            cmdyb: sign_extend_11(raw_yb),
            cmdxc: sign_extend_11(raw_xc),
            cmdyc: sign_extend_11(raw_yc),
            cmdxd: sign_extend_11(raw_xd),
            cmdyd: sign_extend_11(raw_yd),
            raw_xa,
            raw_ya,
            raw_xc,
            raw_yc,
            cmdgrda: rw(0x1C),
        }
    }

    /// True if `CMDCTRL.END` (bit 15) terminates command table processing.
    #[inline]
    pub const fn is_end(&self) -> bool {
        (self.cmdctrl & 0x8000) != 0
    }

    /// Jump select (`CMDCTRL` bits `14..=12`: `0=Next, 1=Assign, 2=Call, 3=Return, 4..7=Skip+*`).
    #[inline]
    pub const fn jump_mode(&self) -> u8 {
        ((self.cmdctrl >> 12) & 0x7) as u8
    }

    /// True if command drawing is skipped (`JP >= 4`).
    #[inline]
    pub const fn is_skip(&self) -> bool {
        (self.cmdctrl & 0x4000) != 0
    }

    /// Zoom point (`CMDCTRL` bits `11..=8`) for scaled sprites.
    #[inline]
    pub const fn zoom_point(&self) -> u8 {
        ((self.cmdctrl >> 8) & 0xF) as u8
    }

    /// Horizontal character flip (`CMDCTRL` bit 4).
    #[inline]
    pub const fn flip_x(&self) -> bool {
        (self.cmdctrl & 0x0010) != 0
    }

    /// Vertical character flip (`CMDCTRL` bit 5).
    #[inline]
    pub const fn flip_y(&self) -> bool {
        (self.cmdctrl & 0x0020) != 0
    }

    /// Command code (`CMDCTRL` bits `3..=0`).
    #[inline]
    pub const fn comm(&self) -> u8 {
        (self.cmdctrl & 0x000F) as u8
    }

    /// Target link byte address in VDP1 VRAM (`(cmdlink << 3) & 0x7_FFE0`).
    #[inline]
    pub const fn link_addr(&self) -> u32 {
        ((self.cmdlink as u32) << 3) & 0x0007_FFE0
    }

    /// Character texture byte address in VDP1 VRAM (`(cmdsrca << 3) & 0x7_FFF8`).
    #[inline]
    pub const fn char_addr(&self) -> u32 {
        ((self.cmdsrca as u32) << 3) & 0x0007_FFF8
    }

    /// Character width in texels (`((cmdsize >> 8) & 0x3F) * 8`).
    #[inline]
    pub const fn char_width(&self) -> u16 {
        ((self.cmdsize >> 8) & 0x3F) * 8
    }

    /// Character height in texels (`cmdsize & 0xFF`).
    #[inline]
    pub const fn char_height(&self) -> u16 {
        self.cmdsize & 0xFF
    }

    /// Gouraud shading table byte address in VDP1 VRAM (`(cmdgrda << 3) & 0x7_FFF8`).
    #[inline]
    pub const fn gouraud_addr(&self) -> u32 {
        ((self.cmdgrda as u32) << 3) & 0x0007_FFF8
    }

    /// `CMDPMOD.MON` (bit 15): force destination MSB = 1 (VDP2 MSB shadow).
    #[inline]
    pub const fn msb_on(&self) -> bool {
        (self.cmdpmod & 0x8000) != 0
    }

    /// `CMDPMOD.CLIP` (bit 10): user clipping enabled.
    #[inline]
    pub const fn user_clip_enable(&self) -> bool {
        (self.cmdpmod & 0x0400) != 0
    }

    /// `CMDPMOD.CMOD` (bit 9): false = clip inside, true = clip outside.
    #[inline]
    pub const fn user_clip_outside(&self) -> bool {
        (self.cmdpmod & 0x0200) != 0
    }

    /// `CMDPMOD.MESH` (bit 8): checkerboard mesh (or smooth alpha toggle).
    #[inline]
    pub const fn mesh_enable(&self) -> bool {
        (self.cmdpmod & 0x0100) != 0
    }

    /// `CMDPMOD.ECD` (bit 7): End Code Disable.
    #[inline]
    pub const fn end_code_disable(&self) -> bool {
        (self.cmdpmod & 0x0080) != 0
    }

    /// `CMDPMOD.SPD` (bit 6): Transparent Pixel Disable.
    #[inline]
    pub const fn transparent_pixel_disable(&self) -> bool {
        (self.cmdpmod & 0x0040) != 0
    }

    /// `CMDPMOD.CM` (bits `5..=3`): Color mode (`0..=5`).
    #[inline]
    pub const fn color_mode(&self) -> u8 {
        ((self.cmdpmod >> 3) & 0x7) as u8
    }

    /// `CMDPMOD.CC` (bits `2..=0`): Color calculation mode (`0..=7`).
    #[inline]
    pub const fn color_calc_mode(&self) -> u8 {
        (self.cmdpmod & 0x7) as u8
    }

    /// True if Gouraud shading is enabled (`(CC & 4) != 0`).
    #[inline]
    pub const fn gouraud_enable(&self) -> bool {
        (self.cmdpmod & 0x4) != 0
    }
}

/// Kind of captured VDP1 GPU primitive for `WGP1` Pass 0 emission.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub enum Vdp1PrimKind {
    /// Normal, scaled, or distorted textured sprite quad (`tex_mode = 1.0`).
    TexturedQuad,
    /// Non-textured filled quad polygon (`tex_mode = 0.0`).
    UntexturedQuad,
    /// 4-segment closed polyline `A->B->C->D->A` (`tex_mode = 0.0`).
    Polyline,
    /// Single segment `A->B` (`tex_mode = 0.0`).
    Line,
}

/// Clipping mode active when a VDP1 primitive was drawn.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub enum Vdp1ClipMode {
    /// Only system clipping (`[0..=sys_x2, 0..=sys_y2]`).
    SystemOnly,
    /// Draw inside user clip rect (intersected with system clip).
    UserInside,
    /// Draw outside user clip rect (still bounded by system clip).
    UserOutside,
}

/// Snapshotted decoded VDP1 sprite texture captured at draw time so subsequent guest VRAM
/// overwrites never corrupt `WGP1` texture uploads.
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct Vdp1CapturedTexture {
    pub width: u16,
    pub height: u16,
    /// Raw VDP1 16-bit pixel values per texel (`0x0000` = transparent / skipped by end code;
    /// `bit 15 = 1` = direct RGB555; `bit 15 = 0` = VDP2 CRAM palette/priority code).
    pub raw_pixels: Vec<u16>,
    /// True if opaque pixel `0x0000` (`SPD=1`) should be treated as solid index 0 rather than transparent.
    pub transparent_pixel_disable: bool,
    /// Fast 64-bit hash of `(width, height, raw_pixels, spd)`.
    pub raw_hash: u64,
}

/// One captured VDP1 primitive recorded during command-table execution.
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct Vdp1CapturedPrimitive {
    pub kind: Vdp1PrimKind,
    /// 4 corners `[A, B, C, D]` in inclusive VDP1 screen pixel coordinates (after local coordinate offset).
    pub verts: [[f32; 2]; 4],
    /// Normalized UVs `[A, B, C, D]` (with H/V flip already applied).
    pub uvs: [[f32; 2]; 4],
    /// Perspective homography weights `q_persp > 0` per corner (`[1.0; 4]` for standard quads/lines).
    pub q_persp: [f32; 4],
    pub cmdpmod: u16,
    pub cmdcolr: u16,
    /// Index into `Vdp1CapturedFrame::textures` for textured sprites.
    pub texture_idx: Option<usize>,
    /// Snapshotted 4-corner 16-bit Gouraud table entries `[A, B, C, D]` when Gouraud active.
    pub gouraud: Option<[u16; 4]>,
    /// Active System Clipping `[0, 0, sys_x2, sys_y2]` (inclusive Saturn pixels).
    pub sys_clip: [i32; 4],
    /// Active User Clipping `[ux0, uy0, ux1, uy1]` (inclusive Saturn pixels).
    pub user_clip: [i32; 4],
    pub clip_mode: Vdp1ClipMode,
}

/// Complete per-frame VDP1 snapshot captured at draw completion and promoted on buffer swap.
#[derive(Clone, Debug, Default, PartialEq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct Vdp1CapturedFrame {
    pub primitives: Vec<Vdp1CapturedPrimitive>,
    pub textures: Vec<Vdp1CapturedTexture>,
    pub ewdr: u16,
    pub tvmr: u16,
    pub draw_count: u64,
}

impl Vdp1CapturedFrame {
    pub fn clear(&mut self) {
        self.primitives.clear();
        self.textures.clear();
    }
}

/// Complete Sega Saturn VDP1 state (`512 KiB` VRAM, `2 × 256 KiB` double-buffered framebuffers,
/// registers, clipping/local-coord state, and double-buffered `WGP1` primitive snapshots).
#[derive(Clone, Debug)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct Vdp1 {
    /// `512 KiB` VDP1 VRAM (big-endian: command tables, character patterns, CLUTs, Gouraud tables).
    pub vram: Vec<u8>,
    /// `2 × 256 KiB` double-buffered VDP1 framebuffers (big-endian).
    pub fb: [Vec<u8>; 2],
    /// Index (`0` or `1`) of the current **draw** (back) framebuffer; display is `draw_fb_idx ^ 1`.
    pub draw_fb_idx: usize,
    pub regs: Vdp1Regs,
    /// Active System Clipping `[x2, y2]` (inclusive, origin `(0, 0)`).
    pub sys_clip: [i32; 2],
    /// Active User Clipping `[x0, y0, x1, y1]` (inclusive).
    pub user_clip: [i32; 4],
    /// Active Local Coordinate offset `[lx, ly]`.
    pub local_coord: [i32; 2],
    /// Latched VDP1 Draw-End interrupt flag (cleared by `take_draw_end_irq`).
    pub draw_end_irq: bool,
    /// Total completed VDP1 command-table executions.
    pub frames_drawn: u64,
    /// Set when guest CPU reads the VDP1 framebuffer (requests async RTT readback in `WGP1`).
    pub cpu_fb_read_requested: bool,

    /// Snapshotted `WGP1` primitives for the active draw framebuffer (preserved across SaveState).
    pub captured_draw: Vdp1CapturedFrame,
    /// Snapshotted `WGP1` primitives for the active display framebuffer (promoted on buffer swap).
    pub captured_display: Vdp1CapturedFrame,
    /// True once at least one framebuffer swap has promoted a captured draw frame to display.
    pub has_swapped_capture: bool,
    /// Reusable visited-pixel bitset scratch buffer for SW quad rasterization (transient).
    #[cfg_attr(feature = "serde", serde(skip))]
    pub(crate) raster_visited: Vec<u8>,
}

impl Default for Vdp1 {
    fn default() -> Self {
        Self::new()
    }
}

impl Vdp1 {
    pub fn new() -> Self {
        Self {
            vram: vec![0u8; VDP1_VRAM_BYTES],
            fb: [vec![0u8; VDP1_FB_BYTES], vec![0u8; VDP1_FB_BYTES]],
            draw_fb_idx: 0,
            regs: Vdp1Regs::new(),
            sys_clip: [319, 223],
            user_clip: [0, 0, 319, 223],
            local_coord: [0, 0],
            draw_end_irq: false,
            frames_drawn: 0,
            cpu_fb_read_requested: false,
            captured_draw: Vdp1CapturedFrame::default(),
            captured_display: Vdp1CapturedFrame::default(),
            has_swapped_capture: false,
            raster_visited: Vec::new(),
        }
    }

    pub fn reset(&mut self) {
        self.vram.fill(0);
        self.fb[0].fill(0);
        self.fb[1].fill(0);
        self.draw_fb_idx = 0;
        self.regs = Vdp1Regs::new();
        self.sys_clip = [319, 223];
        self.user_clip = [0, 0, 319, 223];
        self.local_coord = [0, 0];
        self.draw_end_irq = false;
        self.frames_drawn = 0;
        self.cpu_fb_read_requested = false;
        self.captured_draw.clear();
        self.captured_display.clear();
        self.has_swapped_capture = false;
        self.raster_visited.clear();
    }

    /// Validates memory sizing invariants after SaveState load while preserving captured
    /// `WGP1` draw/display command snapshots so the first post-load frame matches bit-for-bit.
    pub fn post_load_restore(&mut self) {
        if self.vram.len() != VDP1_VRAM_BYTES {
            self.vram.resize(VDP1_VRAM_BYTES, 0);
        }
        for bank in &mut self.fb {
            if bank.len() != VDP1_FB_BYTES {
                bank.resize(VDP1_FB_BYTES, 0);
            }
        }
        self.draw_fb_idx &= 1;
    }

    /// Returns the index (`0` or `1`) of the current display (front) framebuffer scanned by VDP2.
    #[inline]
    pub const fn display_fb_idx(&self) -> usize {
        self.draw_fb_idx ^ 1
    }

    /// Returns an immutable slice to the current display (front) framebuffer scanned by VDP2.
    #[inline]
    pub fn display_fb(&self) -> &[u8] {
        &self.fb[self.display_fb_idx()]
    }

    /// Returns an immutable slice to the current draw (back) framebuffer.
    #[inline]
    pub fn draw_fb(&self) -> &[u8] {
        &self.fb[self.draw_fb_idx]
    }

    /// Returns the active captured `WGP1` frame (prefers `captured_display` once swapped,
    /// falling back to `captured_draw` when drawn without a swap yet).
    #[inline]
    pub fn active_captured_frame(&self) -> &Vdp1CapturedFrame {
        if self.has_swapped_capture {
            &self.captured_display
        } else {
            &self.captured_draw
        }
    }

    /// Consumes and clears the VDP1 Draw-End interrupt flag.
    #[inline]
    pub fn take_draw_end_irq(&mut self) -> bool {
        let v = self.draw_end_irq;
        self.draw_end_irq = false;
        v
    }

    // ---- Big-Endian VRAM Accessors (`0x05C0_0000..=0x05C7_FFFF`) ----

    #[inline]
    pub fn vram_read_u8(&self, addr: u32) -> u8 {
        self.vram[(addr & VDP1_VRAM_MASK) as usize]
    }

    #[inline]
    pub fn vram_read_u16(&self, addr: u32) -> u16 {
        let a = (addr & VDP1_VRAM_MASK & !1) as usize;
        u16::from_be_bytes([self.vram[a], self.vram[a + 1]])
    }

    #[inline]
    pub fn vram_read_u32(&self, addr: u32) -> u32 {
        let a = (addr & VDP1_VRAM_MASK & !3) as usize;
        u32::from_be_bytes([
            self.vram[a],
            self.vram[a + 1],
            self.vram[a + 2],
            self.vram[a + 3],
        ])
    }

    #[inline]
    pub fn vram_write_u8(&mut self, addr: u32, val: u8) {
        self.vram[(addr & VDP1_VRAM_MASK) as usize] = val;
    }

    #[inline]
    pub fn vram_write_u16(&mut self, addr: u32, val: u16) {
        let a = (addr & VDP1_VRAM_MASK & !1) as usize;
        let b = val.to_be_bytes();
        self.vram[a] = b[0];
        self.vram[a + 1] = b[1];
    }

    #[inline]
    pub fn vram_write_u32(&mut self, addr: u32, val: u32) {
        let a = (addr & VDP1_VRAM_MASK & !3) as usize;
        let b = val.to_be_bytes();
        self.vram[a..a + 4].copy_from_slice(&b);
    }

    /// Writes a slice of big-endian 16-bit words into VDP1 VRAM starting at `addr`.
    pub fn vram_write_words(&mut self, addr: u32, words: &[u16]) {
        for (i, &w) in words.iter().enumerate() {
            self.vram_write_u16(addr.wrapping_add((i * 2) as u32), w);
        }
    }

    // ---- Big-Endian Framebuffer CPU Accessors (`0x05C8_0000..=0x05CB_FFFF`) ----

    #[inline]
    pub fn fb_read_u8(&mut self, addr: u32) -> u8 {
        self.cpu_fb_read_requested = true;
        self.fb[self.draw_fb_idx][(addr & VDP1_FB_MASK) as usize]
    }

    #[inline]
    pub fn fb_read_u16(&mut self, addr: u32) -> u16 {
        self.cpu_fb_read_requested = true;
        let a = (addr & VDP1_FB_MASK & !1) as usize;
        let bank = &self.fb[self.draw_fb_idx];
        u16::from_be_bytes([bank[a], bank[a + 1]])
    }

    #[inline]
    pub fn fb_read_u32(&mut self, addr: u32) -> u32 {
        self.cpu_fb_read_requested = true;
        let a = (addr & VDP1_FB_MASK & !3) as usize;
        let bank = &self.fb[self.draw_fb_idx];
        u32::from_be_bytes([bank[a], bank[a + 1], bank[a + 2], bank[a + 3]])
    }

    #[inline]
    pub fn fb_write_u8(&mut self, addr: u32, val: u8) {
        self.fb[self.draw_fb_idx][(addr & VDP1_FB_MASK) as usize] = val;
    }

    #[inline]
    pub fn fb_write_u16(&mut self, addr: u32, val: u16) {
        let a = (addr & VDP1_FB_MASK & !1) as usize;
        let b = val.to_be_bytes();
        let bank = &mut self.fb[self.draw_fb_idx];
        bank[a] = b[0];
        bank[a + 1] = b[1];
    }

    #[inline]
    pub fn fb_write_u32(&mut self, addr: u32, val: u32) {
        let a = (addr & VDP1_FB_MASK & !3) as usize;
        let b = val.to_be_bytes();
        self.fb[self.draw_fb_idx][a..a + 4].copy_from_slice(&b);
    }

    // ---- Register Accessors (`0x05D0_0000..=0x05D0_0017`) ----

    #[inline]
    pub fn reg_read_u16(&self, addr: u32) -> u16 {
        self.regs.read_u16(addr)
    }

    /// Writes a 16-bit VDP1 register and executes `PTMR=1` immediate draws when triggered.
    pub fn reg_write_u16(&mut self, addr: u32, val: u16, mesh_smooth_alpha: bool) {
        match self.regs.write_u16(addr, val) {
            Vdp1WriteEffect::StartDraw => {
                self.execute_command_table(mesh_smooth_alpha);
            }
            Vdp1WriteEffect::ForceStop
            | Vdp1WriteEffect::ManualChangePending
            | Vdp1WriteEffect::None => {}
        }
    }

    /// Erases the current draw framebuffer rectangle `[EWLR..EWRR]` using `EWDR`.
    pub fn erase_draw_fb(&mut self) {
        let is_8bpp = self.regs.is_8bpp();
        let stride = self.regs.fb_stride_pixels();
        let max_h = self.regs.fb_max_height();
        let x_step = if is_8bpp { 16 } else { 8 };

        let x1 = ((((self.regs.ewlr >> 9) & 0x3F) as usize) * x_step).min(stride);
        let y1 = ((self.regs.ewlr & 0x1FF) as usize).min(max_h);
        let x3 = ((((self.regs.ewrr >> 9) & 0x7F) as usize) * x_step).min(stride);
        let y3 = ((self.regs.ewrr & 0x1FF) as usize).min(max_h.saturating_sub(1));

        if x3 <= x1 || y1 > y3 {
            return;
        }
        let ewdr = self.regs.ewdr;
        let hi = (ewdr >> 8) as u8;
        let lo = (ewdr & 0xFF) as u8;
        let fb = &mut self.fb[self.draw_fb_idx];

        if is_8bpp {
            if hi == lo {
                if x1 == 0 && x3 == stride {
                    let start = (y1 * stride).min(VDP1_FB_BYTES);
                    let end = ((y3 + 1) * stride).min(VDP1_FB_BYTES);
                    if start < end {
                        fb[start..end].fill(hi);
                    }
                } else {
                    for y in y1..=y3 {
                        let start = (y * stride + x1).min(VDP1_FB_BYTES);
                        let end = (y * stride + x3).min(VDP1_FB_BYTES);
                        if start < end {
                            fb[start..end].fill(hi);
                        }
                    }
                }
            } else {
                for y in y1..=y3 {
                    let row_off = y * stride;
                    let start = (row_off + x1).min(VDP1_FB_BYTES);
                    let end = (row_off + x3).min(VDP1_FB_BYTES);
                    if start < end {
                        let slice = &mut fb[start..end];
                        let mut chunks = slice.chunks_exact_mut(2);
                        for pair in &mut chunks {
                            pair[0] = hi;
                            pair[1] = lo;
                        }
                        if let Some(last) = chunks.into_remainder().first_mut() {
                            *last = hi;
                        }
                    }
                }
            }
        } else if hi == lo {
            if x1 == 0 && x3 == stride {
                let start = (y1 * stride * 2).min(VDP1_FB_BYTES);
                let end = ((y3 + 1) * stride * 2).min(VDP1_FB_BYTES);
                if start < end {
                    fb[start..end].fill(hi);
                }
            } else {
                for y in y1..=y3 {
                    let start = ((y * stride + x1) * 2).min(VDP1_FB_BYTES);
                    let end = ((y * stride + x3) * 2).min(VDP1_FB_BYTES);
                    if start < end {
                        fb[start..end].fill(hi);
                    }
                }
            }
        } else {
            for y in y1..=y3 {
                let start = ((y * stride + x1) * 2).min(VDP1_FB_BYTES);
                let end = ((y * stride + x3) * 2).min(VDP1_FB_BYTES);
                if start < end {
                    for pair in fb[start..end].chunks_exact_mut(2) {
                        pair[0] = hi;
                        pair[1] = lo;
                    }
                }
            }
        }
    }

    /// Swaps the VDP1 double-buffered framebuffers (`draw_fb` <-> `display_fb`), updates
    /// `EDSR.BEF` from `EDSR.CEF`, promotes the captured `WGP1` draw snapshot to display,
    /// erases the new draw framebuffer, and auto-starts drawing if `PTMR == 2`.
    pub fn swap_framebuffers(&mut self, mesh_smooth_alpha: bool) {
        // Shift EDSR CEF (bit 1) -> BEF (bit 0) and clear CEF.
        let prev_cef = (self.regs.edsr >> 1) & 1;
        self.regs.edsr = prev_cef;

        // Flip double-buffer bank index so old draw becomes display, old display becomes draw.
        self.draw_fb_idx ^= 1;

        // Promote captured WGP1 draw frame to display via swap (zero allocation; old display
        // capacity is reused by the next frame's `captured_draw`).
        core::mem::swap(&mut self.captured_display, &mut self.captured_draw);
        self.has_swapped_capture = true;

        // Erase the newly active draw framebuffer with EWDR over [EWLR..EWRR].
        self.erase_draw_fb();
        self.captured_draw.clear();
        self.captured_draw.ewdr = self.regs.ewdr;
        self.captured_draw.tvmr = self.regs.tvmr;

        if self.regs.plot_mode() == 2 {
            self.execute_command_table(mesh_smooth_alpha);
        }
    }

    /// Handles VBlank start: swaps framebuffers in 1-cycle automatic mode (`FCM=0`) or when
    /// a manual change (`FCM=1, FCT=1`) is pending, or performs manual erase (`FCM=1, FCT=0`).
    pub fn on_vblank_in(&mut self, mesh_smooth_alpha: bool) {
        if !self.regs.manual_change_mode() {
            self.swap_framebuffers(mesh_smooth_alpha);
        } else if self.regs.manual_swap_pending {
            self.regs.manual_swap_pending = false;
            self.regs.manual_erase_pending = false;
            self.swap_framebuffers(mesh_smooth_alpha);
        } else if self.regs.manual_erase_pending || self.regs.vblank_erase_enabled() {
            self.regs.manual_erase_pending = false;
            self.erase_draw_fb();
        }
    }

    /// Reads one raw 16-bit pixel from the current **display** framebuffer at `(x, y)`
    /// (zero-extended from 8-bit in 8bpp modes).
    #[inline]
    pub fn read_display_pixel(&self, x: usize, y: usize) -> u16 {
        let stride = self.regs.fb_stride_pixels();
        let max_h = self.regs.fb_max_height();
        if x >= stride || y >= max_h {
            return 0;
        }
        let fb = self.display_fb();
        if self.regs.is_8bpp() {
            let p = y * stride + x;
            if p < VDP1_FB_BYTES {
                fb[p] as u16
            } else {
                0
            }
        } else {
            let p = (y * stride + x) * 2;
            if p + 1 < VDP1_FB_BYTES {
                u16::from_be_bytes([fb[p], fb[p + 1]])
            } else {
                0
            }
        }
    }

    /// Reads one raw 16-bit pixel from the current **draw** framebuffer at `(x, y)`.
    #[inline]
    pub fn read_draw_pixel(&self, x: usize, y: usize) -> u16 {
        let stride = self.regs.fb_stride_pixels();
        let max_h = self.regs.fb_max_height();
        if x >= stride || y >= max_h {
            return 0;
        }
        let fb = self.draw_fb();
        if self.regs.is_8bpp() {
            let p = y * stride + x;
            if p < VDP1_FB_BYTES {
                fb[p] as u16
            } else {
                0
            }
        } else {
            let p = (y * stride + x) * 2;
            if p + 1 < VDP1_FB_BYTES {
                u16::from_be_bytes([fb[p], fb[p + 1]])
            } else {
                0
            }
        }
    }
}

// ---- Command Table Entry Builder Helpers (for clean-room tests & HLE BIOS) ----

/// Encodes a 16-word End Command (`CMDCTRL = 0x8000`).
#[inline]
pub const fn vdp1_cmd_end() -> [u16; 16] {
    [0x8000, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]
}

/// Encodes a System Clipping Command (`COMM = 0x9`, clipping `[0..=xc, 0..=yc]`).
#[inline]
pub const fn vdp1_cmd_system_clip(xc: u16, yc: u16) -> [u16; 16] {
    [0x0009, 0, 0, 0, 0, 0, 0, 0, 0, 0, xc, yc, 0, 0, 0, 0]
}

/// Encodes a User Clipping Command (`COMM = 0x8`, clipping `[xa..=xc, ya..=yc]`).
#[inline]
pub const fn vdp1_cmd_user_clip(xa: u16, ya: u16, xc: u16, yc: u16) -> [u16; 16] {
    [0x0008, 0, 0, 0, 0, 0, xa, ya, 0, 0, xc, yc, 0, 0, 0, 0]
}

/// Encodes a Local Coordinate Set Command (`COMM = 0xA`, offset `(xa, ya)`).
#[inline]
pub const fn vdp1_cmd_local_coord(xa: i16, ya: i16) -> [u16; 16] {
    [
        0x000A, 0, 0, 0, 0, 0, xa as u16, ya as u16, 0, 0, 0, 0, 0, 0, 0, 0,
    ]
}
