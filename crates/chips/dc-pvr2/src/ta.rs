// SPDX-License-Identifier: MIT
//! PowerVR2 CLX2 Tile Accelerator (TA) 32-byte / 64-byte Command FIFO Parser.
//!
//! Accepts Store-Queue 32-byte bursts (`0x1000_0000`) and DMA byte streams, decoding:
//! - Control parameters: `EndOfList (0x00)`, `UserTileClip (0x01)`, `ObjectListSet (0x02)`
//! - Global parameters: Polygon / Modifier Volume (`0x04`), Sprite (`0x05`)
//! - All 18 PowerVR2 Vertex Parameter types (`0..=17`, both 32B and 64B, packed/floating/
//!   intensity colors, 16-bit BF16-style & 32-bit UVs, two-volume modifier params, sprites,
//!   and modifier volume polygons)
//! - All 5 hardware polygon lists (`0=Opaque`, `1=OpaqueModifierVolume`, `2=Translucent`,
//!   `3=TranslucentModifierVolume`, `4=PunchThrough`).

use alloc::vec::Vec;

#[cfg(feature = "serde")]
use serde::{Deserialize, Serialize};

use crate::regs::Pvr2Interrupts;

/// Safe per-frame TA geometry caps to prevent unbounded allocations in WASM.
pub const MAX_TA_TRIANGLES: usize = 65_536;
pub const MAX_TA_MODIFIER_TRIS: usize = 32_768;

/// PowerVR2 Tile Accelerator polygon list type (`0..=4`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub enum ListType {
    #[default]
    Opaque = 0,
    OpaqueModifierVolume = 1,
    Translucent = 2,
    TranslucentModifierVolume = 3,
    PunchThrough = 4,
}

impl ListType {
    #[inline]
    pub const fn from_bits(bits: u32) -> Option<Self> {
        match bits & 7 {
            0 => Some(Self::Opaque),
            1 => Some(Self::OpaqueModifierVolume),
            2 => Some(Self::Translucent),
            3 => Some(Self::TranslucentModifierVolume),
            4 => Some(Self::PunchThrough),
            _ => None,
        }
    }

    #[inline]
    pub const fn is_modifier_volume(self) -> bool {
        matches!(
            self,
            Self::OpaqueModifierVolume | Self::TranslucentModifierVolume
        )
    }

    #[inline]
    pub const fn index(self) -> usize {
        self as usize
    }
}

/// PowerVR2 color encoding mode inside Global Parameter `para_ctrl` bits `5..=4`.
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub enum ColorType {
    #[default]
    Packed = 0,
    Floating = 1,
    IntensityMode1 = 2,
    IntensityMode2 = 3,
}

impl ColorType {
    #[inline]
    pub const fn from_bits(bits: u32) -> Self {
        match bits & 3 {
            0 => Self::Packed,
            1 => Self::Floating,
            2 => Self::IntensityMode1,
            _ => Self::IntensityMode2,
        }
    }
}

/// PowerVR2 Modifier Volume instruction (`ISP/TSP` bits `31..=29` on MV headers).
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub enum ModifierMode {
    #[default]
    Other = 0,
    FirstPolygonInclude = 1,
    LastPolygonExclude = 2,
}

impl ModifierMode {
    #[inline]
    pub const fn from_isp_word(isp: u32) -> Self {
        match (isp >> 29) & 7 {
            1 => Self::FirstPolygonInclude,
            2 => Self::LastPolygonExclude,
            _ => Self::Other,
        }
    }

    #[inline]
    pub const fn as_tag_f32(self) -> f32 {
        match self {
            Self::Other => 0.0,
            Self::FirstPolygonInclude => 1.0,
            Self::LastPolygonExclude => 2.0,
        }
    }
}

/// User Tile Clip rectangle in pixel coordinates (`xmin, ymin, xmax_excl, ymax_excl`).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct TileClipRect {
    pub min_x: u16,
    pub min_y: u16,
    pub max_x: u16,
    pub max_y: u16,
}

impl Default for TileClipRect {
    fn default() -> Self {
        Self {
            min_x: 0,
            min_y: 0,
            max_x: 640,
            max_y: 480,
        }
    }
}

/// Active TA Global Parameter state parsed from a `0x04` (Polygon/MV) or `0x05` (Sprite) header.
#[derive(Copy, Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct PolygonGlobal {
    pub list_type: ListType,
    pub is_sprite: bool,
    pub para_ctrl: u32,
    pub isp_tsp: u32,
    pub tsp: u32,
    pub tcw: u32,
    pub tsp_vol1: u32,
    pub tcw_vol1: u32,
    pub shadow: bool,
    pub two_volume: bool,
    pub color_type: ColorType,
    pub textured: bool,
    pub offset_color: bool,
    pub gouraud: bool,
    pub uv_16bit: bool,
    /// `0 = Disable`, `2 = Inside clip`, `3 = Outside clip`.
    pub user_clip_mode: u8,
    pub strip_len: u8,
    pub group_en: bool,
    /// Modifier volume instruction when `list_type.is_modifier_volume()`.
    pub modifier_mode: ModifierMode,
    /// Base color used by Intensity Mode 1/2 (`[r, g, b, a]`) or Sprite global base color.
    pub face_color_0: [f32; 4],
    /// Offset color used by Intensity Mode 1/2 or Sprite global offset color.
    pub offset_color_0: [f32; 4],
    /// Second-volume face color (when `two_volume == true`).
    pub face_color_1: [f32; 4],
}

impl Default for PolygonGlobal {
    fn default() -> Self {
        Self {
            list_type: ListType::Opaque,
            is_sprite: false,
            para_ctrl: 0,
            isp_tsp: 0,
            tsp: 0,
            tcw: 0,
            tsp_vol1: 0,
            tcw_vol1: 0,
            shadow: false,
            two_volume: false,
            color_type: ColorType::Packed,
            textured: false,
            offset_color: false,
            gouraud: true,
            uv_16bit: false,
            user_clip_mode: 0,
            strip_len: 0,
            group_en: false,
            modifier_mode: ModifierMode::Other,
            face_color_0: [1.0, 1.0, 1.0, 1.0],
            offset_color_0: [0.0, 0.0, 0.0, 0.0],
            face_color_1: [0.5, 0.5, 0.5, 1.0],
        }
    }
}

impl PolygonGlobal {
    /// ISP depth compare function (`0..=7`: Never, Less, Equal, LEq, Greater, NEq, GEq, Always).
    #[inline]
    pub const fn depth_func(&self) -> u8 {
        ((self.isp_tsp >> 29) & 7) as u8
    }

    /// ISP cull mode (`0=Disabled, 1=Small, 2=CullCCW, 3=CullCW`).
    #[inline]
    pub const fn cull_mode(&self) -> u8 {
        ((self.isp_tsp >> 27) & 3) as u8
    }

    /// True if depth buffer writes are enabled (`!(isp_tsp bit 26)`).
    #[inline]
    pub const fn depth_write(&self) -> bool {
        (self.isp_tsp & (1 << 26)) == 0
    }

    /// TSP source alpha blend factor (`0..=7`).
    #[inline]
    pub const fn src_blend(&self) -> u8 {
        ((self.tsp >> 29) & 7) as u8
    }

    /// TSP destination alpha blend factor (`0..=7`).
    #[inline]
    pub const fn dst_blend(&self) -> u8 {
        ((self.tsp >> 26) & 7) as u8
    }

    /// TSP secondary accumulation buffer source select (`0` or `1`).
    #[inline]
    pub const fn src_select(&self) -> u8 {
        ((self.tsp >> 25) & 1) as u8
    }

    /// TSP secondary accumulation buffer destination select (`0` or `1`).
    #[inline]
    pub const fn dst_select(&self) -> u8 {
        ((self.tsp >> 24) & 1) as u8
    }

    /// TSP fog mode (`0=Table, 1=Vert, 2=Off, 3=Table2`).
    #[inline]
    pub const fn fog_mode(&self) -> u8 {
        ((self.tsp >> 22) & 3) as u8
    }

    /// TSP `use_alpha` flag (`bit 20`).
    #[inline]
    pub const fn use_alpha(&self) -> bool {
        (self.tsp & (1 << 20)) != 0
    }

    /// TSP texture shading environment (`0=Decal, 1=Modulate, 2=DecalAlpha, 3=ModulateAlpha`).
    #[inline]
    pub const fn tex_env_mode(&self) -> u8 {
        ((self.tsp >> 6) & 3) as u8
    }

    /// Determines the PowerVR2 Vertex Parameter Type (`0..=17`) expected for this global header.
    pub const fn vertex_type(&self) -> u8 {
        if self.list_type.is_modifier_volume() {
            return 17;
        }
        if self.is_sprite {
            return if self.textured { 16 } else { 15 };
        }
        if self.two_volume {
            if !self.textured {
                return match self.color_type {
                    ColorType::Packed => 9,
                    _ => 10,
                };
            }
            return match (self.color_type, self.uv_16bit) {
                (ColorType::Packed, false) => 11,
                (ColorType::Packed, true) => 12,
                (_, false) => 13,
                (_, true) => 14,
            };
        }
        if !self.textured {
            return match self.color_type {
                ColorType::Packed => 0,
                ColorType::Floating => 1,
                ColorType::IntensityMode1 | ColorType::IntensityMode2 => 2,
            };
        }
        match (self.color_type, self.uv_16bit) {
            (ColorType::Packed, false) => 3,
            (ColorType::Packed, true) => 4,
            (ColorType::Floating, false) => 5,
            (ColorType::Floating, true) => 6,
            (ColorType::IntensityMode1 | ColorType::IntensityMode2, false) => 7,
            (ColorType::IntensityMode1 | ColorType::IntensityMode2, true) => 8,
        }
    }

    /// Returns true if the vertex parameters following this header are 64 bytes (2 × 32B chunks).
    pub const fn vertex_is_64b(&self) -> bool {
        matches!(
            self.vertex_type(),
            5 | 6 | 11 | 12 | 13 | 14 | 15 | 16 | 17
        )
    }
}

/// Decoded TA vertex in screen coordinates (`x, y`, `inv_w = 1/w`) with primary & optional
/// second-volume color/UV attributes.
#[derive(Copy, Clone, Debug, Default, PartialEq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct TaVertex {
    pub x: f32,
    pub y: f32,
    pub inv_w: f32,
    pub u: f32,
    pub v: f32,
    /// `[r, g, b, a]` in `[0.0, 1.0]`.
    pub base_color: [f32; 4],
    /// `[r, g, b, a]` in `[0.0, 1.0]` (`a` carries per-vertex fog alpha when `fog_mode == 1`).
    pub offset_color: [f32; 4],
    /// Optional second-volume inside-modifier color `[r, g, b, a]`.
    pub base_color_1: [f32; 4],
    /// Optional second-volume inside-modifier offset `[r, g, b, a]`.
    pub offset_color_1: [f32; 4],
    pub u1: f32,
    pub v1: f32,
}

/// One assembled polygon triangle stored in an Opaque, Translucent, or Punch-Through TA list.
#[derive(Copy, Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct TaTriangle {
    pub global: PolygonGlobal,
    pub verts: [TaVertex; 3],
    pub user_clip: TileClipRect,
    pub submit_order: u32,
}

/// One assembled Modifier Volume triangle stored in the Opaque or Translucent MV TA list.
#[derive(Copy, Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct TaModifierTri {
    pub mode: ModifierMode,
    pub cull_mode: u8,
    pub is_translucent: bool,
    pub verts: [[f32; 3]; 3],
    pub user_clip: TileClipRect,
    pub volume_id: u32,
}

/// Decodes a packed Dreamcast `ARGB8888` (`0xAARRGGBB`) u32 into normalized `[r, g, b, a]`.
#[inline]
pub fn decode_packed_argb(raw: u32) -> [f32; 4] {
    [
        ((raw >> 16) & 0xFF) as f32 / 255.0,
        ((raw >> 8) & 0xFF) as f32 / 255.0,
        (raw & 0xFF) as f32 / 255.0,
        ((raw >> 24) & 0xFF) as f32 / 255.0,
    ]
}

/// Decodes Dreamcast PowerVR2 16-bit floating-point UV pair (`hi16 = u`, `lo16 = v`,
/// upper 16 bits of IEEE-754 `f32`, i.e. BF16-style truncation).
#[inline]
pub fn decode_uv16(word: u32) -> (f32, f32) {
    let u = f32::from_bits(word & 0xFFFF_0000);
    let v = f32::from_bits(word << 16);
    (u, v)
}

/// Encodes two `f32` coordinates into PowerVR2 16-bit UV packed word.
#[inline]
pub fn encode_uv16(u: f32, v: f32) -> u32 {
    (u.to_bits() & 0xFFFF_0000) | ((v.to_bits() >> 16) & 0x0000_FFFF)
}

#[inline]
fn scale_intensity(color: [f32; 4], intensity: f32) -> [f32; 4] {
    let k = intensity.clamp(0.0, 1.0);
    [
        (color[0] * k).clamp(0.0, 1.0),
        (color[1] * k).clamp(0.0, 1.0),
        (color[2] * k).clamp(0.0, 1.0),
        color[3].clamp(0.0, 1.0),
    ]
}

/// Complete Tile Accelerator (TA) parser and 5-list scene geometry accumulator.
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct TileAccelerator {
    /// Partial 32-byte FIFO staging buffer for unaligned DMA/word writes.
    fifo_buf: [u8; 32],
    fifo_len: usize,
    /// Pending first 32 bytes of a 64-byte global or vertex parameter.
    half_buf: [u32; 8],
    expecting_second_half: bool,
    second_half_is_global: bool,

    /// Active polygon/sprite/MV global parameter header.
    pub current_global: PolygonGlobal,
    /// Whether a list is currently open (between first global header and `EndOfList`).
    pub list_open: bool,
    /// Active list type currently receiving polygons.
    pub active_list: ListType,
    /// Last Intensity Mode 1 face/offset colors persisted for Intensity Mode 2.
    last_intensity_face_0: [f32; 4],
    last_intensity_offset_0: [f32; 4],
    last_intensity_face_1: [f32; 4],

    /// Active User Tile Clip rectangle (`0x01` command).
    pub user_clip: TileClipRect,
    /// Last Object List Set base address (`0x02` command).
    pub object_list_set_addr: u32,

    /// Triangle strip staging window (previous 2 vertices & strip counter).
    strip_v0: TaVertex,
    strip_v1: TaVertex,
    strip_count: u32,

    /// Monotonic submission counter for deterministic OIT tie-breaking.
    submit_seq: u32,
    /// Current modifier volume group ID (incremented on `FirstPolygonInclude`).
    mv_volume_id: u32,

    // All 5 hardware polygon lists:
    pub opaque: Vec<TaTriangle>,
    pub opaque_mv: Vec<TaModifierTri>,
    pub translucent: Vec<TaTriangle>,
    pub translucent_mv: Vec<TaModifierTri>,
    pub punch_through: Vec<TaTriangle>,

    /// Bitmask of completed lists (`1 << list_type`) since `TA_LIST_INIT`.
    pub lists_completed: u8,
    /// Cumulative TA diagnostic counters.
    pub total_vertices_parsed: u64,
    pub total_commands_parsed: u64,
}

impl Default for TileAccelerator {
    fn default() -> Self {
        Self::new()
    }
}

impl TileAccelerator {
    pub fn new() -> Self {
        Self {
            fifo_buf: [0u8; 32],
            fifo_len: 0,
            half_buf: [0u32; 8],
            expecting_second_half: false,
            second_half_is_global: false,
            current_global: PolygonGlobal::default(),
            list_open: false,
            active_list: ListType::Opaque,
            last_intensity_face_0: [1.0, 1.0, 1.0, 1.0],
            last_intensity_offset_0: [0.0, 0.0, 0.0, 0.0],
            last_intensity_face_1: [0.5, 0.5, 0.5, 1.0],
            user_clip: TileClipRect::default(),
            object_list_set_addr: 0,
            strip_v0: TaVertex::default(),
            strip_v1: TaVertex::default(),
            strip_count: 0,
            submit_seq: 0,
            mv_volume_id: 0,
            opaque: Vec::new(),
            opaque_mv: Vec::new(),
            translucent: Vec::new(),
            translucent_mv: Vec::new(),
            punch_through: Vec::new(),
            lists_completed: 0,
            total_vertices_parsed: 0,
            total_commands_parsed: 0,
        }
    }

    /// Resets the TA state and clears all 5 polygon lists (called on `TA_LIST_INIT` or soft reset).
    pub fn list_init(&mut self) {
        self.fifo_len = 0;
        self.expecting_second_half = false;
        self.second_half_is_global = false;
        self.list_open = false;
        self.strip_count = 0;
        self.submit_seq = 0;
        self.mv_volume_id = 0;
        self.lists_completed = 0;
        self.opaque.clear();
        self.opaque_mv.clear();
        self.translucent.clear();
        self.translucent_mv.clear();
        self.punch_through.clear();
    }

    /// Continues list accumulation without clearing already-submitted geometry (`TA_LIST_CONT`).
    pub fn list_continue(&mut self) {
        self.fifo_len = 0;
        self.expecting_second_half = false;
        self.second_half_is_global = false;
        self.list_open = false;
        self.strip_count = 0;
    }

    /// Returns total triangle count across all 5 TA polygon lists.
    #[inline]
    pub fn total_triangles(&self) -> usize {
        self.opaque.len()
            + self.opaque_mv.len()
            + self.translucent.len()
            + self.translucent_mv.len()
            + self.punch_through.len()
    }

    /// Returns true if all 5 TA lists are empty.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.total_triangles() == 0
    }

    /// Submits an arbitrary-length DMA byte stream into the TA Polygon FIFO.
    pub fn submit_dma(&mut self, bytes: &[u8], irqs: &mut Pvr2Interrupts) {
        let mut offset = 0usize;
        if self.fifo_len > 0 {
            let need = 32 - self.fifo_len;
            let take = need.min(bytes.len());
            self.fifo_buf[self.fifo_len..self.fifo_len + take].copy_from_slice(&bytes[..take]);
            self.fifo_len += take;
            offset += take;
            if self.fifo_len == 32 {
                let block = self.fifo_buf;
                self.fifo_len = 0;
                self.submit_32b(&block, irqs);
            }
        }
        while offset + 32 <= bytes.len() {
            let mut block = [0u8; 32];
            block.copy_from_slice(&bytes[offset..offset + 32]);
            self.submit_32b(&block, irqs);
            offset += 32;
        }
        if offset < bytes.len() {
            let rem = bytes.len() - offset;
            self.fifo_buf[..rem].copy_from_slice(&bytes[offset..]);
            self.fifo_len = rem;
        }
    }

    /// Submits a single 32-bit word into the TA FIFO (e.g., individual SH-4 writes to `0x1000_0000`).
    pub fn submit_u32(&mut self, word: u32, irqs: &mut Pvr2Interrupts) {
        self.submit_dma(&word.to_le_bytes(), irqs);
    }

    /// Submits one 32-byte Store-Queue burst (8 × `u32` LE) directly into the TA parser.
    pub fn submit_32b(&mut self, bytes: &[u8; 32], irqs: &mut Pvr2Interrupts) {
        let mut words = [0u32; 8];
        for (i, w) in words.iter_mut().enumerate() {
            let o = i * 4;
            *w = u32::from_le_bytes([bytes[o], bytes[o + 1], bytes[o + 2], bytes[o + 3]]);
        }
        self.submit_words(&words, irqs);
    }

    /// Submits one 32-byte TA command packet as 8 × `u32` words.
    pub fn submit_words(&mut self, words: &[u32; 8], irqs: &mut Pvr2Interrupts) {
        self.total_commands_parsed = self.total_commands_parsed.wrapping_add(1);

        if self.expecting_second_half {
            self.expecting_second_half = false;
            let first = self.half_buf;
            if self.second_half_is_global {
                self.finish_global_64b(&first, words);
            } else {
                self.finish_vertex_64b(&first, words);
            }
            return;
        }

        let para_ctrl = words[0];
        let para_type = (para_ctrl >> 29) & 7;
        match para_type {
            0 => self.handle_end_of_list(irqs),
            1 => self.handle_user_tile_clip(words),
            2 => self.handle_object_list_set(words),
            4 => self.handle_polygon_global(words),
            5 => self.handle_sprite_global(words),
            7 => self.handle_vertex_first_32b(words),
            _ => {}
        }
    }

    fn handle_end_of_list(&mut self, irqs: &mut Pvr2Interrupts) {
        self.strip_count = 0;
        if self.list_open {
            self.lists_completed |= 1u8 << self.active_list.index();
            match self.active_list {
                ListType::Opaque => irqs.end_of_opaque = true,
                ListType::OpaqueModifierVolume => irqs.end_of_opaque_mv = true,
                ListType::Translucent => irqs.end_of_translucent = true,
                ListType::TranslucentModifierVolume => irqs.end_of_translucent_mv = true,
                ListType::PunchThrough => irqs.end_of_punch_through = true,
            }
            self.list_open = false;
        }
    }

    fn handle_user_tile_clip(&mut self, words: &[u32; 8]) {
        let xmin = (words[4] & 0x3F) as u16;
        let ymin = (words[5] & 0x0F) as u16;
        let xmax = (words[6] & 0x3F) as u16;
        let ymax = (words[7] & 0x0F) as u16;
        self.user_clip = TileClipRect {
            min_x: xmin.saturating_mul(32),
            min_y: ymin.saturating_mul(32),
            max_x: xmax.saturating_add(1).saturating_mul(32),
            max_y: ymax.saturating_add(1).saturating_mul(32),
        };
    }

    fn handle_object_list_set(&mut self, words: &[u32; 8]) {
        self.object_list_set_addr = words[4];
    }

    fn handle_polygon_global(&mut self, words: &[u32; 8]) {
        let para_ctrl = words[0];
        let list_type = ListType::from_bits(para_ctrl >> 24).unwrap_or(ListType::Opaque);
        if !self.list_open {
            self.active_list = list_type;
            self.list_open = true;
        }
        let eff_list = self.active_list;
        self.strip_count = 0;

        let group_en = (para_ctrl & (1 << 23)) != 0;
        let strip_len = match (para_ctrl >> 18) & 3 {
            0 => 1,
            1 => 2,
            2 => 4,
            _ => 6,
        };
        let user_clip_mode = ((para_ctrl >> 16) & 3) as u8;
        let shadow = (para_ctrl & (1 << 7)) != 0;
        let two_volume = (para_ctrl & (1 << 6)) != 0 && !eff_list.is_modifier_volume();
        let color_type = ColorType::from_bits(para_ctrl >> 4);
        let textured = (para_ctrl & (1 << 3)) != 0 && !eff_list.is_modifier_volume();
        let offset_color = (para_ctrl & (1 << 2)) != 0 && !eff_list.is_modifier_volume();
        let gouraud = (para_ctrl & (1 << 1)) != 0;
        let uv_16bit = (para_ctrl & 1) != 0;

        let modifier_mode = if eff_list.is_modifier_volume() {
            let m = ModifierMode::from_isp_word(words[1]);
            if m == ModifierMode::FirstPolygonInclude {
                self.mv_volume_id = self.mv_volume_id.wrapping_add(1);
            }
            m
        } else {
            ModifierMode::Other
        };

        let mut global = PolygonGlobal {
            list_type: eff_list,
            is_sprite: false,
            para_ctrl,
            isp_tsp: words[1],
            tsp: words[2],
            tcw: words[3],
            tsp_vol1: words[2],
            tcw_vol1: words[3],
            shadow,
            two_volume,
            color_type,
            textured,
            offset_color,
            gouraud,
            uv_16bit,
            user_clip_mode,
            strip_len,
            group_en,
            modifier_mode,
            face_color_0: self.last_intensity_face_0,
            offset_color_0: self.last_intensity_offset_0,
            face_color_1: self.last_intensity_face_1,
        };

        if eff_list.is_modifier_volume() {
            self.current_global = global;
            return;
        }

        // Check if this Global Parameter is 64 bytes:
        // - IntensityMode1 + !two_volume + offset_color => 64B (w4..w7 face, w8..w11 offset)
        // - IntensityMode1 + two_volume => 64B (w4=tsp1, w5=tcw1, w8..w11 face0, w12..w15 face1)
        let is_64b = color_type == ColorType::IntensityMode1 && (offset_color || two_volume);
        if is_64b {
            if two_volume {
                global.tsp_vol1 = words[4];
                global.tcw_vol1 = words[5];
            }
            self.current_global = global;
            self.half_buf = *words;
            self.expecting_second_half = true;
            self.second_half_is_global = true;
            return;
        }

        if two_volume {
            global.tsp_vol1 = words[4];
            global.tcw_vol1 = words[5];
        } else if color_type == ColorType::IntensityMode1 {
            // 32B Intensity Mode 1 (no offset): w4..w7 = (a, r, g, b)
            let face = [
                f32::from_bits(words[5]).clamp(0.0, 1.0),
                f32::from_bits(words[6]).clamp(0.0, 1.0),
                f32::from_bits(words[7]).clamp(0.0, 1.0),
                f32::from_bits(words[4]).clamp(0.0, 1.0),
            ];
            global.face_color_0 = face;
            self.last_intensity_face_0 = face;
        }

        self.current_global = global;
    }

    fn finish_global_64b(&mut self, first: &[u32; 8], second: &[u32; 8]) {
        if self.current_global.two_volume {
            // w8..w11 = face_color_0 (a,r,g,b), w12..w15 = face_color_1 (a,r,g,b)
            let face0 = [
                f32::from_bits(second[1]).clamp(0.0, 1.0),
                f32::from_bits(second[2]).clamp(0.0, 1.0),
                f32::from_bits(second[3]).clamp(0.0, 1.0),
                f32::from_bits(second[0]).clamp(0.0, 1.0),
            ];
            let face1 = [
                f32::from_bits(second[5]).clamp(0.0, 1.0),
                f32::from_bits(second[6]).clamp(0.0, 1.0),
                f32::from_bits(second[7]).clamp(0.0, 1.0),
                f32::from_bits(second[4]).clamp(0.0, 1.0),
            ];
            self.current_global.face_color_0 = face0;
            self.current_global.face_color_1 = face1;
            self.last_intensity_face_0 = face0;
            self.last_intensity_face_1 = face1;
        } else {
            // IntensityMode1 + offset_color: w4..w7 = face (a,r,g,b), w8..w11 = offset (a,r,g,b)
            let face0 = [
                f32::from_bits(first[5]).clamp(0.0, 1.0),
                f32::from_bits(first[6]).clamp(0.0, 1.0),
                f32::from_bits(first[7]).clamp(0.0, 1.0),
                f32::from_bits(first[4]).clamp(0.0, 1.0),
            ];
            let off0 = [
                f32::from_bits(second[1]).clamp(0.0, 1.0),
                f32::from_bits(second[2]).clamp(0.0, 1.0),
                f32::from_bits(second[3]).clamp(0.0, 1.0),
                f32::from_bits(second[0]).clamp(0.0, 1.0),
            ];
            self.current_global.face_color_0 = face0;
            self.current_global.offset_color_0 = off0;
            self.last_intensity_face_0 = face0;
            self.last_intensity_offset_0 = off0;
        }
    }

    fn handle_sprite_global(&mut self, words: &[u32; 8]) {
        let para_ctrl = words[0];
        let list_type = ListType::from_bits(para_ctrl >> 24).unwrap_or(ListType::Opaque);
        if !self.list_open {
            self.active_list = list_type;
            self.list_open = true;
        }
        self.strip_count = 0;

        let textured = (para_ctrl & (1 << 3)) != 0;
        let offset_color = (para_ctrl & (1 << 2)) != 0;
        let shadow = (para_ctrl & (1 << 7)) != 0;
        let user_clip_mode = ((para_ctrl >> 16) & 3) as u8;
        let base_col = decode_packed_argb(words[4]);
        let off_col = decode_packed_argb(words[5]);

        self.current_global = PolygonGlobal {
            list_type: self.active_list,
            is_sprite: true,
            para_ctrl,
            isp_tsp: words[1],
            tsp: words[2],
            tcw: words[3],
            tsp_vol1: words[2],
            tcw_vol1: words[3],
            shadow,
            two_volume: false,
            color_type: ColorType::Packed,
            textured,
            offset_color,
            gouraud: false,
            uv_16bit: true,
            user_clip_mode,
            strip_len: 1,
            group_en: false,
            modifier_mode: ModifierMode::Other,
            face_color_0: base_col,
            offset_color_0: off_col,
            face_color_1: base_col,
        };
    }

    fn handle_vertex_first_32b(&mut self, words: &[u32; 8]) {
        if self.current_global.vertex_is_64b() {
            self.half_buf = *words;
            self.expecting_second_half = true;
            self.second_half_is_global = false;
            return;
        }

        let end_of_strip = (words[0] & (1 << 28)) != 0;
        let vtype = self.current_global.vertex_type();
        let x = f32::from_bits(words[1]);
        let y = f32::from_bits(words[2]);
        let inv_w = f32::from_bits(words[3]);

        let mut vtx = TaVertex {
            x,
            y,
            inv_w,
            ..TaVertex::default()
        };

        match vtype {
            // Type 0: Non-textured, Packed Color
            0 => {
                vtx.base_color = decode_packed_argb(words[6]);
            }
            // Type 1: Non-textured, Floating Color (w4=a, w5=r, w6=g, w7=b)
            1 => {
                vtx.base_color = [
                    f32::from_bits(words[5]).clamp(0.0, 1.0),
                    f32::from_bits(words[6]).clamp(0.0, 1.0),
                    f32::from_bits(words[7]).clamp(0.0, 1.0),
                    f32::from_bits(words[4]).clamp(0.0, 1.0),
                ];
            }
            // Type 2: Non-textured, Intensity
            2 => {
                let inten = f32::from_bits(words[6]);
                vtx.base_color = scale_intensity(self.current_global.face_color_0, inten);
            }
            // Type 3: Textured, Packed Color, 32-bit UV
            3 => {
                vtx.u = f32::from_bits(words[4]);
                vtx.v = f32::from_bits(words[5]);
                vtx.base_color = decode_packed_argb(words[6]);
                if self.current_global.offset_color || self.current_global.fog_mode() == 1 {
                    vtx.offset_color = decode_packed_argb(words[7]);
                }
            }
            // Type 4: Textured, Packed Color, 16-bit UV
            4 => {
                let (u, v) = decode_uv16(words[4]);
                vtx.u = u;
                vtx.v = v;
                vtx.base_color = decode_packed_argb(words[6]);
                if self.current_global.offset_color || self.current_global.fog_mode() == 1 {
                    vtx.offset_color = decode_packed_argb(words[7]);
                }
            }
            // Type 7: Textured, Intensity, 32-bit UV
            7 => {
                vtx.u = f32::from_bits(words[4]);
                vtx.v = f32::from_bits(words[5]);
                vtx.base_color =
                    scale_intensity(self.current_global.face_color_0, f32::from_bits(words[6]));
                if self.current_global.offset_color || self.current_global.fog_mode() == 1 {
                    vtx.offset_color = scale_intensity(
                        self.current_global.offset_color_0,
                        f32::from_bits(words[7]),
                    );
                }
            }
            // Type 8: Textured, Intensity, 16-bit UV
            8 => {
                let (u, v) = decode_uv16(words[4]);
                vtx.u = u;
                vtx.v = v;
                vtx.base_color =
                    scale_intensity(self.current_global.face_color_0, f32::from_bits(words[6]));
                if self.current_global.offset_color || self.current_global.fog_mode() == 1 {
                    vtx.offset_color = scale_intensity(
                        self.current_global.offset_color_0,
                        f32::from_bits(words[7]),
                    );
                }
            }
            // Type 9: Non-textured, Packed Color, Two-Volume
            9 => {
                vtx.base_color = decode_packed_argb(words[4]);
                vtx.base_color_1 = decode_packed_argb(words[5]);
            }
            // Type 10: Non-textured, Intensity, Two-Volume
            10 => {
                vtx.base_color =
                    scale_intensity(self.current_global.face_color_0, f32::from_bits(words[4]));
                vtx.base_color_1 =
                    scale_intensity(self.current_global.face_color_1, f32::from_bits(words[5]));
            }
            _ => {}
        }

        self.total_vertices_parsed = self.total_vertices_parsed.wrapping_add(1);
        self.push_strip_vertex(vtx, end_of_strip);
    }

    fn finish_vertex_64b(&mut self, w0: &[u32; 8], w1: &[u32; 8]) {
        let end_of_strip = (w0[0] & (1 << 28)) != 0;
        let vtype = self.current_global.vertex_type();

        // Type 17: Modifier Volume Polygon (3 vertices = 1 triangle directly in a 64B packet)
        if vtype == 17 {
            self.total_vertices_parsed = self.total_vertices_parsed.wrapping_add(3);
            let a = [
                f32::from_bits(w0[1]),
                f32::from_bits(w0[2]),
                f32::from_bits(w0[3]),
            ];
            let b = [
                f32::from_bits(w0[4]),
                f32::from_bits(w0[5]),
                f32::from_bits(w0[6]),
            ];
            let c = [
                f32::from_bits(w0[7]),
                f32::from_bits(w1[0]),
                f32::from_bits(w1[1]),
            ];
            let tri = TaModifierTri {
                mode: self.current_global.modifier_mode,
                cull_mode: self.current_global.cull_mode(),
                is_translucent: self.current_global.list_type
                    == ListType::TranslucentModifierVolume,
                verts: [a, b, c],
                user_clip: self.user_clip,
                volume_id: self.mv_volume_id,
            };
            if self.current_global.list_type == ListType::OpaqueModifierVolume {
                if self.opaque_mv.len() < MAX_TA_MODIFIER_TRIS {
                    self.opaque_mv.push(tri);
                }
            } else if self.translucent_mv.len() < MAX_TA_MODIFIER_TRIS {
                self.translucent_mv.push(tri);
            }
            return;
        }

        // Type 15 (Non-textured Sprite) & Type 16 (Textured Sprite): 4-corner quad -> 2 triangles
        if vtype == 15 || vtype == 16 {
            self.total_vertices_parsed = self.total_vertices_parsed.wrapping_add(4);
            let ax = f32::from_bits(w0[1]);
            let ay = f32::from_bits(w0[2]);
            let az = f32::from_bits(w0[3]);
            let bx = f32::from_bits(w0[4]);
            let by = f32::from_bits(w0[5]);
            let bz = f32::from_bits(w0[6]);
            let cx = f32::from_bits(w0[7]);
            let cy = f32::from_bits(w1[0]);
            let cz = f32::from_bits(w1[1]);
            let dx = f32::from_bits(w1[2]);
            let dy = f32::from_bits(w1[3]);
            let dz = (az + cz - bz).max(1e-6);

            let (ua, va, ub, vb, uc, vc, ud, vd) = if vtype == 16 {
                let (ua, va) = decode_uv16(w1[5]);
                let (ub, vb) = decode_uv16(w1[6]);
                let (uc, vc) = decode_uv16(w1[7]);
                (ua, va, ub, vb, uc, vc, ua + uc - ub, va + vc - vb)
            } else {
                (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
            };

            let base_c = self.current_global.face_color_0;
            let off_c = if self.current_global.offset_color || self.current_global.fog_mode() == 1 {
                self.current_global.offset_color_0
            } else {
                [0.0; 4]
            };

            let mk = |x: f32, y: f32, z: f32, u: f32, v: f32| TaVertex {
                x,
                y,
                inv_w: z,
                u,
                v,
                base_color: base_c,
                offset_color: off_c,
                base_color_1: base_c,
                offset_color_1: off_c,
                u1: u,
                v1: v,
            };
            let va_v = mk(ax, ay, az, ua, va);
            let vb_v = mk(bx, by, bz, ub, vb);
            let vc_v = mk(cx, cy, cz, uc, vc);
            let vd_v = mk(dx, dy, dz, ud, vd);

            self.push_triangle([va_v, vb_v, vc_v]);
            self.push_triangle([va_v, vc_v, vd_v]);
            return;
        }

        let x = f32::from_bits(w0[1]);
        let y = f32::from_bits(w0[2]);
        let inv_w = f32::from_bits(w0[3]);
        let mut vtx = TaVertex {
            x,
            y,
            inv_w,
            ..TaVertex::default()
        };

        match vtype {
            // Type 5: Textured, Floating Color, 32-bit UV
            5 => {
                vtx.u = f32::from_bits(w0[4]);
                vtx.v = f32::from_bits(w0[5]);
                vtx.base_color = [
                    f32::from_bits(w1[1]).clamp(0.0, 1.0),
                    f32::from_bits(w1[2]).clamp(0.0, 1.0),
                    f32::from_bits(w1[3]).clamp(0.0, 1.0),
                    f32::from_bits(w1[0]).clamp(0.0, 1.0),
                ];
                if self.current_global.offset_color || self.current_global.fog_mode() == 1 {
                    vtx.offset_color = [
                        f32::from_bits(w1[5]).clamp(0.0, 1.0),
                        f32::from_bits(w1[6]).clamp(0.0, 1.0),
                        f32::from_bits(w1[7]).clamp(0.0, 1.0),
                        f32::from_bits(w1[4]).clamp(0.0, 1.0),
                    ];
                }
            }
            // Type 6: Textured, Floating Color, 16-bit UV
            6 => {
                let (u, v) = decode_uv16(w0[4]);
                vtx.u = u;
                vtx.v = v;
                vtx.base_color = [
                    f32::from_bits(w1[1]).clamp(0.0, 1.0),
                    f32::from_bits(w1[2]).clamp(0.0, 1.0),
                    f32::from_bits(w1[3]).clamp(0.0, 1.0),
                    f32::from_bits(w1[0]).clamp(0.0, 1.0),
                ];
                if self.current_global.offset_color || self.current_global.fog_mode() == 1 {
                    vtx.offset_color = [
                        f32::from_bits(w1[5]).clamp(0.0, 1.0),
                        f32::from_bits(w1[6]).clamp(0.0, 1.0),
                        f32::from_bits(w1[7]).clamp(0.0, 1.0),
                        f32::from_bits(w1[4]).clamp(0.0, 1.0),
                    ];
                }
            }
            // Type 11: Textured, Packed Color, 32-bit UV, Two-Volume
            11 => {
                vtx.u = f32::from_bits(w0[4]);
                vtx.v = f32::from_bits(w0[5]);
                vtx.base_color = decode_packed_argb(w0[6]);
                vtx.offset_color = decode_packed_argb(w0[7]);
                vtx.u1 = f32::from_bits(w1[0]);
                vtx.v1 = f32::from_bits(w1[1]);
                vtx.base_color_1 = decode_packed_argb(w1[2]);
                vtx.offset_color_1 = decode_packed_argb(w1[3]);
            }
            // Type 12: Textured, Packed Color, 16-bit UV, Two-Volume
            12 => {
                let (u0, v0) = decode_uv16(w0[4]);
                let (u1, v1) = decode_uv16(w1[0]);
                vtx.u = u0;
                vtx.v = v0;
                vtx.base_color = decode_packed_argb(w0[6]);
                vtx.offset_color = decode_packed_argb(w0[7]);
                vtx.u1 = u1;
                vtx.v1 = v1;
                vtx.base_color_1 = decode_packed_argb(w1[2]);
                vtx.offset_color_1 = decode_packed_argb(w1[3]);
            }
            // Type 13: Textured, Intensity, 32-bit UV, Two-Volume
            13 => {
                vtx.u = f32::from_bits(w0[4]);
                vtx.v = f32::from_bits(w0[5]);
                vtx.base_color =
                    scale_intensity(self.current_global.face_color_0, f32::from_bits(w0[6]));
                vtx.offset_color =
                    scale_intensity(self.current_global.offset_color_0, f32::from_bits(w0[7]));
                vtx.u1 = f32::from_bits(w1[0]);
                vtx.v1 = f32::from_bits(w1[1]);
                vtx.base_color_1 =
                    scale_intensity(self.current_global.face_color_1, f32::from_bits(w1[2]));
                vtx.offset_color_1 =
                    scale_intensity(self.current_global.offset_color_0, f32::from_bits(w1[3]));
            }
            // Type 14: Textured, Intensity, 16-bit UV, Two-Volume
            14 => {
                let (u0, v0) = decode_uv16(w0[4]);
                let (u1, v1) = decode_uv16(w1[0]);
                vtx.u = u0;
                vtx.v = v0;
                vtx.base_color =
                    scale_intensity(self.current_global.face_color_0, f32::from_bits(w0[6]));
                vtx.offset_color =
                    scale_intensity(self.current_global.offset_color_0, f32::from_bits(w0[7]));
                vtx.u1 = u1;
                vtx.v1 = v1;
                vtx.base_color_1 =
                    scale_intensity(self.current_global.face_color_1, f32::from_bits(w1[2]));
                vtx.offset_color_1 =
                    scale_intensity(self.current_global.offset_color_0, f32::from_bits(w1[3]));
            }
            _ => {}
        }

        self.total_vertices_parsed = self.total_vertices_parsed.wrapping_add(1);
        self.push_strip_vertex(vtx, end_of_strip);
    }

    fn push_strip_vertex(&mut self, vtx: TaVertex, end_of_strip: bool) {
        if self.strip_count == 0 {
            self.strip_v0 = vtx;
            self.strip_count = 1;
        } else if self.strip_count == 1 {
            self.strip_v1 = vtx;
            self.strip_count = 2;
        } else {
            let tri_index = self.strip_count - 2;
            // Alternate strip winding so culling orientation stays consistent along the strip.
            let tri = if (tri_index & 1) == 0 {
                [self.strip_v0, self.strip_v1, vtx]
            } else {
                [self.strip_v1, self.strip_v0, vtx]
            };
            self.push_triangle(tri);
            self.strip_v0 = self.strip_v1;
            self.strip_v1 = vtx;
            self.strip_count += 1;
        }
        // `group_en` + `strip_len` is only a hardware Object-List tiling/splitting hint:
        // the TA breaks long strips into sub-chunks in VRAM by duplicating the shared edge,
        // without terminating the guest's strip. A strip ends only on `EndOfStrip` (bit 28)
        // or a new Global Parameter / EndOfList packet.
        if end_of_strip {
            self.strip_count = 0;
        }
    }

    fn push_triangle(&mut self, verts: [TaVertex; 3]) {
        let target = match self.current_global.list_type {
            ListType::Opaque => &mut self.opaque,
            ListType::Translucent => &mut self.translucent,
            ListType::PunchThrough => &mut self.punch_through,
            ListType::OpaqueModifierVolume | ListType::TranslucentModifierVolume => return,
        };
        if target.len() >= MAX_TA_TRIANGLES {
            return;
        }
        let order = self.submit_seq;
        self.submit_seq = self.submit_seq.wrapping_add(1);
        target.push(TaTriangle {
            global: self.current_global,
            verts,
            user_clip: self.user_clip,
            submit_order: order,
        });
    }
}

// ---- Clean-Room TA Packet Encoding Helpers ----

/// Builds a 32-byte TA End-of-List (`0x00`) packet.
#[inline]
pub const fn ta_cmd_end_of_list() -> [u32; 8] {
    [0; 8]
}

/// Builds a 32-byte TA User Tile Clip (`0x01`) packet (`xmin..=xmax`, `ymin..=ymax` in 32px tiles).
#[inline]
pub const fn ta_cmd_user_tile_clip(xmin: u32, ymin: u32, xmax: u32, ymax: u32) -> [u32; 8] {
    [
        1 << 29,
        0,
        0,
        0,
        xmin & 0x3F,
        ymin & 0x0F,
        xmax & 0x3F,
        ymax & 0x0F,
    ]
}

/// Builds a 32-byte TA Object List Set (`0x02`) packet.
#[inline]
pub const fn ta_cmd_object_list_set(addr: u32) -> [u32; 8] {
    [2 << 29, 0, 0, 0, addr, 0, 0, 0]
}

/// Builds a 32-byte TA Polygon / Modifier Volume Global Parameter (`0x04`) packet.
#[inline]
pub const fn ta_cmd_polygon_global(
    para_ctrl_low: u32,
    list_type: ListType,
    isp_tsp: u32,
    tsp: u32,
    tcw: u32,
) -> [u32; 8] {
    let para_ctrl = (4 << 29) | ((list_type as u32) << 24) | (para_ctrl_low & 0x00FF_FFFF);
    [para_ctrl, isp_tsp, tsp, tcw, 0, 0, 0, 0]
}

/// Builds a 32-byte TA Sprite Global Parameter (`0x05`) packet.
#[inline]
pub const fn ta_cmd_sprite_global(
    para_ctrl_low: u32,
    list_type: ListType,
    isp_tsp: u32,
    tsp: u32,
    tcw: u32,
    base_argb: u32,
    offset_argb: u32,
) -> [u32; 8] {
    let para_ctrl = (5 << 29) | ((list_type as u32) << 24) | (para_ctrl_low & 0x00FF_FFFF);
    [para_ctrl, isp_tsp, tsp, tcw, base_argb, offset_argb, 0, 0]
}

/// Builds a 32-byte Vertex Parameter Type 0 (Non-textured, Packed ARGB) packet.
#[inline]
pub fn ta_vtx_type0(x: f32, y: f32, inv_w: f32, argb: u32, end_of_strip: bool) -> [u32; 8] {
    let ctrl = (7 << 29) | if end_of_strip { 1 << 28 } else { 0 };
    [ctrl, x.to_bits(), y.to_bits(), inv_w.to_bits(), 0, 0, argb, 0]
}

/// Builds a 32-byte Vertex Parameter Type 3 (Textured, Packed ARGB, 32-bit UV) packet.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn ta_vtx_type3(
    x: f32,
    y: f32,
    inv_w: f32,
    u: f32,
    v: f32,
    base_argb: u32,
    offset_argb: u32,
    end_of_strip: bool,
) -> [u32; 8] {
    let ctrl = (7 << 29) | if end_of_strip { 1 << 28 } else { 0 };
    [
        ctrl,
        x.to_bits(),
        y.to_bits(),
        inv_w.to_bits(),
        u.to_bits(),
        v.to_bits(),
        base_argb,
        offset_argb,
    ]
}

/// Builds a 64-byte (`[u32; 16]`) Vertex Parameter Type 17 (Modifier Volume Triangle) packet.
#[inline]
pub fn ta_vtx_type17_mv(
    a: [f32; 3],
    b: [f32; 3],
    c: [f32; 3],
    end_of_strip: bool,
) -> ([u32; 8], [u32; 8]) {
    let ctrl = (7 << 29) | if end_of_strip { 1 << 28 } else { 0 };
    let w0 = [
        ctrl,
        a[0].to_bits(),
        a[1].to_bits(),
        a[2].to_bits(),
        b[0].to_bits(),
        b[1].to_bits(),
        b[2].to_bits(),
        c[0].to_bits(),
    ];
    let w1 = [c[1].to_bits(), c[2].to_bits(), 0, 0, 0, 0, 0, 0];
    (w0, w1)
}
