// SPDX-License-Identifier: MIT
//! Locked `WGP1` Dual-Mode Emitter for Nintendo 64 RCP (`SHADER_N64_RDP`, raw pipeline ID `4`):
//! - `BindPipeline(pipeline, flags)`: bit 0 = WebGPU Compute LLE RDP preferred (`1`),
//!   bit 1 = VI AA/divot, bit 2 = VI gamma, bit 3 = 16:9 widescreen.
//! - **HLE vertex/fragment draw stream** (always emitted for HLE & WebGL2 fallback):
//!   - `48`-byte vertex stride (`12 × f32` LE: `pos: vec4`, `color: vec4`, `uv: vec2`, `fog_z: vec2`)
//!   - `SetUniforms(slot = 0)` (`96` bytes LE: `prim_color`, `env_color`, `fog_color`, `blend_color`,
//!     `combine_regs: [combine_hi, combine_lo, other_hi, other_lo]`, `vi_flags: [fb_w, fb_h, tex_flags, vi_ctrl]`)
//!   - `UploadTexture` / `BindTexture` / `UploadVertices` / `UploadIndices` / `DrawIndexed`
//!     / `BindVirtualRtt` / `CaptureVirtualRtt`
//! - **WebGPU Compute Parallel LLE RDP payload**:
//!   - `SetUniforms(slot = 4)` with 32-byte header `[magic = 0x31504452 ("RDP1"), cmd_count,
//!     fb_width, fb_height, fb_origin, fb_format_size, zb_origin, flags]` + `cmd_count × [hi, lo]`
//!   - `SetUniforms(slot = 5)` carrying the `4096`-byte TMEM snapshot whenever TMEM changed.

use alloc::collections::BTreeMap;
use alloc::vec::Vec;

#[cfg(feature = "serde")]
use serde::{Deserialize, Serialize};

use wasmulator_core_api::{GpuCommandBuffer, ShaderPipelineId};

use crate::memory::RDRAM_ADDR_MASK;
use crate::rdp::tmem::TMEM_BYTES;
use crate::rdp::Rdp;

/// Reserved `ShaderPipelineId` raw value for `SHADER_N64_RDP` (`docs/systems/n64.md`).
pub const N64_RDP_PIPELINE_RAW: u16 = 4;
/// Locked `SHADER_N64_RDP` vertex stride in bytes (`12 × f32 LE = 48 bytes`).
pub const SHADER_N64_RDP_VERTEX_STRIDE: u16 = 48;
/// Locked `SHADER_N64_RDP` Uniform Slot 0 payload length (`96 bytes LE`).
pub const SHADER_N64_RDP_UNIFORM_SLOT0_BYTES: usize = 96;
/// Locked `SetUniforms(slot = 4)` magic header for WebGPU Compute LLE RDP (`"RDP1"` LE).
pub const N64_COMPUTE_LLE_MAGIC: u32 = 0x3150_4452;
/// `SetUniforms` slot carrying the `"RDP1"` Compute LLE RDP header & raw 64-bit command stream.
pub const N64_COMPUTE_LLE_UNIFORM_SLOT: u32 = 4;
/// `SetUniforms` slot carrying `K × 4096`-byte TMEM snapshots (`K >= 1`).
pub const N64_COMPUTE_TMEM_UNIFORM_SLOT: u32 = 5;
/// Maximum unique `4096`-byte TMEM snapshots deduplicated per frame (`128 × 4 KiB = 512 KiB`).
pub const MAX_TMEM_SNAPSHOTS: usize = 128;
/// Upper 16-bit tag of the locked 64-bit Nop TMEM-select marker (`hi = 0x0054_0000 | (snap_idx & 0xFFFF)`).
pub const N64_TMEM_SELECT_NOP_HI_TAG: u32 = 0x0054_0000;
/// Lower 32-bit magic of the locked 64-bit Nop TMEM-select marker (`"TMEM"` BE = `0x544D_454D`).
pub const N64_TMEM_SELECT_NOP_LO_MAGIC: u32 = 0x544D_454D;
/// Header size in bytes for `SetUniforms(slot = 4)` (`8 × u32 LE = 32 bytes`).
pub const N64_COMPUTE_LLE_HEADER_BYTES: usize = 32;

/// Encodes the locked 64-bit Nop TMEM-select marker emitted into `"RDP1"` right after
/// `LoadTlut` (`0x30`), `LoadBlock` (`0x33`), or `LoadTile` (`0x34`):
/// `hi = 0x0054_0000 | (snap_idx & 0xFFFF)`, `lo = 0x544D_454D` (`"TMEM"`).
#[inline]
pub const fn encode_tmem_select_nop(snap_idx: u16) -> u64 {
    let hi = N64_TMEM_SELECT_NOP_HI_TAG | (snap_idx as u32);
    ((hi as u64) << 32) | (N64_TMEM_SELECT_NOP_LO_MAGIC as u64)
}
/// `DrawIndexed` triangle-list topology code.
pub const TOPOLOGY_TRIANGLE_LIST: u32 = 3;
/// `UploadIndices` format codes.
pub const INDEX_FORMAT_U16: u16 = 0;
pub const INDEX_FORMAT_U32: u16 = 1;
/// `UploadTexture` format code for decoded RGBA8888 texels.
pub const TEX_FORMAT_RGBA8888: u16 = 0;
/// `CaptureVirtualRtt` flag bit requesting async 1-frame CPU readback.
pub const CAPTURE_RTT_FLAG_ASYNC_CPU_READBACK: u16 = 0x0100;
/// Maximum tracked Virtual RDRAM RTT slots (`render_target_id = 1..=8`).
pub const MAX_VIRTUAL_RTTS: usize = 8;

/// Safe per-frame limits to prevent unbounded allocations in WASM.
pub const MAX_FRAME_VERTICES: usize = 262_144;
pub const MAX_FRAME_INDICES: usize = 786_432;
pub const MAX_FRAME_BATCHES: usize = 4_096;

/// `BindPipeline(pipeline, flags)` bit definitions (locked with `apps/web`).
pub mod pipeline_flags {
    /// Bit 0: WebGPU Compute Parallel LLE RDP preferred (`1`).
    pub const COMPUTE_LLE_PREFERRED: u16 = 1 << 0;
    /// Bit 1: Video Interface (VI) anti-aliasing & divot filter enabled.
    pub const VI_AA_DIVOT: u16 = 1 << 1;
    /// Bit 2: Video Interface (VI) hardware gamma correction enabled.
    pub const VI_GAMMA: u16 = 1 << 2;
    /// Bit 3: Optional 16:9 widescreen aspect hack (off by default).
    pub const WIDESCREEN_16_9: u16 = 1 << 3;
}

/// Slot 0 `vi_flags[2]` (`tex_flags` packed as exact integer `f32`) bit definitions.
pub mod tex_flags {
    pub const TEXTURED: u32 = 1 << 0;
    pub const CLAMP_S: u32 = 1 << 1;
    pub const CLAMP_T: u32 = 1 << 2;
    pub const MIRROR_S: u32 = 1 << 3;
    pub const MIRROR_T: u32 = 1 << 4;
    pub const BILINEAR: u32 = 1 << 5;
    pub const FOG_ENABLE: u32 = 1 << 6;
}

/// Slot 0 `vi_flags[3]` (`vi_ctrl` packed as exact integer `f32`) bit definitions.
pub mod vi_ctrl_bits {
    pub const AA_DIVOT: u32 = 1 << 0;
    pub const GAMMA: u32 = 1 << 1;
    pub const WIDESCREEN_16_9: u32 = 1 << 2;
    pub const INTERNAL_SCALE_SHIFT: u32 = 8;
}

/// Slot 4 `"RDP1"` header `flags` bit definitions.
pub mod compute_header_flags {
    pub const SCALE_MASK: u32 = 0x0F;
    pub const TMEM_DIRTY: u32 = 1 << 4;
    pub const ZBUF_ENABLE: u32 = 1 << 5;
}

/// `UploadTexture` sampling flag bits (locked bit-for-bit with Slot 0 `tex_flags` / `N64_TEX_FLAG`).
pub mod tex_upload_flags {
    pub const TEXTURED: u16 = 1 << 0;
    pub const CLAMP_S: u16 = 1 << 1;
    pub const CLAMP_T: u16 = 1 << 2;
    pub const MIRROR_S: u16 = 1 << 3;
    pub const MIRROR_T: u16 = 1 << 4;
    pub const BILINEAR: u16 = 1 << 5;
}

/// Clamps N64 internal resolution scaling to `1..=4`.
#[inline]
pub const fn clamp_internal_scale(scale: u8) -> u8 {
    if scale < 1 {
        1
    } else if scale > 4 {
        4
    } else {
        scale
    }
}

/// Presentation & dual-mode configuration forwarded into `BindPipeline`, Slot 0, and Slot 4.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct N64VideoConfig {
    /// Prefer WebGPU Compute Parallel LLE RDP (`BindPipeline` bit 0).
    pub prefer_compute_lle: bool,
    /// VI AA / divot filter (`BindPipeline` bit 1).
    pub vi_aa_divot: bool,
    /// VI gamma correction (`BindPipeline` bit 2).
    pub vi_gamma: bool,
    /// Optional 16:9 widescreen mode (`BindPipeline` bit 3, off by default).
    pub widescreen_16_9: bool,
    /// Internal scaling factor `1..=4`.
    pub internal_scale: u8,
    /// Active VI output height (used for viewport & Slot 4 `fb_height`; defaults to `240`).
    pub vi_height: u16,
}

impl Default for N64VideoConfig {
    fn default() -> Self {
        Self {
            prefer_compute_lle: true,
            vi_aa_divot: true,
            vi_gamma: false,
            widescreen_16_9: false,
            internal_scale: 1,
            vi_height: 240,
        }
    }
}

impl N64VideoConfig {
    /// Packs `BindPipeline` `flags` word (bits `0..=3`).
    #[inline]
    pub const fn bind_pipeline_flags(&self) -> u16 {
        (if self.prefer_compute_lle {
            pipeline_flags::COMPUTE_LLE_PREFERRED
        } else {
            0
        }) | (if self.vi_aa_divot {
            pipeline_flags::VI_AA_DIVOT
        } else {
            0
        }) | (if self.vi_gamma {
            pipeline_flags::VI_GAMMA
        } else {
            0
        }) | (if self.widescreen_16_9 {
            pipeline_flags::WIDESCREEN_16_9
        } else {
            0
        })
    }

    /// Packs Slot 0 `vi_flags[3]` (`vi_ctrl`) integer bitmask.
    #[inline]
    pub const fn vi_ctrl_bits(&self) -> u32 {
        let scale = clamp_internal_scale(self.internal_scale) as u32;
        (if self.vi_aa_divot {
            vi_ctrl_bits::AA_DIVOT
        } else {
            0
        }) | (if self.vi_gamma {
            vi_ctrl_bits::GAMMA
        } else {
            0
        }) | (if self.widescreen_16_9 {
            vi_ctrl_bits::WIDESCREEN_16_9
        } else {
            0
        }) | (scale << vi_ctrl_bits::INTERNAL_SCALE_SHIFT)
    }
}

/// One locked `48`-byte (`12 × f32` LE) `SHADER_N64_RDP` HLE vertex.
#[derive(Copy, Clone, Debug, Default, PartialEq)]
pub struct N64RdpVertex {
    /// `0..16`: OpenGL-style clip-space position (`x, y, z ∈ [-w, w]`, `w > 0`).
    pub pos: [f32; 4],
    /// `16..32`: Vertex shade/fill RGBA in `[0, 1]`.
    pub color: [f32; 4],
    /// `32..40`: Normalized texture coordinates `(u, v)`.
    pub uv: [f32; 2],
    /// `40..48`: `[fog_factor (0..1), prim_lod_frac (0..1)]`.
    pub fog_z: [f32; 2],
}

impl N64RdpVertex {
    /// Appends this vertex as exactly `48` little-endian bytes (`12 × f32` LE).
    #[inline]
    pub fn write_le_bytes(&self, out: &mut Vec<u8>) {
        for &v in &self.pos {
            out.extend_from_slice(&v.to_bits().to_le_bytes());
        }
        for &v in &self.color {
            out.extend_from_slice(&v.to_bits().to_le_bytes());
        }
        for &v in &self.uv {
            out.extend_from_slice(&v.to_bits().to_le_bytes());
        }
        for &v in &self.fog_z {
            out.extend_from_slice(&v.to_bits().to_le_bytes());
        }
    }

    /// Decodes one `48`-byte little-endian `SHADER_N64_RDP` vertex slice.
    pub fn from_le_bytes(bytes: &[u8]) -> Option<Self> {
        if bytes.len() < SHADER_N64_RDP_VERTEX_STRIDE as usize {
            return None;
        }
        let rd = |off: usize| -> f32 {
            f32::from_bits(u32::from_le_bytes([
                bytes[off],
                bytes[off + 1],
                bytes[off + 2],
                bytes[off + 3],
            ]))
        };
        Some(Self {
            pos: [rd(0), rd(4), rd(8), rd(12)],
            color: [rd(16), rd(20), rd(24), rd(28)],
            uv: [rd(32), rd(36)],
            fog_z: [rd(40), rd(44)],
        })
    }
}

/// Decoded snapshot of the locked `96`-byte `SetUniforms(slot = 0)` payload.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct N64UniformSlot0 {
    pub prim_color: [f32; 4],
    pub env_color: [f32; 4],
    pub fog_color: [f32; 4],
    pub blend_color: [f32; 4],
    pub combine_regs: [u32; 4],
    pub vi_flags: [f32; 4],
}

impl N64UniformSlot0 {
    /// Builds Slot 0 uniforms directly from current [`Rdp`] state and [`N64VideoConfig`].
    pub fn from_rdp(
        rdp: &Rdp,
        cfg: &N64VideoConfig,
        textured: bool,
        tile_idx: u8,
        fog_enable: bool,
    ) -> Self {
        let norm4 = |c: [u8; 4]| -> [f32; 4] {
            [
                c[0] as f32 / 255.0,
                c[1] as f32 / 255.0,
                c[2] as f32 / 255.0,
                c[3] as f32 / 255.0,
            ]
        };
        let tile = &rdp.tiles[(tile_idx & 7) as usize];
        let tflags: u32 = (if textured { tex_flags::TEXTURED } else { 0 })
            | (if tile.clamp_s { tex_flags::CLAMP_S } else { 0 })
            | (if tile.clamp_t { tex_flags::CLAMP_T } else { 0 })
            | (if tile.mirror_s { tex_flags::MIRROR_S } else { 0 })
            | (if tile.mirror_t { tex_flags::MIRROR_T } else { 0 })
            | (if rdp.other_modes.bilinear() {
                tex_flags::BILINEAR
            } else {
                0
            })
            | (if fog_enable { tex_flags::FOG_ENABLE } else { 0 });

        let fb_w = (rdp.color_image.width as f32).max(1.0);
        let fb_h = (cfg.vi_height as f32).max(1.0);

        Self {
            prim_color: norm4(rdp.colors.prim_color),
            env_color: norm4(rdp.colors.env_color),
            fog_color: norm4(rdp.colors.fog_color),
            blend_color: norm4(rdp.colors.blend_color),
            combine_regs: [
                rdp.combine.hi,
                rdp.combine.lo,
                rdp.other_modes.hi,
                rdp.other_modes.lo,
            ],
            vi_flags: [fb_w, fb_h, tflags as f32, cfg.vi_ctrl_bits() as f32],
        }
    }

    /// Encodes into the locked `96`-byte little-endian wire layout.
    pub fn to_le_bytes(&self) -> [u8; SHADER_N64_RDP_UNIFORM_SLOT0_BYTES] {
        let mut out = [0u8; SHADER_N64_RDP_UNIFORM_SLOT0_BYTES];
        let write_f4 = |dst: &mut [u8], off: usize, v: [f32; 4]| {
            for (i, &f) in v.iter().enumerate() {
                dst[off + i * 4..off + i * 4 + 4].copy_from_slice(&f.to_bits().to_le_bytes());
            }
        };
        write_f4(&mut out, 0, self.prim_color);
        write_f4(&mut out, 16, self.env_color);
        write_f4(&mut out, 32, self.fog_color);
        write_f4(&mut out, 48, self.blend_color);
        for (i, &u) in self.combine_regs.iter().enumerate() {
            out[64 + i * 4..64 + i * 4 + 4].copy_from_slice(&u.to_le_bytes());
        }
        write_f4(&mut out, 80, self.vi_flags);
        out
    }

    /// Decodes from a `96`-byte little-endian slice.
    pub fn from_le_bytes(bytes: &[u8]) -> Option<Self> {
        if bytes.len() < SHADER_N64_RDP_UNIFORM_SLOT0_BYTES {
            return None;
        }
        let ru = |off: usize| -> u32 {
            u32::from_le_bytes([bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]])
        };
        let rf = |off: usize| -> f32 { f32::from_bits(ru(off)) };
        Some(Self {
            prim_color: [rf(0), rf(4), rf(8), rf(12)],
            env_color: [rf(16), rf(20), rf(24), rf(28)],
            fog_color: [rf(32), rf(36), rf(40), rf(44)],
            blend_color: [rf(48), rf(52), rf(56), rf(60)],
            combine_regs: [ru(64), ru(68), ru(72), ru(76)],
            vi_flags: [rf(80), rf(84), rf(88), rf(92)],
        })
    }
}

/// Decoded header for `SetUniforms(slot = 4)` WebGPU Compute Parallel LLE RDP payload (`32` bytes).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct N64ComputeLleHeader {
    pub magic: u32,
    pub cmd_count: u32,
    pub fb_width: u32,
    pub fb_height: u32,
    pub fb_origin: u32,
    pub fb_format_size: u32,
    pub zb_origin: u32,
    pub flags: u32,
}

impl N64ComputeLleHeader {
    /// Encodes this header into `32` little-endian bytes.
    pub fn to_le_bytes(&self) -> [u8; N64_COMPUTE_LLE_HEADER_BYTES] {
        let mut out = [0u8; N64_COMPUTE_LLE_HEADER_BYTES];
        out[0..4].copy_from_slice(&self.magic.to_le_bytes());
        out[4..8].copy_from_slice(&self.cmd_count.to_le_bytes());
        out[8..12].copy_from_slice(&self.fb_width.to_le_bytes());
        out[12..16].copy_from_slice(&self.fb_height.to_le_bytes());
        out[16..20].copy_from_slice(&self.fb_origin.to_le_bytes());
        out[20..24].copy_from_slice(&self.fb_format_size.to_le_bytes());
        out[24..28].copy_from_slice(&self.zb_origin.to_le_bytes());
        out[28..32].copy_from_slice(&self.flags.to_le_bytes());
        out
    }

    /// Decodes a `32`-byte `"RDP1"` header slice.
    pub fn from_le_bytes(bytes: &[u8]) -> Option<Self> {
        if bytes.len() < N64_COMPUTE_LLE_HEADER_BYTES {
            return None;
        }
        let ru = |off: usize| -> u32 {
            u32::from_le_bytes([bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]])
        };
        let magic = ru(0);
        if magic != N64_COMPUTE_LLE_MAGIC {
            return None;
        }
        Some(Self {
            magic,
            cmd_count: ru(4),
            fb_width: ru(8),
            fb_height: ru(12),
            fb_origin: ru(16),
            fb_format_size: ru(20),
            zb_origin: ru(24),
            flags: ru(28),
        })
    }
}

/// Decoded RGBA8888 texture cached by `xxhash64` content key (deterministic `BTreeMap`, `no_std`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CachedTexture {
    pub width: u16,
    pub height: u16,
    pub flags: u16,
    pub content_hash: u64,
    pub rgba: Vec<u8>,
    pub uploaded: bool,
}

/// Deterministic content-hash texture cache (host-only transient state).
#[derive(Clone, Debug, Default)]
pub struct TextureCache {
    entries: BTreeMap<u64, CachedTexture>,
}

impl TextureCache {
    pub fn new() -> Self {
        Self {
            entries: BTreeMap::new(),
        }
    }

    pub fn clear(&mut self) {
        self.entries.clear();
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Registers a decoded RGBA8888 texture, returning its content hash and whether it needs upload.
    pub fn insert_or_get(
        &mut self,
        width: u16,
        height: u16,
        flags: u16,
        content_hash: u64,
        rgba: Vec<u8>,
    ) -> u64 {
        self.entries.entry(content_hash).or_insert_with(|| CachedTexture {
            width,
            height,
            flags,
            content_hash,
            rgba,
            uploaded: false,
        });
        content_hash
    }

    /// Marks `content_hash` uploaded and returns a reference to the cached entry if not yet uploaded.
    pub fn take_pending_upload(&mut self, content_hash: u64) -> Option<&CachedTexture> {
        let entry = self.entries.get_mut(&content_hash)?;
        if entry.uploaded {
            None
        } else {
            entry.uploaded = true;
            Some(entry)
        }
    }
}

/// One Virtual RDRAM render-target slot (`render_target_id = 1..=8`).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct VirtualRttSlot {
    pub id: u32,
    pub dram_addr: u32,
    pub width: u16,
    pub height: u16,
    pub active: bool,
    pub dirty: bool,
    pub readback_requested: bool,
    pub last_used_seq: u64,
}

/// Tracks offscreen RDRAM color targets (`render_target_id = 1..=8`) vs primary VI target (`0`).
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct VirtualRttTracker {
    pub primary_fb_addr: u32,
    slots: [VirtualRttSlot; MAX_VIRTUAL_RTTS],
    use_seq: u64,
}

impl Default for VirtualRttTracker {
    fn default() -> Self {
        Self::new(0)
    }
}

impl VirtualRttTracker {
    pub fn new(primary_fb_addr: u32) -> Self {
        let mut slots = [VirtualRttSlot::default(); MAX_VIRTUAL_RTTS];
        for (i, slot) in slots.iter_mut().enumerate() {
            slot.id = (i + 1) as u32;
        }
        Self {
            primary_fb_addr,
            slots,
            use_seq: 0,
        }
    }

    pub fn reset(&mut self, primary_fb_addr: u32) {
        *self = Self::new(primary_fb_addr);
    }

    /// Resolves `color_image.dram_addr` to `0` (primary) or `1..=8` (Virtual RTT slot).
    pub fn resolve_target(&mut self, dram_addr: u32, width: u16, height: u16) -> u32 {
        if dram_addr == self.primary_fb_addr {
            return 0;
        }
        self.use_seq = self.use_seq.wrapping_add(1);
        let seq = self.use_seq;
        let w = width.clamp(1, 640);
        let h = height.clamp(1, 480);

        for s in &mut self.slots {
            if s.active && s.dram_addr == dram_addr {
                s.width = w;
                s.height = h;
                s.dirty = true;
                s.last_used_seq = seq;
                return s.id;
            }
        }

        let mut chosen = 0usize;
        let mut oldest = u64::MAX;
        for (i, s) in self.slots.iter().enumerate() {
            if !s.active {
                chosen = i;
                break;
            }
            if s.last_used_seq < oldest {
                oldest = s.last_used_seq;
                chosen = i;
            }
        }
        let s = &mut self.slots[chosen];
        s.dram_addr = dram_addr;
        s.width = w;
        s.height = h;
        s.active = true;
        s.dirty = true;
        s.readback_requested = false;
        s.last_used_seq = seq;
        s.id
    }

    /// Returns `Some(rtt_id)` if `tex_dram_addr` matches an active Virtual RTT framebuffer.
    #[inline]
    pub fn find_rtt_for_texture(&self, tex_dram_addr: u32) -> Option<u32> {
        for s in &self.slots {
            if s.active && s.dram_addr == tex_dram_addr {
                return Some(s.id);
            }
        }
        None
    }

    /// Marks the Virtual RTT slot containing `dram_addr` for async 1-frame CPU readback.
    pub fn request_cpu_readback(&mut self, dram_addr: u32) -> Option<u32> {
        for s in &mut self.slots {
            if !s.active {
                continue;
            }
            let span = (s.width as u32) * (s.height as u32) * 2;
            if dram_addr >= s.dram_addr && dram_addr < s.dram_addr.saturating_add(span.max(1)) {
                s.readback_requested = true;
                return Some(s.id);
            }
        }
        None
    }

    /// Consumes capture metadata `(flags, w, h)` for `rtt_id` (`1..=8`).
    pub fn take_capture_params(&mut self, rtt_id: u32) -> Option<(u16, u16, u16)> {
        if !(1..=MAX_VIRTUAL_RTTS as u32).contains(&rtt_id) {
            return None;
        }
        let s = &mut self.slots[(rtt_id - 1) as usize];
        if !s.active {
            return None;
        }
        let flags = if s.readback_requested {
            CAPTURE_RTT_FLAG_ASYNC_CPU_READBACK
        } else {
            0
        };
        s.dirty = false;
        s.readback_requested = false;
        Some((flags, s.width, s.height))
    }

    /// Deactivates any Virtual RTT slot matching `dram_addr` (used when remapping a
    /// misclassified primary framebuffer address back to `render_target_id = 0`).
    pub fn deactivate_addr(&mut self, dram_addr: u32) -> Option<u32> {
        for s in &mut self.slots {
            if s.active && s.dram_addr == dram_addr {
                s.active = false;
                s.dirty = false;
                s.readback_requested = false;
                return Some(s.id);
            }
        }
        None
    }

    #[inline]
    pub fn slots(&self) -> &[VirtualRttSlot; MAX_VIRTUAL_RTTS] {
        &self.slots
    }
}

/// One recorded HLE draw batch (shares uniform/scissor/texture state across its triangle list).
#[derive(Clone, Debug)]
pub struct RdpDrawBatch {
    pub render_target_id: u32,
    pub color_dram_addr: u32,
    pub first_index: u32,
    pub index_count: u32,
    pub scissor: [u16; 4],
    pub uniform_slot0: [u8; SHADER_N64_RDP_UNIFORM_SLOT0_BYTES],
    pub texture_hash: Option<u64>,
    pub virtual_rtt_bind: Option<u32>,
}

/// Staging buffer collecting HLE vertices, indices, and draw batches for one frame.
#[derive(Clone, Debug, Default)]
pub struct RdpFrame {
    pub vertices: Vec<N64RdpVertex>,
    pub indices: Vec<u32>,
    pub batches: Vec<RdpDrawBatch>,
    pub pending_textures: Vec<(u16, u16, u16, u64, Vec<u8>)>,
    pub video_cfg: N64VideoConfig,
    pub rtt_tracker: VirtualRttTracker,
}

impl RdpFrame {
    pub fn with_capacity(verts: usize, indices: usize) -> Self {
        Self {
            vertices: Vec::with_capacity(verts),
            indices: Vec::with_capacity(indices),
            batches: Vec::with_capacity(64),
            pending_textures: Vec::new(),
            video_cfg: N64VideoConfig::default(),
            rtt_tracker: VirtualRttTracker::new(0),
        }
    }

    pub fn clear(&mut self) {
        self.vertices.clear();
        self.indices.clear();
        self.batches.clear();
        self.pending_textures.clear();
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.batches.is_empty()
    }

    /// Appends one triangle (`3` vertices) with current RDP state into the HLE draw stream.
    pub fn push_triangle(
        &mut self,
        rdp: &Rdp,
        textured: bool,
        tile_idx: u8,
        verts: [N64RdpVertex; 3],
    ) {
        self.push_prim_indexed(rdp, textured, tile_idx, false, &verts, &[0, 1, 2]);
    }

    /// Appends one quad (`4` vertices, `6` indices = 2 triangles) into the HLE draw stream.
    pub fn push_quad(
        &mut self,
        rdp: &Rdp,
        textured: bool,
        tile_idx: u8,
        verts: [N64RdpVertex; 4],
    ) {
        self.push_prim_indexed(rdp, textured, tile_idx, false, &verts, &[0, 1, 2, 0, 2, 3]);
    }

    /// Appends a triangle list with explicit fog toggle into the HLE frame stream.
    pub fn push_prim_indexed(
        &mut self,
        rdp: &Rdp,
        textured: bool,
        tile_idx: u8,
        fog_enable: bool,
        verts: &[N64RdpVertex],
        local_indices: &[u32],
    ) {
        if self.vertices.len() + verts.len() > MAX_FRAME_VERTICES
            || self.indices.len() + local_indices.len() > MAX_FRAME_INDICES
            || self.batches.len() >= MAX_FRAME_BATCHES
        {
            return;
        }

        let fb_w = rdp.color_image.width.max(1);
        let fb_h = self.video_cfg.vi_height.max(1);
        let color_dram_addr = rdp.color_image.dram_addr & RDRAM_ADDR_MASK;
        let rt_id = self
            .rtt_tracker
            .resolve_target(color_dram_addr, fb_w, fb_h);

        let mut virtual_rtt_bind = None;
        let mut texture_hash = None;
        if textured {
            if let Some(src_rtt) = self
                .rtt_tracker
                .find_rtt_for_texture(rdp.texture_image.dram_addr)
            {
                virtual_rtt_bind = Some(src_rtt);
            } else {
                let tile = &rdp.tiles[(tile_idx & 7) as usize];
                let up_flags: u16 = tex_upload_flags::TEXTURED
                    | (if tile.clamp_s {
                        tex_upload_flags::CLAMP_S
                    } else {
                        0
                    })
                    | (if tile.clamp_t {
                        tex_upload_flags::CLAMP_T
                    } else {
                        0
                    })
                    | (if tile.mirror_s {
                        tex_upload_flags::MIRROR_S
                    } else {
                        0
                    })
                    | (if tile.mirror_t {
                        tex_upload_flags::MIRROR_T
                    } else {
                        0
                    })
                    | (if rdp.other_modes.bilinear() {
                        tex_upload_flags::BILINEAR
                    } else {
                        0
                    });
                let (tw, th, hash, rgba) = rdp.tmem.decode_tile_rgba8888(
                    tile,
                    rdp.other_modes.tlut_en(),
                    rdp.other_modes.tlut_ia16(),
                    &rdp.convert,
                    up_flags,
                );
                texture_hash = Some(hash);
                if !self.pending_textures.iter().any(|t| t.3 == hash) {
                    self.pending_textures.push((tw, th, up_flags, hash, rgba));
                }
            }
        }

        let uniform = N64UniformSlot0::from_rdp(rdp, &self.video_cfg, textured, tile_idx, fog_enable)
            .to_le_bytes();
        let sx = rdp.scissor.min_x().clamp(0, fb_w as i32) as u16;
        let sy = rdp.scissor.min_y().clamp(0, fb_h as i32) as u16;
        let sw = (rdp.scissor.max_x() - sx as i32).clamp(1, fb_w as i32) as u16;
        let sh = (rdp.scissor.max_y() - sy as i32).clamp(1, fb_h as i32) as u16;
        let scissor = [sx, sy, sw, sh];

        let base_v = self.vertices.len() as u32;
        let first_idx = self.indices.len() as u32;
        self.vertices.extend_from_slice(verts);
        for &li in local_indices {
            self.indices.push(base_v + li);
        }

        // Coalesce consecutive batches with identical pipeline/uniform/texture/scissor/RT state.
        if let Some(last) = self.batches.last_mut() {
            if last.render_target_id == rt_id
                && last.color_dram_addr == color_dram_addr
                && last.scissor == scissor
                && last.uniform_slot0 == uniform
                && last.texture_hash == texture_hash
                && last.virtual_rtt_bind == virtual_rtt_bind
            {
                last.index_count += local_indices.len() as u32;
                return;
            }
        }

        self.batches.push(RdpDrawBatch {
            render_target_id: rt_id,
            color_dram_addr,
            first_index: first_idx,
            index_count: local_indices.len() as u32,
            scissor,
            uniform_slot0: uniform,
            texture_hash,
            virtual_rtt_bind,
        });
    }
}

/// Deterministic `WGP1` Dual-Mode Emitter producing BOTH:
/// 1. WebGPU Compute Parallel LLE RDP payloads (`SetUniforms(slot = 4)` `"RDP1"` + `slot = 5` TMEM), AND
/// 2. HLE vertex/fragment draw streams (`48`-byte vertices, `96`-byte `slot = 0` uniforms, textures,
///    `DrawIndexed`, Virtual RTTs) for WebGPU HLE & approximate WebGL2 fallback.
#[derive(Clone, Debug, Default)]
pub struct Wgp1Emitter {
    scratch_vtx: Vec<u8>,
    scratch_idx: Vec<u8>,
    scratch_slot4: Vec<u8>,
    scratch_slot5: Vec<u8>,
}

impl Wgp1Emitter {
    pub fn new() -> Self {
        Self {
            scratch_vtx: Vec::with_capacity(1024 * SHADER_N64_RDP_VERTEX_STRIDE as usize),
            scratch_idx: Vec::with_capacity(2048 * 2),
            scratch_slot4: Vec::with_capacity(1024),
            scratch_slot5: Vec::with_capacity(TMEM_BYTES * 4),
        }
    }

    /// Encodes the locked `SetUniforms(slot = 4)` `"RDP1"` WebGPU Compute Parallel LLE payload
    /// (`32`-byte header + `cmd_count × [hi: u32 LE, lo: u32 LE]`).
    pub fn encode_compute_lle_payload(
        rdp: &Rdp,
        cfg: &N64VideoConfig,
        out: &mut Vec<u8>,
    ) -> N64ComputeLleHeader {
        let scale = clamp_internal_scale(cfg.internal_scale) as u32;
        let zb_origin = if rdp.z_image_addr != 0 {
            rdp.z_image_addr
        } else {
            rdp.frame_z_image_addr
        };
        let color_img = if zb_origin != 0 && rdp.color_image.dram_addr == zb_origin {
            rdp.frame_non_z_color_image
                .filter(|c| c.dram_addr != zb_origin)
                .unwrap_or(rdp.color_image)
        } else {
            rdp.color_image
        };
        let flags = (scale & compute_header_flags::SCALE_MASK)
            | (if rdp.tmem_dirty || !rdp.tmem_snapshots.is_empty() {
                compute_header_flags::TMEM_DIRTY
            } else {
                0
            })
            | (if rdp.frame_used_zbuf
                || rdp.other_modes.z_compare_en()
                || rdp.other_modes.z_update_en()
            {
                compute_header_flags::ZBUF_ENABLE
            } else {
                0
            });
        let header = N64ComputeLleHeader {
            magic: N64_COMPUTE_LLE_MAGIC,
            cmd_count: rdp.recorded_cmds.len() as u32,
            fb_width: color_img.width as u32,
            fb_height: cfg.vi_height.max(1) as u32,
            fb_origin: color_img.dram_addr,
            fb_format_size: color_img.format_size_code(),
            zb_origin,
            flags,
        };
        out.clear();
        out.reserve(N64_COMPUTE_LLE_HEADER_BYTES + rdp.recorded_cmds.len() * 8);
        out.extend_from_slice(&header.to_le_bytes());
        for &cmd in &rdp.recorded_cmds {
            let hi = (cmd >> 32) as u32;
            let lo = cmd as u32;
            out.extend_from_slice(&hi.to_le_bytes());
            out.extend_from_slice(&lo.to_le_bytes());
        }
        header
    }

    /// Concatenates all unique `4096`-byte TMEM snapshots captured during the frame into `out`
    /// (`K × 4096` bytes; if `K == 0`, emits 1 snapshot of current `rdp.tmem.data` = `4096` B
    /// for 100% backward compatibility).
    fn encode_tmem_snapshots(rdp: &Rdp, out: &mut Vec<u8>) {
        out.clear();
        if rdp.tmem_snapshots.is_empty() {
            out.extend_from_slice(&rdp.tmem.data[..TMEM_BYTES]);
        } else {
            out.reserve(rdp.tmem_snapshots.len() * TMEM_BYTES);
            for snap in &rdp.tmem_snapshots {
                out.extend_from_slice(&snap[..TMEM_BYTES]);
            }
        }
    }

    /// Emits the complete dual-mode `WGP1` frame command stream into `out`.
    ///
    /// Takes `pipeline: ShaderPipelineId` as an argument so Wave 1 does not modify `crates/core/api`
    /// (Wave 2 `sys-n64` passes `ShaderPipelineId::N64Rdp`, raw value `N64_RDP_PIPELINE_RAW = 4`).
    pub fn emit_gpu_commands(
        &mut self,
        out: &mut GpuCommandBuffer,
        pipeline: ShaderPipelineId,
        rdp: &mut Rdp,
        frame: &mut RdpFrame,
        tex_cache: &mut TextureCache,
        cfg: &N64VideoConfig,
    ) {
        out.clear();
        let has_lle = !rdp.recorded_cmds.is_empty();
        let has_hle = !frame.is_empty();
        if !has_lle && !has_hle {
            return;
        }

        // Resolve true end-of-frame primary framebuffer address so frames where `VI_ORIGIN`
        // was `0` (frame 0) or pointed at the previous frontbuffer (double-buffering) still
        // render directly to primary target `render_target_id = 0` instead of offscreen RTT `1`.
        if has_hle {
            let zb_addr = if rdp.z_image_addr != 0 {
                rdp.z_image_addr
            } else {
                rdp.frame_z_image_addr
            };
            let configured_primary = frame.rtt_tracker.primary_fb_addr;
            let effective_primary = if configured_primary != 0
                && frame
                    .batches
                    .iter()
                    .any(|b| b.color_dram_addr == configured_primary)
            {
                Some(configured_primary)
            } else {
                frame
                    .batches
                    .iter()
                    .rev()
                    .find(|b| zb_addr == 0 || b.color_dram_addr != zb_addr)
                    .or_else(|| frame.batches.last())
                    .map(|b| b.color_dram_addr)
            };
            if let Some(primary_addr) = effective_primary {
                let deactivated_id = frame.rtt_tracker.deactivate_addr(primary_addr);
                for batch in &mut frame.batches {
                    if batch.color_dram_addr == primary_addr {
                        batch.render_target_id = 0;
                    }
                    if deactivated_id.is_some() && batch.virtual_rtt_bind == deactivated_id {
                        batch.virtual_rtt_bind = None;
                    }
                }
            }
        }

        // Register all staged HLE textures into the deterministic session cache.
        for (tw, th, flags, hash, rgba) in frame.pending_textures.drain(..) {
            tex_cache.insert_or_get(tw, th, flags, hash, rgba);
        }

        let bind_flags = cfg.bind_pipeline_flags();
        let fb_w = (rdp.color_image.width as f32).max(1.0);
        let fb_h = (cfg.vi_height as f32).max(1.0);

        // Pack all HLE vertices (48-byte stride) and indices once.
        let use_u32_idx = frame.vertices.len() > u16::MAX as usize;
        self.scratch_vtx.clear();
        self.scratch_vtx
            .reserve(frame.vertices.len() * SHADER_N64_RDP_VERTEX_STRIDE as usize);
        for v in &frame.vertices {
            v.write_le_bytes(&mut self.scratch_vtx);
        }
        self.scratch_idx.clear();
        if use_u32_idx {
            self.scratch_idx.reserve(frame.indices.len() * 4);
            for &i in &frame.indices {
                self.scratch_idx.extend_from_slice(&i.to_le_bytes());
            }
        } else {
            self.scratch_idx.reserve(frame.indices.len() * 2);
            for &i in &frame.indices {
                self.scratch_idx.extend_from_slice(&(i as u16).to_le_bytes());
            }
        }

        // Emit compute LLE payload inside the primary pass header so both WebGPU Compute
        // and WebGL2 HLE decoders receive all required uniforms in a deterministic order.
        let mut emitted_compute_payload = false;
        let mut uploaded_geometry = false;

        if !has_hle {
            // Compute-LLE-only frame (still binds pipeline, viewport, scissor, slot 0 + slot 4/5).
            out.push_begin_pass(0, 0, 0xFF00_0000, 1.0);
            out.push_bind_pipeline(pipeline, bind_flags);
            out.push_set_viewport(0.0, 0.0, fb_w, fb_h, 0.0, 1.0);
            out.push_set_scissor(
                rdp.scissor.min_x().max(0) as u16,
                rdp.scissor.min_y().max(0) as u16,
                (rdp.scissor.max_x() - rdp.scissor.min_x()).max(1) as u16,
                (rdp.scissor.max_y() - rdp.scissor.min_y()).max(1) as u16,
            );
            let slot0 = N64UniformSlot0::from_rdp(rdp, cfg, false, rdp.last_tile_used, false)
                .to_le_bytes();
            out.push_set_uniforms(0, &slot0);
            Self::encode_compute_lle_payload(rdp, cfg, &mut self.scratch_slot4);
            out.push_set_uniforms(N64_COMPUTE_LLE_UNIFORM_SLOT, &self.scratch_slot4);
            Self::encode_tmem_snapshots(rdp, &mut self.scratch_slot5);
            out.push_set_uniforms(N64_COMPUTE_TMEM_UNIFORM_SLOT, &self.scratch_slot5);
            rdp.tmem_dirty = false;
            out.push_end_pass();
            return;
        }

        // Group consecutive batches by `render_target_id`.
        let mut bi = 0usize;
        while bi < frame.batches.len() {
            let rt_id = frame.batches[bi].render_target_id;
            let mut pass_end = bi + 1;
            while pass_end < frame.batches.len()
                && frame.batches[pass_end].render_target_id == rt_id
            {
                pass_end += 1;
            }

            // Upload any un-uploaded textures referenced in this pass BEFORE BeginPass.
            for batch in &frame.batches[bi..pass_end] {
                if let Some(hash) = batch.texture_hash {
                    if let Some(tex) = tex_cache.take_pending_upload(hash) {
                        out.push_upload_texture(
                            tex.content_hash,
                            tex.width,
                            tex.height,
                            TEX_FORMAT_RGBA8888,
                            tex.flags,
                            &tex.rgba,
                        );
                    }
                }
            }

            let pass_fb_w = N64UniformSlot0::from_le_bytes(&frame.batches[bi].uniform_slot0)
                .map(|u| u.vi_flags[0].max(1.0))
                .unwrap_or(fb_w);
            out.push_begin_pass(rt_id, 0, 0xFF00_0000, 1.0);
            out.push_bind_pipeline(pipeline, bind_flags);
            out.push_set_viewport(0.0, 0.0, pass_fb_w, fb_h, 0.0, 1.0);

            // Emit Compute LLE payload once per frame (slots 4 and 5).
            if !emitted_compute_payload && has_lle {
                Self::encode_compute_lle_payload(rdp, cfg, &mut self.scratch_slot4);
                out.push_set_uniforms(N64_COMPUTE_LLE_UNIFORM_SLOT, &self.scratch_slot4);
                Self::encode_tmem_snapshots(rdp, &mut self.scratch_slot5);
                out.push_set_uniforms(N64_COMPUTE_TMEM_UNIFORM_SLOT, &self.scratch_slot5);
                rdp.tmem_dirty = false;
                emitted_compute_payload = true;
            }

            if !uploaded_geometry && !frame.vertices.is_empty() {
                out.push_upload_vertices(
                    SHADER_N64_RDP_VERTEX_STRIDE,
                    frame.vertices.len() as u32,
                    &self.scratch_vtx,
                );
                out.push_upload_indices(
                    if use_u32_idx {
                        INDEX_FORMAT_U32
                    } else {
                        INDEX_FORMAT_U16
                    },
                    frame.indices.len() as u32,
                    &self.scratch_idx,
                );
                uploaded_geometry = true;
            }

            for batch in &frame.batches[bi..pass_end] {
                out.push_set_scissor(
                    batch.scissor[0],
                    batch.scissor[1],
                    batch.scissor[2],
                    batch.scissor[3],
                );
                out.push_set_uniforms(0, &batch.uniform_slot0);
                if let Some(rtt_src) = batch.virtual_rtt_bind {
                    out.push_bind_virtual_rtt(0, rtt_src);
                } else if let Some(hash) = batch.texture_hash {
                    out.push_bind_texture(0, hash);
                }
                out.push_draw_indexed(
                    TOPOLOGY_TRIANGLE_LIST,
                    batch.index_count,
                    batch.first_index,
                    0,
                );
            }

            out.push_end_pass();

            if rt_id >= 1 {
                if let Some((cap_flags, cw, ch)) = frame.rtt_tracker.take_capture_params(rt_id) {
                    out.push_capture_virtual_rtt(rt_id, 0, cap_flags, cw, ch);
                }
            }

            bi = pass_end;
        }
    }
}
