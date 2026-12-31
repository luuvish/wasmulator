// SPDX-License-Identifier: MIT
//! 2D video surfaces and compact little-endian 3D `GpuCommandBuffer` wire types.

use alloc::vec;
use alloc::vec::Vec;
use serde::{Deserialize, Serialize};

/// Canonical pixel formats emitted by 2D emulated video hardware.
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum PixelFormat {
    /// 4 bytes per pixel in `[R, G, B, A]` byte order.
    #[default]
    Rgba8888 = 0,
    /// 2 bytes per pixel in little-endian RGB565 order.
    Rgb565 = 1,
}

impl PixelFormat {
    #[inline]
    pub const fn bytes_per_pixel(self) -> usize {
        match self {
            Self::Rgba8888 => 4,
            Self::Rgb565 => 2,
        }
    }

    #[inline]
    pub const fn from_u8(raw: u8) -> Option<Self> {
        match raw {
            0 => Some(Self::Rgba8888),
            1 => Some(Self::Rgb565),
            _ => None,
        }
    }
}

/// Interlace field flag for 2D presentation (progressive, or even/odd field for MSX/SNES).
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum InterlaceField {
    #[default]
    Progressive = 0,
    Even = 1,
    Odd = 2,
}

impl InterlaceField {
    #[inline]
    pub const fn from_u8(raw: u8) -> Option<Self> {
        match raw {
            0 => Some(Self::Progressive),
            1 => Some(Self::Even),
            2 => Some(Self::Odd),
            _ => None,
        }
    }
}

/// Borrowed mutable 2D framebuffer surface written directly by a system core.
pub struct VideoSurface<'a> {
    pub display_id: u8,
    pub width: u16,
    pub height: u16,
    pub stride_bytes: u32,
    pub format: PixelFormat,
    pub interlaced_field: InterlaceField,
    pub pixels: &'a mut [u8],
}

impl<'a> VideoSurface<'a> {
    /// Minimum required pixel buffer size in bytes for this surface.
    #[inline]
    pub const fn required_bytes(&self) -> usize {
        self.stride_bytes as usize * self.height as usize
    }

    /// Returns a mutable slice for scanline `y`, or `None` if out of range.
    #[inline]
    pub fn row_mut(&mut self, y: u16) -> Option<&mut [u8]> {
        if y >= self.height {
            return None;
        }
        let stride = self.stride_bytes as usize;
        let row_bytes = self.width as usize * self.format.bytes_per_pixel();
        let start = y as usize * stride;
        let end = start.checked_add(row_bytes)?;
        self.pixels.get_mut(start..end)
    }

    /// Writes a single `Rgba8888` pixel `[r, g, b, a]` if in bounds and format matches.
    #[inline]
    pub fn put_pixel_rgba8888(&mut self, x: u16, y: u16, rgba: [u8; 4]) {
        if self.format != PixelFormat::Rgba8888 || x >= self.width || y >= self.height {
            return;
        }
        let offset = y as usize * self.stride_bytes as usize + x as usize * 4;
        if let Some(dst) = self.pixels.get_mut(offset..offset + 4) {
            dst.copy_from_slice(&rgba);
        }
    }

    /// Fills the entire surface with a solid `Rgba8888` color.
    pub fn clear_rgba8888(&mut self, rgba: [u8; 4]) {
        if self.format != PixelFormat::Rgba8888 {
            return;
        }
        for y in 0..self.height {
            if let Some(row) = self.row_mut(y) {
                for px in row.chunks_exact_mut(4) {
                    px.copy_from_slice(&rgba);
                }
            }
        }
    }
}

/// Zero-allocation host video output sink supporting single- and dual-screen systems.
pub trait VideoSink {
    /// Requests a writable 2D surface for `display_id` sized to `(width, height)`.
    ///
    /// Returning `None` indicates the host skipped presentation or the display ID is invalid.
    fn surface_mut(
        &mut self,
        display_id: u8,
        width: u16,
        height: u16,
        format: PixelFormat,
    ) -> Option<VideoSurface<'_>>;

    /// Marks the frame for `display_id` complete with its final dimensions and interlace field.
    fn present(
        &mut self,
        display_id: u8,
        width: u16,
        height: u16,
        format: PixelFormat,
        field: InterlaceField,
    );
}

/// Metadata for a single display slot inside [`OwnedFramebuffer`].
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct DisplayFrameMeta {
    pub width: u16,
    pub height: u16,
    pub stride_bytes: u32,
    pub format: PixelFormat,
    pub field: InterlaceField,
    pub presented: bool,
}

/// Pre-allocated owned framebuffer sink supporting up to 2 displays (e.g. NDS dual screens).
///
/// Once initialized with maximum dimensions, `surface_mut` and `present` perform zero heap
/// allocations.
#[derive(Clone, Debug)]
pub struct OwnedFramebuffer {
    buffers: [Vec<u8>; 2],
    max_dims: [(u16, u16); 2],
    meta: [DisplayFrameMeta; 2],
}

impl OwnedFramebuffer {
    /// Allocates a single-display RGBA8888 framebuffer (`display_id = 0`).
    pub fn new_single(max_width: u16, max_height: u16) -> Self {
        let len = max_width as usize * max_height as usize * 4;
        Self {
            buffers: [vec![0u8; len], Vec::new()],
            max_dims: [(max_width, max_height), (0, 0)],
            meta: [DisplayFrameMeta::default(); 2],
        }
    }

    /// Allocates a dual-display RGBA8888 framebuffer (`display_id = 0` and `1`).
    pub fn new_dual(d0: (u16, u16), d1: (u16, u16)) -> Self {
        let len0 = d0.0 as usize * d0.1 as usize * 4;
        let len1 = d1.0 as usize * d1.1 as usize * 4;
        Self {
            buffers: [vec![0u8; len0], vec![0u8; len1]],
            max_dims: [d0, d1],
            meta: [DisplayFrameMeta::default(); 2],
        }
    }

    /// Resets the per-frame `presented` flags without reallocating backing buffers.
    pub fn begin_frame(&mut self) {
        self.meta[0].presented = false;
        self.meta[1].presented = false;
    }

    #[inline]
    pub fn buffer(&self, display_id: u8) -> Option<&[u8]> {
        self.buffers.get(display_id as usize).map(Vec::as_slice)
    }

    #[inline]
    pub fn buffer_mut(&mut self, display_id: u8) -> Option<&mut [u8]> {
        self.buffers
            .get_mut(display_id as usize)
            .map(Vec::as_mut_slice)
    }

    #[inline]
    pub fn meta(&self, display_id: u8) -> Option<DisplayFrameMeta> {
        self.meta.get(display_id as usize).copied()
    }

    /// Returns the active pixel slice (`height * stride_bytes`) for a presented display.
    pub fn presented_pixels(&self, display_id: u8) -> Option<&[u8]> {
        let idx = display_id as usize;
        let meta = *self.meta.get(idx)?;
        if !meta.presented {
            return None;
        }
        let len = meta.stride_bytes as usize * meta.height as usize;
        self.buffers.get(idx)?.get(..len)
    }
}

impl VideoSink for OwnedFramebuffer {
    fn surface_mut(
        &mut self,
        display_id: u8,
        width: u16,
        height: u16,
        format: PixelFormat,
    ) -> Option<VideoSurface<'_>> {
        let idx = display_id as usize;
        if idx >= self.buffers.len() {
            return None;
        }
        let (max_w, max_h) = self.max_dims[idx];
        if width == 0 || height == 0 || width > max_w || height > max_h {
            return None;
        }
        let stride_bytes = width as u32 * format.bytes_per_pixel() as u32;
        let needed = stride_bytes as usize * height as usize;
        let buf = self.buffers.get_mut(idx)?;
        if buf.len() < needed {
            return None;
        }
        self.meta[idx] = DisplayFrameMeta {
            width,
            height,
            stride_bytes,
            format,
            field: InterlaceField::Progressive,
            presented: false,
        };
        Some(VideoSurface {
            display_id,
            width,
            height,
            stride_bytes,
            format,
            interlaced_field: InterlaceField::Progressive,
            pixels: &mut buf[..needed],
        })
    }

    fn present(
        &mut self,
        display_id: u8,
        width: u16,
        height: u16,
        format: PixelFormat,
        field: InterlaceField,
    ) {
        if let Some(meta) = self.meta.get_mut(display_id as usize) {
            meta.width = width;
            meta.height = height;
            meta.stride_bytes = width as u32 * format.bytes_per_pixel() as u32;
            meta.format = format;
            meta.field = field;
            meta.presented = true;
        }
    }
}

/// Magic 4CC prefix at offset 0 of a binary [`GpuCommandBuffer`] stream.
pub const GPU_COMMAND_STREAM_MAGIC: [u8; 4] = *b"WGP1";
/// Wire format version for [`GpuCommandBuffer`].
pub const GPU_COMMAND_STREAM_VERSION: u16 = 1;

/// Per-system 3D shader pipeline identifier bound inside a [`GpuCommandBuffer`].
///
/// Discriminant `3 = Psx3d` activates Phase 8 (`SHADER_PSX_3D`), `4 = N64Rdp` activates
/// Phase 14 (`SHADER_N64_RDP`), `5 = DcPvr2` activates Phase 15 (`SHADER_DC_PVR2`), and
/// `6 = SaturnVdp1` activates Phase 16 (`SHADER_SATURN_VDP1`).
/// Discriminants `7..=10` remain permanently reserved in `docs/PLAN.md` for future 3D
/// systems and are activated as their respective phases open.
#[repr(u16)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ShaderPipelineId {
    Present2D = 0,
    /// Dedicated NDS GX 3D shader pipeline (`SHADER_NDS_3D`).
    Nds3d = 1,
    /// Dedicated PSP GU 3D shader pipeline (`SHADER_PSP_GU`).
    PspGu = 2,
    /// Dedicated PS1 / PSX hardware 3D GPU shader pipeline (`SHADER_PSX_3D`).
    Psx3d = 3,
    /// Dedicated Nintendo 64 RDP Compute-LLE / HLE shader pipeline (`SHADER_N64_RDP`).
    N64Rdp = 4,
    /// Dedicated Sega Dreamcast PowerVR2 CLX2 WebGPU OIT / Modifier Volume pipeline (`SHADER_DC_PVR2`).
    DcPvr2 = 5,
    /// Dedicated Sega Saturn VDP1 Quad/Sprite & VDP2 Composite shader pipeline (`SHADER_SATURN_VDP1`).
    SaturnVdp1 = 6,
}

impl ShaderPipelineId {
    #[inline]
    pub const fn from_u16(raw: u16) -> Option<Self> {
        match raw {
            0 => Some(Self::Present2D),
            1 => Some(Self::Nds3d),
            2 => Some(Self::PspGu),
            3 => Some(Self::Psx3d),
            4 => Some(Self::N64Rdp),
            5 => Some(Self::DcPvr2),
            6 => Some(Self::SaturnVdp1),
            _ => None,
        }
    }
}

/// Wire opcodes inside the little-endian [`GpuCommandBuffer`] binary stream.
///
/// Every command begins with an 8-byte header:
/// `[opcode: u16 LE, flags: u16 LE, payload_bytes: u32 LE]`, followed by `payload_bytes` bytes
/// padded to a 4-byte boundary.
#[repr(u16)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum GpuCommandOpcode {
    Nop = 0x0000,
    BeginPass = 0x0001,
    EndPass = 0x0002,
    BindPipeline = 0x0003,
    SetViewport = 0x0004,
    SetScissor = 0x0005,
    UploadTexture = 0x0006,
    BindTexture = 0x0007,
    SetUniforms = 0x0008,
    UploadVertices = 0x0009,
    UploadIndices = 0x000A,
    DrawArrays = 0x000B,
    DrawIndexed = 0x000C,
    BindVirtualRtt = 0x000D,
    CaptureVirtualRtt = 0x000E,
}

impl GpuCommandOpcode {
    #[inline]
    pub const fn from_u16(raw: u16) -> Option<Self> {
        match raw {
            0x0000 => Some(Self::Nop),
            0x0001 => Some(Self::BeginPass),
            0x0002 => Some(Self::EndPass),
            0x0003 => Some(Self::BindPipeline),
            0x0004 => Some(Self::SetViewport),
            0x0005 => Some(Self::SetScissor),
            0x0006 => Some(Self::UploadTexture),
            0x0007 => Some(Self::BindTexture),
            0x0008 => Some(Self::SetUniforms),
            0x0009 => Some(Self::UploadVertices),
            0x000A => Some(Self::UploadIndices),
            0x000B => Some(Self::DrawArrays),
            0x000C => Some(Self::DrawIndexed),
            0x000D => Some(Self::BindVirtualRtt),
            0x000E => Some(Self::CaptureVirtualRtt),
            _ => None,
        }
    }
}

/// Compact, deterministic, little-endian binary 3D command stream shared across WebGPU, WebGL2,
/// and CLI determinism checks.
///
/// Stream header (12 bytes):
/// - `0..4`: `GPU_COMMAND_STREAM_MAGIC` (`b"WGP1"`)
/// - `4..6`: `GPU_COMMAND_STREAM_VERSION` (`u16 LE`)
/// - `6..8`: reserved (`0u16`)
/// - `8..12`: command count (`u32 LE`)
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct GpuCommandBuffer {
    bytes: Vec<u8>,
    command_count: u32,
}

impl GpuCommandBuffer {
    const STREAM_HEADER_LEN: usize = 12;

    /// Pre-allocates a command buffer with `capacity_bytes` bytes.
    pub fn with_capacity(capacity_bytes: usize) -> Self {
        let mut buf = Self {
            bytes: Vec::with_capacity(capacity_bytes.max(Self::STREAM_HEADER_LEN)),
            command_count: 0,
        };
        buf.clear();
        buf
    }

    /// Resets the buffer for a new frame while preserving heap capacity.
    pub fn clear(&mut self) {
        self.bytes.clear();
        self.command_count = 0;
        self.bytes.extend_from_slice(&GPU_COMMAND_STREAM_MAGIC);
        self.bytes
            .extend_from_slice(&GPU_COMMAND_STREAM_VERSION.to_le_bytes());
        self.bytes.extend_from_slice(&0u16.to_le_bytes());
        self.bytes.extend_from_slice(&0u32.to_le_bytes());
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.command_count == 0
    }

    #[inline]
    pub fn command_count(&self) -> u32 {
        self.command_count
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.bytes.len()
    }

    #[inline]
    pub fn capacity(&self) -> usize {
        self.bytes.capacity()
    }

    #[inline]
    pub fn as_bytes(&self) -> &[u8] {
        &self.bytes
    }

    #[inline]
    pub fn as_ptr(&self) -> *const u8 {
        self.bytes.as_ptr()
    }

    /// Iterates over all encoded commands in this buffer.
    pub fn iter(&self) -> GpuCommandIter<'_> {
        GpuCommandIter::new(&self.bytes)
    }

    fn write_command_raw(&mut self, opcode: GpuCommandOpcode, flags: u16, payload: &[u8]) {
        self.write_command_parts(opcode, flags, payload, &[]);
    }

    fn write_command_parts(
        &mut self,
        opcode: GpuCommandOpcode,
        flags: u16,
        header: &[u8],
        data: &[u8],
    ) {
        if self.bytes.len() < Self::STREAM_HEADER_LEN {
            self.clear();
        }
        let total = header.len() + data.len();
        let pad = (4 - (total & 3)) & 3;
        self.bytes.reserve(8 + total + pad);
        self.bytes.extend_from_slice(&(opcode as u16).to_le_bytes());
        self.bytes.extend_from_slice(&flags.to_le_bytes());
        self.bytes.extend_from_slice(&(total as u32).to_le_bytes());
        self.bytes.extend_from_slice(header);
        self.bytes.extend_from_slice(data);
        // Pad to 4-byte alignment so JS TypedArray views stay aligned.
        for _ in 0..pad {
            self.bytes.push(0);
        }
        self.command_count = self.command_count.wrapping_add(1);
        self.bytes[8..12].copy_from_slice(&self.command_count.to_le_bytes());
    }

    pub fn push_begin_pass(
        &mut self,
        render_target_id: u32,
        clear_flags: u32,
        clear_rgba: u32,
        clear_depth: f32,
    ) {
        let mut p = [0u8; 16];
        p[0..4].copy_from_slice(&render_target_id.to_le_bytes());
        p[4..8].copy_from_slice(&clear_flags.to_le_bytes());
        p[8..12].copy_from_slice(&clear_rgba.to_le_bytes());
        p[12..16].copy_from_slice(&clear_depth.to_bits().to_le_bytes());
        self.write_command_raw(GpuCommandOpcode::BeginPass, 0, &p);
    }

    pub fn push_end_pass(&mut self) {
        self.write_command_raw(GpuCommandOpcode::EndPass, 0, &[]);
    }

    pub fn push_bind_pipeline(&mut self, pipeline: ShaderPipelineId, flags: u16) {
        let mut p = [0u8; 4];
        p[0..2].copy_from_slice(&(pipeline as u16).to_le_bytes());
        p[2..4].copy_from_slice(&flags.to_le_bytes());
        self.write_command_raw(GpuCommandOpcode::BindPipeline, flags, &p);
    }

    pub fn push_set_viewport(
        &mut self,
        x: f32,
        y: f32,
        width: f32,
        height: f32,
        min_depth: f32,
        max_depth: f32,
    ) {
        let mut p = [0u8; 24];
        p[0..4].copy_from_slice(&x.to_bits().to_le_bytes());
        p[4..8].copy_from_slice(&y.to_bits().to_le_bytes());
        p[8..12].copy_from_slice(&width.to_bits().to_le_bytes());
        p[12..16].copy_from_slice(&height.to_bits().to_le_bytes());
        p[16..20].copy_from_slice(&min_depth.to_bits().to_le_bytes());
        p[20..24].copy_from_slice(&max_depth.to_bits().to_le_bytes());
        self.write_command_raw(GpuCommandOpcode::SetViewport, 0, &p);
    }

    pub fn push_set_scissor(&mut self, x: u16, y: u16, width: u16, height: u16) {
        let mut p = [0u8; 8];
        p[0..2].copy_from_slice(&x.to_le_bytes());
        p[2..4].copy_from_slice(&y.to_le_bytes());
        p[4..6].copy_from_slice(&width.to_le_bytes());
        p[6..8].copy_from_slice(&height.to_le_bytes());
        self.write_command_raw(GpuCommandOpcode::SetScissor, 0, &p);
    }

    pub fn push_upload_texture(
        &mut self,
        content_hash: u64,
        width: u16,
        height: u16,
        format: u16,
        flags: u16,
        rgba_or_texels: &[u8],
    ) {
        let mut header = [0u8; 20];
        header[0..8].copy_from_slice(&content_hash.to_le_bytes());
        header[8..10].copy_from_slice(&width.to_le_bytes());
        header[10..12].copy_from_slice(&height.to_le_bytes());
        header[12..14].copy_from_slice(&format.to_le_bytes());
        header[14..16].copy_from_slice(&flags.to_le_bytes());
        header[16..20].copy_from_slice(&(rgba_or_texels.len() as u32).to_le_bytes());
        self.write_command_parts(
            GpuCommandOpcode::UploadTexture,
            flags,
            &header,
            rgba_or_texels,
        );
    }

    pub fn push_bind_texture(&mut self, slot: u32, content_hash: u64) {
        let mut p = [0u8; 12];
        p[0..4].copy_from_slice(&slot.to_le_bytes());
        p[4..12].copy_from_slice(&content_hash.to_le_bytes());
        self.write_command_raw(GpuCommandOpcode::BindTexture, 0, &p);
    }

    pub fn push_set_uniforms(&mut self, slot: u32, data: &[u8]) {
        let mut header = [0u8; 8];
        header[0..4].copy_from_slice(&slot.to_le_bytes());
        header[4..8].copy_from_slice(&(data.len() as u32).to_le_bytes());
        self.write_command_parts(GpuCommandOpcode::SetUniforms, 0, &header, data);
    }

    /// Emits `GpuCommandOpcode::UploadVertices` (`0x0009`) with locked payload layout:
    /// `[stride_bytes: u16 LE, reserved: u16 (0), vertex_count: u32 LE, data...]` (4-byte padded).
    pub fn push_upload_vertices(&mut self, stride_bytes: u16, vertex_count: u32, data: &[u8]) {
        let mut header = [0u8; 8];
        header[0..2].copy_from_slice(&stride_bytes.to_le_bytes());
        header[2..4].copy_from_slice(&0u16.to_le_bytes());
        header[4..8].copy_from_slice(&vertex_count.to_le_bytes());
        self.write_command_parts(GpuCommandOpcode::UploadVertices, 0, &header, data);
    }

    /// Emits `GpuCommandOpcode::UploadIndices` (`0x000A`) with locked payload layout:
    /// `[index_format: u16 LE (0=u16, 1=u32), reserved: u16 (0), index_count: u32 LE, data...]`
    /// (4-byte padded).
    pub fn push_upload_indices(&mut self, index_format: u16, index_count: u32, data: &[u8]) {
        let mut header = [0u8; 8];
        header[0..2].copy_from_slice(&index_format.to_le_bytes());
        header[2..4].copy_from_slice(&0u16.to_le_bytes());
        header[4..8].copy_from_slice(&index_count.to_le_bytes());
        self.write_command_parts(GpuCommandOpcode::UploadIndices, 0, &header, data);
    }

    pub fn push_draw_arrays(&mut self, topology: u32, first_vertex: u32, vertex_count: u32) {
        let mut p = [0u8; 12];
        p[0..4].copy_from_slice(&topology.to_le_bytes());
        p[4..8].copy_from_slice(&first_vertex.to_le_bytes());
        p[8..12].copy_from_slice(&vertex_count.to_le_bytes());
        self.write_command_raw(GpuCommandOpcode::DrawArrays, 0, &p);
    }

    pub fn push_draw_indexed(
        &mut self,
        topology: u32,
        index_count: u32,
        first_index: u32,
        base_vertex: i32,
    ) {
        let mut p = [0u8; 16];
        p[0..4].copy_from_slice(&topology.to_le_bytes());
        p[4..8].copy_from_slice(&index_count.to_le_bytes());
        p[8..12].copy_from_slice(&first_index.to_le_bytes());
        p[12..16].copy_from_slice(&base_vertex.to_le_bytes());
        self.write_command_raw(GpuCommandOpcode::DrawIndexed, 0, &p);
    }

    pub fn push_bind_virtual_rtt(&mut self, slot: u32, rtt_id: u32) {
        let mut p = [0u8; 8];
        p[0..4].copy_from_slice(&slot.to_le_bytes());
        p[4..8].copy_from_slice(&rtt_id.to_le_bytes());
        self.write_command_raw(GpuCommandOpcode::BindVirtualRtt, 0, &p);
    }

    pub fn push_capture_virtual_rtt(
        &mut self,
        rtt_id: u32,
        source_display_id: u16,
        flags: u16,
        width: u16,
        height: u16,
    ) {
        let mut p = [0u8; 12];
        p[0..4].copy_from_slice(&rtt_id.to_le_bytes());
        p[4..6].copy_from_slice(&source_display_id.to_le_bytes());
        p[6..8].copy_from_slice(&flags.to_le_bytes());
        p[8..10].copy_from_slice(&width.to_le_bytes());
        p[10..12].copy_from_slice(&height.to_le_bytes());
        self.write_command_raw(GpuCommandOpcode::CaptureVirtualRtt, flags, &p);
    }
}

/// Decoded zero-copy command view yielded by [`GpuCommandIter`].
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct GpuCommand<'a> {
    pub opcode: GpuCommandOpcode,
    pub flags: u16,
    pub payload: &'a [u8],
}

/// Zero-copy iterator over an encoded [`GpuCommandBuffer`] byte stream.
pub struct GpuCommandIter<'a> {
    bytes: &'a [u8],
    offset: usize,
    remaining: u32,
}

impl<'a> GpuCommandIter<'a> {
    pub fn new(bytes: &'a [u8]) -> Self {
        if bytes.len() < 12 || bytes[0..4] != GPU_COMMAND_STREAM_MAGIC {
            return Self {
                bytes: &[],
                offset: 0,
                remaining: 0,
            };
        }
        let version = u16::from_le_bytes([bytes[4], bytes[5]]);
        if version != GPU_COMMAND_STREAM_VERSION {
            return Self {
                bytes: &[],
                offset: 0,
                remaining: 0,
            };
        }
        let count = u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]);
        Self {
            bytes,
            offset: 12,
            remaining: count,
        }
    }
}

impl<'a> Iterator for GpuCommandIter<'a> {
    type Item = GpuCommand<'a>;

    fn next(&mut self) -> Option<Self::Item> {
        if self.remaining == 0 || self.offset + 8 > self.bytes.len() {
            return None;
        }
        let raw_op = u16::from_le_bytes([self.bytes[self.offset], self.bytes[self.offset + 1]]);
        let flags = u16::from_le_bytes([self.bytes[self.offset + 2], self.bytes[self.offset + 3]]);
        let payload_len = u32::from_le_bytes([
            self.bytes[self.offset + 4],
            self.bytes[self.offset + 5],
            self.bytes[self.offset + 6],
            self.bytes[self.offset + 7],
        ]) as usize;
        let payload_start = self.offset + 8;
        let payload_end = payload_start.checked_add(payload_len)?;
        if payload_end > self.bytes.len() {
            self.remaining = 0;
            return None;
        }
        let padded_len = (payload_len + 3) & !3;
        let next_offset = payload_start.checked_add(padded_len)?;
        if next_offset > self.bytes.len() {
            self.remaining = 0;
            return None;
        }
        let opcode = GpuCommandOpcode::from_u16(raw_op)?;
        self.offset = next_offset;
        self.remaining -= 1;
        Some(GpuCommand {
            opcode,
            flags,
            payload: &self.bytes[payload_start..payload_end],
        })
    }
}

/// Optional host sink trait for receiving 3D command streams.
pub trait GpuCommandSink {
    fn gpu_commands_mut(&mut self) -> Option<&mut GpuCommandBuffer>;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn owned_framebuffer_writes_and_presents_without_alloc() {
        let mut fb = OwnedFramebuffer::new_single(256, 240);
        fb.begin_frame();
        {
            let mut surf = fb
                .surface_mut(0, 256, 240, PixelFormat::Rgba8888)
                .expect("primary surface");
            surf.put_pixel_rgba8888(10, 20, [0x11, 0x22, 0x33, 0xFF]);
        }
        fb.present(
            0,
            256,
            240,
            PixelFormat::Rgba8888,
            InterlaceField::Progressive,
        );
        let pixels = fb.presented_pixels(0).expect("presented");
        let off = (20 * 256 + 10) * 4;
        assert_eq!(&pixels[off..off + 4], &[0x11, 0x22, 0x33, 0xFF]);
    }

    #[test]
    fn gpu_command_buffer_round_trip() {
        let mut cmd = GpuCommandBuffer::with_capacity(256);
        cmd.push_begin_pass(0, 1, 0xFF00_00FF, 1.0);
        cmd.push_bind_pipeline(ShaderPipelineId::Nds3d, 0);
        cmd.push_set_scissor(0, 0, 256, 192);
        cmd.push_bind_texture(0, 0xDEAD_BEEF_CAFE_BABE);
        cmd.push_draw_arrays(3, 0, 36);
        cmd.push_end_pass();

        assert_eq!(cmd.command_count(), 6);
        let ops: Vec<GpuCommandOpcode> = cmd.iter().map(|c| c.opcode).collect();
        assert_eq!(
            ops,
            vec![
                GpuCommandOpcode::BeginPass,
                GpuCommandOpcode::BindPipeline,
                GpuCommandOpcode::SetScissor,
                GpuCommandOpcode::BindTexture,
                GpuCommandOpcode::DrawArrays,
                GpuCommandOpcode::EndPass,
            ]
        );
    }

    #[test]
    fn gpu_command_buffer_full_3d_wgp1_round_trip() {
        let mut cmd = GpuCommandBuffer::with_capacity(1024);
        let texels = [0xAAu8, 0xBB, 0xCC, 0xFF, 0x11, 0x22, 0x33, 0xFF];
        let uniform0 = [0x5Au8; 64];
        let vertices: Vec<u8> = (0..144).map(|i| (i & 0xFF) as u8).collect();
        // 3 u16 indices = 6 bytes (not a multiple of 4 -> exercises 4-byte padding).
        let indices_u16: [u8; 6] = [0, 0, 1, 0, 2, 0];
        let indices_u32: [u8; 12] = [0, 0, 0, 0, 1, 0, 0, 0, 2, 0, 0, 0];

        cmd.push_begin_pass(0, 3, 0xFF10_2030, 1.0);
        cmd.push_bind_pipeline(ShaderPipelineId::Nds3d, 0x0005);
        cmd.push_set_viewport(0.0, 0.0, 256.0, 192.0, 0.0, 1.0);
        cmd.push_set_scissor(8, 12, 240, 168);
        cmd.push_upload_texture(0x1122_3344_5566_7788, 2, 1, 0, 0x0003, &texels);
        cmd.push_bind_texture(0, 0x1122_3344_5566_7788);
        cmd.push_set_uniforms(0, &uniform0);
        cmd.push_upload_vertices(48, 3, &vertices);
        cmd.push_upload_indices(0, 3, &indices_u16);
        cmd.push_upload_indices(1, 3, &indices_u32);
        cmd.push_bind_virtual_rtt(1, 2);
        cmd.push_draw_indexed(3, 3, 0, -1);
        cmd.push_end_pass();
        cmd.push_capture_virtual_rtt(2, 0, 0x0007, 256, 192);

        let raw = cmd.as_bytes();
        assert_eq!(&raw[0..4], &GPU_COMMAND_STREAM_MAGIC);
        assert_eq!(
            u16::from_le_bytes([raw[4], raw[5]]),
            GPU_COMMAND_STREAM_VERSION
        );
        assert_eq!(u32::from_le_bytes([raw[8], raw[9], raw[10], raw[11]]), 14);
        assert_eq!(raw.len() % 4, 0);

        let decoded: Vec<GpuCommand<'_>> = cmd.iter().collect();
        assert_eq!(decoded.len(), 14);
        assert_eq!(
            decoded.iter().map(|c| c.opcode).collect::<Vec<_>>(),
            vec![
                GpuCommandOpcode::BeginPass,
                GpuCommandOpcode::BindPipeline,
                GpuCommandOpcode::SetViewport,
                GpuCommandOpcode::SetScissor,
                GpuCommandOpcode::UploadTexture,
                GpuCommandOpcode::BindTexture,
                GpuCommandOpcode::SetUniforms,
                GpuCommandOpcode::UploadVertices,
                GpuCommandOpcode::UploadIndices,
                GpuCommandOpcode::UploadIndices,
                GpuCommandOpcode::BindVirtualRtt,
                GpuCommandOpcode::DrawIndexed,
                GpuCommandOpcode::EndPass,
                GpuCommandOpcode::CaptureVirtualRtt,
            ]
        );

        // Verify UploadTexture payload layout.
        let tex_cmd = decoded[4];
        assert_eq!(tex_cmd.flags, 0x0003);
        assert_eq!(
            u64::from_le_bytes(tex_cmd.payload[0..8].try_into().unwrap()),
            0x1122_3344_5566_7788
        );
        assert_eq!(
            u16::from_le_bytes([tex_cmd.payload[8], tex_cmd.payload[9]]),
            2
        );
        assert_eq!(
            u16::from_le_bytes([tex_cmd.payload[10], tex_cmd.payload[11]]),
            1
        );
        assert_eq!(
            u32::from_le_bytes(tex_cmd.payload[16..20].try_into().unwrap()),
            texels.len() as u32
        );
        assert_eq!(&tex_cmd.payload[20..], &texels);

        // Verify SetUniforms payload layout.
        let uni_cmd = decoded[6];
        assert_eq!(
            u32::from_le_bytes(uni_cmd.payload[0..4].try_into().unwrap()),
            0
        );
        assert_eq!(
            u32::from_le_bytes(uni_cmd.payload[4..8].try_into().unwrap()),
            64
        );
        assert_eq!(&uni_cmd.payload[8..], &uniform0);

        // Verify UploadVertices locked layout: [stride: u16 LE, reserved: u16 (0), count: u32 LE, data...].
        let vtx_cmd = decoded[7];
        assert_eq!(vtx_cmd.flags, 0);
        assert_eq!(
            u16::from_le_bytes([vtx_cmd.payload[0], vtx_cmd.payload[1]]),
            48
        );
        assert_eq!(
            u16::from_le_bytes([vtx_cmd.payload[2], vtx_cmd.payload[3]]),
            0
        );
        assert_eq!(
            u32::from_le_bytes(vtx_cmd.payload[4..8].try_into().unwrap()),
            3
        );
        assert_eq!(&vtx_cmd.payload[8..], vertices.as_slice());

        // Verify UploadIndices (u16, 6-byte payload + 2-byte stream alignment padding).
        let idx16_cmd = decoded[8];
        assert_eq!(idx16_cmd.flags, 0);
        assert_eq!(
            u16::from_le_bytes([idx16_cmd.payload[0], idx16_cmd.payload[1]]),
            0
        );
        assert_eq!(
            u16::from_le_bytes([idx16_cmd.payload[2], idx16_cmd.payload[3]]),
            0
        );
        assert_eq!(
            u32::from_le_bytes(idx16_cmd.payload[4..8].try_into().unwrap()),
            3
        );
        assert_eq!(&idx16_cmd.payload[8..], &indices_u16);

        // Verify UploadIndices (u32).
        let idx32_cmd = decoded[9];
        assert_eq!(
            u16::from_le_bytes([idx32_cmd.payload[0], idx32_cmd.payload[1]]),
            1
        );
        assert_eq!(
            u16::from_le_bytes([idx32_cmd.payload[2], idx32_cmd.payload[3]]),
            0
        );
        assert_eq!(
            u32::from_le_bytes(idx32_cmd.payload[4..8].try_into().unwrap()),
            3
        );
        assert_eq!(&idx32_cmd.payload[8..], &indices_u32);

        // Verify BindVirtualRtt.
        let rtt_bind = decoded[10];
        assert_eq!(
            u32::from_le_bytes(rtt_bind.payload[0..4].try_into().unwrap()),
            1
        );
        assert_eq!(
            u32::from_le_bytes(rtt_bind.payload[4..8].try_into().unwrap()),
            2
        );

        // Verify DrawIndexed.
        let draw = decoded[11];
        assert_eq!(
            u32::from_le_bytes(draw.payload[0..4].try_into().unwrap()),
            3
        );
        assert_eq!(
            u32::from_le_bytes(draw.payload[4..8].try_into().unwrap()),
            3
        );
        assert_eq!(
            u32::from_le_bytes(draw.payload[8..12].try_into().unwrap()),
            0
        );
        assert_eq!(
            i32::from_le_bytes(draw.payload[12..16].try_into().unwrap()),
            -1
        );

        // Verify CaptureVirtualRtt.
        let cap = decoded[13];
        assert_eq!(cap.flags, 0x0007);
        assert_eq!(u32::from_le_bytes(cap.payload[0..4].try_into().unwrap()), 2);
        assert_eq!(u16::from_le_bytes([cap.payload[4], cap.payload[5]]), 0);
        assert_eq!(u16::from_le_bytes([cap.payload[6], cap.payload[7]]), 0x0007);
        assert_eq!(u16::from_le_bytes([cap.payload[8], cap.payload[9]]), 256);
        assert_eq!(u16::from_le_bytes([cap.payload[10], cap.payload[11]]), 192);
    }

    #[test]
    fn shader_pipeline_id_round_trip_and_psx3d_n64rdp_dcpvr2_saturnvdp1_bind() {
        for (raw, expected) in [
            (0, ShaderPipelineId::Present2D),
            (1, ShaderPipelineId::Nds3d),
            (2, ShaderPipelineId::PspGu),
            (3, ShaderPipelineId::Psx3d),
            (4, ShaderPipelineId::N64Rdp),
            (5, ShaderPipelineId::DcPvr2),
            (6, ShaderPipelineId::SaturnVdp1),
        ] {
            assert_eq!(ShaderPipelineId::from_u16(raw), Some(expected));
            assert_eq!(expected as u16, raw);
        }
        for reserved in 7..=10 {
            assert_eq!(ShaderPipelineId::from_u16(reserved), None);
        }
        assert_eq!(ShaderPipelineId::from_u16(99), None);

        let mut cmd = GpuCommandBuffer::with_capacity(128);
        cmd.push_bind_pipeline(ShaderPipelineId::Psx3d, 0x0003);
        cmd.push_bind_pipeline(ShaderPipelineId::N64Rdp, 0x0007);
        cmd.push_bind_pipeline(ShaderPipelineId::DcPvr2, 0x1048);
        cmd.push_bind_pipeline(ShaderPipelineId::SaturnVdp1, 0x0015);
        let decoded: Vec<GpuCommand<'_>> = cmd.iter().collect();
        assert_eq!(decoded.len(), 4);
        assert_eq!(decoded[0].opcode, GpuCommandOpcode::BindPipeline);
        assert_eq!(decoded[0].flags, 0x0003);
        let pid0 = u16::from_le_bytes([decoded[0].payload[0], decoded[0].payload[1]]);
        assert_eq!(
            ShaderPipelineId::from_u16(pid0),
            Some(ShaderPipelineId::Psx3d)
        );

        assert_eq!(decoded[1].opcode, GpuCommandOpcode::BindPipeline);
        assert_eq!(decoded[1].flags, 0x0007);
        let pid1 = u16::from_le_bytes([decoded[1].payload[0], decoded[1].payload[1]]);
        assert_eq!(
            ShaderPipelineId::from_u16(pid1),
            Some(ShaderPipelineId::N64Rdp)
        );

        assert_eq!(decoded[2].opcode, GpuCommandOpcode::BindPipeline);
        assert_eq!(decoded[2].flags, 0x1048);
        let pid2 = u16::from_le_bytes([decoded[2].payload[0], decoded[2].payload[1]]);
        assert_eq!(
            ShaderPipelineId::from_u16(pid2),
            Some(ShaderPipelineId::DcPvr2)
        );

        assert_eq!(decoded[3].opcode, GpuCommandOpcode::BindPipeline);
        assert_eq!(decoded[3].flags, 0x0015);
        let pid3 = u16::from_le_bytes([decoded[3].payload[0], decoded[3].payload[1]]);
        assert_eq!(
            ShaderPipelineId::from_u16(pid3),
            Some(ShaderPipelineId::SaturnVdp1)
        );
    }
}
