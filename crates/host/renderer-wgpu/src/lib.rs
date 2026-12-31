// SPDX-License-Identifier: MIT
//! Standalone pure-`wgpu` host 2D/3D (`WGP1`) renderer for wasmulator.
//!
//! Supports Metal, Vulkan, and DX12 backends with deterministic software fallback,
//! 4 built-in 2D WGSL post-processing shaders + validated single-pass `.wshader.json`
//! custom WGSL shaders, and full `WGP1` 3D command-stream execution with Virtual RTT.
//!
//! Strictly self-contained: depends ONLY on `wasmulator-core-api`, `wgpu`, `pollster`,
//! `bytemuck`, `serde`, and `serde_json` (zero dependency on system engines, native
//! execution runtimes, or networking).

#![forbid(unsafe_code)]

use std::fmt;

use serde::{Deserialize, Serialize};

mod dc_pvr2;
mod n64_rdp;
mod renderer;
mod saturn_vdp1;

/// Host GPU backend identifier shared between server handshake JSON and `FrameMeta.gpu_backend`.
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum GpuBackendKind {
    #[default]
    #[serde(rename = "software-fallback")]
    SoftwareFallback = 0,
    #[serde(rename = "wgpu-metal")]
    WgpuMetal = 1,
    #[serde(rename = "wgpu-vulkan")]
    WgpuVulkan = 2,
    #[serde(rename = "wgpu-dx12")]
    WgpuDx12 = 3,
}

impl GpuBackendKind {
    #[inline]
    pub const fn from_u8(raw: u8) -> Option<Self> {
        match raw {
            0 => Some(Self::SoftwareFallback),
            1 => Some(Self::WgpuMetal),
            2 => Some(Self::WgpuVulkan),
            3 => Some(Self::WgpuDx12),
            _ => None,
        }
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::SoftwareFallback => "software-fallback",
            Self::WgpuMetal => "wgpu-metal",
            Self::WgpuVulkan => "wgpu-vulkan",
            Self::WgpuDx12 => "wgpu-dx12",
        }
    }
}

/// Error returned by [`HostWgpuRenderer`] and custom shader parsing.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum RendererError {
    /// Invalid framebuffer dimensions, pixel format, or byte length.
    InvalidInput(String),
    /// Invalid `.wshader.json` preset or WGSL shader source.
    Shader(String),
    /// Host `wgpu` device, buffer readback, or execution error.
    Gpu(String),
    /// Malformed `WGP1` 3D command stream.
    CommandStream(String),
}

impl fmt::Display for RendererError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidInput(msg) => write!(f, "renderer invalid input: {msg}"),
            Self::Shader(msg) => write!(f, "renderer shader error: {msg}"),
            Self::Gpu(msg) => write!(f, "renderer GPU error: {msg}"),
            Self::CommandStream(msg) => write!(f, "renderer WGP1 command error: {msg}"),
        }
    }
}

impl std::error::Error for RendererError {}

pub use renderer::{
    build_custom_wgsl_source, parse_custom_shader_json, BuiltInPostShader, CustomShaderPreset,
    Gpu3dMetrics, HostWgpuRenderer, Render2dResult, Render3dResult, ShaderApplyResult,
};
