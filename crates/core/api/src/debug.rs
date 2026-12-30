// SPDX-License-Identifier: MIT
//! Zero-cost-in-release CPU trace probe and unified `DebugInspector` contract for TUI & GDB.

use alloc::borrow::Cow;
use alloc::string::String;
use alloc::vec::Vec;
use serde::{Deserialize, Serialize};

/// Canonical CPU trace record emitted during [`crate::Machine::step_instruction`].
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct CpuTraceRecord {
    pub cpu_id: u8,
    pub cycle: u64,
    pub pc: u32,
    pub opcode: u32,
    pub regs: [u32; 16],
    pub flags: u32,
}

/// Optional execution probe supplied only on verification/debug stepping paths.
pub trait DebugProbe {
    fn on_cpu_trace(&mut self, record: &CpuTraceRecord);
    fn on_memory_access(&mut self, _cpu_id: u8, _addr: u32, _value: u32, _is_write: bool) {}
}

/// Single named CPU or hardware register snapshot entry.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct RegisterEntry {
    pub name: Cow<'static, str>,
    pub value: u32,
    pub bits: u8,
}

impl RegisterEntry {
    #[inline]
    pub fn new(name: &'static str, value: u32, bits: u8) -> Self {
        Self {
            name: Cow::Borrowed(name),
            value,
            bits,
        }
    }
}

/// Disassembled instruction line returned by [`DebugInspector::disassemble`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct DisasmLine {
    pub addr: u32,
    pub bytes: [u8; 8],
    pub byte_len: u8,
    pub text: String,
}

/// Static descriptor for a guest memory address region inspectable in hex/RAM-search views.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Serialize)]
pub struct MemoryRegionDesc {
    pub id: u8,
    pub name: &'static str,
    pub base_addr: u32,
    pub size: u32,
    pub writable: bool,
}

/// Breakpoint trigger mode.
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum BreakpointKind {
    Execute = 0,
    Read = 1,
    Write = 2,
    ReadWrite = 3,
}

/// Active breakpoint descriptor.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Breakpoint {
    pub id: u32,
    pub cpu_id: u8,
    pub addr: u32,
    pub kind: BreakpointKind,
    pub enabled: bool,
}

/// Inspectable video layer status entry.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct VideoLayerInfo {
    pub id: u8,
    pub name: String,
    pub enabled: bool,
    pub width: u16,
    pub height: u16,
}

/// Structured PPU/VDP/GPU debug snapshot for the TUI and Web inspector panels.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct VideoDebugSnapshot {
    pub frame: u64,
    pub scanline: u16,
    pub dot: u16,
    /// Packed `0xRRGGBBAA` or RGBA entries for active palette inspection.
    pub palettes_rgba: Vec<u32>,
    pub tile_atlas_width: u16,
    pub tile_atlas_height: u16,
    pub tile_atlas_rgba: Vec<u8>,
    pub oam_summary: Vec<String>,
    pub layers: Vec<VideoLayerInfo>,
    pub extra_registers: Vec<RegisterEntry>,
}

/// Uniform debugger and TUI inspection trait implemented by system engines.
pub trait DebugInspector {
    fn cpu_count(&self) -> u8;
    fn read_registers(&self, cpu_id: u8) -> Vec<RegisterEntry>;

    /// Optional register mutation hook (used by GDB Remote Serial Protocol clients).
    fn write_register(&mut self, _cpu_id: u8, _name: &str, _value: u32) -> bool {
        false
    }

    fn disassemble(&self, cpu_id: u8, addr: u32, count: usize) -> Vec<DisasmLine>;
    fn memory_regions(&self) -> &'static [MemoryRegionDesc];
    fn read_memory(&self, region_id: u8, offset: u32, out: &mut [u8]) -> usize;
    fn write_memory(&mut self, region_id: u8, offset: u32, data: &[u8]) -> usize;
    fn inspect_video_state(&self) -> VideoDebugSnapshot;
    fn set_breakpoint(&mut self, cpu_id: u8, addr: u32, kind: BreakpointKind) -> u32;
    fn clear_breakpoint(&mut self, id: u32);

    fn list_breakpoints(&self) -> Vec<Breakpoint> {
        Vec::new()
    }
}
