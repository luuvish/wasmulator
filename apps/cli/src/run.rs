// SPDX-License-Identifier: MIT
//! Headless `wasmulator run` execution engine with movie, PNG/WAV, trace JSONL, and cheat support.

use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::Path;

use wasmulator_core_api::{
    AudioSink, CpuTraceRecord, DebugProbe, FrameContext, FrameStats, GpuCommandBuffer, InputFrame,
    Machine, NullAudioSink, OwnedFramebuffer, StepStats, SystemDescriptor, SystemId, VecAudioSink,
    CANONICAL_SAMPLE_RATE_HZ,
};
use wasmulator_runtime::{
    decode_wmlt, export_jsonl, import_jsonl, xxhash64, CheatEngine, WmovMovie, WmovPlayer,
    WMOV_MAGIC,
};

use crate::cli::{
    collect_all_media_slots, parse_firmware_specs, resolve_bool_override,
    resolve_gb_color_correction, resolve_saturn_pad_mode, resolve_sega32x_pad_mode,
    resolve_system_id, RunArgs,
};
use crate::error::CliError;
use crate::factory::{
    flush_amiga_persistent_media, flush_c64_persistent_media, flush_dos_persistent_media,
    flush_fmtowns_persistent_media, flush_pc98_persistent_media, flush_x68k_persistent_save,
    mount_launch_assets, parse_cheat_specs, MachineFactory, MachineLaunchConfig,
};
use crate::media_io::{
    framebuffer_to_rgba, hash_framebuffer, write_rgba_png, write_wav_stereo_pcm16,
};

/// Summary metrics returned by [`run_machine`].
#[derive(Clone, Debug)]
pub struct RunReport {
    pub system: SystemId,
    pub frames_executed: u64,
    pub total_cycles: u64,
    pub total_instructions: u64,
    pub final_frame_hash: Option<u64>,
    pub final_gpu_hash: Option<u64>,
    pub gpu_command_bytes: u32,
    pub audio_frames_captured: usize,
    pub trace_records_written: u64,
}

/// Allocates a single- or dual-screen [`OwnedFramebuffer`] matching `desc.displays`.
pub fn allocate_framebuffer(desc: &SystemDescriptor) -> OwnedFramebuffer {
    match desc.displays {
        [] => OwnedFramebuffer::new_single(256, 240),
        [d0] => OwnedFramebuffer::new_single(d0.max_width.max(1), d0.max_height.max(1)),
        [d0, d1, ..] => OwnedFramebuffer::new_dual(
            (d0.max_width.max(1), d0.max_height.max(1)),
            (d1.max_width.max(1), d1.max_height.max(1)),
        ),
    }
}

/// Allocates a reusable [`GpuCommandBuffer`] when `desc.supports_gpu_3d` is `true`.
pub fn allocate_gpu_command_buffer(desc: &SystemDescriptor) -> Option<GpuCommandBuffer> {
    if desc.supports_gpu_3d {
        Some(GpuCommandBuffer::with_capacity(65_536))
    } else {
        None
    }
}

/// Loads either a binary `.wmov` container or human-editable `.wmov.jsonl` file.
pub fn load_movie_file(path: &Path) -> Result<WmovMovie, CliError> {
    let bytes = fs::read(path)?;
    if bytes.len() >= 4 && bytes[0..4] == WMOV_MAGIC {
        Ok(WmovMovie::decode(&bytes)?)
    } else {
        let text = String::from_utf8(bytes).map_err(|e| {
            CliError::InvalidArgument(format!("movie file is not WMOV or UTF-8: {e}"))
        })?;
        Ok(import_jsonl(&text)?)
    }
}

/// Saves a [`WmovMovie`] as `.wmov.jsonl` if `path` ends with `.jsonl`, else binary `.wmov`.
pub fn save_movie_file(path: &Path, movie: &WmovMovie) -> Result<(), CliError> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)?;
        }
    }
    let is_jsonl = path
        .file_name()
        .and_then(|s| s.to_str())
        .map(|s| s.ends_with(".jsonl"))
        .unwrap_or(false);
    if is_jsonl {
        let text = export_jsonl(movie)?;
        fs::write(path, text)?;
    } else {
        let bin = movie.encode()?;
        fs::write(path, bin)?;
    }
    Ok(())
}

/// Formats a [`CpuTraceRecord`] into the canonical JSONL trace format specified in
/// `docs/architecture/04-verification-and-oracle.md` Section 4.
pub fn format_trace_jsonl_line(system: SystemId, rec: &CpuTraceRecord) -> String {
    match system {
        SystemId::Nes => format!(
            "{{\"cpu\":{},\"cycle\":{},\"pc\":\"0x{:04X}\",\"op\":\"0x{:02X}\",\"regs\":{{\"a\":\"0x{:02X}\",\"x\":\"0x{:02X}\",\"y\":\"0x{:02X}\",\"sp\":\"0x{:02X}\"}},\"flags\":\"0x{:02X}\"}}",
            rec.cpu_id,
            rec.cycle,
            rec.pc & 0xFFFF,
            rec.opcode & 0xFF,
            rec.regs[0] & 0xFF,
            rec.regs[1] & 0xFF,
            rec.regs[2] & 0xFF,
            rec.regs[3] & 0xFF,
            rec.flags & 0xFF,
        ),
        SystemId::Msx | SystemId::Pc88 => format!(
            "{{\"cpu\":{},\"cycle\":{},\"pc\":\"0x{:04X}\",\"op\":\"0x{:02X}\",\"regs\":{{\"af\":\"0x{:04X}\",\"bc\":\"0x{:04X}\",\"de\":\"0x{:04X}\",\"hl\":\"0x{:04X}\",\"ix\":\"0x{:04X}\",\"iy\":\"0x{:04X}\",\"sp\":\"0x{:04X}\",\"af_alt\":\"0x{:04X}\",\"bc_alt\":\"0x{:04X}\",\"de_alt\":\"0x{:04X}\",\"hl_alt\":\"0x{:04X}\",\"i\":\"0x{:02X}\",\"r\":\"0x{:02X}\",\"wz\":\"0x{:04X}\",\"im\":\"0x{:02X}\",\"iff\":\"0x{:02X}\"}},\"flags\":\"0x{:02X}\"}}",
            rec.cpu_id,
            rec.cycle,
            rec.pc & 0xFFFF,
            rec.opcode & 0xFF,
            rec.regs[0] & 0xFFFF,
            rec.regs[1] & 0xFFFF,
            rec.regs[2] & 0xFFFF,
            rec.regs[3] & 0xFFFF,
            rec.regs[4] & 0xFFFF,
            rec.regs[5] & 0xFFFF,
            rec.regs[6] & 0xFFFF,
            rec.regs[7] & 0xFFFF,
            rec.regs[8] & 0xFFFF,
            rec.regs[9] & 0xFFFF,
            rec.regs[10] & 0xFFFF,
            rec.regs[11] & 0xFF,
            rec.regs[12] & 0xFF,
            rec.regs[13] & 0xFFFF,
            rec.regs[14] & 0xFF,
            rec.regs[15] & 0xFF,
            rec.flags & 0xFF,
        ),
        SystemId::Snes => format!(
            "{{\"cpu\":{},\"cycle\":{},\"pc\":\"0x{:06X}\",\"op\":\"0x{:02X}\",\"regs\":{{\"a\":\"0x{:04X}\",\"x\":\"0x{:04X}\",\"y\":\"0x{:04X}\",\"s\":\"0x{:04X}\",\"d\":\"0x{:04X}\",\"pbr\":\"0x{:02X}\",\"dbr\":\"0x{:02X}\",\"p\":\"0x{:02X}\",\"e\":\"0x{:02X}\"}},\"flags\":\"0x{:02X}\"}}",
            rec.cpu_id,
            rec.cycle,
            rec.pc & 0x00FF_FFFF,
            rec.opcode & 0xFF,
            rec.regs[0] & 0xFFFF,
            rec.regs[1] & 0xFFFF,
            rec.regs[2] & 0xFFFF,
            rec.regs[3] & 0xFFFF,
            rec.regs[4] & 0xFFFF,
            rec.regs[5] & 0xFF,
            rec.regs[6] & 0xFF,
            rec.regs[7] & 0xFF,
            rec.regs[8] & 0x01,
            rec.flags & 0xFF,
        ),
        SystemId::Gb => format!(
            "{{\"cpu\":{},\"cycle\":{},\"pc\":\"0x{:04X}\",\"op\":\"0x{:02X}\",\"regs\":{{\"af\":\"0x{:04X}\",\"bc\":\"0x{:04X}\",\"de\":\"0x{:04X}\",\"hl\":\"0x{:04X}\",\"sp\":\"0x{:04X}\"}},\"flags\":\"0x{:02X}\"}}",
            rec.cpu_id,
            rec.cycle,
            rec.pc & 0xFFFF,
            rec.opcode & 0xFF,
            rec.regs[0] & 0xFFFF,
            rec.regs[1] & 0xFFFF,
            rec.regs[2] & 0xFFFF,
            rec.regs[3] & 0xFFFF,
            rec.regs[4] & 0xFFFF,
            rec.flags & 0xFF,
        ),
        SystemId::Pce => format!(
            "{{\"cpu\":{},\"cycle\":{},\"pc\":\"0x{:04X}\",\"op\":\"0x{:02X}\",\"regs\":{{\"a\":\"0x{:02X}\",\"x\":\"0x{:02X}\",\"y\":\"0x{:02X}\",\"sp\":\"0x{:02X}\",\"mpr0\":\"0x{:02X}\",\"mpr1\":\"0x{:02X}\",\"mpr2\":\"0x{:02X}\",\"mpr3\":\"0x{:02X}\",\"mpr4\":\"0x{:02X}\",\"mpr5\":\"0x{:02X}\",\"mpr6\":\"0x{:02X}\",\"mpr7\":\"0x{:02X}\"}},\"flags\":\"0x{:02X}\"}}",
            rec.cpu_id,
            rec.cycle,
            rec.pc & 0xFFFF,
            rec.opcode & 0xFF,
            rec.regs[0] & 0xFF,
            rec.regs[1] & 0xFF,
            rec.regs[2] & 0xFF,
            rec.regs[3] & 0xFF,
            rec.regs[4] & 0xFF,
            rec.regs[5] & 0xFF,
            rec.regs[6] & 0xFF,
            rec.regs[7] & 0xFF,
            rec.regs[8] & 0xFF,
            rec.regs[9] & 0xFF,
            rec.regs[10] & 0xFF,
            rec.regs[11] & 0xFF,
            rec.flags & 0xFF,
        ),
        SystemId::Md | SystemId::Sega32x | SystemId::NeoGeo | SystemId::Cps => format!(
            "{{\"cpu\":{},\"cycle\":{},\"pc\":\"0x{:06X}\",\"op\":\"0x{:04X}\",\"regs\":{{\"d0\":\"0x{:08X}\",\"d1\":\"0x{:08X}\",\"d2\":\"0x{:08X}\",\"d3\":\"0x{:08X}\",\"d4\":\"0x{:08X}\",\"d5\":\"0x{:08X}\",\"d6\":\"0x{:08X}\",\"d7\":\"0x{:08X}\",\"a0\":\"0x{:08X}\",\"a1\":\"0x{:08X}\",\"a2\":\"0x{:08X}\",\"a3\":\"0x{:08X}\",\"a4\":\"0x{:08X}\",\"a5\":\"0x{:08X}\",\"a6\":\"0x{:08X}\",\"a7\":\"0x{:08X}\"}},\"flags\":\"0x{:04X}\"}}",
            rec.cpu_id,
            rec.cycle,
            rec.pc & 0x00FF_FFFF,
            rec.opcode & 0xFFFF,
            rec.regs[0],
            rec.regs[1],
            rec.regs[2],
            rec.regs[3],
            rec.regs[4],
            rec.regs[5],
            rec.regs[6],
            rec.regs[7],
            rec.regs[8],
            rec.regs[9],
            rec.regs[10],
            rec.regs[11],
            rec.regs[12],
            rec.regs[13],
            rec.regs[14],
            rec.regs[15],
            rec.flags & 0xFFFF,
        ),
        SystemId::Sms | SystemId::Coleco => format!(
            "{{\"cpu\":{},\"cycle\":{},\"pc\":\"0x{:04X}\",\"op\":\"0x{:02X}\",\"regs\":{{\"af\":\"0x{:04X}\",\"bc\":\"0x{:04X}\",\"de\":\"0x{:04X}\",\"hl\":\"0x{:04X}\",\"ix\":\"0x{:04X}\",\"iy\":\"0x{:04X}\",\"sp\":\"0x{:04X}\",\"i\":\"0x{:02X}\",\"r\":\"0x{:02X}\"}},\"flags\":\"0x{:02X}\"}}",
            rec.cpu_id,
            rec.cycle,
            rec.pc & 0xFFFF,
            rec.opcode & 0xFF,
            rec.regs[0] & 0xFFFF,
            rec.regs[1] & 0xFFFF,
            rec.regs[2] & 0xFFFF,
            rec.regs[3] & 0xFFFF,
            rec.regs[4] & 0xFFFF,
            rec.regs[5] & 0xFFFF,
            rec.regs[6] & 0xFFFF,
            rec.regs[7] & 0xFF,
            rec.regs[8] & 0xFF,
            rec.flags & 0xFF,
        ),
        SystemId::X68k => format!(
            "{{\"cpu\":{},\"cycle\":{},\"pc\":\"0x{:08X}\",\"op\":\"0x{:04X}\",\"regs\":{{\"d0\":\"0x{:08X}\",\"d1\":\"0x{:08X}\",\"d2\":\"0x{:08X}\",\"d3\":\"0x{:08X}\",\"d4\":\"0x{:08X}\",\"d5\":\"0x{:08X}\",\"d6\":\"0x{:08X}\",\"d7\":\"0x{:08X}\",\"a0\":\"0x{:08X}\",\"a1\":\"0x{:08X}\",\"a2\":\"0x{:08X}\",\"a3\":\"0x{:08X}\",\"a4\":\"0x{:08X}\",\"a5\":\"0x{:08X}\",\"a6\":\"0x{:08X}\",\"a7\":\"0x{:08X}\"}},\"flags\":\"0x{:04X}\"}}",
            rec.cpu_id,
            rec.cycle,
            rec.pc,
            rec.opcode & 0xFFFF,
            rec.regs[0],
            rec.regs[1],
            rec.regs[2],
            rec.regs[3],
            rec.regs[4],
            rec.regs[5],
            rec.regs[6],
            rec.regs[7],
            rec.regs[8],
            rec.regs[9],
            rec.regs[10],
            rec.regs[11],
            rec.regs[12],
            rec.regs[13],
            rec.regs[14],
            rec.regs[15],
            rec.flags & 0xFFFF,
        ),
        SystemId::Mcd if rec.cpu_id == 2 => format!(
            "{{\"cpu\":{},\"cycle\":{},\"pc\":\"0x{:04X}\",\"op\":\"0x{:02X}\",\"regs\":{{\"af\":\"0x{:04X}\",\"bc\":\"0x{:04X}\",\"de\":\"0x{:04X}\",\"hl\":\"0x{:04X}\",\"sp\":\"0x{:04X}\"}},\"flags\":\"0x{:02X}\"}}",
            rec.cpu_id,
            rec.cycle,
            rec.pc & 0xFFFF,
            rec.opcode & 0xFF,
            rec.regs[0] & 0xFFFF,
            rec.regs[1] & 0xFFFF,
            rec.regs[2] & 0xFFFF,
            rec.regs[3] & 0xFFFF,
            rec.regs[4] & 0xFFFF,
            rec.flags & 0xFF,
        ),
        SystemId::Mcd => format!(
            "{{\"cpu\":{},\"cycle\":{},\"pc\":\"0x{:06X}\",\"op\":\"0x{:04X}\",\"regs\":{{\"d0\":\"0x{:08X}\",\"d1\":\"0x{:08X}\",\"d2\":\"0x{:08X}\",\"d3\":\"0x{:08X}\",\"d4\":\"0x{:08X}\",\"d5\":\"0x{:08X}\",\"d6\":\"0x{:08X}\",\"d7\":\"0x{:08X}\",\"a0\":\"0x{:08X}\",\"a1\":\"0x{:08X}\",\"a2\":\"0x{:08X}\",\"a3\":\"0x{:08X}\",\"a4\":\"0x{:08X}\",\"a5\":\"0x{:08X}\",\"a6\":\"0x{:08X}\",\"a7\":\"0x{:08X}\"}},\"flags\":\"0x{:04X}\"}}",
            rec.cpu_id,
            rec.cycle,
            rec.pc & 0x00FF_FFFF,
            rec.opcode & 0xFFFF,
            rec.regs[0],
            rec.regs[1],
            rec.regs[2],
            rec.regs[3],
            rec.regs[4],
            rec.regs[5],
            rec.regs[6],
            rec.regs[7],
            rec.regs[8],
            rec.regs[9],
            rec.regs[10],
            rec.regs[11],
            rec.regs[12],
            rec.regs[13],
            rec.regs[14],
            rec.regs[15],
            rec.flags & 0xFFFF,
        ),
        SystemId::C64 | SystemId::Atari | SystemId::Lynx => format!(
            "{{\"cpu\":{},\"cycle\":{},\"pc\":\"0x{:04X}\",\"op\":\"0x{:02X}\",\"regs\":{{\"a\":\"0x{:02X}\",\"x\":\"0x{:02X}\",\"y\":\"0x{:02X}\",\"sp\":\"0x{:02X}\"}},\"flags\":\"0x{:02X}\"}}",
            rec.cpu_id,
            rec.cycle,
            rec.pc & 0xFFFF,
            rec.opcode & 0xFF,
            rec.regs[0] & 0xFF,
            rec.regs[1] & 0xFF,
            rec.regs[2] & 0xFF,
            rec.regs[3] & 0xFF,
            rec.flags & 0xFF,
        ),
        SystemId::Amiga => format!(
            "{{\"cpu\":{},\"cycle\":{},\"pc\":\"0x{:08X}\",\"op\":\"0x{:04X}\",\"regs\":{{\"d0\":\"0x{:08X}\",\"d1\":\"0x{:08X}\",\"d2\":\"0x{:08X}\",\"d3\":\"0x{:08X}\",\"d4\":\"0x{:08X}\",\"d5\":\"0x{:08X}\",\"d6\":\"0x{:08X}\",\"d7\":\"0x{:08X}\",\"a0\":\"0x{:08X}\",\"a1\":\"0x{:08X}\",\"a2\":\"0x{:08X}\",\"a3\":\"0x{:08X}\",\"a4\":\"0x{:08X}\",\"a5\":\"0x{:08X}\",\"a6\":\"0x{:08X}\",\"a7\":\"0x{:08X}\"}},\"flags\":\"0x{:04X}\"}}",
            rec.cpu_id,
            rec.cycle,
            rec.pc,
            rec.opcode & 0xFFFF,
            rec.regs[0],
            rec.regs[1],
            rec.regs[2],
            rec.regs[3],
            rec.regs[4],
            rec.regs[5],
            rec.regs[6],
            rec.regs[7],
            rec.regs[8],
            rec.regs[9],
            rec.regs[10],
            rec.regs[11],
            rec.regs[12],
            rec.regs[13],
            rec.regs[14],
            rec.regs[15],
            rec.flags & 0xFFFF,
        ),
        SystemId::Pc98 | SystemId::Dos | SystemId::FmTowns => format!(
            "{{\"cpu\":{},\"cycle\":{},\"pc\":\"0x{:08X}\",\"op\":\"0x{:02X}\",\"regs\":{{\"eax\":\"0x{:08X}\",\"ecx\":\"0x{:08X}\",\"edx\":\"0x{:08X}\",\"ebx\":\"0x{:08X}\",\"esp\":\"0x{:08X}\",\"ebp\":\"0x{:08X}\",\"esi\":\"0x{:08X}\",\"edi\":\"0x{:08X}\",\"cs\":\"0x{:04X}\",\"ds\":\"0x{:04X}\",\"es\":\"0x{:04X}\",\"ss\":\"0x{:04X}\",\"cr0\":\"0x{:08X}\",\"cr3\":\"0x{:08X}\"}},\"flags\":\"0x{:08X}\"}}",
            rec.cpu_id,
            rec.cycle,
            rec.pc,
            rec.opcode & 0xFF,
            rec.regs[0],
            rec.regs[1],
            rec.regs[2],
            rec.regs[3],
            rec.regs[4],
            rec.regs[5],
            rec.regs[6],
            rec.regs[7],
            rec.regs[8] & 0xFFFF,
            rec.regs[9] & 0xFFFF,
            rec.regs[10] & 0xFFFF,
            rec.regs[11] & 0xFFFF,
            rec.regs[12],
            rec.regs[13],
            rec.flags,
        ),
        SystemId::Saturn => format!(
            "{{\"cpu\":{},\"cycle\":{},\"pc\":\"0x{:08X}\",\"op\":\"0x{:04X}\",\"regs\":{{\"r0\":\"0x{:08X}\",\"r1\":\"0x{:08X}\",\"r2\":\"0x{:08X}\",\"r3\":\"0x{:08X}\",\"r4\":\"0x{:08X}\",\"r5\":\"0x{:08X}\",\"r6\":\"0x{:08X}\",\"r7\":\"0x{:08X}\",\"r8\":\"0x{:08X}\",\"r9\":\"0x{:08X}\",\"r10\":\"0x{:08X}\",\"r11\":\"0x{:08X}\",\"r12\":\"0x{:08X}\",\"r13\":\"0x{:08X}\",\"r14\":\"0x{:08X}\",\"r15\":\"0x{:08X}\"}},\"flags\":\"0x{:08X}\"}}",
            rec.cpu_id,
            rec.cycle,
            rec.pc,
            rec.opcode & 0xFFFF,
            rec.regs[0],
            rec.regs[1],
            rec.regs[2],
            rec.regs[3],
            rec.regs[4],
            rec.regs[5],
            rec.regs[6],
            rec.regs[7],
            rec.regs[8],
            rec.regs[9],
            rec.regs[10],
            rec.regs[11],
            rec.regs[12],
            rec.regs[13],
            rec.regs[14],
            rec.regs[15],
            rec.flags,
        ),
        SystemId::Ws => format!(
            "{{\"cpu\":{},\"cycle\":{},\"pc\":\"0x{:05X}\",\"op\":\"0x{:02X}\",\"regs\":{{\"ax\":\"0x{:04X}\",\"cx\":\"0x{:04X}\",\"dx\":\"0x{:04X}\",\"bx\":\"0x{:04X}\",\"sp\":\"0x{:04X}\",\"bp\":\"0x{:04X}\",\"si\":\"0x{:04X}\",\"di\":\"0x{:04X}\",\"cs\":\"0x{:04X}\",\"ds\":\"0x{:04X}\",\"es\":\"0x{:04X}\",\"ss\":\"0x{:04X}\"}},\"flags\":\"0x{:04X}\"}}",
            rec.cpu_id,
            rec.cycle,
            rec.pc & 0x000F_FFFF,
            rec.opcode & 0xFF,
            rec.regs[0] & 0xFFFF,
            rec.regs[1] & 0xFFFF,
            rec.regs[2] & 0xFFFF,
            rec.regs[3] & 0xFFFF,
            rec.regs[4] & 0xFFFF,
            rec.regs[5] & 0xFFFF,
            rec.regs[6] & 0xFFFF,
            rec.regs[7] & 0xFFFF,
            rec.regs[8] & 0xFFFF,
            rec.regs[9] & 0xFFFF,
            rec.regs[10] & 0xFFFF,
            rec.regs[11] & 0xFFFF,
            rec.flags & 0xFFFF,
        ),
        SystemId::Ngp if rec.cpu_id == 1 => format!(
            "{{\"cpu\":{},\"cycle\":{},\"pc\":\"0x{:04X}\",\"op\":\"0x{:02X}\",\"regs\":{{\"af\":\"0x{:04X}\",\"bc\":\"0x{:04X}\",\"de\":\"0x{:04X}\",\"hl\":\"0x{:04X}\",\"sp\":\"0x{:04X}\"}},\"flags\":\"0x{:02X}\"}}",
            rec.cpu_id,
            rec.cycle,
            rec.pc & 0xFFFF,
            rec.opcode & 0xFF,
            rec.regs[0] & 0xFFFF,
            rec.regs[1] & 0xFFFF,
            rec.regs[2] & 0xFFFF,
            rec.regs[3] & 0xFFFF,
            rec.regs[4] & 0xFFFF,
            rec.flags & 0xFF,
        ),
        SystemId::Ngp => format!(
            "{{\"cpu\":{},\"cycle\":{},\"pc\":\"0x{:06X}\",\"op\":\"0x{:02X}\",\"regs\":{{\"xwa\":\"0x{:08X}\",\"xbc\":\"0x{:08X}\",\"xde\":\"0x{:08X}\",\"xhl\":\"0x{:08X}\",\"xix\":\"0x{:08X}\",\"xiy\":\"0x{:08X}\",\"xiz\":\"0x{:08X}\",\"xsp\":\"0x{:08X}\"}},\"flags\":\"0x{:04X}\"}}",
            rec.cpu_id,
            rec.cycle,
            rec.pc & 0x00FF_FFFF,
            rec.opcode & 0xFF,
            rec.regs[0],
            rec.regs[1],
            rec.regs[2],
            rec.regs[3],
            rec.regs[4],
            rec.regs[5],
            rec.regs[6],
            rec.regs[7],
            rec.flags & 0xFFFF,
        ),
        SystemId::Vb => format!(
            "{{\"cpu\":{},\"cycle\":{},\"pc\":\"0x{:08X}\",\"op\":\"0x{:08X}\",\"regs\":{{\"r0\":\"0x{:08X}\",\"r1\":\"0x{:08X}\",\"r2\":\"0x{:08X}\",\"r3\":\"0x{:08X}\",\"r4\":\"0x{:08X}\",\"r5\":\"0x{:08X}\",\"r6\":\"0x{:08X}\",\"r7\":\"0x{:08X}\",\"r8\":\"0x{:08X}\",\"r9\":\"0x{:08X}\",\"r10\":\"0x{:08X}\",\"r11\":\"0x{:08X}\",\"r12\":\"0x{:08X}\",\"r13\":\"0x{:08X}\",\"r14\":\"0x{:08X}\",\"r15\":\"0x{:08X}\"}},\"flags\":\"0x{:08X}\"}}",
            rec.cpu_id,
            rec.cycle,
            rec.pc,
            rec.opcode,
            rec.regs[0],
            rec.regs[1],
            rec.regs[2],
            rec.regs[3],
            rec.regs[4],
            rec.regs[5],
            rec.regs[6],
            rec.regs[7],
            rec.regs[8],
            rec.regs[9],
            rec.regs[10],
            rec.regs[11],
            rec.regs[12],
            rec.regs[13],
            rec.regs[14],
            rec.regs[15],
            rec.flags,
        ),
        _ => {
            let mut regs_json = String::from("{");
            for (i, &v) in rec.regs.iter().enumerate() {
                if i > 0 {
                    regs_json.push(',');
                }
                regs_json.push_str(&format!("\"r{i}\":\"0x{v:08X}\""));
            }
            regs_json.push('}');
            format!(
                "{{\"cpu\":{},\"cycle\":{},\"pc\":\"0x{:08X}\",\"op\":\"0x{:08X}\",\"regs\":{},\"flags\":\"0x{:08X}\"}}",
                rec.cpu_id, rec.cycle, rec.pc, rec.opcode, regs_json, rec.flags
            )
        }
    }
}

struct JsonlTraceProbe<W: Write> {
    system: SystemId,
    writer: W,
    count: u64,
    last_opcode: u32,
    io_err: Option<std::io::Error>,
}

impl<W: Write> JsonlTraceProbe<W> {
    fn new(system: SystemId, writer: W) -> Self {
        Self {
            system,
            writer,
            count: 0,
            last_opcode: 0,
            io_err: None,
        }
    }
}

impl<W: Write> DebugProbe for JsonlTraceProbe<W> {
    fn on_cpu_trace(&mut self, record: &CpuTraceRecord) {
        self.last_opcode = record.opcode;
        if self.io_err.is_some() {
            return;
        }
        let line = format_trace_jsonl_line(self.system, record);
        if let Err(err) = writeln!(self.writer, "{line}") {
            self.io_err = Some(err);
        } else {
            self.count += 1;
        }
    }
}

fn is_psp_cpu_halted(machine: &mut dyn Machine) -> bool {
    machine.inspector().is_some_and(|insp| {
        insp.read_registers(0)
            .iter()
            .any(|r| r.name == "HALT" && r.value != 0)
    })
}

/// Executes `wasmulator run` using the given [`MachineFactory`].
pub fn execute_run(args: &RunArgs, factory: &dyn MachineFactory) -> Result<RunReport, CliError> {
    let system = resolve_system_id(
        args.system.as_deref(),
        &args.media,
        &[
            args.cart_b.as_ref(),
            args.floppy_a.as_ref(),
            args.floppy_b.as_ref(),
            args.hdd.as_ref(),
            args.cassette.as_ref(),
        ],
    )?;
    let (media_path, mut extra_media_slots) = collect_all_media_slots(
        system,
        &args.media,
        args.save.as_ref(),
        args.cart_b.as_ref(),
        args.floppy_a.as_ref(),
        args.floppy_b.as_ref(),
        args.cassette.as_ref(),
    )?;
    if let Some(mc0) = args.mc0.as_ref() {
        if extra_media_slots.iter().any(|&(s, _)| s == 1) {
            return Err(CliError::InvalidArgument(format!(
                "media slot 1 specified multiple times (conflict with --mc0 '{}')",
                mc0.display()
            )));
        }
        extra_media_slots.push((1, mc0.clone()));
    }
    if let Some(mc1) = args.mc1.as_ref() {
        if extra_media_slots.iter().any(|&(s, _)| s == 2) {
            return Err(CliError::InvalidArgument(format!(
                "media slot 2 specified multiple times (conflict with --mc1 '{}')",
                mc1.display()
            )));
        }
        extra_media_slots.push((2, mc1.clone()));
    }
    if let Some(hdd) = args.hdd.as_ref() {
        let hdd_slot = match system {
            SystemId::X68k | SystemId::Pc98 | SystemId::Dos => 2,
            SystemId::FmTowns => 3,
            SystemId::Amiga => 4,
            _ => {
                return Err(CliError::InvalidArgument(format!(
                    "--hdd '{}' is only supported for '--system x68k', '--system pc98', '--system dos', '--system fmtowns', or '--system amiga'",
                    hdd.display()
                )));
            }
        };
        if extra_media_slots.iter().any(|&(s, _)| s == hdd_slot) {
            return Err(CliError::InvalidArgument(format!(
                "media slot {hdd_slot} specified multiple times (conflict with --hdd '{}')",
                hdd.display()
            )));
        }
        extra_media_slots.push((hdd_slot, hdd.clone()));
    }
    let config = MachineLaunchConfig {
        system,
        media_path,
        extra_media_slots,
        bios_slots: parse_firmware_specs(&args.bios, &args.firmware),
        profile: if system == SystemId::Pc98 {
            args.pc98_profile.clone().or_else(|| args.profile.clone())
        } else {
            args.profile.clone()
        },
        region: args.region.clone(),
        mapper: args.mapper.clone(),
        msx_audio: args.msx_audio,
        moonsound: args.moonsound,
        snes_pseudo_hires: args.snes_pseudo_hires,
        snes_deinterlace: args.snes_deinterlace.clone(),
        snes_mouse_port: args.snes_mouse_port,
        nds_3d_scale: args.nds_3d_scale,
        nds_lcd_correction: args.nds_lcd_correction,
        psp_3d_scale: args.psp_3d_scale,
        psp_wasm_jit: args.psp_wasm_jit,
        native_jit: args.native_jit,
        psp_lcd_correction: args.psp_lcd_correction,
        gba_lcd_color_correction: args.gba_lcd_color_correction,
        gb_palette: args.gb_palette.clone(),
        gb_color_correction: resolve_gb_color_correction(
            args.gb_color_correction,
            args.no_gb_color_correction,
        ),
        psx_scale: args.psx_scale,
        psx_pgxp: resolve_bool_override(args.psx_pgxp, args.no_psx_pgxp),
        psx_dither: resolve_bool_override(args.psx_dither, args.no_psx_dither),
        psx_controller: args.psx_controller.clone(),
        pce_color_space: args.pce_color_space.clone(),
        pce_sprite_limit: resolve_bool_override(args.pce_sprite_limit, args.no_pce_sprite_limit),
        pce_pad_mode: args.pce_pad_mode.clone(),
        pce_turbo_i: args.pce_turbo_i,
        pce_turbo_ii: args.pce_turbo_ii,
        pc88_mode: args.pc88_mode.clone(),
        pc88_scanlines: args.pc88_scanlines,
        pc88_disk_index: args.pc88_disk_index,
        pc88_disk2_index: args.pc88_disk2_index,
        md_pad_mode: args.md_pad_mode.clone(),
        md_deinterlace: args.md_deinterlace.clone(),
        md_composite_blend: args.md_composite_blend,
        md_sprite_limit: resolve_bool_override(args.md_sprite_limit, args.no_md_sprite_limit),
        md_ym2612_ladder: resolve_bool_override(args.md_ym2612_ladder, args.no_md_ym2612_ladder),
        sms_fm_mode: args.sms_fm_mode.clone(),
        sms_sprite_limit: resolve_bool_override(args.sms_sprite_limit, args.no_sms_sprite_limit),
        sms_gg_lcd_cc: resolve_bool_override(args.sms_gg_lcd_cc, args.no_sms_gg_lcd_cc),
        x68k_ram_mb: args.x68k_ram_mb,
        x68k_text: resolve_bool_override(args.x68k_text, args.no_x68k_text),
        x68k_gvram: resolve_bool_override(args.x68k_gvram, args.no_x68k_gvram),
        x68k_sprites: resolve_bool_override(args.x68k_sprites, args.no_x68k_sprites),
        x68k_bg: resolve_bool_override(args.x68k_bg, args.no_x68k_bg),
        x68k_extended_sprites: args.x68k_extended_sprites,
        x68k_save_path: if system == SystemId::X68k {
            args.save.clone()
        } else {
            None
        },
        pc98_sound: args.pc98_sound.clone(),
        pc98_scanlines: args.pc98_scanlines,
        pc98_disk_index: args.pc98_disk_index,
        pc98_disk2_index: args.pc98_disk2_index,
        n64_scale: args.n64_scale,
        n64_rsp_mode: args.n64_rsp.clone(),
        n64_rdp_mode: args.n64_rdp.clone(),
        n64_expansion_pak: resolve_bool_override(args.n64_expansion_pak, args.no_n64_expansion_pak),
        n64_vi_aa_divot: resolve_bool_override(args.n64_vi_aa_divot, args.no_n64_vi_aa_divot),
        n64_vi_gamma: resolve_bool_override(args.n64_vi_gamma, args.no_n64_vi_gamma),
        n64_widescreen: args.n64_widescreen,
        n64_pak: args.n64_pak.clone(),
        n64_wasm_jit: args.n64_wasm_jit,
        dc_scale: args.dc_scale,
        dc_cable: args.dc_cable.clone(),
        dc_oit: resolve_bool_override(args.dc_oit, args.no_dc_oit),
        dc_modifier_volumes: resolve_bool_override(
            args.dc_modifier_volumes,
            args.no_dc_modifier_volumes,
        ),
        dc_widescreen: args.dc_widescreen,
        dc_show_vmu_lcd: resolve_bool_override(args.dc_vmu_lcd, args.no_dc_vmu_lcd),
        dc_maple: args.dc_maple.clone(),
        dc_wasm_jit: args.dc_wasm_jit,
        saturn_scale: args.saturn_scale,
        saturn_mesh_smooth: resolve_bool_override(
            args.saturn_mesh_smooth,
            args.no_saturn_mesh_smooth,
        ),
        saturn_deinterlace_bob: resolve_bool_override(
            args.saturn_deinterlace_bob,
            args.no_saturn_deinterlace_bob,
        ),
        saturn_cart_slot: args.saturn_cart.clone(),
        saturn_pad_mode: resolve_saturn_pad_mode(args.saturn_3d_pad, args.no_saturn_3d_pad),
        saturn_wasm_jit: args.saturn_wasm_jit,
        sega32x_pad_mode: resolve_sega32x_pad_mode(
            args.sega32x_six_button,
            args.no_sega32x_six_button,
        ),
        sega32x_composite_blend: resolve_bool_override(
            args.sega32x_composite,
            args.no_sega32x_composite,
        ),
        sega32x_wasm_jit: args.sega32x_wasm_jit,
        neogeo_mode: args.neogeo_mode.clone(),
        neogeo_crop_overscan: resolve_bool_override(
            args.neogeo_crop_overscan,
            args.no_neogeo_crop_overscan,
        ),
        neogeo_sprite_limit: resolve_bool_override(
            args.neogeo_sprite_limit,
            args.no_neogeo_sprite_limit,
        ),
        neogeo_bios_mode: args.neogeo_bios_mode.clone(),
        neogeo_dip_switches: args.neogeo_dip,
        cps_board: args.cps_board.clone(),
        cps_rotation: args.cps_rotation.clone(),
        cps_tate_rotate_controls: resolve_bool_override(
            args.cps_tate_rotate_controls,
            args.no_cps_tate_rotate_controls,
        ),
        cps_players: args.cps_players,
        cps_qsound_echo: resolve_bool_override(args.cps_qsound_echo, args.no_cps_qsound_echo),
        cps_dips: args.cps_dips.clone(),
        ws_orientation: args.ws_orientation.clone(),
        ws_auto_rotate_controls: resolve_bool_override(
            args.ws_auto_rotate_controls,
            args.no_ws_auto_rotate_controls,
        ),
        ws_lcd_color_correction: resolve_bool_override(
            args.ws_lcd_color_correction,
            args.no_ws_lcd_color_correction,
        ),
        ws_lcd_persistence: resolve_bool_override(
            args.ws_lcd_persistence,
            args.no_ws_lcd_persistence,
        ),
        ws_mono_palette: args.ws_mono_palette.clone(),
        ngp_language: args.ngp_language.clone(),
        ngp_lcd_color_correction: resolve_bool_override(
            args.ngp_lcd_color_correction,
            args.no_ngp_lcd_color_correction,
        ),
        ngp_mono_palette: args.ngp_mono_palette.clone(),
        ngp_bios_mode: args.ngp_bios_mode.clone(),
        vb_stereo_mode: args.vb_stereo_mode.clone(),
        vb_eye_select: args.vb_eye_select.clone(),
        vb_anaglyph_ghosting: args.vb_anaglyph_ghosting,
        vb_parallax_scale: args.vb_parallax_scale,
        dos_ram_mb: args.dos_ram_mb,
        dos_cga_composite: resolve_bool_override(args.dos_cga_composite, args.no_dos_cga_composite),
        dos_wasm_jit: args.dos_wasm_jit,
        dos_save_path: if system == SystemId::Dos {
            args.save.clone()
        } else {
            None
        },
        fmtowns_ram_mb: args.fmtowns_ram_mb,
        fmtowns_scanlines: args.fmtowns_scanlines.clone(),
        fmtowns_wasm_jit: args.fmtowns_wasm_jit,
        fmtowns_save_path: if system == SystemId::FmTowns {
            args.save.clone()
        } else {
            None
        },
        mcd_pad_mode: args.mcd_pad_mode.clone(),
        mcd_deinterlace: args.mcd_deinterlace.clone(),
        mcd_composite_blend: resolve_bool_override(
            args.mcd_composite_blend,
            args.no_mcd_composite_blend,
        ),
        mcd_bram_cart: resolve_bool_override(args.mcd_bram_cart, args.no_mcd_bram_cart),
        c64_sid_model: args.c64_sid_model.clone(),
        c64_digi_boost: resolve_bool_override(args.c64_digi_boost, args.no_c64_digi_boost),
        c64_show_borders: resolve_bool_override(args.c64_show_borders, args.no_c64_show_borders),
        c64_joy_swap: resolve_bool_override(args.c64_joy_swap, args.no_c64_joy_swap),
        c64_mouse_1351: resolve_bool_override(args.c64_mouse_1351, args.no_c64_mouse_1351),
        c64_true_drive_1541: resolve_bool_override(
            args.c64_true_drive_1541,
            args.no_c64_true_drive_1541,
        ),
        amiga_chip_ram_kb: args.amiga_chip_ram_kb,
        amiga_slow_ram_kb: args.amiga_slow_ram_kb,
        amiga_fast_ram_mb: args.amiga_fast_ram_mb,
        amiga_deinterlace: args.amiga_deinterlace.clone(),
        amiga_audio_filter: args.amiga_audio_filter.clone(),
        amiga_stereo_sep: args.amiga_stereo_sep,
        amiga_floppy_turbo: resolve_bool_override(
            args.amiga_floppy_turbo,
            args.no_amiga_floppy_turbo,
        ),
        amiga_cd32_pad: resolve_bool_override(args.amiga_cd32_pad, args.no_amiga_cd32_pad),
        amiga_save_path: if system == SystemId::Amiga {
            args.save.clone()
        } else {
            None
        },
        coleco_sgm: resolve_bool_override(args.coleco_sgm, args.no_coleco_sgm),
        coleco_sprite_limit: resolve_bool_override(
            args.coleco_sprite_limit,
            args.no_coleco_sprite_limit,
        ),
        coleco_overscan_border: resolve_bool_override(
            args.coleco_overscan_border,
            args.no_coleco_overscan_border,
        ),
        coleco_bios_mode: args.coleco_bios_mode.clone(),
        coleco_controller: args.coleco_controller.clone(),
        atari_model: args.atari_model.clone(),
        atari_phosphor_blend: resolve_bool_override(
            args.atari_phosphor_blend,
            args.no_atari_phosphor_blend,
        ),
        atari_artifact_colors: resolve_bool_override(
            args.atari_artifact_colors,
            args.no_atari_artifact_colors,
        ),
        atari_controller: args.atari_controller.clone(),
        atari_pokey: args.atari_pokey.clone(),
        atari_hsc: resolve_bool_override(args.atari_hsc, args.no_atari_hsc),
        lynx_model: args.lynx_model.clone(),
        lynx_orientation: args.lynx_orientation.clone(),
        lynx_auto_rotate_controls: resolve_bool_override(
            args.lynx_auto_rotate_controls,
            args.no_lynx_auto_rotate_controls,
        ),
        lynx_lcd_color_correction: resolve_bool_override(
            args.lynx_lcd_color_correction,
            args.no_lynx_lcd_color_correction,
        ),
        lynx_lcd_grid: resolve_bool_override(args.lynx_lcd_grid, args.no_lynx_lcd_grid),
        lynx_bios_mode: args.lynx_bios_mode.clone(),
        smoke_case: None,
        writable_file_backing: true,
    };
    let mut machine = factory.create(&config)?;
    mount_launch_assets(&mut *machine, &config)?;
    let cheats = parse_cheat_specs(system, &args.cheats)?;
    let report = run_machine_inner(&mut *machine, args, &cheats, false)?;
    flush_x68k_persistent_save(&mut *machine, &config)?;
    flush_pc98_persistent_media(&mut *machine, &config)?;
    flush_dos_persistent_media(&mut *machine, &config)?;
    flush_fmtowns_persistent_media(&mut *machine, &config)?;
    flush_c64_persistent_media(&mut *machine, &config)?;
    flush_amiga_persistent_media(&mut *machine, &config)?;
    machine.flush_persistent_storage()?;
    Ok(report)
}

fn run_frame_with_context(
    machine: &mut dyn Machine,
    input: &InputFrame,
    fb: &mut OwnedFramebuffer,
    audio: &mut dyn AudioSink,
    gpu_cmds: Option<&mut GpuCommandBuffer>,
    present_video: bool,
) -> Result<FrameStats, CliError> {
    let mut ctx = FrameContext::new(input, fb, audio).with_present_video(present_video);
    if let Some(gpu) = gpu_cmds {
        ctx = ctx.with_gpu_commands(gpu);
    }
    Ok(machine.run_frame(&mut ctx)?)
}

fn step_instruction_with_context(
    machine: &mut dyn Machine,
    input: &InputFrame,
    fb: &mut OwnedFramebuffer,
    audio: &mut dyn AudioSink,
    gpu_cmds: Option<&mut GpuCommandBuffer>,
    present_video: bool,
    probe: Option<&mut dyn DebugProbe>,
) -> Result<StepStats, CliError> {
    let mut ctx = FrameContext::new(input, fb, audio).with_present_video(present_video);
    if let Some(gpu) = gpu_cmds {
        ctx = ctx.with_gpu_commands(gpu);
    }
    Ok(machine.step_instruction(&mut ctx, probe)?)
}

/// Runs an already-initialized [`Machine`] according to [`RunArgs`] and [`CheatEngine`].
pub fn run_machine(
    machine: &mut dyn Machine,
    args: &RunArgs,
    cheats: &CheatEngine,
) -> Result<RunReport, CliError> {
    run_machine_inner(machine, args, cheats, true)
}

fn run_machine_inner(
    machine: &mut dyn Machine,
    args: &RunArgs,
    cheats: &CheatEngine,
    flush_storage: bool,
) -> Result<RunReport, CliError> {
    let desc = machine.descriptor();
    let system = desc.id;
    let mut fb = allocate_framebuffer(desc);
    // Only capture a `WGP1` GPU command stream when explicitly requested via `--dump-gpu`.
    // Leaving `gpu_cmds` as `None` lets 3D-capable cores (e.g. NDS) run their deterministic
    // software 3D rasterizer so headless `--dump-frame` PNGs include full 2D + 3D output.
    let mut gpu_cmds = if args.dump_gpu.is_some() {
        allocate_gpu_command_buffer(desc)
    } else {
        None
    };

    let mut player = if let Some(movie_path) = &args.movie {
        let movie = load_movie_file(movie_path)?;
        if let Some(init_bytes) = movie.initial_state.as_deref() {
            let (_hdr, mut reader) = decode_wmlt(init_bytes, Some(system), None, None)?;
            machine.load_state(&mut reader)?;
        }
        Some(WmovPlayer::new(movie))
    } else {
        None
    };

    let target_frames = args
        .frames
        .or_else(|| player.as_ref().map(|p| p.total_frames()))
        .unwrap_or(60);

    let mut recorder = if args.record_movie.is_some() {
        let mut mov = WmovMovie::new(system, machine.media_fingerprint());
        mov.set_cheat_hash(cheats.active_table_hash());
        Some(mov)
    } else {
        None
    };

    if cheats.table().has_active_cheats() {
        machine.sync_cheats(cheats.table());
    }

    let capture_audio = args.dump_audio.is_some();
    let mut vec_audio = if capture_audio {
        VecAudioSink::with_capacity_frames((target_frames as usize).saturating_mul(850).max(2048))
    } else {
        VecAudioSink::with_capacity_frames(0)
    };
    let mut null_audio = NullAudioSink::new();

    let mut trace_probe = if let Some(trace_path) = &args.dump_trace {
        if let Some(parent) = trace_path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)?;
            }
        }
        let file = File::create(trace_path)?;
        Some(JsonlTraceProbe::new(system, BufWriter::new(file)))
    } else {
        None
    };

    let mut total_cycles = 0u64;
    let mut total_instructions = 0u64;
    let mut frames_executed = 0u64;

    for frame_idx in 0..target_frames {
        let input = player
            .as_mut()
            .and_then(|p| p.next_frame())
            .unwrap_or_else(InputFrame::neutral);

        if let Some(rec) = recorder.as_mut() {
            rec.push_frame(input);
        }

        if cheats.table().has_active_cheats() {
            machine.sync_cheats(cheats.table());
            if system == SystemId::Psp {
                if let Some(insp) = machine.inspector() {
                    cheats.apply_frame_to_inspector(insp);
                }
            }
        }

        let is_last_frame = frame_idx + 1 == target_frames;
        let present_video = args.dump_frame.is_some() || is_last_frame;
        fb.begin_frame();
        if let Some(gpu) = gpu_cmds.as_mut() {
            gpu.clear();
        }

        if let Some(probe) = trace_probe.as_mut() {
            // Instruction-level stepping until one video frame completes.
            const MAX_INSTR_PER_FRAME: u32 = 2_000_000;
            const MAX_PSP_TRACE_STEPS_PER_FRAME: u32 = 16_384;
            const MAX_PSX_TRACE_STEPS_PER_FRAME: u32 = 4_096;
            const MAX_PCE_TRACE_STEPS_PER_FRAME: u32 = 4_096;
            const MAX_MD_TRACE_STEPS_PER_FRAME: u32 = 4_096;
            const MAX_X68K_TRACE_STEPS_PER_FRAME: u32 = 4_096;
            const MAX_PC98_TRACE_STEPS_PER_FRAME: u32 = 4_096;
            const MAX_N64_TRACE_STEPS_PER_FRAME: u32 = 4_096;
            const MAX_DC_TRACE_STEPS_PER_FRAME: u32 = 4_096;
            const MAX_SATURN_TRACE_STEPS_PER_FRAME: u32 = 4_096;
            const MAX_SEGA32X_TRACE_STEPS_PER_FRAME: u32 = 4_096;
            const MAX_NEOGEO_TRACE_STEPS_PER_FRAME: u32 = 4_096;
            const MAX_CPS_TRACE_STEPS_PER_FRAME: u32 = 4_096;
            const MAX_WS_TRACE_STEPS_PER_FRAME: u32 = 4_096;
            const MAX_NGP_TRACE_STEPS_PER_FRAME: u32 = 4_096;
            const MAX_VB_TRACE_STEPS_PER_FRAME: u32 = 4_096;
            const MAX_DOS_TRACE_STEPS_PER_FRAME: u32 = 4_096;
            const MAX_FMTOWNS_TRACE_STEPS_PER_FRAME: u32 = 4_096;
            const MAX_MCD_TRACE_STEPS_PER_FRAME: u32 = 4_096;
            const MAX_C64_TRACE_STEPS_PER_FRAME: u32 = 4_096;
            const MAX_AMIGA_TRACE_STEPS_PER_FRAME: u32 = 4_096;
            const MAX_COLECO_TRACE_STEPS_PER_FRAME: u32 = 4_096;
            const MAX_ATARI_TRACE_STEPS_PER_FRAME: u32 = 4_096;
            const MAX_LYNX_TRACE_STEPS_PER_FRAME: u32 = 4_096;
            let max_steps = match system {
                SystemId::Psp => MAX_PSP_TRACE_STEPS_PER_FRAME,
                SystemId::Psx => MAX_PSX_TRACE_STEPS_PER_FRAME,
                SystemId::Pce => MAX_PCE_TRACE_STEPS_PER_FRAME,
                SystemId::Md => MAX_MD_TRACE_STEPS_PER_FRAME,
                SystemId::X68k => MAX_X68K_TRACE_STEPS_PER_FRAME,
                SystemId::Pc98 => MAX_PC98_TRACE_STEPS_PER_FRAME,
                SystemId::N64 => MAX_N64_TRACE_STEPS_PER_FRAME,
                SystemId::Dc => MAX_DC_TRACE_STEPS_PER_FRAME,
                SystemId::Saturn => MAX_SATURN_TRACE_STEPS_PER_FRAME,
                SystemId::Sega32x => MAX_SEGA32X_TRACE_STEPS_PER_FRAME,
                SystemId::NeoGeo => MAX_NEOGEO_TRACE_STEPS_PER_FRAME,
                SystemId::Cps => MAX_CPS_TRACE_STEPS_PER_FRAME,
                SystemId::Ws => MAX_WS_TRACE_STEPS_PER_FRAME,
                SystemId::Ngp => MAX_NGP_TRACE_STEPS_PER_FRAME,
                SystemId::Vb => MAX_VB_TRACE_STEPS_PER_FRAME,
                SystemId::Dos => MAX_DOS_TRACE_STEPS_PER_FRAME,
                SystemId::FmTowns => MAX_FMTOWNS_TRACE_STEPS_PER_FRAME,
                SystemId::Mcd => MAX_MCD_TRACE_STEPS_PER_FRAME,
                SystemId::C64 => MAX_C64_TRACE_STEPS_PER_FRAME,
                SystemId::Amiga => MAX_AMIGA_TRACE_STEPS_PER_FRAME,
                SystemId::Coleco => MAX_COLECO_TRACE_STEPS_PER_FRAME,
                SystemId::Atari => MAX_ATARI_TRACE_STEPS_PER_FRAME,
                SystemId::Lynx => MAX_LYNX_TRACE_STEPS_PER_FRAME,
                _ => MAX_INSTR_PER_FRAME,
            };
            let mut steps = 0u32;
            let mut completed = false;
            loop {
                let st = if capture_audio {
                    step_instruction_with_context(
                        machine,
                        &input,
                        &mut fb,
                        &mut vec_audio,
                        gpu_cmds.as_mut(),
                        present_video,
                        Some(probe),
                    )?
                } else {
                    step_instruction_with_context(
                        machine,
                        &input,
                        &mut fb,
                        &mut null_audio,
                        gpu_cmds.as_mut(),
                        present_video,
                        Some(probe),
                    )?
                };
                total_cycles = total_cycles.saturating_add(st.cycles_executed as u64);
                total_instructions =
                    total_instructions.saturating_add(st.instructions_executed as u64);
                steps += 1;
                if st.frame_completed {
                    completed = true;
                    break;
                }
                if system == SystemId::Psp {
                    let op = probe.last_opcode;
                    let may_halt = (op & 0xFC00_003F) == 0x0000_000C
                        || (op & 0xFE00_003F) == 0x4200_0020
                        || steps.is_multiple_of(64);
                    if may_halt && is_psp_cpu_halted(machine) {
                        break;
                    }
                }
                if steps >= max_steps {
                    break;
                }
            }
            if let Some(err) = probe.io_err.take() {
                return Err(CliError::Io(err));
            }
            // High-level systems whose `step_instruction` does not trigger VBlank/audio/video presentation;
            // finish the frame via `run_frame` after instruction tracing completes.
            if matches!(
                system,
                SystemId::Psp
                    | SystemId::Psx
                    | SystemId::Pce
                    | SystemId::Md
                    | SystemId::X68k
                    | SystemId::Pc98
                    | SystemId::N64
                    | SystemId::Dc
                    | SystemId::Saturn
                    | SystemId::Sega32x
                    | SystemId::NeoGeo
                    | SystemId::Cps
                    | SystemId::Ws
                    | SystemId::Ngp
                    | SystemId::Vb
                    | SystemId::Dos
                    | SystemId::FmTowns
                    | SystemId::Mcd
                    | SystemId::C64
                    | SystemId::Amiga
                    | SystemId::Coleco
                    | SystemId::Atari
                    | SystemId::Lynx
            ) && !completed
            {
                let stats = if capture_audio {
                    run_frame_with_context(
                        machine,
                        &input,
                        &mut fb,
                        &mut vec_audio,
                        gpu_cmds.as_mut(),
                        present_video,
                    )?
                } else {
                    run_frame_with_context(
                        machine,
                        &input,
                        &mut fb,
                        &mut null_audio,
                        gpu_cmds.as_mut(),
                        present_video,
                    )?
                };
                total_cycles = total_cycles.saturating_add(stats.cycles_executed);
                total_instructions = total_instructions.saturating_add(stats.instructions_executed);
            }
        } else {
            let stats = if capture_audio {
                run_frame_with_context(
                    machine,
                    &input,
                    &mut fb,
                    &mut vec_audio,
                    gpu_cmds.as_mut(),
                    present_video,
                )?
            } else {
                run_frame_with_context(
                    machine,
                    &input,
                    &mut fb,
                    &mut null_audio,
                    gpu_cmds.as_mut(),
                    present_video,
                )?
            };
            total_cycles = total_cycles.saturating_add(stats.cycles_executed);
            total_instructions = total_instructions.saturating_add(stats.instructions_executed);
        }

        frames_executed += 1;
    }

    let trace_records_written = if let Some(mut probe) = trace_probe {
        probe.writer.flush()?;
        probe.count
    } else {
        0
    };

    let final_frame_hash = hash_framebuffer(&fb);
    let final_gpu_hash = gpu_cmds.as_ref().map(|g| xxhash64(g.as_bytes(), 0));
    let gpu_command_bytes = gpu_cmds.as_ref().map_or(0, |g| g.len() as u32);

    if let Some(png_path) = &args.dump_frame {
        let img = framebuffer_to_rgba(&fb, false)?.ok_or_else(|| {
            CliError::MediaCodec(String::from(
                "machine did not present a video frame to dump",
            ))
        })?;
        write_rgba_png(png_path, img.width, img.height, &img.pixels)?;
    }

    if let Some(gpu_path) = &args.dump_gpu {
        let gpu = gpu_cmds.as_ref().ok_or_else(|| {
            CliError::InvalidArgument(format!(
                "--dump-gpu is only supported on 3D-capable systems (system '{system}' has supports_gpu_3d=false)"
            ))
        })?;
        if let Some(parent) = gpu_path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)?;
            }
        }
        fs::write(gpu_path, gpu.as_bytes())?;
    }

    if let Some(wav_path) = &args.dump_audio {
        write_wav_stereo_pcm16(wav_path, CANONICAL_SAMPLE_RATE_HZ, vec_audio.samples())?;
    }

    if let (Some(out_path), Some(mov)) = (&args.record_movie, &recorder) {
        save_movie_file(out_path, mov)?;
    }

    if flush_storage {
        machine.flush_persistent_storage()?;
    }

    Ok(RunReport {
        system,
        frames_executed,
        total_cycles,
        total_instructions,
        final_frame_hash,
        final_gpu_hash,
        gpu_command_bytes,
        audio_frames_captured: vec_audio.frames(),
        trace_records_written,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::media_io::{read_rgba_png, read_wav};
    use crate::mock::MockMachine;

    #[test]
    fn run_machine_dumps_png_wav_trace_and_movie() {
        let tmp = std::env::temp_dir().join(format!("wasmulator-run-test-{}", std::process::id()));
        fs::create_dir_all(&tmp).unwrap();
        let png_path = tmp.join("frame.png");
        let wav_path = tmp.join("audio.wav");
        let trace_path = tmp.join("trace.jsonl");
        let movie_path = tmp.join("rec.wmov");

        let mut machine = MockMachine::new();
        let args = RunArgs {
            system: Some(String::from("nes")),
            media: vec![tmp.join("dummy.nes").display().to_string()],
            frames: Some(5),
            record_movie: Some(movie_path.clone()),
            dump_frame: Some(png_path.clone()),
            dump_audio: Some(wav_path.clone()),
            cheats: vec![String::from("0010:8:AB")],
            ..Default::default()
        };
        let cheats = parse_cheat_specs(SystemId::Nes, &args.cheats).unwrap();
        let report = run_machine(&mut machine, &args, &cheats).unwrap();
        assert_eq!(report.frames_executed, 5);
        assert!(report.final_frame_hash.is_some());
        assert!(report.audio_frames_captured >= 5 * 790);
        assert_eq!(machine.mem[0x0010], 0xAB);

        let img = read_rgba_png(&png_path).unwrap();
        assert_eq!((img.width, img.height), (256, 240));

        let wav = read_wav(&wav_path).unwrap();
        assert_eq!(wav.sample_rate_hz, 48_000);
        assert_eq!(wav.channels, 2);
        assert!(wav.frame_count() >= 5 * 790);

        let mov = load_movie_file(&movie_path).unwrap();
        assert_eq!(mov.total_frames(), 5);

        // Now test trace dumping mode.
        let mut trace_machine = MockMachine::new();
        let trace_args = RunArgs {
            frames: Some(2),
            dump_frame: None,
            dump_audio: None,
            record_movie: None,
            dump_trace: Some(trace_path.clone()),
            cheats: vec![],
            ..args
        };
        let trace_report =
            run_machine(&mut trace_machine, &trace_args, &CheatEngine::new()).unwrap();
        assert!(trace_report.trace_records_written > 0);
        let trace_text = fs::read_to_string(&trace_path).unwrap();
        assert!(trace_text
            .lines()
            .next()
            .unwrap()
            .contains("\"pc\":\"0xC000\""));

        let _ = fs::remove_dir_all(&tmp);
    }
}
