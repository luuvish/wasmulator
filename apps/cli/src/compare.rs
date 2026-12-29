// SPDX-License-Identifier: MIT
//! Black-box oracle comparison suite (`wasmulator compare --mode <trace|frame|audio>`).
//!
//! - `trace`: canonical JSONL (or `nestest.log`) diff with first divergence, ±N context window,
//!   register deltas, and optional cycle/flag masks.
//! - `frame`: 2D exact `xxHash64` + pixel diff count AND 3D perceptual PSNR (dB), max per-channel
//!   delta, % mismatched pixels, and optional visual diff heatmap PNG.
//! - `audio`: DC-offset removal + FFT cross-correlation lag alignment + windowed RMS envelope
//!   difference (dB) + Welch FFT spectral magnitude distance (dB).

use std::collections::{BTreeMap, HashSet};
use std::f64::consts::TAU;
use std::fs;
use std::path::{Path, PathBuf};

use serde::Serialize;
use wasmulator_core_api::{GpuCommandIter, GPU_COMMAND_STREAM_MAGIC, GPU_COMMAND_STREAM_VERSION};
use wasmulator_runtime_common::xxhash64;

use crate::cli::{CompareArgs, CompareMode};
use crate::error::CliError;
use crate::media_io::{read_rgba_png, read_wav, write_rgba_png, RgbaImage, WavAudio};

/// Parsed tolerance key-value table from `--tolerance` (accepts `k=v,k2=v2` or JSON object).
#[derive(Clone, Debug, Default)]
pub struct ToleranceMap {
    values: BTreeMap<String, String>,
}

impl ToleranceMap {
    pub fn parse(raw: Option<&str>) -> Result<Self, CliError> {
        let mut values = BTreeMap::new();
        let Some(text) = raw.map(str::trim).filter(|s| !s.is_empty()) else {
            return Ok(Self { values });
        };

        if text.starts_with('{') {
            let obj: serde_json::Value = serde_json::from_str(text)?;
            let map = obj.as_object().ok_or_else(|| {
                CliError::InvalidArgument(String::from("--tolerance JSON must be an object"))
            })?;
            for (k, v) in map {
                let s = match v {
                    serde_json::Value::String(st) => st.clone(),
                    other => other.to_string(),
                };
                values.insert(k.to_ascii_lowercase(), s);
            }
        } else {
            for part in text.split([',', ';']) {
                let part = part.trim();
                if part.is_empty() {
                    continue;
                }
                let (k, v) = part.split_once('=').ok_or_else(|| {
                    CliError::InvalidArgument(format!(
                        "invalid tolerance entry '{part}' (expected key=value)"
                    ))
                })?;
                values.insert(k.trim().to_ascii_lowercase(), v.trim().to_string());
            }
        }

        Ok(Self { values })
    }

    pub fn has(&self, key: &str) -> bool {
        self.values.contains_key(key)
    }

    pub fn get_str(&self, key: &str) -> Option<&str> {
        self.values.get(key).map(String::as_str)
    }

    pub fn get_bool(&self, key: &str, default: bool) -> Result<bool, CliError> {
        let Some(raw) = self.get_str(key) else {
            return Ok(default);
        };
        match raw.to_ascii_lowercase().as_str() {
            "1" | "true" | "yes" | "on" => Ok(true),
            "0" | "false" | "no" | "off" => Ok(false),
            _ => Err(CliError::InvalidArgument(format!(
                "invalid bool tolerance '{key}={raw}'"
            ))),
        }
    }

    pub fn get_u64(&self, key: &str, default: u64) -> Result<u64, CliError> {
        let Some(raw) = self.get_str(key) else {
            return Ok(default);
        };
        parse_hex_or_dec_u64(raw)
            .ok_or_else(|| CliError::InvalidArgument(format!("invalid integer '{key}={raw}'")))
    }

    pub fn get_u32(&self, key: &str, default: u32) -> Result<u32, CliError> {
        let v = self.get_u64(key, default as u64)?;
        u32::try_from(v)
            .map_err(|_| CliError::InvalidArgument(format!("value out of u32 range for '{key}'")))
    }

    pub fn get_f64(&self, key: &str, default: f64) -> Result<f64, CliError> {
        let Some(raw) = self.get_str(key) else {
            return Ok(default);
        };
        raw.parse::<f64>()
            .map_err(|_| CliError::InvalidArgument(format!("invalid float '{key}={raw}'")))
    }
}

fn parse_hex_or_dec_u64(s: &str) -> Option<u64> {
    let t = s.trim();
    if let Some(hex) = t.strip_prefix("0x").or_else(|| t.strip_prefix("0X")) {
        u64::from_str_radix(hex, 16).ok()
    } else if let Some(hex) = t.strip_prefix('$') {
        u64::from_str_radix(hex, 16).ok()
    } else {
        t.parse::<u64>().ok()
    }
}

fn parse_json_u32(val: &serde_json::Value) -> Option<u32> {
    match val {
        serde_json::Value::Number(n) => n.as_u64().and_then(|v| u32::try_from(v).ok()),
        serde_json::Value::String(s) => parse_hex_or_dec_u64(s).and_then(|v| u32::try_from(v).ok()),
        _ => None,
    }
}

fn parse_json_u64(val: &serde_json::Value) -> Option<u64> {
    match val {
        serde_json::Value::Number(n) => n.as_u64(),
        serde_json::Value::String(s) => parse_hex_or_dec_u64(s),
        _ => None,
    }
}

// =============================================================================
// 1. Trace Mode
// =============================================================================

/// Normalized CPU instruction trace entry parsed from canonical JSONL or `nestest.log`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct TraceEntry {
    pub line_number: usize,
    pub cpu: u8,
    pub cycle: u64,
    pub pc: u32,
    pub op: u32,
    pub flags: u32,
    pub regs: BTreeMap<String, u32>,
}

/// Configuration controlling trace comparison strictness.
#[derive(Clone, Debug)]
pub struct TraceCompareConfig {
    pub ignore_cycles: bool,
    pub cycle_tolerance: u64,
    pub flag_mask: u32,
    pub context_window: usize,
    pub ignore_regs: HashSet<String>,
    pub max_instructions: Option<usize>,
}

impl Default for TraceCompareConfig {
    fn default() -> Self {
        Self {
            ignore_cycles: false,
            cycle_tolerance: 0,
            flag_mask: 0xFFFF_FFFF,
            context_window: 10,
            ignore_regs: HashSet::new(),
            max_instructions: None,
        }
    }
}

impl TraceCompareConfig {
    pub fn from_tolerance(tol: &ToleranceMap) -> Result<Self, CliError> {
        let mut ignore_regs = HashSet::new();
        if let Some(raw) = tol.get_str("ignore_regs") {
            for r in raw.split('|') {
                let r = r.trim().to_ascii_lowercase();
                if !r.is_empty() {
                    ignore_regs.insert(r);
                }
            }
        }
        let max_instructions = if tol.has("max_instructions") {
            Some(tol.get_u64("max_instructions", 0)? as usize)
        } else {
            None
        };
        Ok(Self {
            ignore_cycles: tol.get_bool("ignore_cycles", false)?,
            cycle_tolerance: tol.get_u64("cycle_tolerance", 0)?,
            flag_mask: tol.get_u32("flag_mask", 0xFFFF_FFFF)?,
            context_window: tol.get_u64("context", 10)? as usize,
            ignore_regs,
            max_instructions,
        })
    }
}

/// Field-level difference on the first divergent trace instruction.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct FieldDelta {
    pub field: String,
    pub actual: String,
    pub oracle: String,
}

/// Paired context line around a trace divergence.
#[derive(Clone, Debug, Serialize)]
pub struct TraceContextRow {
    pub index: usize,
    pub marker: &'static str,
    pub actual: Option<TraceEntry>,
    pub oracle: Option<TraceEntry>,
}

/// Structured result of `--mode trace`.
#[derive(Clone, Debug, Serialize)]
pub struct TraceCompareReport {
    pub passed: bool,
    pub instructions_compared: usize,
    pub actual_count: usize,
    pub oracle_count: usize,
    pub first_divergence_index: Option<usize>,
    pub deltas: Vec<FieldDelta>,
    pub context: Vec<TraceContextRow>,
    pub summary: String,
}

/// Parses a single canonical JSONL or `nestest.log` trace line.
pub fn parse_trace_line(line: &str, line_number: usize) -> Result<TraceEntry, CliError> {
    let trimmed = line.trim();
    if trimmed.starts_with('{') {
        let v: serde_json::Value = serde_json::from_str(trimmed)?;
        let obj = v.as_object().ok_or_else(|| {
            CliError::InvalidArgument(format!("line {line_number}: expected JSON object"))
        })?;
        let cpu = obj.get("cpu").and_then(parse_json_u32).unwrap_or(0) as u8;
        let cycle = obj.get("cycle").and_then(parse_json_u64).unwrap_or(0);
        let pc = obj
            .get("pc")
            .and_then(parse_json_u32)
            .ok_or_else(|| CliError::InvalidArgument(format!("line {line_number}: missing pc")))?;
        let op = obj
            .get("op")
            .or_else(|| obj.get("opcode"))
            .and_then(parse_json_u32)
            .unwrap_or(0);
        let flags = obj.get("flags").and_then(parse_json_u32).unwrap_or(0);
        let mut regs = BTreeMap::new();
        if let Some(reg_obj) = obj.get("regs").and_then(|r| r.as_object()) {
            for (k, rv) in reg_obj {
                if let Some(parsed) = parse_json_u32(rv) {
                    regs.insert(k.to_ascii_lowercase(), parsed);
                }
            }
        }
        Ok(TraceEntry {
            line_number,
            cpu,
            cycle,
            pc,
            op,
            flags,
            regs,
        })
    } else {
        parse_nestest_trace_line(trimmed, line_number)
    }
}

/// Parses a standard `nestest.log` golden CPU trace line:
/// `C000  4C F5 C5  JMP $C5F5                       A:00 X:00 Y:00 P:24 SP:FD PPU:  0, 21 CYC:7`
pub fn parse_nestest_trace_line(line: &str, line_number: usize) -> Result<TraceEntry, CliError> {
    if line.len() < 8 {
        return Err(CliError::InvalidArgument(format!(
            "line {line_number}: malformed trace line"
        )));
    }
    let pc_str = line.get(0..4).ok_or_else(|| {
        CliError::InvalidArgument(format!("line {line_number}: missing nestest PC"))
    })?;
    let pc = u32::from_str_radix(pc_str.trim(), 16).map_err(|_| {
        CliError::InvalidArgument(format!("line {line_number}: invalid PC '{pc_str}'"))
    })?;
    let op_str = line.get(6..8).unwrap_or("00").trim();
    let op = u32::from_str_radix(op_str, 16).map_err(|_| {
        CliError::InvalidArgument(format!("line {line_number}: invalid opcode '{op_str}'"))
    })?;

    let extract_hex = |prefix: &str| -> Result<u32, CliError> {
        let pos = line.find(prefix).ok_or_else(|| {
            CliError::InvalidArgument(format!("line {line_number}: missing '{prefix}'"))
        })?;
        let rest = &line[pos + prefix.len()..];
        let tok = rest.split_whitespace().next().unwrap_or("");
        u32::from_str_radix(tok, 16).map_err(|_| {
            CliError::InvalidArgument(format!(
                "line {line_number}: invalid hex for '{prefix}' ('{tok}')"
            ))
        })
    };

    let a = extract_hex("A:")?;
    let x = extract_hex("X:")?;
    let y = extract_hex("Y:")?;
    let p = extract_hex("P:")?;
    let sp = extract_hex("SP:")?;
    let cycle = if let Some(pos) = line.find("CYC:") {
        let tok = line[pos + 4..].split_whitespace().next().unwrap_or("0");
        tok.parse::<u64>().map_err(|_| {
            CliError::InvalidArgument(format!("line {line_number}: invalid CYC '{tok}'"))
        })?
    } else {
        0
    };

    let mut regs = BTreeMap::new();
    regs.insert(String::from("a"), a);
    regs.insert(String::from("x"), x);
    regs.insert(String::from("y"), y);
    regs.insert(String::from("sp"), sp);

    Ok(TraceEntry {
        line_number,
        cpu: 0,
        cycle,
        pc,
        op,
        flags: p,
        regs,
    })
}

/// Parses an entire trace document (canonical JSONL or `nestest.log`).
pub fn parse_trace_text(text: &str) -> Result<Vec<TraceEntry>, CliError> {
    let mut entries = Vec::new();
    for (idx, line) in text.lines().enumerate() {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        entries.push(parse_trace_line(trimmed, idx + 1)?);
    }
    Ok(entries)
}

/// Compares two parsed traces, reporting the first divergent instruction, register deltas, and
/// `±context_window` instructions around the divergence.
pub fn compare_traces(
    actual: &[TraceEntry],
    oracle: &[TraceEntry],
    cfg: &TraceCompareConfig,
) -> TraceCompareReport {
    let limit = actual
        .len()
        .min(oracle.len())
        .min(cfg.max_instructions.unwrap_or(usize::MAX));

    let mut first_div: Option<usize> = None;
    let mut deltas = Vec::new();

    for i in 0..limit {
        let a = &actual[i];
        let o = &oracle[i];
        let mut row_deltas = Vec::new();

        if a.cpu != o.cpu {
            row_deltas.push(FieldDelta {
                field: String::from("cpu"),
                actual: a.cpu.to_string(),
                oracle: o.cpu.to_string(),
            });
        }
        if a.pc != o.pc {
            row_deltas.push(FieldDelta {
                field: String::from("pc"),
                actual: format!("0x{:04X}", a.pc),
                oracle: format!("0x{:04X}", o.pc),
            });
        }
        if a.op != o.op {
            row_deltas.push(FieldDelta {
                field: String::from("op"),
                actual: format!("0x{:02X}", a.op),
                oracle: format!("0x{:02X}", o.op),
            });
        }
        if (a.flags & cfg.flag_mask) != (o.flags & cfg.flag_mask) {
            row_deltas.push(FieldDelta {
                field: String::from("flags"),
                actual: format!("0x{:02X}", a.flags & cfg.flag_mask),
                oracle: format!("0x{:02X}", o.flags & cfg.flag_mask),
            });
        }
        if !cfg.ignore_cycles && a.cycle.abs_diff(o.cycle) > cfg.cycle_tolerance {
            row_deltas.push(FieldDelta {
                field: String::from("cycle"),
                actual: a.cycle.to_string(),
                oracle: o.cycle.to_string(),
            });
        }

        // Compare union of register keys excluding ignored registers.
        let mut all_keys: Vec<&String> = a.regs.keys().chain(o.regs.keys()).collect();
        all_keys.sort();
        all_keys.dedup();
        for key in all_keys {
            if cfg.ignore_regs.contains(key) {
                continue;
            }
            let av = a.regs.get(key).copied();
            let ov = o.regs.get(key).copied();
            if av != ov {
                row_deltas.push(FieldDelta {
                    field: format!("reg.{key}"),
                    actual: av
                        .map(|v| format!("0x{v:02X}"))
                        .unwrap_or_else(|| String::from("<missing>")),
                    oracle: ov
                        .map(|v| format!("0x{v:02X}"))
                        .unwrap_or_else(|| String::from("<missing>")),
                });
            }
        }

        if !row_deltas.is_empty() {
            first_div = Some(i);
            deltas = row_deltas;
            break;
        }
    }

    // Check length mismatch when no content divergence happened within `limit`.
    let target_len_mismatch =
        first_div.is_none() && cfg.max_instructions.is_none() && actual.len() != oracle.len();
    if target_len_mismatch {
        first_div = Some(limit);
        deltas.push(FieldDelta {
            field: String::from("length"),
            actual: actual.len().to_string(),
            oracle: oracle.len().to_string(),
        });
    }

    let mut context = Vec::new();
    if let Some(div_idx) = first_div {
        let start = div_idx.saturating_sub(cfg.context_window);
        let max_len = actual.len().max(oracle.len());
        let end = (div_idx + cfg.context_window + 1).min(max_len);
        for idx in start..end {
            context.push(TraceContextRow {
                index: idx,
                marker: if idx == div_idx { ">>>" } else { "   " },
                actual: actual.get(idx).cloned(),
                oracle: oracle.get(idx).cloned(),
            });
        }
    }

    let passed = first_div.is_none();
    let summary = if passed {
        format!("TRACE MATCH: {limit} instruction(s) matched with 0 divergences")
    } else {
        let idx = first_div.unwrap_or(0);
        let fields: Vec<String> = deltas
            .iter()
            .map(|d| format!("{} (actual={} oracle={})", d.field, d.actual, d.oracle))
            .collect();
        format!(
            "TRACE DIVERGENCE at instruction #{idx}: {}",
            fields.join(", ")
        )
    };

    TraceCompareReport {
        passed,
        instructions_compared: if let Some(d) = first_div {
            d + 1
        } else {
            limit
        },
        actual_count: actual.len(),
        oracle_count: oracle.len(),
        first_divergence_index: first_div,
        deltas,
        context,
        summary,
    }
}

// =============================================================================
// 2. Frame Mode (2D Exact xxHash64 + 3D Perceptual PSNR + Visual Heatmap)
// =============================================================================

/// Configuration controlling frame comparison mode (2D exact vs 3D perceptual).
#[derive(Clone, Debug)]
pub struct FrameCompareConfig {
    pub perceptual: bool,
    pub min_psnr_db: f64,
    pub max_channel_delta: u8,
    pub max_diff_pct: f64,
    pub ignore_alpha: bool,
    pub diff_heatmap_out: Option<PathBuf>,
}

impl Default for FrameCompareConfig {
    fn default() -> Self {
        Self {
            perceptual: false,
            min_psnr_db: 38.0,
            max_channel_delta: 0,
            max_diff_pct: 0.0,
            ignore_alpha: false,
            diff_heatmap_out: None,
        }
    }
}

impl FrameCompareConfig {
    pub fn from_tolerance(tol: &ToleranceMap, diff_out: Option<&Path>) -> Result<Self, CliError> {
        let has_perceptual_knob = tol.has("min_psnr_db")
            || tol.has("max_channel_delta")
            || tol.has("max_diff_pct")
            || tol.get_bool("perceptual", false)?;
        let perceptual = tol.get_bool("perceptual", has_perceptual_knob)?;
        let min_psnr_db =
            tol.get_f64("min_psnr_db", if perceptual { 38.0 } else { f64::INFINITY })?;
        let max_channel_delta =
            tol.get_u32("max_channel_delta", if perceptual { 255 } else { 0 })? as u8;
        let max_diff_pct = tol.get_f64("max_diff_pct", if perceptual { 100.0 } else { 0.0 })?;
        let ignore_alpha = tol.get_bool("ignore_alpha", false)?;
        let diff_heatmap_out = diff_out
            .map(Path::to_path_buf)
            .or_else(|| tol.get_str("heatmap").map(PathBuf::from));

        Ok(Self {
            perceptual,
            min_psnr_db,
            max_channel_delta,
            max_diff_pct,
            ignore_alpha,
            diff_heatmap_out,
        })
    }
}

/// Structured result of `--mode frame`.
#[derive(Clone, Debug, Serialize)]
pub struct FrameCompareReport {
    pub passed: bool,
    pub mode: &'static str,
    pub width: u32,
    pub height: u32,
    pub actual_xxhash64: String,
    pub oracle_xxhash64: String,
    pub exact_match: bool,
    pub total_pixels: usize,
    pub diff_pixel_count: usize,
    pub diff_pixel_pct: f64,
    pub max_channel_delta: u8,
    pub mse: f64,
    pub psnr_db: Option<f64>,
    pub heatmap_written: Option<String>,
    pub summary: String,
}

/// Builds a visual difference heatmap RGBA image highlighting per-pixel deltas.
pub fn build_diff_heatmap(actual: &RgbaImage, oracle: &RgbaImage, ignore_alpha: bool) -> RgbaImage {
    let total = actual.width as usize * actual.height as usize;
    let mut out = vec![0u8; total * 4];
    let channels = if ignore_alpha { 3 } else { 4 };

    for i in 0..total {
        let base = i * 4;
        let mut max_d = 0u8;
        for c in 0..channels {
            let d = actual.pixels[base + c].abs_diff(oracle.pixels[base + c]);
            if d > max_d {
                max_d = d;
            }
        }
        if max_d == 0 {
            // Subtle dimmed grayscale background so matching geometry remains visible.
            let luma = ((actual.pixels[base] as u16 * 77
                + actual.pixels[base + 1] as u16 * 150
                + actual.pixels[base + 2] as u16 * 29)
                >> 10) as u8;
            out[base] = luma;
            out[base + 1] = luma;
            out[base + 2] = luma;
            out[base + 3] = 0xFF;
        } else {
            // Amplify small differences 4x onto a blue -> cyan -> yellow -> red heat ramp.
            let intensity = max_d.saturating_mul(4);
            let (r, g, b) = if intensity < 85 {
                let t = intensity * 3;
                (0u8, t, 255u8)
            } else if intensity < 170 {
                let t = (intensity - 85) * 3;
                (t, 255u8, 255u8 - t)
            } else {
                let t = (intensity - 170) * 3;
                (255u8, 255u8.saturating_sub(t), 0u8)
            };
            out[base] = r;
            out[base + 1] = g;
            out[base + 2] = b;
            out[base + 3] = 0xFF;
        }
    }

    RgbaImage {
        width: actual.width,
        height: actual.height,
        pixels: out,
    }
}

/// Compares two RGBA framebuffers (2D exact `xxHash64` + 3D perceptual PSNR / channel delta).
pub fn compare_frames(
    actual: &RgbaImage,
    oracle: &RgbaImage,
    cfg: &FrameCompareConfig,
) -> Result<FrameCompareReport, CliError> {
    if actual.width != oracle.width || actual.height != oracle.height {
        return Err(CliError::ComparisonFailed(format!(
            "frame dimension mismatch: actual={}x{} vs oracle={}x{}",
            actual.width, actual.height, oracle.width, oracle.height
        )));
    }

    let actual_hash = xxhash64(&actual.pixels, 0);
    let oracle_hash = xxhash64(&oracle.pixels, 0);
    let total_pixels = actual.width as usize * actual.height as usize;
    let channels = if cfg.ignore_alpha { 3usize } else { 4usize };

    let mut diff_pixel_count = 0usize;
    let mut max_channel_delta = 0u8;
    let mut sq_err_sum = 0.0f64;

    for i in 0..total_pixels {
        let base = i * 4;
        let mut px_diff = false;
        for c in 0..channels {
            let d = actual.pixels[base + c].abs_diff(oracle.pixels[base + c]);
            if d > 0 {
                px_diff = true;
                if d > max_channel_delta {
                    max_channel_delta = d;
                }
                let df = d as f64;
                sq_err_sum += df * df;
            }
        }
        if px_diff {
            diff_pixel_count += 1;
        }
    }

    let denom = (total_pixels * channels).max(1) as f64;
    let mse = sq_err_sum / denom;
    let psnr_db = if mse == 0.0 {
        f64::INFINITY
    } else {
        10.0 * ((255.0 * 255.0) / mse).log10()
    };
    let diff_pixel_pct = if total_pixels == 0 {
        0.0
    } else {
        (diff_pixel_count as f64 * 100.0) / (total_pixels as f64)
    };
    let exact_match = diff_pixel_count == 0;

    let heatmap_written = if let Some(path) = &cfg.diff_heatmap_out {
        let heatmap = build_diff_heatmap(actual, oracle, cfg.ignore_alpha);
        write_rgba_png(path, heatmap.width, heatmap.height, &heatmap.pixels)?;
        Some(path.display().to_string())
    } else {
        None
    };

    let passed = if cfg.perceptual {
        psnr_db >= cfg.min_psnr_db
            && max_channel_delta <= cfg.max_channel_delta
            && diff_pixel_pct <= cfg.max_diff_pct
    } else {
        exact_match
    };

    let psnr_display = if psnr_db.is_infinite() {
        String::from("inf")
    } else {
        format!("{psnr_db:.2}")
    };
    let mode = if cfg.perceptual {
        "3d-perceptual"
    } else {
        "2d-exact"
    };
    let summary = format!(
        "FRAME {} ({mode}): xxhash64 actual={actual_hash:016x} oracle={oracle_hash:016x}, diff_px={diff_pixel_count}/{total_pixels} ({diff_pixel_pct:.3}%), max_delta={max_channel_delta}, psnr={psnr_display} dB",
        if passed { "PASS" } else { "FAIL" }
    );

    Ok(FrameCompareReport {
        passed,
        mode,
        width: actual.width,
        height: actual.height,
        actual_xxhash64: format!("{actual_hash:016x}"),
        oracle_xxhash64: format!("{oracle_hash:016x}"),
        exact_match,
        total_pixels,
        diff_pixel_count,
        diff_pixel_pct,
        max_channel_delta,
        mse,
        psnr_db: if psnr_db.is_finite() {
            Some(psnr_db)
        } else {
            None
        },
        heatmap_written,
        summary,
    })
}

// =============================================================================
// 3. Audio Mode (DC Removal + FFT Cross-Correlation + Windowed RMS + Spectral dB)
// =============================================================================

/// Configuration controlling audio oracle comparison tolerances.
#[derive(Clone, Debug)]
pub struct AudioCompareConfig {
    pub max_lag_frames: usize,
    pub max_rms_diff_db: f64,
    pub max_spectral_diff_db: f64,
    pub min_correlation: f64,
    pub rms_window_frames: usize,
    pub fft_size: usize,
}

impl Default for AudioCompareConfig {
    fn default() -> Self {
        Self {
            max_lag_frames: 2048,
            max_rms_diff_db: 3.0,
            max_spectral_diff_db: 6.0,
            min_correlation: 0.90,
            rms_window_frames: 512,
            fft_size: 1024,
        }
    }
}

impl AudioCompareConfig {
    pub fn from_tolerance(tol: &ToleranceMap) -> Result<Self, CliError> {
        let d = Self::default();
        let fft_raw = tol.get_u64("fft_size", d.fft_size as u64)? as usize;
        let fft_size = fft_raw.max(64).next_power_of_two();
        Ok(Self {
            max_lag_frames: tol.get_u64("max_lag", d.max_lag_frames as u64)? as usize,
            max_rms_diff_db: tol.get_f64("max_rms_diff_db", d.max_rms_diff_db)?,
            max_spectral_diff_db: tol.get_f64("max_spectral_diff_db", d.max_spectral_diff_db)?,
            min_correlation: tol.get_f64("min_correlation", d.min_correlation)?,
            rms_window_frames: (tol.get_u64("rms_window", d.rms_window_frames as u64)? as usize)
                .max(16),
            fft_size,
        })
    }
}

/// Structured result of `--mode audio`.
#[derive(Clone, Debug, Serialize)]
pub struct AudioCompareReport {
    pub passed: bool,
    pub sample_rate_hz: u32,
    pub aligned_frames: usize,
    pub actual_dc_offset: f64,
    pub oracle_dc_offset: f64,
    pub best_lag_frames: isize,
    pub peak_correlation: f64,
    pub mean_rms_diff_db: f64,
    pub max_rms_diff_db: f64,
    pub mean_spectral_diff_db: f64,
    pub max_spectral_diff_db: f64,
    pub summary: String,
}

/// Minimal clean-room complex number for iterative radix-2 Cooley-Tukey FFT.
#[derive(Copy, Clone, Debug, Default)]
struct Complex {
    re: f64,
    im: f64,
}

impl Complex {
    #[inline]
    fn new(re: f64, im: f64) -> Self {
        Self { re, im }
    }

    #[inline]
    fn conj(self) -> Self {
        Self {
            re: self.re,
            im: -self.im,
        }
    }

    #[inline]
    fn mul(self, rhs: Self) -> Self {
        Self {
            re: self.re * rhs.re - self.im * rhs.im,
            im: self.re * rhs.im + self.im * rhs.re,
        }
    }

    #[inline]
    fn add(self, rhs: Self) -> Self {
        Self {
            re: self.re + rhs.re,
            im: self.im + rhs.im,
        }
    }

    #[inline]
    fn sub(self, rhs: Self) -> Self {
        Self {
            re: self.re - rhs.re,
            im: self.im - rhs.im,
        }
    }

    #[inline]
    fn mag(self) -> f64 {
        (self.re * self.re + self.im * self.im).sqrt()
    }
}

/// Clean-room iterative in-place radix-2 Cooley-Tukey FFT (`buf.len()` must be a power of 2).
fn fft_in_place(buf: &mut [Complex], inverse: bool) {
    let n = buf.len();
    debug_assert!(n.is_power_of_two());
    if n <= 1 {
        return;
    }

    // Bit-reversal permutation.
    let mut j = 0usize;
    for i in 1..n {
        let mut bit = n >> 1;
        while (j & bit) != 0 {
            j ^= bit;
            bit >>= 1;
        }
        j ^= bit;
        if i < j {
            buf.swap(i, j);
        }
    }

    let sign = if inverse { 1.0 } else { -1.0 };
    let mut len = 2usize;
    while len <= n {
        let half = len >> 1;
        let angle = sign * TAU / (len as f64);
        let wlen = Complex::new(angle.cos(), angle.sin());
        let mut i = 0usize;
        while i < n {
            let mut w = Complex::new(1.0, 0.0);
            for k in 0..half {
                let u = buf[i + k];
                let v = buf[i + k + half].mul(w);
                buf[i + k] = u.add(v);
                buf[i + k + half] = u.sub(v);
                w = w.mul(wlen);
            }
            i += len;
        }
        len <<= 1;
    }

    if inverse {
        let inv_n = 1.0 / (n as f64);
        for c in buf.iter_mut() {
            c.re *= inv_n;
            c.im *= inv_n;
        }
    }
}

fn remove_dc(samples: &[f32]) -> (Vec<f64>, f64) {
    if samples.is_empty() {
        return (Vec::new(), 0.0);
    }
    let mean = samples.iter().map(|&s| s as f64).sum::<f64>() / (samples.len() as f64);
    let centered = samples.iter().map(|&s| (s as f64) - mean).collect();
    (centered, mean)
}

/// Finds the integer lag `best_lag` in `[-max_lag..=max_lag]` maximizing cross-correlation
/// between `actual[i + lag]` and `oracle[i]`, using O(N log N) FFT cross-correlation.
fn find_best_lag(actual: &[f64], oracle: &[f64], max_lag: usize) -> (isize, f64) {
    let min_len = actual.len().min(oracle.len());
    if min_len < 4 {
        return (0, 1.0);
    }
    // Cap correlation analysis window to 65,536 frames (~1.36s @ 48 kHz) for fast FFT execution.
    let seg_len = min_len.min(65_536);
    let capped_lag = max_lag.min(seg_len / 2);

    let a = &actual[..seg_len];
    let o = &oracle[..seg_len];

    let energy_a: f64 = a.iter().map(|v| v * v).sum();
    let energy_o: f64 = o.iter().map(|v| v * v).sum();
    if energy_a < 1e-12 && energy_o < 1e-12 {
        return (0, 1.0);
    }
    if energy_a < 1e-12 || energy_o < 1e-12 {
        return (0, 0.0);
    }

    let fft_len = (seg_len * 2).next_power_of_two();
    let mut fa = vec![Complex::default(); fft_len];
    let mut fo = vec![Complex::default(); fft_len];
    for i in 0..seg_len {
        fa[i].re = a[i];
        fo[i].re = o[i];
    }
    fft_in_place(&mut fa, false);
    fft_in_place(&mut fo, false);
    for i in 0..fft_len {
        fa[i] = fa[i].mul(fo[i].conj());
    }
    fft_in_place(&mut fa, true);

    // Search lags in [-capped_lag ..= +capped_lag].
    // Positive lag `k` means `actual[i + k]` aligns with `oracle[i]`, stored at `fa[k]`.
    // Negative lag `-k` means `actual[i]` aligns with `oracle[i + k]`, stored at `fa[fft_len - k]`.
    let mut best_lag = 0isize;
    let mut best_raw = f64::NEG_INFINITY;
    for lag in -(capped_lag as isize)..=(capped_lag as isize) {
        let idx = if lag >= 0 {
            lag as usize
        } else {
            fft_len - ((-lag) as usize)
        };
        let score = fa[idx].re;
        if score > best_raw {
            best_raw = score;
            best_lag = lag;
        }
    }

    // Compute exact normalized correlation over the aligned overlap at `best_lag`.
    let (a_start, o_start, overlap) = if best_lag >= 0 {
        let l = best_lag as usize;
        (l, 0usize, actual.len().saturating_sub(l).min(oracle.len()))
    } else {
        let l = (-best_lag) as usize;
        (0usize, l, actual.len().min(oracle.len().saturating_sub(l)))
    };
    if overlap == 0 {
        return (best_lag, 0.0);
    }
    let mut dot = 0.0f64;
    let mut ea = 0.0f64;
    let mut eo = 0.0f64;
    for i in 0..overlap {
        let av = actual[a_start + i];
        let ov = oracle[o_start + i];
        dot += av * ov;
        ea += av * av;
        eo += ov * ov;
    }
    let denom = (ea * eo).sqrt();
    let corr = if denom > 1e-12 {
        (dot / denom).clamp(-1.0, 1.0)
    } else if ea < 1e-12 && eo < 1e-12 {
        1.0
    } else {
        0.0
    };
    (best_lag, corr)
}

fn windowed_rms_diff_db(a: &[f64], o: &[f64], window: usize) -> (f64, f64) {
    let n = a.len().min(o.len());
    if n == 0 {
        return (0.0, 0.0);
    }
    let win = window.min(n).max(1);
    let step = (win / 2).max(1);
    let floor_lin = 1e-5f64; // -100 dB floor

    let mut sum_diff = 0.0f64;
    let mut max_diff = 0.0f64;
    let mut count = 0usize;

    let mut pos = 0usize;
    while pos + win <= n {
        let rms_a = (a[pos..pos + win].iter().map(|v| v * v).sum::<f64>() / (win as f64)).sqrt();
        let rms_o = (o[pos..pos + win].iter().map(|v| v * v).sum::<f64>() / (win as f64)).sqrt();
        let db_a = 20.0 * rms_a.max(floor_lin).log10();
        let db_o = 20.0 * rms_o.max(floor_lin).log10();
        let diff = (db_a - db_o).abs();
        sum_diff += diff;
        if diff > max_diff {
            max_diff = diff;
        }
        count += 1;
        pos += step;
    }

    if count == 0 {
        (0.0, 0.0)
    } else {
        (sum_diff / (count as f64), max_diff)
    }
}

fn average_spectrum_db(sig: &[f64], fft_size: usize) -> Vec<f64> {
    let bins = fft_size / 2 + 1;
    let mut accum = vec![0.0f64; bins];
    if sig.is_empty() {
        return accum;
    }

    let hann: Vec<f64> = (0..fft_size)
        .map(|i| 0.5 * (1.0 - (TAU * i as f64 / (fft_size as f64)).cos()))
        .collect();
    let step = (fft_size / 2).max(1);
    let mut buf = vec![Complex::default(); fft_size];
    let mut frames = 0usize;

    let mut pos = 0usize;
    loop {
        for i in 0..fft_size {
            let s = sig.get(pos + i).copied().unwrap_or(0.0);
            buf[i] = Complex::new(s * hann[i], 0.0);
        }
        fft_in_place(&mut buf, false);
        let norm = 1.0 / (fft_size as f64);
        for (k, slot) in accum.iter_mut().enumerate() {
            *slot += buf[k].mag() * norm;
        }
        frames += 1;
        if pos + fft_size >= sig.len() {
            break;
        }
        pos += step;
    }

    let inv_frames = 1.0 / (frames.max(1) as f64);
    let floor_lin = 1e-5f64;
    for slot in &mut accum {
        *slot = 20.0 * (*slot * inv_frames).max(floor_lin).log10();
    }
    accum
}

/// Compares two WAV buffers using DC removal, lag alignment, RMS envelope diff, and FFT spectrum.
pub fn compare_audio(
    actual: &WavAudio,
    oracle: &WavAudio,
    cfg: &AudioCompareConfig,
) -> Result<AudioCompareReport, CliError> {
    if actual.sample_rate_hz != oracle.sample_rate_hz {
        return Err(CliError::ComparisonFailed(format!(
            "audio sample rate mismatch: actual={} Hz vs oracle={} Hz",
            actual.sample_rate_hz, oracle.sample_rate_hz
        )));
    }
    let mono_a = actual.to_mono();
    let mono_o = oracle.to_mono();
    if mono_a.is_empty() || mono_o.is_empty() {
        return Err(CliError::ComparisonFailed(String::from(
            "cannot compare empty audio streams",
        )));
    }

    let (centered_a, actual_dc_offset) = remove_dc(&mono_a);
    let (centered_o, oracle_dc_offset) = remove_dc(&mono_o);

    let (best_lag_frames, peak_correlation) =
        find_best_lag(&centered_a, &centered_o, cfg.max_lag_frames);

    let (aligned_a, aligned_o) = if best_lag_frames >= 0 {
        let l = best_lag_frames as usize;
        let len = centered_a.len().saturating_sub(l).min(centered_o.len());
        (&centered_a[l..l + len], &centered_o[..len])
    } else {
        let l = (-best_lag_frames) as usize;
        let len = centered_a.len().min(centered_o.len().saturating_sub(l));
        (&centered_a[..len], &centered_o[l..l + len])
    };

    let (mean_rms_diff_db, max_rms_diff_db) =
        windowed_rms_diff_db(aligned_a, aligned_o, cfg.rms_window_frames);

    let spec_a = average_spectrum_db(aligned_a, cfg.fft_size);
    let spec_o = average_spectrum_db(aligned_o, cfg.fft_size);
    let mut spec_sum = 0.0f64;
    let mut spec_max = 0.0f64;
    for (&da, &do_) in spec_a.iter().zip(spec_o.iter()) {
        let d = (da - do_).abs();
        spec_sum += d;
        if d > spec_max {
            spec_max = d;
        }
    }
    let mean_spectral_diff_db = spec_sum / (spec_a.len().max(1) as f64);
    let max_spectral_diff_db = spec_max;

    let passed = peak_correlation >= cfg.min_correlation
        && mean_rms_diff_db <= cfg.max_rms_diff_db
        && mean_spectral_diff_db <= cfg.max_spectral_diff_db;

    let summary = format!(
        "AUDIO {}: lag={best_lag_frames} frames, corr={peak_correlation:.4}, rms_diff={mean_rms_diff_db:.2} dB (max {max_rms_diff_db:.2} dB), spectral_diff={mean_spectral_diff_db:.2} dB (max {max_spectral_diff_db:.2} dB)",
        if passed { "PASS" } else { "FAIL" }
    );

    Ok(AudioCompareReport {
        passed,
        sample_rate_hz: actual.sample_rate_hz,
        aligned_frames: aligned_a.len(),
        actual_dc_offset,
        oracle_dc_offset,
        best_lag_frames,
        peak_correlation,
        mean_rms_diff_db,
        max_rms_diff_db,
        mean_spectral_diff_db,
        max_spectral_diff_db,
        summary,
    })
}

// =============================================================================
// 4. GPU Mode (Exact WGP1 GpuCommandBuffer Stream Comparison)
// =============================================================================

/// Structured result of `--mode gpu` comparing two binary `WGP1` [`GpuCommandBuffer`] streams.
#[derive(Clone, Debug, Serialize)]
pub struct GpuCompareReport {
    pub passed: bool,
    pub exact_match: bool,
    pub actual_xxhash64: String,
    pub oracle_xxhash64: String,
    pub actual_bytes: usize,
    pub oracle_bytes: usize,
    pub actual_commands: usize,
    pub oracle_commands: usize,
    pub first_divergence_command: Option<usize>,
    pub summary: String,
}

fn validate_wgp1_header(label: &str, bytes: &[u8]) -> Result<(), CliError> {
    if bytes.len() < 12 || bytes[0..4] != GPU_COMMAND_STREAM_MAGIC {
        return Err(CliError::ComparisonFailed(format!(
            "{label} is not a valid WGP1 GpuCommandBuffer stream (len={})",
            bytes.len()
        )));
    }
    let ver = u16::from_le_bytes([bytes[4], bytes[5]]);
    if ver != GPU_COMMAND_STREAM_VERSION {
        return Err(CliError::ComparisonFailed(format!(
            "{label} has unsupported WGP1 version {ver} (expected {GPU_COMMAND_STREAM_VERSION})"
        )));
    }
    Ok(())
}

/// Compares two binary `WGP1` 3D `GpuCommandBuffer` byte streams for bit-exact determinism.
pub fn compare_gpu_commands(actual: &[u8], oracle: &[u8]) -> Result<GpuCompareReport, CliError> {
    validate_wgp1_header("actual", actual)?;
    validate_wgp1_header("oracle", oracle)?;

    let actual_hash = xxhash64(actual, 0);
    let oracle_hash = xxhash64(oracle, 0);
    let actual_cmds: Vec<_> = GpuCommandIter::new(actual).collect();
    let oracle_cmds: Vec<_> = GpuCommandIter::new(oracle).collect();
    let exact_match = actual == oracle;

    let mut first_div = None;
    if !exact_match {
        let min_len = actual_cmds.len().min(oracle_cmds.len());
        for i in 0..min_len {
            if actual_cmds[i] != oracle_cmds[i] {
                first_div = Some(i);
                break;
            }
        }
        if first_div.is_none() && actual_cmds.len() != oracle_cmds.len() {
            first_div = Some(min_len);
        }
    }

    let summary = if exact_match {
        format!(
            "GPU PASS (wgp1-exact): xxhash64={actual_hash:016x}, commands={}, bytes={}",
            actual_cmds.len(),
            actual.len()
        )
    } else {
        format!(
            "GPU FAIL (wgp1-exact): actual={actual_hash:016x} ({} cmds, {} B) != oracle={oracle_hash:016x} ({} cmds, {} B), first_div_cmd={first_div:?}",
            actual_cmds.len(),
            actual.len(),
            oracle_cmds.len(),
            oracle.len()
        )
    };

    Ok(GpuCompareReport {
        passed: exact_match,
        exact_match,
        actual_xxhash64: format!("{actual_hash:016x}"),
        oracle_xxhash64: format!("{oracle_hash:016x}"),
        actual_bytes: actual.len(),
        oracle_bytes: oracle.len(),
        actual_commands: actual_cmds.len(),
        oracle_commands: oracle_cmds.len(),
        first_divergence_command: first_div,
        summary,
    })
}

/// Top-level dispatcher for `wasmulator compare`.
pub fn execute_compare(args: &CompareArgs) -> Result<String, CliError> {
    let tol = ToleranceMap::parse(args.tolerance.as_deref())?;

    match args.mode {
        CompareMode::Trace => {
            let cfg = TraceCompareConfig::from_tolerance(&tol)?;
            let actual_text = fs::read_to_string(&args.actual)?;
            let oracle_text = fs::read_to_string(&args.oracle)?;
            let actual = parse_trace_text(&actual_text)?;
            let oracle = parse_trace_text(&oracle_text)?;
            let report = compare_traces(&actual, &oracle, &cfg);
            let output = if args.json {
                serde_json::to_string_pretty(&report)?
            } else {
                format_trace_report_human(&report)
            };
            if report.passed {
                Ok(output)
            } else {
                Err(CliError::ComparisonFailed(output))
            }
        }
        CompareMode::Frame => {
            let cfg = FrameCompareConfig::from_tolerance(&tol, args.diff_out.as_deref())?;
            let actual = read_rgba_png(&args.actual)?;
            let oracle = read_rgba_png(&args.oracle)?;
            let report = compare_frames(&actual, &oracle, &cfg)?;
            let output = if args.json {
                serde_json::to_string_pretty(&report)?
            } else {
                report.summary.clone()
            };
            if report.passed {
                Ok(output)
            } else {
                Err(CliError::ComparisonFailed(output))
            }
        }
        CompareMode::Audio => {
            let cfg = AudioCompareConfig::from_tolerance(&tol)?;
            let actual = read_wav(&args.actual)?;
            let oracle = read_wav(&args.oracle)?;
            let report = compare_audio(&actual, &oracle, &cfg)?;
            let output = if args.json {
                serde_json::to_string_pretty(&report)?
            } else {
                report.summary.clone()
            };
            if report.passed {
                Ok(output)
            } else {
                Err(CliError::ComparisonFailed(output))
            }
        }
        CompareMode::Gpu => {
            let actual = fs::read(&args.actual)?;
            let oracle = fs::read(&args.oracle)?;
            let report = compare_gpu_commands(&actual, &oracle)?;
            let output = if args.json {
                serde_json::to_string_pretty(&report)?
            } else {
                report.summary.clone()
            };
            if report.passed {
                Ok(output)
            } else {
                Err(CliError::ComparisonFailed(output))
            }
        }
    }
}

fn format_trace_report_human(report: &TraceCompareReport) -> String {
    let mut out = String::new();
    out.push_str(&report.summary);
    out.push('\n');
    if !report.context.is_empty() {
        out.push_str("Context window:\n");
        for row in &report.context {
            let a_str = row
                .actual
                .as_ref()
                .map(|e| {
                    format!(
                        "PC=0x{:04X} OP=0x{:02X} F=0x{:02X} CYC={}",
                        e.pc, e.op, e.flags, e.cycle
                    )
                })
                .unwrap_or_else(|| String::from("<EOF>"));
            let o_str = row
                .oracle
                .as_ref()
                .map(|e| {
                    format!(
                        "PC=0x{:04X} OP=0x{:02X} F=0x{:02X} CYC={}",
                        e.pc, e.op, e.flags, e.cycle
                    )
                })
                .unwrap_or_else(|| String::from("<EOF>"));
            out.push_str(&format!(
                "  {} #{:<6} actual=[{}]  oracle=[{}]\n",
                row.marker, row.index, a_str, o_str
            ));
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn trace_compare_reports_exact_divergence_and_context_window() {
        let mut actual_lines = String::new();
        let mut oracle_lines = String::new();
        for i in 0..25u32 {
            let a_val = if i == 12 { 0x99 } else { i };
            let cyc_a = if i >= 12 { i * 2 + 1 } else { i * 2 };
            actual_lines.push_str(&format!(
                "{{\"cpu\":0,\"cycle\":{cyc_a},\"pc\":\"0x{:04X}\",\"op\":\"0xEA\",\"regs\":{{\"a\":\"0x{a_val:02X}\",\"x\":\"0x00\"}},\"flags\":\"0x24\"}}\n",
                0xC000 + i
            ));
            oracle_lines.push_str(&format!(
                "{{\"cpu\":0,\"cycle\":{},\"pc\":\"0x{:04X}\",\"op\":\"0xEA\",\"regs\":{{\"a\":\"0x{i:02X}\",\"x\":\"0x00\"}},\"flags\":\"0x24\"}}\n",
                i * 2,
                0xC000 + i
            ));
        }
        let actual = parse_trace_text(&actual_lines).unwrap();
        let oracle = parse_trace_text(&oracle_lines).unwrap();

        let report = compare_traces(&actual, &oracle, &TraceCompareConfig::default());
        assert!(!report.passed);
        assert_eq!(report.first_divergence_index, Some(12));
        assert!(report.deltas.iter().any(|d| d.field == "reg.a"));
        assert!(report.deltas.iter().any(|d| d.field == "cycle"));
        // ±10 window around index 12 => indices 2..=22 => 21 rows
        assert_eq!(report.context.len(), 21);

        // Masking reg.a and ignoring cycles makes them match.
        let tol = ToleranceMap::parse(Some("ignore_cycles=true,ignore_regs=a")).unwrap();
        let relaxed_cfg = TraceCompareConfig::from_tolerance(&tol).unwrap();
        let relaxed = compare_traces(&actual, &oracle, &relaxed_cfg);
        assert!(relaxed.passed);
    }

    #[test]
    fn frame_compare_exact_and_perceptual_psnr_plus_heatmap() {
        let base = RgbaImage::new(4, 4, vec![100u8; 4 * 4 * 4]).unwrap();
        let exact = compare_frames(&base, &base, &FrameCompareConfig::default()).unwrap();
        assert!(exact.passed);
        assert!(exact.exact_match);
        assert_eq!(exact.diff_pixel_count, 0);
        assert_eq!(exact.actual_xxhash64, exact.oracle_xxhash64);

        // Perturb 1 pixel by +2 in R channel -> fails 2D exact, passes 3D perceptual PSNR.
        let mut tweaked = base.clone();
        tweaked.pixels[0] = 102;
        let fail_2d = compare_frames(&tweaked, &base, &FrameCompareConfig::default()).unwrap();
        assert!(!fail_2d.passed);
        assert_eq!(fail_2d.diff_pixel_count, 1);
        assert_eq!(fail_2d.max_channel_delta, 2);
        assert!(fail_2d.psnr_db.unwrap() > 45.0);

        let tol = ToleranceMap::parse(Some("min_psnr_db=40,max_channel_delta=4")).unwrap();
        let cfg_3d = FrameCompareConfig::from_tolerance(&tol, None).unwrap();
        let pass_3d = compare_frames(&tweaked, &base, &cfg_3d).unwrap();
        assert!(pass_3d.passed);

        let heatmap = build_diff_heatmap(&tweaked, &base, false);
        assert_eq!((heatmap.width, heatmap.height), (4, 4));
        // Differing pixel (0,0) gets non-gray blue heat tint.
        assert_eq!(heatmap.pixels[2], 255);
    }

    #[test]
    fn audio_compare_removes_dc_and_aligns_lag_accurately() {
        let sr = 48_000u32;
        let frames = 4096usize;
        let mut oracle_samples = Vec::with_capacity(frames * 2);
        let mut actual_samples = Vec::with_capacity(frames * 2);

        // Generate a chirped multi-tone pulse (non-periodic so lag is uniquely identifiable).
        let sig = |i: usize| -> f32 {
            let t = i as f64 / sr as f64;
            let env = (-((t - 0.03) / 0.012).powi(2)).exp();
            let wave = (TAU * (440.0 * t + 3000.0 * t * t)).sin();
            (env * wave * 0.5) as f32
        };

        let lag = 37usize;
        for i in 0..frames {
            let o = sig(i);
            oracle_samples.push(o);
            oracle_samples.push(o);

            // Actual is delayed/shifted by `lag` frames AND has +0.15 DC offset.
            let a = if i + lag < frames {
                sig(i + lag) + 0.15
            } else {
                0.15
            };
            actual_samples.push(a);
            actual_samples.push(a);
        }

        let actual = WavAudio {
            sample_rate_hz: sr,
            channels: 2,
            samples: actual_samples,
        };
        let oracle = WavAudio {
            sample_rate_hz: sr,
            channels: 2,
            samples: oracle_samples,
        };

        let report = compare_audio(&actual, &oracle, &AudioCompareConfig::default()).unwrap();
        assert!(report.passed, "expected audio pass: {:?}", report);
        assert_eq!(report.best_lag_frames, -(lag as isize));
        assert!(report.peak_correlation > 0.99);
        assert!((report.actual_dc_offset - 0.15).abs() < 0.02);
        assert!(report.mean_rms_diff_db < 0.5);
        assert!(report.mean_spectral_diff_db < 1.0);
    }

    #[test]
    fn trace_compare_handles_nestest_format_and_flag_mask() {
        let a = "C000  4C F5 C5  JMP $C5F5                       A:00 X:00 Y:00 P:34 SP:FD PPU:  0, 21 CYC:7\n";
        let o = "C000  4C F5 C5  JMP $C5F5                       A:00 X:00 Y:00 P:24 SP:FD PPU:  0, 21 CYC:7\n";
        let pa = parse_trace_text(a).unwrap();
        let po = parse_trace_text(o).unwrap();
        assert!(!compare_traces(&pa, &po, &TraceCompareConfig::default()).passed);

        let tol = ToleranceMap::parse(Some("{\"flag_mask\":\"0xCF\"}")).unwrap();
        let cfg = TraceCompareConfig::from_tolerance(&tol).unwrap();
        assert!(compare_traces(&pa, &po, &cfg).passed);
    }

    #[test]
    fn audio_compare_fails_on_divergent_frequency_and_frame_heatmap_writes_png() {
        let sr = 48_000u32;
        let frames = 2048usize;
        let sine = |freq: f64| -> WavAudio {
            let mut s = Vec::with_capacity(frames * 2);
            for i in 0..frames {
                let v = (TAU * freq * i as f64 / sr as f64).sin() as f32 * 0.5;
                s.push(v);
                s.push(v);
            }
            WavAudio {
                sample_rate_hz: sr,
                channels: 2,
                samples: s,
            }
        };
        let rep =
            compare_audio(&sine(440.0), &sine(1760.0), &AudioCompareConfig::default()).unwrap();
        assert!(!rep.passed);

        let tmp = std::env::temp_dir().join(format!(
            "wasmulator-heatmap-test-{}.png",
            std::process::id()
        ));
        let img_a = RgbaImage::new(4, 4, vec![50u8; 64]).unwrap();
        let mut img_b = img_a.clone();
        img_b.pixels[0] = 200;
        let cfg = FrameCompareConfig {
            diff_heatmap_out: Some(tmp.clone()),
            ..FrameCompareConfig::default()
        };
        let frep = compare_frames(&img_a, &img_b, &cfg).unwrap();
        assert!(!frep.passed);
        assert!(frep.heatmap_written.is_some());
        let hm = read_rgba_png(&tmp).unwrap();
        assert_eq!((hm.width, hm.height), (4, 4));
        let _ = fs::remove_file(&tmp);
    }

    #[test]
    fn gpu_command_stream_compare_detects_exact_match_and_divergence() {
        use wasmulator_core_api::{GpuCommandBuffer, ShaderPipelineId};

        let mut a = GpuCommandBuffer::with_capacity(256);
        a.push_begin_pass(0, 3, 0xFF00_0000, 1.0);
        a.push_bind_pipeline(ShaderPipelineId::Nds3d, 0);
        a.push_end_pass();

        let b = a.clone();
        let ok = compare_gpu_commands(a.as_bytes(), b.as_bytes()).unwrap();
        assert!(ok.passed && ok.exact_match);
        assert_eq!(ok.actual_commands, 3);
        assert_eq!(ok.first_divergence_command, None);

        let mut c = GpuCommandBuffer::with_capacity(256);
        c.push_begin_pass(0, 3, 0xFF00_0000, 1.0);
        c.push_bind_pipeline(ShaderPipelineId::Nds3d, 1);
        c.push_end_pass();
        let diff = compare_gpu_commands(a.as_bytes(), c.as_bytes()).unwrap();
        assert!(!diff.passed);
        assert_eq!(diff.first_divergence_command, Some(1));
    }
}
