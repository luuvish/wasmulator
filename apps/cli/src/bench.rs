// SPDX-License-Identifier: MIT
//! Native headless throughput benchmark (`wasmulator bench`) emitting CI-compatible JSON metrics.

use std::fs;
use std::time::Instant;

use serde::{Deserialize, Serialize};
use wasmulator_core_api::{FrameContext, InputFrame, Machine, NullAudioSink};
use wasmulator_runtime_common::xxhash64;

use crate::cli::{collect_extra_media_slots, parse_bios_specs, parse_system_id, BenchArgs};
use crate::error::CliError;
use crate::factory::{mount_launch_assets, MachineFactory, MachineLaunchConfig};
use crate::run::allocate_framebuffer;

/// Structured benchmark output schema compatible with `.github/workflows/ci.yml`'s
/// `>= 20x realtime` and `> 10%` regression gate.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct BenchReport {
    pub system: String,
    pub media: String,
    pub frames: u64,
    pub warmup_frames: u64,
    pub native_fps: f64,
    pub total_ms: f64,
    pub fps: f64,
    pub realtime_multiplier: f64,
    pub avg_frame_ms: f64,
    pub min_frame_ms: f64,
    pub p50_frame_ms: f64,
    pub p95_frame_ms: f64,
    pub p99_frame_ms: f64,
    pub max_frame_ms: f64,
    pub final_frame_hash: String,
}

/// Computes percentile `p` in `[0.0, 100.0]` over a sorted ascending slice.
fn percentile_sorted(sorted: &[f64], p: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let idx = (((p / 100.0) * (sorted.len().saturating_sub(1) as f64)).ceil() as usize)
        .min(sorted.len() - 1);
    sorted[idx]
}

/// Executes `wasmulator bench` using the provided [`MachineFactory`].
pub fn execute_bench(
    args: &BenchArgs,
    factory: &dyn MachineFactory,
) -> Result<BenchReport, CliError> {
    let system = parse_system_id(&args.system)?;
    let config = MachineLaunchConfig {
        system,
        media_path: args.media.clone(),
        extra_media_slots: collect_extra_media_slots(
            args.cart_b.as_ref(),
            args.floppy_a.as_ref(),
            args.floppy_b.as_ref(),
            args.cassette.as_ref(),
        ),
        bios_slots: parse_bios_specs(&args.bios),
        profile: args.profile.clone(),
        region: args.region.clone(),
        mapper: args.mapper.clone(),
        msx_audio: args.msx_audio,
        moonsound: args.moonsound,
        writable_file_backing: true,
    };
    let mut machine = factory.create(&config)?;
    mount_launch_assets(&mut *machine, &config)?;
    let media_label = config.media_display_label();
    let report = bench_machine(&mut *machine, &media_label, args.frames, args.warmup)?;
    machine.flush_persistent_storage()?;

    if let Some(json_path) = &args.json_out {
        if let Some(parent) = json_path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)?;
            }
        }
        let pretty = serde_json::to_string_pretty(&report)?;
        fs::write(json_path, format!("{pretty}\n"))?;
    }

    Ok(report)
}

/// Benchmarks an initialized [`Machine`] for `warmup` unmeasured + `frames` measured frames.
pub fn bench_machine(
    machine: &mut dyn Machine,
    media_label: &str,
    frames: u64,
    warmup: u64,
) -> Result<BenchReport, CliError> {
    if frames == 0 {
        return Err(CliError::InvalidArgument(String::from(
            "--frames must be greater than 0",
        )));
    }
    let desc = machine.descriptor();
    let mut fb = allocate_framebuffer(desc);
    let mut audio = NullAudioSink::new();
    let input = InputFrame::neutral();

    for _ in 0..warmup {
        fb.begin_frame();
        let mut ctx = FrameContext::new(&input, &mut fb, &mut audio).with_present_video(true);
        machine.run_frame(&mut ctx)?;
    }

    let mut samples_ms = Vec::with_capacity(frames as usize);
    let start_total = Instant::now();
    for _ in 0..frames {
        let t0 = Instant::now();
        fb.begin_frame();
        let mut ctx = FrameContext::new(&input, &mut fb, &mut audio).with_present_video(true);
        machine.run_frame(&mut ctx)?;
        samples_ms.push(t0.elapsed().as_secs_f64() * 1000.0);
    }
    let total_elapsed = start_total.elapsed();
    let total_secs = total_elapsed.as_secs_f64().max(1e-9);
    let total_ms = total_secs * 1000.0;

    samples_ms.sort_by(|a, b| a.total_cmp(b));
    let avg_frame_ms = total_ms / (frames as f64);
    let fps = (frames as f64) / total_secs;
    let native_fps = desc.native_fps();
    let realtime_multiplier = fps / native_fps;
    let final_hash = fb
        .presented_pixels(0)
        .map(|px| xxhash64(px, 0))
        .unwrap_or(0);

    Ok(BenchReport {
        system: desc.id.as_str().to_string(),
        media: media_label.to_string(),
        frames,
        warmup_frames: warmup,
        native_fps,
        total_ms,
        fps,
        realtime_multiplier,
        avg_frame_ms,
        min_frame_ms: samples_ms.first().copied().unwrap_or(0.0),
        p50_frame_ms: percentile_sorted(&samples_ms, 50.0),
        p95_frame_ms: percentile_sorted(&samples_ms, 95.0),
        p99_frame_ms: percentile_sorted(&samples_ms, 99.0),
        max_frame_ms: samples_ms.last().copied().unwrap_or(0.0),
        final_frame_hash: format!("{final_hash:016x}"),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mock::MockMachine;

    #[test]
    fn bench_machine_produces_ci_compatible_json() {
        let mut machine = MockMachine::new();
        let report = bench_machine(&mut machine, "mock.nes", 30, 5).unwrap();
        assert_eq!(report.system, "nes");
        assert_eq!(report.frames, 30);
        assert_eq!(report.warmup_frames, 5);
        assert!(report.fps > 0.0);
        assert!(report.avg_frame_ms > 0.0);
        assert!(report.realtime_multiplier > 0.0);
        assert!(report.p95_frame_ms >= report.p50_frame_ms);
        assert!(report.p99_frame_ms >= report.p95_frame_ms);

        // Verify JSON keys expected by `.github/workflows/ci.yml`.
        let json: serde_json::Value =
            serde_json::from_str(&serde_json::to_string(&report).unwrap()).unwrap();
        assert!(json.get("fps").and_then(|v| v.as_f64()).is_some());
        assert!(json.get("avg_frame_ms").and_then(|v| v.as_f64()).is_some());
        assert!(json
            .get("realtime_multiplier")
            .and_then(|v| v.as_f64())
            .is_some());
        assert!(json.get("p95_frame_ms").and_then(|v| v.as_f64()).is_some());
        assert!(json.get("p99_frame_ms").and_then(|v| v.as_f64()).is_some());
        assert_eq!(json.get("frames").and_then(|v| v.as_u64()), Some(30));
    }
}
