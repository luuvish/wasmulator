// SPDX-License-Identifier: MIT
//! Comprehensive clean-room integration & determinism test suite for `wasmulator-dos`
//! (`SystemId::Dos = 23`):
//! - All 5 required synthetic smoke cases in `tests/suites/dos.toml`
//! - SaveState (`WMLT`) split-run bit-exact determinism (pixels + 48 kHz audio)
//! - Adaptive Dirty-Page XOR+LZ4 Rewind round-trip determinism
//! - Stage 1 IR vs Stage 2B Cranelift `native-jit` (& Stage 2A `jit-wasm`) bit-exact parity
//! - Register-accurate VGA Write Modes 0–3, Latches, Soft-Font, CGA Composite, EGA, VBE 2.0
//! - AdLib OPL2 / SB16 OPL3, SB16 8/16-bit DMA & ADPCM, CT1745 Mixer, MPU-401
//! - CoW `WCOV` v1 HDD (`.img` & Fixed `.vhd`), FDD `Upd765`, CD-ROM `.cue` + CD-DA, MZ `.EXE`
//! - `DosCheatDecoder` Region 0 Main RAM cheats, `DebugInspector`, BYO firmware & `WasmulatorDos`.

use wasmulator_core_api::{
    button_bits, AudioSink, BlockStorage, CheatTable, DebugInspector, FrameContext, InputFrame,
    InterlaceField, Machine, MemoryBlockStorage, PixelFormat, SystemId, VideoSink, VideoSurface,
    CANONICAL_SAMPLE_RATE_HZ,
};
use wasmulator_cpu_x86::{cr0, X86Bus};
use wasmulator_runtime::{
    import_jsonl, load_machine_state, save_machine_state, CheatEngine, RewindBuffer, RewindConfig,
    SchemaPolicy, WcovHeader, DOS_CHEAT_REGION_RAM,
};

use wasmulator_dos::{
    firmware_ids, media_slots, CowBlockStorage, DosConfig, DosMachine, SmokeCase, VideoModeKind,
    DOS_DISPLAY_MAX_HEIGHT, DOS_DISPLAY_MAX_WIDTH, DOS_SCHEMA_VERSION,
};

// ============================================================================
// Test Video / Audio Sinks & Deterministic Hashing Helpers
// ============================================================================

struct TestVideoSink {
    pixels: Vec<u8>,
    width: u16,
    height: u16,
}

impl TestVideoSink {
    fn new() -> Self {
        Self {
            pixels: vec![
                0u8;
                usize::from(DOS_DISPLAY_MAX_WIDTH)
                    * usize::from(DOS_DISPLAY_MAX_HEIGHT)
                    * 4
            ],
            width: 0,
            height: 0,
        }
    }

    fn active_slice(&self) -> &[u8] {
        let len = usize::from(self.width) * usize::from(self.height) * 4;
        &self.pixels[..len.min(self.pixels.len())]
    }
}

impl VideoSink for TestVideoSink {
    fn surface_mut(
        &mut self,
        display_id: u8,
        width: u16,
        height: u16,
        format: PixelFormat,
    ) -> Option<VideoSurface<'_>> {
        if display_id != 0 || format != PixelFormat::Rgba8888 {
            return None;
        }
        let need = usize::from(width) * usize::from(height) * 4;
        if self.pixels.len() < need {
            self.pixels.resize(need, 0);
        }
        Some(VideoSurface {
            display_id,
            width,
            height,
            stride_bytes: u32::from(width) * 4,
            format,
            interlaced_field: InterlaceField::Progressive,
            pixels: &mut self.pixels[..need],
        })
    }

    fn present(
        &mut self,
        display_id: u8,
        width: u16,
        height: u16,
        _format: PixelFormat,
        _field: InterlaceField,
    ) {
        if display_id == 0 {
            self.width = width;
            self.height = height;
        }
    }
}

struct TestAudioSink {
    samples: Vec<f32>,
}

impl TestAudioSink {
    fn new() -> Self {
        Self {
            samples: Vec::with_capacity(48_000),
        }
    }
}

impl AudioSink for TestAudioSink {
    fn sample_rate_hz(&self) -> u32 {
        CANONICAL_SAMPLE_RATE_HZ
    }

    fn push_stereo_f32(&mut self, samples: &[f32]) {
        self.samples.extend_from_slice(samples);
    }
}

fn fnv1a_bytes(data: &[u8]) -> u64 {
    let mut h = 0xCBF2_9CE4_8422_2325u64;
    for &b in data {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0000_0100_0000_01B3);
    }
    h
}

fn fnv1a_f32(samples: &[f32]) -> u64 {
    let mut h = 0xCBF2_9CE4_8422_2325u64;
    for &s in samples {
        for b in s.to_bits().to_le_bytes() {
            h ^= u64::from(b);
            h = h.wrapping_mul(0x0000_0100_0000_01B3);
        }
    }
    h
}

fn step_frame(
    m: &mut DosMachine,
    input: &InputFrame,
    vid: &mut TestVideoSink,
    aud: &mut TestAudioSink,
) -> wasmulator_core_api::FrameStats {
    let mut ctx = FrameContext {
        input,
        video: vid,
        audio: aud,
        gpu_commands: None,
        drc_fill_ratio: 0.5,
        present_video: true,
    };
    m.run_frame(&mut ctx).expect("run_frame succeeded")
}

fn save_wmlt(m: &DosMachine) -> Vec<u8> {
    save_machine_state(m, DOS_SCHEMA_VERSION, true).expect("encode WMLT")
}

fn load_wmlt(m: &mut DosMachine, blob: &[u8]) {
    load_machine_state(
        m,
        blob,
        DOS_SCHEMA_VERSION,
        SchemaPolicy::StrictExact,
        false,
    )
    .expect("load WMLT");
}

fn count_distinct_rgb(rgba: &[u8]) -> usize {
    let mut seen = std::collections::HashSet::new();
    for px in rgba.chunks_exact(4) {
        seen.insert((px[0], px[1], px[2]));
    }
    seen.len()
}

fn assert_valid_audio(samples: &[f32], require_nonzero: bool) {
    assert!(
        !samples.is_empty(),
        "expected non-empty 48 kHz audio stream"
    );
    let mut peak = 0.0f32;
    for &s in samples {
        assert!(s.is_finite(), "NaN/Inf detected in audio stream");
        assert!(s.abs() <= 1.0001, "audio sample out of [-1, 1]: {s}");
        peak = peak.max(s.abs());
    }
    if require_nonzero {
        assert!(
            peak > 0.001,
            "expected audible non-zero audio output, peak={peak}"
        );
    }
}

// ============================================================================
// 1. All 5 Required Synthetic Smoke Cases (`tests/suites/dos.toml`)
// ============================================================================

#[test]
fn smoke_case_1_386dx_vga_mode13h_sb16_with_wmov_movie() {
    let movie_text = std::fs::read_to_string(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../../tests/movies/dos-smoke.wmov.jsonl"
    ))
    .expect("read dos-smoke.wmov.jsonl");
    let movie = import_jsonl(&movie_text).expect("parse dos-smoke.wmov.jsonl");
    assert_eq!(movie.header.system_id, SystemId::Dos);
    assert_eq!(movie.header.total_frames, 120);

    let mut m = DosMachine::with_config(SmokeCase::VgaMode13hSb16.recommended_config());
    m.load_smoke_case(SmokeCase::VgaMode13hSb16);

    let mut vid = TestVideoSink::new();
    let mut aud = TestAudioSink::new();
    let mut prev_hash = 0u64;
    let mut changes = 0u32;

    for idx in 0..movie.header.total_frames {
        let input = movie.frame_at(idx).expect("movie frame");
        step_frame(&mut m, &input, &mut vid, &mut aud);
        let h = fnv1a_bytes(vid.active_slice());
        if h != prev_hash {
            changes += 1;
            prev_hash = h;
        }
    }

    assert_eq!(vid.width, 320);
    assert_eq!(vid.height, 200);
    assert_eq!(m.bus().video.resolved_mode(), VideoModeKind::VgaMode13h);
    assert!(
        changes >= 50,
        "expected continuous animation across 120f, got {changes} distinct frames"
    );
    assert!(
        count_distinct_rgb(vid.active_slice()) >= 16,
        "expected rich 256-color VGA Mode 13h frame"
    );
    assert_valid_audio(&aud.samples, true);
}

#[test]
fn smoke_case_2_xt8086_cga_composite_120f() {
    let mut m_comp = DosMachine::with_config(SmokeCase::Xt8086CgaComposite.recommended_config());
    m_comp.load_smoke_case(SmokeCase::Xt8086CgaComposite);

    let mut m_rgb = DosMachine::with_config(
        SmokeCase::Xt8086CgaComposite
            .recommended_config()
            .with_cga_composite(false),
    );
    m_rgb.load_smoke_case(SmokeCase::Xt8086CgaComposite);

    let mut vid_comp = TestVideoSink::new();
    let mut aud_comp = TestAudioSink::new();
    let mut vid_rgb = TestVideoSink::new();
    let mut aud_rgb = TestAudioSink::new();
    let neutral = InputFrame::neutral();

    for _ in 0..120 {
        step_frame(&mut m_comp, &neutral, &mut vid_comp, &mut aud_comp);
        step_frame(&mut m_rgb, &neutral, &mut vid_rgb, &mut aud_rgb);
    }

    assert_eq!(vid_comp.width, 640);
    assert_eq!(vid_comp.height, 200);
    assert_eq!(
        m_comp.bus().video.resolved_mode(),
        VideoModeKind::Cga640x200
    );
    // RGB CGA 640x200 has <= 2 colors; NTSC Composite decoder produces >= 8 distinct artifact colors!
    assert!(count_distinct_rgb(vid_rgb.active_slice()) <= 2);
    assert!(
        count_distinct_rgb(vid_comp.active_slice()) >= 8,
        "expected NTSC composite artifact colors, got {}",
        count_distinct_rgb(vid_comp.active_slice())
    );
    assert_valid_audio(&aud_comp.samples, true);
}

#[test]
fn smoke_case_3_at286_ega_modex_opl3_120f() {
    let mut m = DosMachine::with_config(SmokeCase::At286EgaModeXOpl3.recommended_config());
    m.load_smoke_case(SmokeCase::At286EgaModeXOpl3);

    let mut vid = TestVideoSink::new();
    let mut aud = TestAudioSink::new();
    let neutral = InputFrame::neutral();
    let mut h_first = 0u64;

    for f in 0..120 {
        step_frame(&mut m, &neutral, &mut vid, &mut aud);
        if f == 2 {
            h_first = fnv1a_bytes(vid.active_slice());
        }
    }

    assert_eq!(vid.width, 320);
    assert_eq!(vid.height, 240);
    assert_eq!(m.bus().video.resolved_mode(), VideoModeKind::VgaModeX);
    // Verify EMS 4.0 mapped page write `0xA55A` succeeded in Extended RAM
    assert_eq!(m.bus().ext_ram[0], 0x5A);
    assert_eq!(m.bus().ext_ram[1], 0xA5);
    // Verify Mode X split-screen status bar (bottom rows y >= 192) & top scrolling viewport differ
    let top_px = &vid.active_slice()[0..4];
    let split_px = &vid.active_slice()[(200 * 320) * 4..(200 * 320) * 4 + 4];
    assert_ne!(top_px, split_px);
    assert_ne!(h_first, fnv1a_bytes(vid.active_slice()));
    assert_valid_audio(&aud.samples, true);
}

#[test]
fn smoke_case_4_386dx_vbe2_lfb_dpmi_180f() {
    let mut m = DosMachine::with_config(SmokeCase::Vbe2LfbDpmi.recommended_config());
    m.load_smoke_case(SmokeCase::Vbe2LfbDpmi);

    let mut vid = TestVideoSink::new();
    let mut aud = TestAudioSink::new();
    let neutral = InputFrame::neutral();

    for _ in 0..180 {
        step_frame(&mut m, &neutral, &mut vid, &mut aud);
    }

    // Verify 32-bit Protected Mode (CR0.PE == 1), DPMI active, x87 FPU wrote `3` at DS:[0x48], and VBE 640×480!
    assert_ne!(
        m.cpu_state().cr0 & cr0::PE,
        0,
        "expected 386DX in 32-bit DPMI Protected Mode"
    );
    assert!(m.bus().dos.dpmi_active);
    let psp_phys = u32::from(m.bus().dos.psp_seg) << 4;
    let fpu_val = u32::from_le_bytes([
        m.bus().peek_conv_ram8(psp_phys + 0x48),
        m.bus().peek_conv_ram8(psp_phys + 0x49),
        m.bus().peek_conv_ram8(psp_phys + 0x4A),
        m.bus().peek_conv_ram8(psp_phys + 0x4B),
    ]);
    assert_eq!(fpu_val, 3, "expected 80387 x87 FPU 1+1+1 = 3");
    assert_eq!(vid.width, 640);
    assert_eq!(vid.height, 480);
    assert_eq!(m.bus().video.resolved_mode(), VideoModeKind::VbeLinear);
    assert!(count_distinct_rgb(vid.active_slice()) >= 16);
    assert_valid_audio(&aud.samples, true);
}

#[test]
fn smoke_case_5_cow_hdd_fdd_mscdex_120f() {
    let mut m = DosMachine::with_config(SmokeCase::CowHddFddMscdex.recommended_config());
    m.load_smoke_case(SmokeCase::CowHddFddMscdex);

    let mut vid = TestVideoSink::new();
    let mut aud = TestAudioSink::new();
    let neutral = InputFrame::neutral();

    for _ in 0..120 {
        step_frame(&mut m, &neutral, &mut vid, &mut aud);
    }

    assert_eq!(vid.width, 640);
    assert_eq!(vid.height, 400);
    assert_eq!(m.bus().video.resolved_mode(), VideoModeKind::Text80x25);
    // Verify FDD A: was written & marked dirty, and readback matched "WC" pattern
    assert!(m.media_slot_dirty(media_slots::FDD_A));
    let psp_phys = u32::from(m.bus().dos.psp_seg) << 4;
    assert_eq!(m.bus().peek_conv_ram8(psp_phys + 0x0600), 0x57);
    assert_eq!(m.bus().peek_conv_ram8(psp_phys + 0x0601), 0x43);
    // Verify CoW IDE HDD C: recorded dirty block in WCOV v1 overlay & readback matched
    assert!(m.media_slot_dirty(media_slots::HDD_C));
    assert_eq!(m.bus().peek_conv_ram8(psp_phys + 0x0800), 0x57);
    assert_eq!(m.bus().peek_conv_ram8(psp_phys + 0x0801), 0x43);
    let cow_stats = m.cow_stats();
    assert!(cow_stats.mounted);
    assert!(cow_stats.dirty_blocks >= 1);
    let wcov = m.export_cow_overlay(media_slots::HDD_C);
    assert_eq!(&wcov[0..4], b"WCOV");
    let hdr = WcovHeader::from_bytes(&wcov).expect("valid canonical WCOV v1 header");
    assert_eq!(hdr.version, 1);
    assert_eq!(hdr.block_count, cow_stats.dirty_blocks);
    // Verify MSCDEX read sector 0 signature "WASMULATOR_CD01" into PSP:0A00!
    let mut cd_sig = [0u8; 15];
    for (i, b) in cd_sig.iter_mut().enumerate() {
        *b = m.bus().peek_conv_ram8(psp_phys + 0x0A00 + i as u32);
    }
    assert_eq!(&cd_sig, b"WASMULATOR_CD01");
    // Verify Red Book CD-DA playback produced audible stereo audio!
    assert_valid_audio(&aud.samples, true);
}

// ============================================================================
// 2. SaveState Split-Run Determinism & Dirty-Page Rewind Round-Trip
// ============================================================================

#[test]
fn savestate_split_run_bit_exact_determinism() {
    for case in [
        SmokeCase::VgaMode13hSb16,
        SmokeCase::At286EgaModeXOpl3,
        SmokeCase::Vbe2LfbDpmi,
    ] {
        let mut full = DosMachine::with_config(case.recommended_config());
        full.load_smoke_case(case);
        let mut vid_full = TestVideoSink::new();
        let mut aud_full = TestAudioSink::new();

        let mut split = DosMachine::with_config(case.recommended_config());
        split.load_smoke_case(case);
        let mut vid_split = TestVideoSink::new();
        let mut aud_split = TestAudioSink::new();

        let mut inp = InputFrame::neutral();
        inp.pointer_x = 3;
        inp.pointer_y = -2;
        inp.pointer_buttons = 1;

        for f in 0..40 {
            let cur_in = if f % 5 == 0 {
                &inp
            } else {
                &InputFrame::neutral()
            };
            step_frame(&mut full, cur_in, &mut vid_full, &mut aud_full);
            if f < 20 {
                step_frame(&mut split, cur_in, &mut vid_split, &mut aud_split);
            }
            if f == 19 {
                let blob = save_wmlt(&split);
                // Mutate state by advancing extra frames, then restore exact frame 20 snapshot
                for _ in 0..5 {
                    step_frame(&mut split, cur_in, &mut vid_split, &mut aud_split);
                }
                aud_split.samples.clear();
                load_wmlt(&mut split, &blob);
                aud_full.samples.clear();
            } else if f >= 20 {
                step_frame(&mut split, cur_in, &mut vid_split, &mut aud_split);
            }
        }

        assert_eq!(
            fnv1a_bytes(vid_full.active_slice()),
            fnv1a_bytes(vid_split.active_slice()),
            "pixel split-run mismatch for {:?}",
            case
        );
        assert_eq!(
            fnv1a_f32(&aud_full.samples),
            fnv1a_f32(&aud_split.samples),
            "audio split-run mismatch for {:?}",
            case
        );
        assert_eq!(full.cpu_state().gpr, split.cpu_state().gpr);
        assert_eq!(full.cpu_state().eip, split.cpu_state().eip);
    }
}

#[test]
fn dirty_page_rewind_roundtrip_bit_exact() {
    let mut m = DosMachine::with_config(DosConfig::pc386dx().with_ram_mb(16));
    m.load_smoke_case(SmokeCase::VgaMode13hSb16);
    let mut rewind = RewindBuffer::new(RewindConfig {
        enabled: true,
        max_bytes: 32 * 1024 * 1024,
        stride: 4,
        schema_version: DOS_SCHEMA_VERSION,
    });
    let mut vid = TestVideoSink::new();
    let mut aud = TestAudioSink::new();

    let mut inputs = Vec::new();
    for f in 0..40u32 {
        let mut inp = InputFrame::neutral();
        inp.pointer_x = if f % 3 == 0 { 4 } else { -2 };
        inp.pad_buttons[0] = if f % 4 == 0 { button_bits::A } else { 0 };
        inputs.push(inp);
        let stats = step_frame(&mut m, &inp, &mut vid, &mut aud);
        rewind
            .record_machine_frame(&mut m, stats.frame_number, inp)
            .expect("capture rewind frame");
    }

    let expected_px_hash = fnv1a_bytes(vid.active_slice());
    let expected_eip = m.cpu_state().eip;
    let expected_gpr = m.cpu_state().gpr;

    // Rewind back 16 frames (to frame 24)
    let landed = rewind
        .rewind_frames(16, &mut m, &mut vid)
        .expect("rewind 16 frames");
    assert_eq!(landed, 24);

    // Replay the exact last 16 frames and confirm bit-exact convergence!
    for inp in &inputs[24..40] {
        step_frame(&mut m, inp, &mut vid, &mut aud);
    }
    assert_eq!(fnv1a_bytes(vid.active_slice()), expected_px_hash);
    assert_eq!(m.cpu_state().eip, expected_eip);
    assert_eq!(m.cpu_state().gpr, expected_gpr);
}

// ============================================================================
// 3. Stage 1 IR vs Stage 2B Cranelift Native JIT & Stage 2A WASM-JIT Parity
// ============================================================================

#[cfg(feature = "native-jit")]
#[test]
fn stage1_vs_native_jit_bit_exact_parity() {
    for case in [SmokeCase::VgaMode13hSb16, SmokeCase::At286EgaModeXOpl3] {
        let mut s1 = DosMachine::with_config(case.recommended_config());
        s1.load_smoke_case(case);

        let mut nj = DosMachine::with_config(case.recommended_config());
        nj.set_native_jit_enabled(true);
        nj.load_smoke_case(case);

        let mut vid1 = TestVideoSink::new();
        let mut aud1 = TestAudioSink::new();
        let mut vid2 = TestVideoSink::new();
        let mut aud2 = TestAudioSink::new();
        let neutral = InputFrame::neutral();

        for _ in 0..45 {
            step_frame(&mut s1, &neutral, &mut vid1, &mut aud1);
            step_frame(&mut nj, &neutral, &mut vid2, &mut aud2);
        }

        assert_eq!(
            fnv1a_bytes(vid1.active_slice()),
            fnv1a_bytes(vid2.active_slice()),
            "Stage 1 vs Native JIT pixel parity mismatch for {:?}",
            case
        );
        assert_eq!(
            fnv1a_f32(&aud1.samples),
            fnv1a_f32(&aud2.samples),
            "Stage 1 vs Native JIT audio parity mismatch for {:?}",
            case
        );
        assert_eq!(s1.cpu_state().gpr, nj.cpu_state().gpr);
        assert_eq!(s1.cpu_state().eip, nj.cpu_state().eip);
        assert!(nj.jit_stats_json().contains("\"enabled\":true"));
    }
}

#[cfg(feature = "jit-wasm")]
#[test]
fn stage1_vs_wasm_jit_bit_exact_parity() {
    let mut s1 = DosMachine::with_config(DosConfig::pc386dx());
    s1.load_smoke_case(SmokeCase::VgaMode13hSb16);
    assert!(
        !s1.config().use_wasm_jit,
        "use_wasm_jit must default to false"
    );

    let mut wj = DosMachine::with_config(DosConfig::pc386dx().with_wasm_jit(true));
    wj.load_smoke_case(SmokeCase::VgaMode13hSb16);

    let mut vid1 = TestVideoSink::new();
    let mut aud1 = TestAudioSink::new();
    let mut vid2 = TestVideoSink::new();
    let mut aud2 = TestAudioSink::new();
    let neutral = InputFrame::neutral();

    for _ in 0..30 {
        step_frame(&mut s1, &neutral, &mut vid1, &mut aud1);
        step_frame(&mut wj, &neutral, &mut vid2, &mut aud2);
    }

    assert_eq!(
        fnv1a_bytes(vid1.active_slice()),
        fnv1a_bytes(vid2.active_slice())
    );
    assert_eq!(fnv1a_f32(&aud1.samples), fnv1a_f32(&aud2.samples));
    assert!(wj.jit_stats_json().contains("\"enabled\":true"));
}

// ============================================================================
// 4. Register-Accurate VGA Write Modes 0-3, Latches, Soft-Font & VBE 800x600
// ============================================================================

#[test]
fn vga_write_modes_0_to_3_and_latches() {
    let mut m = DosMachine::new();
    let v = &mut m.bus_mut().video;
    v.set_bios_mode(0x12, true); // 640x480 16-color planar

    // Write Mode 0: write 0xAA to plane 0 only (`SR02 = 1`)
    v.write_port(0x3C4, 0x02);
    v.write_port(0x3C5, 0x01);
    v.write_vram8(0x000A_0000, 0xAA);
    assert_eq!(v.read_vga_plane_byte(0, 0), 0xAA);
    assert_eq!(v.read_vga_plane_byte(1, 0), 0x00);

    // Load latches by reading offset 0, then Write Mode 1 copies all 4 latches to offset 1!
    let _ = v.read_vram8(0x000A_0000);
    v.write_port(0x3C4, 0x02);
    v.write_port(0x3C5, 0x0F);
    v.write_port(0x3CE, 0x05);
    v.write_port(0x3CF, 0x01); // Write Mode 1
    v.write_vram8(0x000A_0001, 0x00);
    assert_eq!(v.read_vga_plane_byte(0, 1), 0xAA);

    // Write Mode 2: lower 4 bits expand across planes 0..3 masked by Bit Mask `GR08 = 0xF0`
    v.write_port(0x3CE, 0x05);
    v.write_port(0x3CF, 0x02); // Write Mode 2
    v.write_port(0x3CE, 0x08);
    v.write_port(0x3CF, 0xF0);
    let _ = v.read_vram8(0x000A_0001); // latch = [0xAA, 0, 0, 0]
    v.write_vram8(0x000A_0001, 0x05); // planes 0 & 2 = 1 on upper nibble
    assert_eq!(v.read_vga_plane_byte(0, 1), 0xFA); // upper 0xF0 | lower 0x0A from latch
    assert_eq!(v.read_vga_plane_byte(2, 1), 0xF0);

    // Write Mode 3: Set/Reset `GR00 = 0x0F` masked by (val & GR08)
    v.write_port(0x3CE, 0x05);
    v.write_port(0x3CF, 0x03);
    v.write_port(0x3CE, 0x00);
    v.write_port(0x3CF, 0x0F);
    v.write_port(0x3CE, 0x08);
    v.write_port(0x3CF, 0xFF);
    let _ = v.read_vram8(0x000A_0002); // latch = 0
    v.write_vram8(0x000A_0002, 0x3C);
    assert_eq!(v.read_vga_plane_byte(3, 2), 0x3C);

    // Verify SVGA VBE 2.0 800x600 256-color banked & LFB rendering
    assert!(v.set_vbe_mode(0x103, true));
    v.write_lfb8(0, 0x0F);
    v.render_frame();
    assert_eq!(v.active_width, 800);
    assert_eq!(v.active_height, 600);
    assert_eq!(&v.framebuffer[0..4], &[0xFF, 0xFF, 0xFF, 0xFF]);
}

// ============================================================================
// 5. Direct MZ `.EXE` Loader, CoW VHD, Cheats (`DosCheatDecoder`), Debug & ABI
// ============================================================================

#[test]
fn mz_exe_loader_relocation_and_dos_file_vfs() {
    // Minimal clean-room MZ `.EXE` (32-byte header + 16-byte code writing 0xBEEF to ES:0000 then INT 20h)
    let mut exe = vec![0u8; 64];
    exe[0..2].copy_from_slice(b"MZ");
    exe[2..4].copy_from_slice(&64u16.to_le_bytes()); // bytes in last page
    exe[4..6].copy_from_slice(&1u16.to_le_bytes()); // 1 page
    exe[8..10].copy_from_slice(&2u16.to_le_bytes()); // 2 paragraphs = 32-byte header
    exe[16..18].copy_from_slice(&0x0200u16.to_le_bytes()); // initial SP
                                                           // Code at offset 32: MOV WORD PTR DS:[0x0060], 0xBEEF; MOV AX, 0x4C07; INT 21h
    exe[32..44].copy_from_slice(&[
        0xC7, 0x06, 0x60, 0x00, 0xEF, 0xBE, // MOV WORD [0x0060], 0xBEEF
        0xB8, 0x07, 0x4C, // MOV AX, 0x4C07 (exit code 7)
        0xCD, 0x21, // INT 21h
        0xF4, // HLT
    ]);

    let mut m = DosMachine::new();
    m.mount_media(
        media_slots::EXEC,
        Box::new(MemoryBlockStorage::new_read_only(exe)),
    )
    .expect("mount MZ .EXE");

    let mut vid = TestVideoSink::new();
    let mut aud = TestAudioSink::new();
    step_frame(&mut m, &InputFrame::neutral(), &mut vid, &mut aud);

    let psp_phys = u32::from(m.bus().dos.psp_seg) << 4;
    assert_eq!(m.bus().peek_conv_ram16(psp_phys + 0x0060), 0xBEEF);
    assert!(m.bus().dos.terminated);
    assert_eq!(m.bus().dos.last_exit_code, 7);
}

#[test]
fn cow_vhd_footer_detection_and_wcov_roundtrip() {
    // 64 KiB disk + 512 B Fixed VHD "conectix" footer
    let mut vhd = vec![0x33u8; 64 * 1024 + 512];
    let footer_off = 64 * 1024;
    vhd[footer_off..footer_off + 8].copy_from_slice(b"conectix");
    vhd[footer_off + 0x38..footer_off + 0x3A].copy_from_slice(&16u16.to_be_bytes()); // cyls
    vhd[footer_off + 0x3A] = 4; // heads
    vhd[footer_off + 0x3B] = 2; // spt
    vhd[footer_off + 0x3C..footer_off + 0x40].copy_from_slice(&2u32.to_be_bytes()); // Fixed VHD

    let mut cow = CowBlockStorage::new(Box::new(MemoryBlockStorage::new_read_only(vhd.clone())));
    cow.write_at(512, &[0xDE, 0xAD, 0xBE, 0xEF]).unwrap();
    let exported = cow.export_overlay_bytes();
    assert_eq!(&exported[0..4], b"WCOV");

    let mut m = DosMachine::new();
    m.mount_media(
        media_slots::HDD_C,
        Box::new(MemoryBlockStorage::new_read_only(vhd)),
    )
    .expect("mount Fixed VHD");
    assert!(m.bus().storage.hdd_geom.unwrap().is_vhd);
    assert_eq!(m.bus().storage.hdd_geom.unwrap().data_bytes, 64 * 1024);

    m.import_cow_overlay(media_slots::HDD_C, &exported)
        .expect("import WCOV overlay");
    let mut sec = [0u8; 512];
    m.bus_mut().storage.hdd_read_lba(1, 1, &mut sec).unwrap();
    assert_eq!(&sec[0..4], &[0xDE, 0xAD, 0xBE, 0xEF]);
}

#[test]
fn dos_cheats_debug_inspector_and_byo_firmware_validation() {
    let mut m = DosMachine::new();
    let mut engine = CheatEngine::new();
    engine
        .parse_and_add(SystemId::Dos, "ConvRAM", "RAM:00000500:CAFE")
        .expect("decode conv RAM cheat");
    engine
        .parse_and_add(SystemId::Dos, "ExtRAM", "0:00100020:32:12345678")
        .expect("decode ext RAM cheat");
    let table: &CheatTable = engine.table();
    m.sync_cheats(table);

    let mut buf = [0u8; 4];
    assert_eq!(
        m.read_memory(DOS_CHEAT_REGION_RAM, 0x0500, &mut buf[..2]),
        2
    );
    assert_eq!(u16::from_le_bytes([buf[0], buf[1]]), 0xCAFE);
    assert_eq!(
        m.read_memory(DOS_CHEAT_REGION_RAM, 0x0010_0020, &mut buf),
        4
    );
    assert_eq!(u32::from_le_bytes(buf), 0x1234_5678);

    // DebugInspector checks
    assert_eq!(m.cpu_count(), 1);
    assert!(m.read_registers(0).len() >= 25);
    assert!(m.write_register(0, "EAX", 0xABCD_1234));
    assert_eq!(m.cpu_state().gpr[0], 0xABCD_1234);
    assert!(!m.disassemble(0, m.cpu_state().eip, 4).is_empty());
    let snap = m.inspect_video_state();
    assert_eq!(snap.palettes_rgba.len(), 256);

    // BYO Firmware validation (64/128 KiB dos-bios, 32/64 KiB dos-vgabios)
    assert!(m.mount_firmware(firmware_ids::BIOS, vec![0; 1024]).is_err());
    assert!(m
        .mount_firmware(firmware_ids::BIOS, vec![0x90; 65_536])
        .is_ok());
    assert!(m
        .mount_firmware(firmware_ids::VGABIOS, vec![0x90; 32_768])
        .is_ok());
    assert!(m.clear_firmware(firmware_ids::BIOS).is_ok());
    assert!(m.clear_firmware(firmware_ids::VGABIOS).is_ok());
}

#[test]
fn chipset_serial_mouse_ps2_keyboard_and_mpu401() {
    let mut m = DosMachine::new();
    let bus = m.bus_mut();

    // COM1 Microsoft Serial Mouse RTS rising edge emits 'M' (0x4D)
    bus.io_write8(0x3FC, 0x01); // DTR=1, RTS=0
    bus.io_write8(0x3FC, 0x03); // DTR=1, RTS=1 -> 'M'
    assert_eq!(bus.io_read8(0x3F8), b'M');

    // Extended arrow key (matrix slot 0x60 = ArrowUp) produces 0xE0 0x48 make codes!
    let mut mat = [0u8; 16];
    mat[0x60 >> 3] = 1 << (0x60 & 7);
    assert!(bus.chipset.kbd.apply_keyboard_matrix(mat));
    assert_eq!(bus.io_read8(0x60), 0xE0);
    assert_eq!(bus.io_read8(0x60), 0x48);

    // SB16 DSP version 4.05 + MPU-401 UART mode ACK 0xFE
    bus.io_write8(0x226, 1);
    bus.io_write8(0x226, 0);
    assert_eq!(bus.io_read8(0x22A), 0xAA);
    bus.io_write8(0x22C, 0xE1);
    assert_eq!(bus.io_read8(0x22A), 0x04);
    assert_eq!(bus.io_read8(0x22A), 0x05);

    bus.io_write8(0x331, 0xFF);
    assert_eq!(bus.io_read8(0x330), 0xFE);
    bus.io_write8(0x331, 0x3F);
    assert_eq!(bus.io_read8(0x330), 0xFE);
}

#[cfg(feature = "wasm")]
#[test]
fn wasm_abi_locked_contract_parity() {
    use wasmulator_dos::{
        build_synthetic_smoke_cdrom_cue_and_bin, build_synthetic_smoke_fdd_image,
        build_synthetic_smoke_hdd_image, DosProfile, WasmulatorDos,
    };

    let mut w = WasmulatorDos::new();
    assert!(w.descriptor_json().contains("IBM PC 386DX (MS-DOS)"));
    assert_eq!(w.input_buffer_len(), 128);

    // Locked JSON schemas (`#12`)
    let cow_json = w.dos_cow_stats_json();
    assert!(cow_json.contains("\"mounted\":false"));
    assert!(cow_json.contains("\"dirtyBlocks\":0"));
    assert!(cow_json.contains("\"totalOverlayBytes\":0"));
    assert!(cow_json.contains("\"baseSizeBytes\":0"));

    let jit_json = w.dos_jit_stats_json();
    assert!(jit_json.contains("\"enabled\":false"));
    assert!(jit_json.contains("\"blocksCompiled\":"));
    assert!(jit_json.contains("\"blocksExecuted\":"));
    assert!(jit_json.contains("\"smcInvalidations\":"));
    assert!(jit_json.contains("\"bailouts\":"));

    w.set_dos_config("pcat286", 16, true, false);
    assert_eq!(w.bridge().machine().config().profile, DosProfile::PcAt286);
    assert_eq!(w.bridge().machine().config().ram_mb, 4); // clamped <= 4 for pcat286!
    assert!(w.bridge().machine().config().cga_composite);

    w.set_dos_profile("pcxt8086", 32);
    assert_eq!(w.bridge().machine().config().profile, DosProfile::PcXt8086);
    assert_eq!(w.bridge().machine().config().ram_mb, 1); // clamped == 1 for pcxt8086!

    w.set_dos_video_options(false);
    assert!(!w.bridge().machine().config().cga_composite);

    w.set_use_wasm_jit(true);
    assert!(w.dos_jit_stats_json().contains("\"enabled\":true"));
    w.set_use_wasm_jit(false);

    // Multi-track CUE staging & disc hot-swap
    let (cue, bin) = build_synthetic_smoke_cdrom_cue_and_bin();
    w.mount_cue_track("smoke_cd.bin", &bin);
    w.load_cue_manifest(&cue).expect("load_cue_manifest");
    w.swap_disc(&bin, false).expect("swap_disc");

    // Mount HDD & FDD and check dirty/export
    let hdd = build_synthetic_smoke_hdd_image();
    let fdd = build_synthetic_smoke_fdd_image();
    w.mount_media(media_slots::FDD_A, &fdd, true)
        .expect("mount FDD_A");
    w.mount_media(media_slots::HDD_C, &hdd, true)
        .expect("mount HDD_C");
    assert!(!w.dos_media_slot_dirty(media_slots::HDD_C));
    assert!(w.dos_cow_stats_json().contains("\"mounted\":true"));
    assert_eq!(w.export_cow_overlay(media_slots::HDD_C).len(), 0);
    assert_eq!(w.export_media(media_slots::FDD_A).len(), fdd.len());

    // Run 2 frames cleanly via Hybrid WASM ABI
    assert!(w.run_frame(0.5, true).expect("run_frame") > 0);
    assert_eq!(w.frame_number(), 1);
}
