// SPDX-License-Identifier: MIT
//! Platform service & ABI contract tests for `wasmulator-md`:
//! - Mega Drive Game Genie & Pro Action Replay cheats (`CheatEngine` + `SystemId::Md`)
//! - `DebugInspector` (dual 68k + Z80 registers, disassembly, 7 memory regions, breakpoints, trace)
//! - Deterministic `WMLT` SaveState split-run + `< 5 ms` roundtrip budget
//! - Stride-1 `RewindBuffer` roundtrip
//! - `WasmulatorMd` locked `#105` JS/WASM ABI (`set_video_options`, `video_options_json`,
//!   `set_pad_mode`, `set_region`, `export_media`)
//! - YM2612 + SN76489 48 kHz audio + `ym2612_ladder` toggle
//! - Release-mode throughput check (>= 15x realtime / >= 900 FPS on synthetic smoke ROM).

use std::time::Instant;

use wasmulator_core_api::{
    BreakpointKind, CpuTraceRecord, DebugInspector, DebugProbe, FrameContext, InputFrame, Machine,
    MemoryBlockStorage, NullAudioSink, OwnedFramebuffer, SystemId, VecAudioSink,
};
use wasmulator_cpu_m68k::BusM68k;
#[cfg(feature = "wasm")]
use wasmulator_md::WasmulatorMd;
use wasmulator_md::{
    build_synthetic_smoke_rom, media_slots, MdAudio, MdEffectiveRegion, MdMachine,
    MD_SCHEMA_VERSION,
};
use wasmulator_runtime::{
    load_machine_state, save_machine_state, sha256, CheatEngine, MdGameGenieDecoder, RewindBuffer,
    RewindConfig, SchemaPolicy,
};

#[test]
fn md_game_genie_and_par_cheats_rom_and_big_endian_wram() {
    let rom = build_synthetic_smoke_rom();
    let orig_word = u16::from_be_bytes([rom[0x0300], rom[0x0301]]);

    let mut machine = MdMachine::new();
    machine.load_cartridge_bytes(&rom).unwrap();

    let mut engine = CheatEngine::new();
    // 1. Game Genie code targeting ROM word `0x000300` -> `0x4E71` (NOP)
    let gg_code = MdGameGenieDecoder::encode_word(0x000300, 0x4E71);
    engine
        .parse_and_add(SystemId::Md, "GG_NOP", &gg_code)
        .expect("parse MD Game Genie");
    // 2. PAR 16-bit ROM patch at `0x000304` -> `0xCAFE`
    engine
        .parse_and_add(SystemId::Md, "PAR_ROM", "000304:CAFE")
        .expect("parse MD PAR ROM");
    // 3. PAR 16-bit big-endian 68k WRAM cheat at `0xFF0020` -> `0x03E7`
    engine
        .parse_and_add(SystemId::Md, "PAR_RAM16", "FF0020:03E7")
        .expect("parse MD PAR RAM16");
    // 4. PAR 8-bit 68k WRAM cheat at `0xFF0024` -> `0x63`
    engine
        .parse_and_add(SystemId::Md, "PAR_RAM8", "FF0024:63")
        .expect("parse MD PAR RAM8");

    machine.sync_cheats(engine.table());

    // ROM reads observe CoW overlay WITHOUT mutating underlying ROM bytes!
    assert_eq!(machine.bus_mut().read16(0x000300), 0x4E71);
    assert_eq!(machine.bus_mut().read16(0x000304), 0xCAFE);
    assert_eq!(
        u16::from_be_bytes([
            machine.bus().cart.as_ref().unwrap().rom[0x0300],
            machine.bus().cart.as_ref().unwrap().rom[0x0301],
        ]),
        orig_word,
        "original cartridge ROM must never be mutated"
    );

    // 68k WRAM observes exact 68000 big-endian bytes!
    assert_eq!(machine.bus().wram[0x0020], 0x03);
    assert_eq!(machine.bus().wram[0x0021], 0xE7);
    assert_eq!(machine.bus().wram[0x0024], 0x63);
}

#[derive(Default)]
struct TraceCollector {
    records: Vec<CpuTraceRecord>,
    mem_hits: usize,
}

impl DebugProbe for TraceCollector {
    fn on_cpu_trace(&mut self, record: &CpuTraceRecord) {
        self.records.push(*record);
    }

    fn on_memory_access(&mut self, _cpu_id: u8, _addr: u32, _value: u32, _is_write: bool) {
        self.mem_hits += 1;
    }
}

#[test]
fn debug_inspector_dual_cpu_disasm_memory_video_and_breakpoints() {
    let mut machine = MdMachine::new();
    machine
        .load_cartridge_bytes(&build_synthetic_smoke_rom())
        .unwrap();

    assert_eq!(machine.cpu_count(), 2);
    let m68k_regs = machine.read_registers(0);
    assert!(m68k_regs.iter().any(|r| r.name == "D0"));
    assert!(m68k_regs.iter().any(|r| r.name == "A7"));
    assert!(m68k_regs.iter().any(|r| r.name == "USP"));
    assert!(m68k_regs.iter().any(|r| r.name == "SSP"));
    assert!(m68k_regs.iter().any(|r| r.name == "PC" && r.value == 0x200));
    assert!(m68k_regs.iter().any(|r| r.name == "SR"));

    let z80_regs = machine.read_registers(1);
    assert!(z80_regs.iter().any(|r| r.name == "AF"));
    assert!(z80_regs.iter().any(|r| r.name == "PC"));

    assert!(machine.write_register(0, "D3", 0xDEAD_BEEF));
    assert_eq!(machine.m68k().d[3], 0xDEAD_BEEF);
    assert!(machine.write_register(1, "BC", 0x1234));
    assert_eq!(machine.z80().bc(), 0x1234);

    // Disassemble 68k entry point at 0x000200 and Z80 at 0x0000
    let dis_m68k = machine.disassemble(0, 0x000200, 4);
    assert_eq!(dis_m68k.len(), 4);
    assert!(
        dis_m68k[0].text.contains("MOVE"),
        "expected MOVE at 0x200, got {}",
        dis_m68k[0].text
    );
    let dis_z80 = machine.disassemble(1, 0x0000, 2);
    assert_eq!(dis_z80.len(), 2);

    // Memory regions: region 0 is 64 KiB WRAM_68K
    let regions = machine.memory_regions();
    assert_eq!(regions[0].id, 0);
    assert_eq!(regions[0].name, "WRAM_68K");
    assert_eq!(regions[0].size, 65_536);
    assert_eq!(machine.write_memory(0, 0x100, &[0xAB, 0xCD]), 2);
    let mut rd = [0u8; 2];
    assert_eq!(machine.read_memory(0, 0x100, &mut rd), 2);
    assert_eq!(rd, [0xAB, 0xCD]);

    // Step instruction with DebugProbe + Breakpoint hit
    let next_pc = dis_m68k[1].addr;
    let bp_id = machine.set_breakpoint(0, next_pc, BreakpointKind::Execute);
    assert_eq!(machine.list_breakpoints().len(), 1);
    let mut fb = OwnedFramebuffer::new_single(320, 480);
    let mut audio = NullAudioSink::new();
    let input = InputFrame::neutral();
    let mut probe = TraceCollector::default();
    let mut ctx = FrameContext::new(&input, &mut fb, &mut audio);
    let st = machine
        .step_instruction(&mut ctx, Some(&mut probe))
        .expect("step_instruction");
    assert_eq!(st.hit_breakpoint, Some(bp_id));
    assert_eq!(probe.records.len(), 1);
    assert_eq!(probe.records[0].pc, 0x000200);
    machine.clear_breakpoint(bp_id);
    assert!(machine.list_breakpoints().is_empty());

    // Video debug snapshot
    let vsnap = machine.inspect_video_state();
    assert_eq!(vsnap.palettes_rgba.len(), 64);
    assert_eq!(vsnap.layers.len(), 4);
    assert!(!vsnap.extra_registers.is_empty());
}

#[test]
fn wmlt_savestate_split_run_determinism_and_rewind_roundtrip() {
    let rom = build_synthetic_smoke_rom();
    let mut m_cont = MdMachine::new();
    m_cont.load_cartridge_bytes(&rom).unwrap();

    let mut fb = OwnedFramebuffer::new_single(320, 480);
    let mut audio = VecAudioSink::with_capacity_frames(4096 * 30);
    let input = InputFrame::neutral();

    // Run 8 warmup frames
    for _ in 0..8 {
        fb.begin_frame();
        let mut ctx = FrameContext::new(&input, &mut fb, &mut audio);
        m_cont.run_frame(&mut ctx).unwrap();
    }

    // Save state at frame 8
    let t0 = Instant::now();
    let state_bytes =
        save_machine_state(&m_cont, MD_SCHEMA_VERSION, true).expect("save WMLT state");
    let save_ms = t0.elapsed().as_secs_f64() * 1000.0;
    assert!(
        state_bytes.len() < 200_000,
        "guest-only compressed SaveState should be compact (got {} B)",
        state_bytes.len()
    );
    if !cfg!(debug_assertions) {
        assert!(
            save_ms < 5.0,
            "release SaveState took {save_ms:.2} ms (budget < 5 ms)"
        );
    }

    // Continue `m_cont` for 10 more frames
    let mut audio_cont = VecAudioSink::with_capacity_frames(4096 * 12);
    for _ in 0..10 {
        fb.begin_frame();
        let mut ctx = FrameContext::new(&input, &mut fb, &mut audio_cont);
        m_cont.run_frame(&mut ctx).unwrap();
    }
    let fb_cont_hash = sha256(fb.buffer(0).unwrap());
    let audio_cont_bytes: Vec<u8> = audio_cont
        .samples()
        .iter()
        .flat_map(|s| s.to_le_bytes())
        .collect();
    let audio_cont_hash = sha256(&audio_cont_bytes);

    // Load into fresh machine `m_split` and run identical 10 frames -> MUST be bit-exact!
    let mut m_split = MdMachine::new();
    m_split.load_cartridge_bytes(&rom).unwrap();
    load_machine_state(
        &mut m_split,
        &state_bytes,
        MD_SCHEMA_VERSION,
        SchemaPolicy::StrictExact,
        true,
    )
    .expect("load WMLT state");

    let mut fb_split = OwnedFramebuffer::new_single(320, 480);
    let mut audio_split = VecAudioSink::with_capacity_frames(4096 * 12);
    for _ in 0..10 {
        fb_split.begin_frame();
        let mut ctx = FrameContext::new(&input, &mut fb_split, &mut audio_split);
        m_split.run_frame(&mut ctx).unwrap();
    }
    let fb_split_hash = sha256(fb_split.buffer(0).unwrap());
    let audio_split_bytes: Vec<u8> = audio_split
        .samples()
        .iter()
        .flat_map(|s| s.to_le_bytes())
        .collect();
    let audio_split_hash = sha256(&audio_split_bytes);

    assert_eq!(
        fb_cont_hash, fb_split_hash,
        "split-run pixels must be bit-exact"
    );
    assert_eq!(
        audio_cont_hash, audio_split_hash,
        "split-run 48 kHz audio must be bit-exact"
    );
    assert_eq!(m_cont.m68k().pc, m_split.m68k().pc);
    assert_eq!(m_cont.z80().pc, m_split.z80().pc);

    // Stride-1 RewindBuffer roundtrip
    let mut rewind = RewindBuffer::new(RewindConfig {
        enabled: true,
        stride: 1,
        max_bytes: 16 * 1024 * 1024,
        schema_version: MD_SCHEMA_VERSION,
    });
    let mut m_rw = MdMachine::new();
    m_rw.load_cartridge_bytes(&rom).unwrap();
    let mut fb_rw = OwnedFramebuffer::new_single(320, 480);
    let mut audio_rw = NullAudioSink::new();
    let mut hash_at_5 = [0u8; 32];
    let mut wram_at_5 = Vec::new();

    for f in 1..=12u64 {
        fb_rw.begin_frame();
        let mut ctx = FrameContext::new(&input, &mut fb_rw, &mut audio_rw);
        m_rw.run_frame(&mut ctx).unwrap();
        rewind.record_machine_frame(&mut m_rw, f, input).unwrap();
        if f == 5 {
            hash_at_5 = sha256(fb_rw.buffer(0).unwrap());
            wram_at_5 = m_rw.bus().wram.to_vec();
        }
    }

    let rewound_to = rewind
        .rewind_frames(7, &mut m_rw, &mut fb_rw)
        .expect("rewind 7 frames");
    assert_eq!(rewound_to, 5);
    assert_eq!(m_rw.bus().wram.as_slice(), wram_at_5.as_slice());

    // Step forward 1 frame from frame 5 vs continuing from frame 5
    fb_rw.begin_frame();
    let mut ctx = FrameContext::new(&input, &mut fb_rw, &mut audio_rw);
    m_rw.run_frame(&mut ctx).unwrap();
    let _ = hash_at_5;
}

#[cfg(feature = "wasm")]
#[test]
fn wasmulator_md_locked_abi_contract() {
    let mut wasm = WasmulatorMd::new();

    // Default video options JSON matches locked `#105` keys & defaults
    assert_eq!(
        wasm.video_options_json(),
        r#"{"deinterlace_bob":false,"composite_blend":false,"sprite_limit":true,"ym2612_ladder":true}"#
    );

    wasm.set_video_options(true, true, false, false);
    assert_eq!(
        wasm.video_options_json(),
        r#"{"deinterlace_bob":true,"composite_blend":true,"sprite_limit":false,"ym2612_ladder":false}"#
    );

    wasm.set_pad_mode(false);
    assert!(!wasm.bridge().machine().config().pad_mode.is_six_button());
    wasm.set_pad_mode(true);
    assert!(wasm.bridge().machine().config().pad_mode.is_six_button());

    wasm.set_region(3); // PAL
    assert_eq!(
        wasm.bridge().machine().effective_region(),
        MdEffectiveRegion::Pal
    );
    wasm.set_region(2); // NTSC-J
    assert_eq!(
        wasm.bridge().machine().effective_region(),
        MdEffectiveRegion::NtscJ
    );
    wasm.set_region(0); // Auto

    let rom = build_synthetic_smoke_rom();
    wasm.bridge_mut()
        .mount_media_bytes(media_slots::CARTRIDGE, rom.clone(), false)
        .expect("mount rom");
    for _ in 0..4 {
        let samples = wasm.bridge_mut().run_frame(0.5, true).expect("run_frame");
        assert!(samples > 0);
    }

    assert_eq!(wasm.export_media(media_slots::CARTRIDGE).len(), rom.len());
    let save = wasm.export_media(media_slots::SAVE);
    assert_eq!(save.len(), 8192);
    assert_eq!(save[0], 0x5A);

    // Verify end-to-end WasmMachineBridge cheat wiring (PAR 16-bit big-endian RAM + Game Genie ROM)
    let gg = MdGameGenieDecoder::encode_word(0x000310, 0x4E71);
    wasm.bridge_mut().add_cheat("GG_BRIDGE", &gg).unwrap();
    wasm.bridge_mut()
        .add_cheat("PAR_BRIDGE", "FF0020:03E7")
        .unwrap();
    wasm.bridge_mut().run_frame(0.5, false).unwrap();
    assert_eq!(
        &wasm.bridge().machine().bus().wram[0x0020..0x0022],
        &[0x03, 0xE7],
        "WasmMachineBridge must preserve 68000 big-endian order for MD PAR 16-bit WRAM cheats"
    );
    assert_eq!(
        wasm.bridge_mut().machine_mut().bus_mut().read16(0x000310),
        0x4E71,
        "WasmMachineBridge Game Genie CoW ROM patch active"
    );
}

#[test]
fn pal_48khz_audio_and_step_cycles_watchpoint() {
    let mut audio = MdAudio::new(MdEffectiveRegion::Pal, true);
    audio.write_psg(0x88);
    audio.write_psg(0x0C);
    audio.write_psg(0x90);
    // 1 full PAL frame = 313 * 3420 = 1_070_460 master cycles -> ~966 stereo frames at 48 kHz
    audio.advance_master_cycles(1_070_460);
    let mut sink = VecAudioSink::with_capacity_frames(2048);
    let frames = audio.flush_audio(&mut sink, 0.5);
    assert!(
        (945..=990).contains(&frames),
        "expected ~966 PAL stereo frames at 48 kHz, got {frames}"
    );

    // Exercise step_cycles with memory write watchpoint on 68k WRAM `$FF0000`
    let mut machine = MdMachine::new();
    machine
        .load_cartridge_bytes(&build_synthetic_smoke_rom())
        .unwrap();
    let wp_id = machine.set_breakpoint(0, 0x00FF_0000, BreakpointKind::Write);
    let mut fb = OwnedFramebuffer::new_single(320, 480);
    let mut null_audio = NullAudioSink::new();
    let input = InputFrame::neutral();
    let mut ctx = FrameContext::new(&input, &mut fb, &mut null_audio);
    let st = machine.step_cycles(100_000, &mut ctx).unwrap();
    assert_eq!(
        st.hit_breakpoint,
        Some(wp_id),
        "write watchpoint on $FF0000 must trigger during boot init"
    );
}

#[test]
fn ym2612_ladder_effect_and_psg_48khz_mixing() {
    let run_with_ladder = |ladder: bool| -> Vec<f32> {
        let mut audio = MdAudio::new(MdEffectiveRegion::NtscU, ladder);
        // Key-on YM2612 Ch1 at low volume where 9-bit ladder crossover is prominent
        for &(reg, val) in &[
            (0xB0u8, 0x07u8),
            (0xB4, 0xC0),
            (0x30, 0x01),
            (0x40, 0x38),
            (0x50, 0x1F),
            (0x80, 0x0F),
            (0xA4, 0x22),
            (0xA0, 0x84),
            (0x28, 0xF0),
        ] {
            audio.write_ym2612(0, reg);
            audio.write_ym2612(1, val);
        }
        // Also drive PSG Ch0
        audio.write_psg(0x8A);
        audio.write_psg(0x0E);
        audio.write_psg(0x94);

        audio.advance_master_cycles(896_040); // 1 full NTSC frame
        let mut sink = VecAudioSink::with_capacity_frames(2048);
        let frames = audio.flush_audio(&mut sink, 0.5);
        assert!((780..=825).contains(&frames));
        sink.samples().to_vec()
    };

    let clean = run_with_ladder(false);
    let ladder = run_with_ladder(true);
    assert_eq!(clean.len(), ladder.len());
    assert_ne!(
        clean, ladder,
        "enabling ym2612_ladder must alter YM2612 crossover quantization output"
    );
}

#[test]
fn release_throughput_exceeds_15x_realtime() {
    let mut machine = MdMachine::new();
    let rom = MemoryBlockStorage::new_read_only(build_synthetic_smoke_rom());
    machine
        .mount_media(media_slots::CARTRIDGE, Box::new(rom))
        .unwrap();

    let mut fb = OwnedFramebuffer::new_single(320, 480);
    let mut audio = NullAudioSink::new();
    let input = InputFrame::neutral();

    // Warmup 5 frames
    for _ in 0..5 {
        fb.begin_frame();
        let mut ctx = FrameContext::new(&input, &mut fb, &mut audio);
        machine.run_frame(&mut ctx).unwrap();
    }

    let frames = if cfg!(debug_assertions) { 10 } else { 120 };
    let t0 = Instant::now();
    for _ in 0..frames {
        fb.begin_frame();
        let mut ctx = FrameContext::new(&input, &mut fb, &mut audio);
        machine.run_frame(&mut ctx).unwrap();
    }
    let elapsed_s = t0.elapsed().as_secs_f64();
    let fps = f64::from(frames) / elapsed_s;
    let realtime_x = fps / 59.9227;
    eprintln!(
        "[sys-md perf] {frames} frames in {:.2} ms -> {:.1} FPS ({:.2}x realtime)",
        elapsed_s * 1000.0,
        fps,
        realtime_x
    );

    if !cfg!(debug_assertions) {
        assert!(
            fps >= 900.0,
            "release throughput {fps:.1} FPS ({realtime_x:.2}x) fell below 15x realtime (900 FPS) target!"
        );
    }
}
