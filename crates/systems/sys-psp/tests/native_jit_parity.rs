// SPDX-License-Identifier: MIT
//! End-to-end Phase 5 PSP (`wasmulator-psp`) parity and throughput verification
//! comparing Stage 1 (`DecodedBlockCache`) vs Stage 2B Cranelift Native JIT
//! (`AllegrexNativeJitBackend`):
//! - 100% bit-exact CPU registers, HI/LO, CP0, FPU, VFPU, cycles
//! - 100% bit-exact Main RAM (32 MiB), EDRAM (2 MiB), Scratchpad (16 KiB)
//! - 100% bit-exact 48 kHz Stereo PCM audio stream
//! - 100% bit-exact `WGP1` `SHADER_PSP_GU` `GpuCommandBuffer` stream & framebuffer
//! - 100% bit-exact `WMLT` SaveState serialization (confirming Cranelift caches
//!   are never serialized) & split-run restore parity
//! - `--release` throughput measurement on a hot Allegrex MIPS32 compute ELF

#![cfg(feature = "native-jit")]

use std::time::Instant;

use wasmulator_core_api::{
    FrameContext, GpuCommandBuffer, InputFrame, Machine, OwnedFramebuffer, VecAudioSink,
};
use wasmulator_psp::{
    build_synthetic_smoke_elf, PspConfig, PspMachine, PSP_SCHEMA_VERSION, PSP_SCREEN_HEIGHT,
    PSP_SCREEN_WIDTH,
};
use wasmulator_runtime_common::{load_machine_state, save_machine_state, SchemaPolicy};

/// Builds a minimal valid MIPS32 little-endian static ELF32 running `code_words` at
/// `0x0890_0000` (clean-room user RAM).
fn build_minimal_psp_elf(entry: u32, code_words: &[u32]) -> Vec<u8> {
    let ehdr_size = 52u32;
    let phdr_size = 32u32;
    let code_offset = 0x100u32;
    let code_len = (code_words.len() * 4) as u32;
    let mut out = vec![0u8; (code_offset + code_len) as usize];

    // ELF32 header
    out[0..4].copy_from_slice(&[0x7F, b'E', b'L', b'F']);
    out[4] = 1; // ELFCLASS32
    out[5] = 1; // ELFDATA2LSB
    out[6] = 1; // EV_CURRENT
    out[16..18].copy_from_slice(&2u16.to_le_bytes()); // ET_EXEC
    out[18..20].copy_from_slice(&8u16.to_le_bytes()); // EM_MIPS
    out[20..24].copy_from_slice(&1u32.to_le_bytes()); // EV_CURRENT
    out[24..28].copy_from_slice(&entry.to_le_bytes()); // e_entry
    out[28..32].copy_from_slice(&ehdr_size.to_le_bytes()); // e_phoff
    out[40..42].copy_from_slice(&(ehdr_size as u16).to_le_bytes()); // e_ehsize
    out[42..44].copy_from_slice(&(phdr_size as u16).to_le_bytes()); // e_phentsize
    out[44..46].copy_from_slice(&1u16.to_le_bytes()); // e_phnum

    // PT_LOAD program header
    let p = ehdr_size as usize;
    out[p..p + 4].copy_from_slice(&1u32.to_le_bytes()); // PT_LOAD
    out[p + 4..p + 8].copy_from_slice(&code_offset.to_le_bytes()); // p_offset
    out[p + 8..p + 12].copy_from_slice(&entry.to_le_bytes()); // p_vaddr
    out[p + 12..p + 16].copy_from_slice(&entry.to_le_bytes()); // p_paddr
    out[p + 16..p + 20].copy_from_slice(&code_len.to_le_bytes()); // p_filesz
    out[p + 20..p + 24].copy_from_slice(&code_len.to_le_bytes()); // p_memsz
    out[p + 24..p + 28].copy_from_slice(&7u32.to_le_bytes()); // PF_R|W|X
    out[p + 28..p + 32].copy_from_slice(&0x1000u32.to_le_bytes()); // p_align

    // Code payload
    let mut off = code_offset as usize;
    for &w in code_words {
        out[off..off + 4].copy_from_slice(&w.to_le_bytes());
        off += 4;
    }
    out
}

const fn i_type(op: u32, rs: u32, rt: u32, imm: u16) -> u32 {
    ((op & 0x3F) << 26) | ((rs & 0x1F) << 21) | ((rt & 0x1F) << 16) | (imm as u32)
}

const fn r_type(op: u32, rs: u32, rt: u32, rd: u32, sa: u32, funct: u32) -> u32 {
    ((op & 0x3F) << 26)
        | ((rs & 0x1F) << 21)
        | ((rt & 0x1F) << 16)
        | ((rd & 0x1F) << 11)
        | ((sa & 0x1F) << 6)
        | (funct & 0x3F)
}

#[test]
fn psp_stage1_vs_stage2b_cranelift_bit_exact_smoke_and_savestate_parity() {
    let smoke_elf = build_synthetic_smoke_elf();

    let cfg = PspConfig {
        software_3d_enabled: true,
        use_wasm_jit: false,
        ..PspConfig::default()
    };

    let mut m_stage1 = PspMachine::with_config(cfg);
    m_stage1.load_executable_bytes(smoke_elf.clone()).unwrap();

    let mut m_native = PspMachine::with_config_native_jit(cfg);
    assert!(m_native.native_jit_enabled());
    assert!(m_native.native_jit().is_native_active());
    m_native.load_executable_bytes(smoke_elf).unwrap();

    let input = InputFrame::default();
    let mut fb_s1 = OwnedFramebuffer::new_single(PSP_SCREEN_WIDTH, PSP_SCREEN_HEIGHT);
    let mut fb_s2 = OwnedFramebuffer::new_single(PSP_SCREEN_WIDTH, PSP_SCREEN_HEIGHT);
    let mut audio_s1 = VecAudioSink::with_capacity_frames(4096 * 16);
    let mut audio_s2 = VecAudioSink::with_capacity_frames(4096 * 16);
    let mut gpu_s1 = GpuCommandBuffer::with_capacity(64 * 1024);
    let mut gpu_s2 = GpuCommandBuffer::with_capacity(64 * 1024);

    // Run 40 frames (enough to heat up loops past DEFAULT_HOT_THRESHOLD=16!)
    for frame in 0..40 {
        fb_s1.begin_frame();
        fb_s2.begin_frame();
        gpu_s1.clear();
        gpu_s2.clear();

        let mut ctx1 = FrameContext::new(&input, &mut fb_s1, &mut audio_s1)
            .with_gpu_commands(&mut gpu_s1);
        let mut ctx2 = FrameContext::new(&input, &mut fb_s2, &mut audio_s2)
            .with_gpu_commands(&mut gpu_s2);

        let st1 = m_stage1.run_frame(&mut ctx1).unwrap();
        let st2 = m_native.run_frame(&mut ctx2).unwrap();

        assert_eq!(st1.cycles_executed, st2.cycles_executed, "frame {frame} cycles");
        assert_eq!(
            st1.instructions_executed, st2.instructions_executed,
            "frame {frame} insns"
        );
        assert_eq!(
            st1.audio_frames_produced, st2.audio_frames_produced,
            "frame {frame} audio frames"
        );
        assert_eq!(
            gpu_s1.as_bytes(),
            gpu_s2.as_bytes(),
            "frame {frame} GpuCommandBuffer WGP1 divergence!"
        );
        assert_eq!(
            fb_s1.presented_pixels(0),
            fb_s2.presented_pixels(0),
            "frame {frame} framebuffer divergence!"
        );
        assert_eq!(
            m_stage1.cpu().state(),
            m_native.cpu().state(),
            "frame {frame} AllegrexState divergence!"
        );
    }

    // Confirm Stage 2B actually compiled and executed native Cranelift blocks!
    assert!(
        m_native.native_jit().compilations() >= 1,
        "Expected Cranelift JIT to compile hot blocks during PSP smoke run"
    );
    assert!(
        m_native.native_jit().jit_hits() >= 10,
        "Expected Cranelift JIT hits during PSP smoke run"
    );

    // 100% bit-exact 48 kHz audio comparison
    assert_eq!(audio_s1.samples().len(), audio_s2.samples().len());
    for (i, (a, b)) in audio_s1
        .samples()
        .iter()
        .zip(audio_s2.samples().iter())
        .enumerate()
    {
        assert_eq!(a.to_bits(), b.to_bits(), "48 kHz audio sample {i} diverged");
    }

    // 100% bit-exact Main RAM, EDRAM, Scratchpad comparison
    assert_eq!(m_stage1.bus().mem.main_ram, m_native.bus().mem.main_ram);
    assert_eq!(m_stage1.bus().mem.edram, m_native.bus().mem.edram);
    assert_eq!(m_stage1.bus().mem.scratchpad, m_native.bus().mem.scratchpad);

    // 100% bit-exact WMLT SaveState parity (proves Cranelift code cache is NOT serialized!)
    let wmlt_s1 = save_machine_state(&m_stage1, PSP_SCHEMA_VERSION, false).unwrap();
    let wmlt_s2 = save_machine_state(&m_native, PSP_SCHEMA_VERSION, false).unwrap();
    assert_eq!(
        wmlt_s1, wmlt_s2,
        "WMLT SaveState bytes must be 100% identical between Stage 1 and Stage 2B!"
    );

    // Restore Stage 1 WMLT into a fresh native-JIT machine and run 5 more frames
    let mut m_restored = PspMachine::new_with_native_jit();
    load_machine_state(
        &mut m_restored,
        &wmlt_s1,
        PSP_SCHEMA_VERSION,
        SchemaPolicy::StrictExact,
        true,
    )
    .unwrap();
    for _ in 0..5 {
        fb_s1.begin_frame();
        fb_s2.begin_frame();
        let mut ctx1 = FrameContext::new(&input, &mut fb_s1, &mut audio_s1);
        let mut ctx2 = FrameContext::new(&input, &mut fb_s2, &mut audio_s2);
        m_stage1.run_frame(&mut ctx1).unwrap();
        m_restored.run_frame(&mut ctx2).unwrap();
    }
    assert_eq!(m_stage1.cpu().state(), m_restored.cpu().state());
    assert_eq!(m_stage1.bus().mem.main_ram, m_restored.bus().mem.main_ram);
}

#[test]
fn psp_machine_compute_elf_parity_and_release_speedup() {
    // Pure hot compute ELF running continuously inside `PspMachine::run_frame`
    // (1 frame at 222 MHz = ~3.7M guest CPU cycles!).
    let entry = 0x0890_0000u32;
    let code = [
        i_type(0x0F, 0, 8, 0x1357),         // lui $t0, 0x1357
        i_type(0x0D, 8, 8, 0x9BDF),         // ori $t0, $t0, 0x9BDF
        i_type(0x0F, 0, 9, 0x2468),         // lui $t1, 0x2468
        i_type(0x0D, 9, 9, 0xACE1),         // ori $t1, $t1, 0xACE1
        i_type(0x0F, 0, 10, 0x0019),        // lui $t2, 0x0019
        i_type(0x0D, 10, 10, 0x660D),       // ori $t2, $t2, 0x660D
        i_type(0x09, 0, 11, 1),             // addiu $t3, $zero, 1
        // 0x0890_001C (16-insn tight compute loop):
        r_type(0x1C, 8, 10, 8, 0, 0x02),    // mul $t0, $t0, $t2
        i_type(0x09, 8, 8, 12345),          // addiu $t0, $t0, 12345
        r_type(0, 9, 8, 9, 0, 0x26),        // xor $t1, $t1, $t0
        r_type(0, 1, 9, 9, 7, 0x02),        // rotr $t1, $t1, 7
        r_type(0, 11, 9, 11, 0, 0x21),      // addu $t3, $t3, $t1
        r_type(0x1F, 0, 11, 12, 0x02, 0x20),// wsbh $t4, $t3
        r_type(0, 0, 8, 13, 5, 0x02),       // srl $t5, $t0, 5
        r_type(0, 11, 12, 11, 0, 0x26),     // xor $t3, $t3, $t4
        r_type(0, 8, 13, 8, 0, 0x21),       // addu $t0, $t0, $t5
        r_type(0, 8, 9, 14, 0, 0x2D),       // min $t6, $t0, $t1
        r_type(0, 8, 9, 15, 0, 0x2C),       // max $t7, $t0, $t1
        r_type(0, 11, 14, 11, 0, 0x26),     // xor $t3, $t3, $t6
        r_type(0, 11, 15, 11, 0, 0x21),     // addu $t3, $t3, $t7
        r_type(0, 0, 9, 12, 3, 0x00),       // sll $t4, $t1, 3
        i_type(0x05, 11, 0, (-15i16) as u16), // bne $t3, $zero, loop
        r_type(0, 9, 12, 9, 0, 0x23),       // subu $t1, $t1, $t4 (delay slot)
        i_type(0x04, 0, 0, (-1i16) as u16), // beq $zero, $zero, .
        0,
    ];
    let elf = build_minimal_psp_elf(entry, &code);

    let mut m_s1 = PspMachine::new();
    m_s1.load_executable_bytes(elf.clone()).unwrap();

    let mut m_s2b = PspMachine::new_with_native_jit();
    m_s2b.load_executable_bytes(elf).unwrap();

    let input = InputFrame::default();
    let mut fb1 = OwnedFramebuffer::new_single(PSP_SCREEN_WIDTH, PSP_SCREEN_HEIGHT);
    let mut fb2 = OwnedFramebuffer::new_single(PSP_SCREEN_WIDTH, PSP_SCREEN_HEIGHT);
    let mut au1 = VecAudioSink::with_capacity_frames(4096);
    let mut au2 = VecAudioSink::with_capacity_frames(4096);

    let t0 = Instant::now();
    for _ in 0..2 {
        let mut ctx = FrameContext::new(&input, &mut fb1, &mut au1).with_present_video(false);
        m_s1.run_frame(&mut ctx).unwrap();
    }
    let dur_s1 = t0.elapsed();

    let t1 = Instant::now();
    for _ in 0..2 {
        let mut ctx = FrameContext::new(&input, &mut fb2, &mut au2).with_present_video(false);
        m_s2b.run_frame(&mut ctx).unwrap();
    }
    let dur_s2b = t1.elapsed();

    // 100% bit-exact CPU state after 2 full 222 MHz frames (~7.4M instructions)!
    assert_eq!(m_s1.cpu().state(), m_s2b.cpu().state());
    assert!(m_s2b.native_jit().compilations() >= 1);
    assert!(m_s2b.native_jit().jit_hits() >= 100_000);

    let s1_ms = dur_s1.as_secs_f64() * 1000.0;
    let s2b_ms = dur_s2b.as_secs_f64() * 1000.0;
    let speedup = s1_ms / s2b_ms.max(1e-9);
    eprintln!(
        "[PspMachine 2-frame 222MHz compute] Stage1={s1_ms:.2}ms | Stage2B={s2b_ms:.2}ms | speedup={speedup:.2}x | jit_hits={}",
        m_s2b.native_jit().jit_hits()
    );

    #[cfg(not(debug_assertions))]
    assert!(
        dur_s2b < dur_s1,
        "Expected PspMachine Stage 2B Cranelift JIT ({s2b_ms:.2}ms) to beat Stage 1 ({s1_ms:.2}ms) in --release!"
    );
}
