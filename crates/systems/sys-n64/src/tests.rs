// SPDX-License-Identifier: MIT
//! Comprehensive integration tests for `wasmulator-n64` (`sys-n64`, `SystemId::N64 = 15`,
//! `ShaderPipelineId::N64Rdp = 4`).

use wasmulator_core_api::{
    button_bits, AudioSink, BreakpointKind, DebugInspector, FrameContext, GpuCommandBuffer,
    GpuCommandOpcode, InputFrame, Machine, MemoryBlockStorage, OwnedFramebuffer, ResetKind,
    ShaderPipelineId, SystemId, CANONICAL_SAMPLE_RATE_HZ,
};
use wasmulator_cpu_mips_vr4300i::{cop0, reg, BusVr4300};
use wasmulator_n64_rcp::{
    N64ComputeLleHeader, OsTask, RspMode, N64_COMPUTE_LLE_MAGIC, N64_COMPUTE_LLE_UNIFORM_SLOT,
    N64_RDP_PIPELINE_RAW,
};
use wasmulator_runtime::{
    load_machine_state, save_machine_state, CheatEngine, RewindBuffer, RewindConfig, SchemaPolicy,
    WmovMovie,
};

use crate::bus::MI_VERSION_VALUE;
use crate::cart::{CartridgeRom, CicVariant, FlashRam, RomEndian};
use crate::machine::{N64Machine, N64_SCHEMA_VERSION};
use crate::pif::{apply_hle_pif_boot, clamp_n64_octagonal_stick, joybus_data_crc, n64_btn};
use crate::profile::{
    media_slots, N64Config, N64PakKind, N64RdpMode, N64Region, N64SaveType, N64VideoOptions,
    N64_EEPROM_16K_BYTES, N64_EEPROM_4K_BYTES, N64_FLASHRAM_SIZE_BYTES, N64_MEMPAK_SIZE_BYTES,
    N64_RDRAM_4MB, N64_RDRAM_8MB, N64_SRAM_SIZE_BYTES,
};
use crate::test_rom::{build_synthetic_smoke_z64, build_z64_rom, convert_z64_endian, mips};
use crate::WasmulatorN64;

/// Deterministic audio capture sink collecting all 48 kHz stereo `f32` samples.
#[derive(Default)]
struct CaptureAudioSink {
    samples: Vec<f32>,
}

impl AudioSink for CaptureAudioSink {
    fn sample_rate_hz(&self) -> u32 {
        CANONICAL_SAMPLE_RATE_HZ
    }

    fn push_stereo_f32(&mut self, interleaved: &[f32]) {
        self.samples.extend_from_slice(interleaved);
    }

    fn buffer_fill_ratio(&self) -> f32 {
        0.5
    }
}

fn run_frames_capture(
    machine: &mut N64Machine,
    frames: usize,
    input: &InputFrame,
) -> (Vec<u8>, Vec<f32>, Vec<u8>) {
    let mut fb = OwnedFramebuffer::new_single(640, 480);
    let mut audio = CaptureAudioSink::default();
    let mut gpu = GpuCommandBuffer::with_capacity(64 * 1024);

    for _ in 0..frames {
        fb.begin_frame();
        gpu.clear();
        let mut ctx = FrameContext::new(input, &mut fb, &mut audio).with_gpu_commands(&mut gpu);
        let stats = machine.run_frame(&mut ctx).expect("run_frame");
        assert!(stats.video_updated);
        assert!(stats.audio_frames_produced > 0);
    }

    let pixels = fb.presented_pixels(0).expect("presented").to_vec();
    (pixels, audio.samples, gpu.as_bytes().to_vec())
}

#[test]
fn rom_endianness_z64_v64_n64_normalization_and_region_detection() {
    let z64 = build_synthetic_smoke_z64();
    let v64 = convert_z64_endian(&z64, RomEndian::V64);
    let n64 = convert_z64_endian(&z64, RomEndian::N64);

    assert_eq!(&z64[0..4], &[0x80, 0x37, 0x12, 0x40]);
    assert_eq!(&v64[0..4], &[0x37, 0x80, 0x40, 0x12]);
    assert_eq!(&n64[0..4], &[0x40, 0x12, 0x37, 0x80]);

    let c_z64 = CartridgeRom::open(Box::new(MemoryBlockStorage::new_read_only(z64))).unwrap();
    let c_v64 = CartridgeRom::open(Box::new(MemoryBlockStorage::new_read_only(v64))).unwrap();
    let c_n64 = CartridgeRom::open(Box::new(MemoryBlockStorage::new_read_only(n64))).unwrap();

    assert_eq!(c_z64.endian, RomEndian::Z64);
    assert_eq!(c_v64.endian, RomEndian::V64);
    assert_eq!(c_n64.endian, RomEndian::N64);
    // All three formats normalize to the exact same big-endian fingerprint & header!
    assert_eq!(c_z64.fingerprint, c_v64.fingerprint);
    assert_eq!(c_z64.fingerprint, c_n64.fingerprint);
    assert_eq!(c_z64.header, c_v64.header);
    assert_eq!(c_z64.header, c_n64.header);
    assert!(!c_z64.header.is_pal());

    // PAL country code ('P') automatically switches descriptor to 50 Hz PAL timing.
    let pal_rom = build_z64_rom("PAL TEST", b'P', 0x8000_0400, None, &[mips::NOP]);
    let mut m = N64Machine::new();
    m.load_rom_bytes(pal_rom).unwrap();
    assert!(m.effective_is_pal());
    assert_eq!(m.descriptor().native_fps_num, 50);
    assert_eq!(m.descriptor().native_fps_den, 1);

    // Explicit NTSC override switches back to 60000/1001.
    m.set_region(N64Region::Ntsc);
    assert!(!m.effective_is_pal());
    assert_eq!(m.descriptor().native_fps_num, 60_000);
    assert_eq!(m.descriptor().native_fps_den, 1_001);
}

#[test]
fn hle_pif_boot_all_cic_variants_and_expansion_pak_sizing() {
    let base_rom = build_z64_rom(
        "CIC BOOT TEST",
        b'E',
        0x8020_0400,
        None,
        &[mips::addiu(8, 0, 0x1234)],
    );
    let mut cart =
        CartridgeRom::open(Box::new(MemoryBlockStorage::new_read_only(base_rom))).unwrap();

    for (cic, exp_seed, exp_pc) in [
        (CicVariant::Cic6101, 0x3Fu8, 0x8020_0400u32),
        (CicVariant::Cic6102, 0x3F, 0x8020_0400),
        (CicVariant::Cic6103, 0x78, 0x8010_0400),
        (CicVariant::Cic6105, 0x91, 0x8020_0400),
        (CicVariant::Cic6106, 0x85, 0x8000_0400),
    ] {
        cart.cic = cic;
        let mut cpu = wasmulator_cpu_mips_vr4300i::Vr4300State::new();
        let mut rdram = vec![0u8; N64_RDRAM_8MB];
        let mut dmem = [0u8; 4096];
        apply_hle_pif_boot(&mut cpu, &mut rdram, &mut dmem, &cart, false, ResetKind::Hard);

        assert_eq!(cpu.pc as u32, exp_pc, "CIC {cic:?} PC");
        assert_eq!(cpu.gpr[reg::S6], u64::from(exp_seed), "CIC {cic:?} seed");
        assert_eq!(cpu.cop0.status(), 0x3400_0000);
        // Header copied into SP DMEM
        assert_eq!(&dmem[0..4], &[0x80, 0x37, 0x12, 0x40]);
        // osMemSize == 8 MiB at 0x0318 (and also 0x03F0 for CIC-6105)
        assert_eq!(
            u32::from_be_bytes(rdram[0x0318..0x031C].try_into().unwrap()),
            N64_RDRAM_8MB as u32
        );
        if cic == CicVariant::Cic6105 {
            assert_eq!(
                u32::from_be_bytes(rdram[0x03F0..0x03F4].try_into().unwrap()),
                N64_RDRAM_8MB as u32
            );
        }
        // First instruction loaded at physical (exp_pc & 0x7F_FFFF)
        let phys = (exp_pc & 0x007F_FFFF) as usize;
        assert_eq!(
            u32::from_be_bytes(rdram[phys..phys + 4].try_into().unwrap()),
            mips::addiu(8, 0, 0x1234)
        );
    }

    // Standard 4 MiB mode sets osMemSize == 4 MiB and default_rewind_stride == 6.
    let mut m = N64Machine::with_config(N64Config {
        expansion_pak: false,
        ..N64Config::default()
    });
    assert_eq!(m.bus().mem.rdram.len(), N64_RDRAM_4MB);
    assert_eq!(m.descriptor().default_rewind_stride, 6);
    assert_eq!(m.bus().mem.read_rdram_u32_be(0x0318), N64_RDRAM_4MB as u32);
    // Accesses beyond 4 MiB return 0 cleanly.
    assert_eq!(m.bus_mut().read32(0x0040_0000), 0);
}

#[test]
fn vr4300_cpu_64bit_cop0_tlb_fpu_mi_vi_ai_rdp_and_wgp1_smoke() {
    use mips::*;

    // Build a clean-room MIPS III test program exercising:
    // 1. 64-bit arithmetic (`daddiu`, `dsll32`, `daddu`, `sd`) -> RDRAM 0x0000_3000
    // 2. IEEE-754 COP1 FPU (`mtc1`, `add.s`, `mfc1`: 1.5 + 2.25 = 3.75 = 0x4070_0000) -> 0x3008
    // 3. COP0 32-entry TLB mapping virtual 0x0001_0000 -> physical 0x0000_4000 (`tlbwi`),
    //    storing 0xCAFE_BABE through KUSEG 0x0001_0000 and verifying physical 0x0000_4000!
    // 4. MI_VERSION read (`0x0202_0102`) -> 0x300C
    let mut code = Vec::new();
    // 64-bit: $t0 = 0x0000_0001_0000_0000 + 0x2345
    code.push(addiu(8, 0, 1));
    code.push(dsll32(8, 8, 0));
    code.push(daddiu(8, 8, 0x2345));
    li32(&mut code, 9, 0x8000_3000);
    code.push(sd(8, 0, 9));

    // COP1 FPU: 1.5f (0x3FC0_0000) + 2.25f (0x4010_0000) = 3.75f (0x4070_0000)
    code.push(lui(10, 0x3FC0));
    code.push(mtc1(10, 2));
    code.push(lui(11, 0x4010));
    code.push(mtc1(11, 4));
    code.push(add_s(6, 2, 4));
    code.push(mfc1(12, 6));
    code.push(sw(12, 8, 9));

    // Read MI_VERSION (`0xA430_0004`) -> store at 0x8000_300C
    code.push(lui(13, 0xA430));
    code.push(lw(14, 4, 13));
    code.push(sw(14, 12, 9));

    // Program COP0 TLB entry 0: VPN2 = 0x0001_0000 (4 KiB pages), EntryLo0 = PFN 0x0000_4000 | D | V | G
    code.push(mtc0(0, u32::from(cop0::reg::INDEX)));
    code.push(mtc0(0, u32::from(cop0::reg::PAGE_MASK)));
    li32(&mut code, 15, 0x0001_0000);
    code.push(mtc0(15, u32::from(cop0::reg::ENTRY_HI)));
    // PFN = (0x4000 >> 12) = 4 => (4 << 6) | (3 << 3) | (1 << 2) | (1 << 1) | 1 = 0x011F
    li32(&mut code, 16, (4 << 6) | 0x1F);
    code.push(mtc0(16, u32::from(cop0::reg::ENTRY_LO0)));
    li32(&mut code, 17, (5 << 6) | 0x1F);
    code.push(mtc0(17, u32::from(cop0::reg::ENTRY_LO1)));
    code.push(tlbwi());
    code.push(NOP);
    // Write 0xCAFE_BABE to KUSEG 0x0001_0000 -> lands in physical RDRAM 0x0000_4000!
    li32(&mut code, 18, 0xCAFE_BABE);
    code.push(sw(18, 0, 15));

    // Idle spin loop
    let spin = code.len();
    code.push(beq(0, 0, -1));
    code.push(NOP);
    let _ = spin;

    let rom = build_z64_rom("VR4300 UNIT", b'E', 0x8000_0400, None, &code);
    let mut m = N64Machine::new();
    m.load_rom_bytes(rom).unwrap();
    let mut fb = OwnedFramebuffer::new_single(640, 480);
    let mut audio = CaptureAudioSink::default();
    let input = InputFrame::neutral();
    let mut ctx = FrameContext::new(&input, &mut fb, &mut audio);
    m.step_cycles(256, &mut ctx).unwrap();

    assert_eq!(m.bus().mem.read_rdram_u32_be(0x3000), 0x0000_0001);
    assert_eq!(m.bus().mem.read_rdram_u32_be(0x3004), 0x0000_2345);
    assert_eq!(m.bus().mem.read_rdram_u32_be(0x3008), 3.75f32.to_bits());
    assert_eq!(m.bus().mem.read_rdram_u32_be(0x300C), MI_VERSION_VALUE);
    assert_eq!(m.bus().mem.read_rdram_u32_be(0x4000), 0xCAFE_BABE);

    // Now test the built-in smoke ROM end-to-end (VI scanout + AI 48 kHz audio + LLE RDP + WGP1).
    let mut smoke = N64Machine::new();
    let (pixels, samples, wgp1) = run_frames_capture(&mut smoke, 3, &InputFrame::neutral());
    assert_eq!(pixels.len(), 320 * 240 * 4);
    // Smoke ROM fills background with navy blue (RGBA5551 0x084F -> R=8, G=8, B=57/59) and gold box.
    assert!(pixels.iter().any(|&b| b != 0 && b != 0xFF));
    // AI DMA produces non-silent 48 kHz stereo PCM audio!
    assert!(samples.len() >= 1500 * 2);
    assert!(samples.iter().any(|&s| s.abs() > 0.01));

    // Verify deterministic WGP1 `ShaderPipelineId::N64Rdp` (`4`) + Slot 4 `"RDP1"` payload!
    assert!(wgp1.len() > 12);
    let mut saw_bind_n64 = false;
    let mut saw_slot4_rdp1 = false;
    for cmd in wasmulator_core_api::GpuCommandIter::new(&wgp1) {
        if cmd.opcode == GpuCommandOpcode::BindPipeline {
            let pid = u16::from_le_bytes([cmd.payload[0], cmd.payload[1]]);
            assert_eq!(pid, N64_RDP_PIPELINE_RAW);
            assert_eq!(ShaderPipelineId::from_u16(pid), Some(ShaderPipelineId::N64Rdp));
            saw_bind_n64 = true;
        }
        if cmd.opcode == GpuCommandOpcode::SetUniforms {
            let slot = u32::from_le_bytes(cmd.payload[0..4].try_into().unwrap());
            if slot == N64_COMPUTE_LLE_UNIFORM_SLOT {
                let hdr = N64ComputeLleHeader::from_le_bytes(&cmd.payload[8..]).expect("RDP1 hdr");
                assert_eq!(hdr.magic, N64_COMPUTE_LLE_MAGIC);
                assert!(hdr.cmd_count >= 5);
                saw_slot4_rdp1 = true;
            }
        }
    }
    assert!(saw_bind_n64, "WGP1 must bind ShaderPipelineId::N64Rdp (4)");
    assert!(saw_slot4_rdp1, "WGP1 must emit SetUniforms(slot = 4) RDP1 Compute LLE payload");
}

#[test]
fn lle_rsp_and_hle_rsp_execution_and_interrupts() {
    // 1. LLE RSP: upload a tiny RSP program into IMEM that writes 0xDEAD_BEEF to DMEM[0],
    //    DMAs DMEM[0..8] -> RDRAM[0x0000_5000], and executes BREAK (raising MI_INTR_SP).
    let mut m = N64Machine::new();
    m.set_rsp_mode(RspMode::Lle);
    let rsp_prog: &[u32] = &[
        mips::lui(8, 0xDEAD),
        mips::ori(8, 8, 0xBEEF),
        mips::sw(8, 0, 0), // DMEM[0] = 0xDEAD_BEEF
        mips::break_op(),
        mips::NOP,
    ];
    for (i, &w) in rsp_prog.iter().enumerate() {
        m.bus_mut().rcp.rsp.write_imem_u32(i * 4, w);
    }
    m.bus_mut().rcp.rsp.set_pc(0);
    // Clear HALT + set INTR_ON_BREAK via SP_STATUS MMIO (`0x0404_0010`)
    m.bus_mut().write32(0x0404_0010, (1 << 0) | (1 << 8));
    {
        let bus = m.bus_mut();
        let _ = bus.rcp.step_rsp(&mut bus.mem, 32);
        bus.sync_rcp_interrupts();
    }

    assert!(m.bus().rcp.rsp.is_halted());
    assert_eq!(m.bus().rcp.rsp.read_dmem_u32(0), 0xDEAD_BEEF);
    assert_ne!(m.bus().mi_intr & crate::bus::mi_intr::SP, 0);

    // 2. HLE RSP fast path: submit a clean-room F3DEX2 GFX OSTask with a G_FILLRECT command
    //    and verify HLE executes cleanly, halts RSP, raises SP IRQ, and emits WGP1!
    m.set_rsp_mode(RspMode::Hle);
    m.bus_mut().rcp.begin_frame();
    // Place "F3DEX2" ABI signature in RDRAM at 0x0001_0000
    m.bus_mut()
        .mem
        .write_rdram_block(0x0001_0000, b"RSP Gfx ucode F3DEX2 fifo 2.08");
    // Place a minimal display list at RDRAM 0x0001_1000:
    // G_SETCIMG (0xFF10_013F, 0x0010_0000) + G_SETFILLCOLOR + G_FILLRECT + G_ENDDL (0xDF00_0000)
    let dl: &[u64] = &[
        0xFF10_013F_0010_0000,
        0xED00_0000_0050_03C0,
        0xEF30_0000_0000_0000,
        0xF700_0000_F801_F801,
        0xF604_0040_0000_0000,
        0xE900_0000_0000_0000,
        0xDF00_0000_0000_0000,
    ];
    for (i, &cmd) in dl.iter().enumerate() {
        m.bus_mut()
            .mem
            .write_rdram_block(0x0001_1000 + i * 8, &cmd.to_be_bytes());
    }
    let task = OsTask {
        task_type: 1, // GFX
        ucode_data: 0x0001_0000,
        ucode_data_size: 64,
        data_ptr: 0x0001_1000,
        data_size: (dl.len() * 8) as u32,
        ..OsTask::default()
    };
    task.write_to_dmem(&mut m.bus_mut().rcp.rsp.dmem);
    // Clear HALT + set INTR_ON_BREAK via SP_STATUS MMIO -> triggers HLE task dispatch immediately!
    m.bus_mut().write32(0x0404_0010, (1 << 0) | (1 << 8));
    assert!(m.bus().rcp.rsp.is_halted());
    assert_ne!(m.bus().mi_intr & crate::bus::mi_intr::SP, 0);
    // Verify red RGBA5551 (0xF801) pixel written to RDRAM framebuffer 0x0010_0000!
    assert_eq!(m.bus().mem.read_rdram_u16_be(0x0010_0000), 0xF801);
}

#[test]
fn stage1_ir_vs_wasm_jit_and_native_jit_bit_exact_parity() {
    let input = InputFrame::neutral();

    let mut stage1 = N64Machine::new();
    let (px_s1, aud_s1, wgp1_s1) = run_frames_capture(&mut stage1, 4, &input);
    assert_eq!(px_s1.len(), 320 * 240 * 4);
    assert!(!aud_s1.is_empty());
    assert!(wgp1_s1.len() > 12);

    #[cfg(feature = "wasm-jit")]
    {
        let mut stage2a = N64Machine::new();
        stage2a.set_use_wasm_jit(true);
        let (px_2a, aud_2a, wgp1_2a) = run_frames_capture(&mut stage2a, 4, &input);
        assert!(stage2a.wasm_jit().stats().jit_hits > 0, "Stage 2A wasm-jit must execute compiled blocks");
        assert_eq!(px_s1, px_2a, "Stage 1 IR vs Stage 2A wasm-jit framebuffer parity");
        assert_eq!(aud_s1, aud_2a, "Stage 1 IR vs Stage 2A wasm-jit audio parity");
        assert_eq!(wgp1_s1, wgp1_2a, "Stage 1 IR vs Stage 2A wasm-jit WGP1 parity");
        assert_eq!(stage1.bus().mem.rdram, stage2a.bus().mem.rdram);
        assert_eq!(stage1.cpu().state(), stage2a.cpu().state());
    }

    #[cfg(feature = "native-jit")]
    {
        let mut stage2b = N64Machine::new_with_native_jit();
        let (px_2b, aud_2b, wgp1_2b) = run_frames_capture(&mut stage2b, 4, &input);
        assert!(stage2b.native_jit().stats().jit_hits > 0, "Stage 2B native-jit must execute Cranelift blocks");
        assert_eq!(px_s1, px_2b, "Stage 1 IR vs Stage 2B Cranelift native-jit framebuffer parity");
        assert_eq!(aud_s1, aud_2b, "Stage 1 IR vs Stage 2B Cranelift native-jit audio parity");
        assert_eq!(wgp1_s1, wgp1_2b, "Stage 1 IR vs Stage 2B Cranelift native-jit WGP1 parity");
        assert_eq!(stage1.bus().mem.rdram, stage2b.bus().mem.rdram);
        assert_eq!(stage1.cpu().state(), stage2b.cpu().state());
    }
}

#[test]
fn savestate_split_run_and_dirty_page_rewind_determinism() {
    let input = InputFrame::neutral();

    // Baseline: 6 uninterrupted frames.
    let mut continuous = N64Machine::new();
    let (px_cont, aud_cont, wgp1_cont) = run_frames_capture(&mut continuous, 6, &input);

    // Split run: 3 frames -> SaveState -> fresh machine LoadState -> 3 frames.
    let mut first_half = N64Machine::new();
    let _ = run_frames_capture(&mut first_half, 3, &input);
    let wmlt = save_machine_state(&first_half, N64_SCHEMA_VERSION, true).unwrap();

    let mut restored = N64Machine::new();
    let hdr = load_machine_state(
        &mut restored,
        &wmlt,
        N64_SCHEMA_VERSION,
        SchemaPolicy::StrictExact,
        true,
    )
    .unwrap();
    assert_eq!(hdr.system_id, SystemId::N64);
    assert_eq!(restored.frame_number(), 3);

    let (px_split, aud_split, wgp1_split) = run_frames_capture(&mut restored, 3, &input);
    assert_eq!(px_cont, px_split, "SaveState split-run video determinism");
    assert_eq!(wgp1_cont, wgp1_split, "SaveState split-run WGP1 determinism");
    assert_eq!(continuous.bus().mem.rdram, restored.bus().mem.rdram);
    assert_eq!(continuous.cpu().state(), restored.cpu().state());
    // Tail 3 frames of audio must match bit-for-bit!
    assert_eq!(&aud_cont[aud_cont.len() - aud_split.len()..], &aud_split[..]);

    // Dirty-Page Adaptive Rewind round-trip determinism (stride 6 over 4 MiB RDRAM).
    let mut rw_machine = N64Machine::with_config(N64Config {
        expansion_pak: false,
        ..N64Config::default()
    });
    let mut rewind = RewindBuffer::new(RewindConfig {
        enabled: true,
        stride: 6,
        max_bytes: 64 * 1024 * 1024,
        schema_version: N64_SCHEMA_VERSION,
    });
    let mut fb = OwnedFramebuffer::new_single(640, 480);
    let mut audio = CaptureAudioSink::default();

    let mut frame3_rdram = Vec::new();
    for f in 1..=9u64 {
        fb.begin_frame();
        let mut ctx = FrameContext::new(&input, &mut fb, &mut audio);
        let stats = rw_machine.run_frame(&mut ctx).unwrap();
        rewind
            .record_machine_frame(&mut rw_machine, stats.frame_number, input)
            .unwrap();
        if f == 3 {
            frame3_rdram = rw_machine.bus().mem.rdram.clone();
        }
    }
    assert_eq!(rw_machine.frame_number(), 9);
    assert!(rewind.stats().memory_usage_bytes > 0);
    // Rewind 6 frames back from frame 9 -> frame 3!
    let landed = rewind.rewind_frames(6, &mut rw_machine, &mut fb).unwrap();
    assert_eq!(landed, 3);
    assert_eq!(rw_machine.frame_number(), 3);
    assert_eq!(rw_machine.bus().mem.rdram, frame3_rdram);

    // WMOV v2 movie header compatibility for SystemId::N64.
    let mut movie = WmovMovie::new(SystemId::N64, rw_machine.media_fingerprint());
    movie.push_run(4, input);
    let decoded = WmovMovie::from_bytes(&movie.to_bytes().unwrap()).unwrap();
    assert_eq!(decoded.header.system_id, SystemId::N64);
}

#[test]
fn joybus_4p_inputs_octagonal_stick_rumble_pak_and_all_save_types() {
    // 1. Octagonal stick clamping & Y-axis inversion (Up = negative InputFrame -> positive N64).
    assert_eq!(clamp_n64_octagonal_stick(32767, 0), (85, 0));
    assert_eq!(clamp_n64_octagonal_stick(0, -32768), (0, 85));
    assert_eq!(clamp_n64_octagonal_stick(0, 32767), (0, -85));
    let (dx, dy) = clamp_n64_octagonal_stick(32767, -32768);
    assert!((58..=62).contains(&dx) && (58..=62).contains(&dy));

    let mut m = N64Machine::new();
    m.set_controller_pak(0, N64PakKind::Rumble);
    m.set_controller_pak(1, N64PakKind::Mempak);
    m.set_controller_pak(2, N64PakKind::Rumble);
    m.set_controller_pak(3, N64PakKind::None);

    let mut inp = InputFrame::neutral();
    inp.set_button(0, button_bits::A | button_bits::Z | button_bits::C_UP, true);
    inp.set_axis(0, 0, 32767);
    inp.set_axis(0, 1, -32768);
    inp.set_button(1, button_bits::B | button_bits::START, true);
    m.bus_mut().pif.update_input(&inp);

    // 2. Poll P1 & P2 via SI DMA (`SI_PIF_ADDR_WR64B` -> `SI_PIF_ADDR_RD64B`).
    let mut pif_tx = [0u8; 64];
    // Channel 0: tx=1, rx=4, cmd=0x01
    pif_tx[0] = 0x01;
    pif_tx[1] = 0x04;
    pif_tx[2] = 0x01;
    // Channel 1: tx=1, rx=4, cmd=0x01
    pif_tx[7] = 0x01;
    pif_tx[8] = 0x04;
    pif_tx[9] = 0x01;
    pif_tx[14] = 0xFE;
    pif_tx[63] = 0x01; // execute Joybus

    m.bus_mut().mem.write_rdram_block(0x0002_0000, &pif_tx);
    m.bus_mut().write32(0x0480_0000, 0x0002_0000); // SI_DRAM_ADDR
    m.bus_mut().write32(0x0480_0010, 0x1FC0_07C0); // SI_PIF_ADDR_WR64B
    m.bus_mut().write32(0x0480_0004, 0x1FC0_07C0); // SI_PIF_ADDR_RD64B

    let p1_btn = m.bus().mem.read_rdram_u16_be(0x0002_0003);
    assert_eq!(p1_btn, n64_btn::A | n64_btn::Z | n64_btn::C_UP);
    assert_eq!(m.bus().mem.read_rdram_u8(0x0002_0005) as i8, dx);
    assert_eq!(m.bus().mem.read_rdram_u8(0x0002_0006) as i8, dy);
    let p2_btn = m.bus().mem.read_rdram_u16_be(0x0002_000A);
    assert_eq!(p2_btn, n64_btn::B | n64_btn::START);

    // 3. Rumble Pak probe (0x8000 -> 0x80) and motor ON (0xC000 write 0x01) on Port 0!
    let mut rumble_probe = [0u8; 64];
    rumble_probe[0] = 0x03; // tx=3
    rumble_probe[1] = 0x21; // rx=33
    rumble_probe[2] = 0x02; // read accessory
    rumble_probe[3] = 0x80;
    rumble_probe[4] = 0x01;
    rumble_probe[38] = 0xFE;
    rumble_probe[63] = 0x01;
    m.bus_mut().pif.pif_ram.copy_from_slice(&rumble_probe);
    m.bus_mut().pif.process_pif_control();
    assert_eq!(m.bus().pif.pif_ram[5], 0x80);

    let mut rumble_on = [0u8; 64];
    rumble_on[0] = 0x23; // tx=35
    rumble_on[1] = 0x01; // rx=1
    rumble_on[2] = 0x03; // write accessory
    rumble_on[3] = 0xC0;
    rumble_on[4] = 0x1B;
    rumble_on[5..37].fill(0x01);
    rumble_on[38] = 0xFE;
    rumble_on[63] = 0x01;
    m.bus_mut().pif.pif_ram.copy_from_slice(&rumble_on);
    m.bus_mut().pif.process_pif_control();
    assert_eq!(m.bus().pif.pif_ram[37], joybus_data_crc(&[0x01; 32]));
    assert!(m.bus().pif.rumble_state()[0][0] > 0);
    assert_eq!(m.bus().pif.rumble_state()[1], [0, 0]);

    // 4. Controller Pak (Mempak) write + readback + export persistence on Port 1!
    let mut mp_wr = [0u8; 64];
    mp_wr[0] = 0x00; // skip ch0
    mp_wr[1] = 0x23; // ch1 tx=35
    mp_wr[2] = 0x01; // rx=1
    mp_wr[3] = 0x03; // write accessory
    mp_wr[4] = 0x00;
    mp_wr[5] = 0x20; // offset 0x0020
    for i in 0..32u8 {
        mp_wr[6 + i as usize] = 0xA0 + i;
    }
    mp_wr[39] = 0xFE;
    mp_wr[63] = 0x01;
    m.bus_mut().pif.pif_ram.copy_from_slice(&mp_wr);
    m.bus_mut().pif.process_pif_control();
    assert!(m.bus().pif.mempak_dirty[1]);
    let exported_mp = m.export_media_bytes(media_slots::MEMPAK2);
    assert_eq!(exported_mp.len(), N64_MEMPAK_SIZE_BYTES);
    assert_eq!(exported_mp[0x20], 0xA0);
    assert_eq!(exported_mp[0x3F], 0xBF);

    // Reload Controller Pak into a fresh machine and verify readback.
    let mut m_mp = N64Machine::new();
    m_mp.mount_media(
        media_slots::MEMPAK2,
        Box::new(MemoryBlockStorage::new_writable(exported_mp)),
    )
    .unwrap();
    assert_eq!(m_mp.bus().pif.mempaks[1][0x20], 0xA0);

    // 5. EEPROM (4 Kbit & 16 Kbit) over Joybus channel 4 (`0x00`, `0x05`, `0x04`) + persistence!
    m.bus_mut().pif.configure_eeprom(N64SaveType::Eeprom4k);
    let mut eep_wr = [0u8; 64];
    eep_wr[0..4].fill(0x00); // skip ch0..3 -> ch4 (EEPROM)
    eep_wr[4] = 10; // tx=10 (cmd + block + 8 bytes)
    eep_wr[5] = 1; // rx=1
    eep_wr[6] = 0x05; // EEPROM write
    eep_wr[7] = 0x03; // block 3 (bytes 24..32)
    eep_wr[8..16].copy_from_slice(b"WMLT_EEP");
    eep_wr[17] = 0xFE;
    eep_wr[63] = 0x01;
    m.bus_mut().pif.pif_ram.copy_from_slice(&eep_wr);
    m.bus_mut().pif.process_pif_control();
    assert!(m.bus().pif.eeprom_dirty);
    let eep_blob = m.export_media_bytes(media_slots::SAVE);
    assert_eq!(eep_blob.len(), N64_EEPROM_4K_BYTES);
    assert_eq!(&eep_blob[24..32], b"WMLT_EEP");

    // 6. 32 KiB SRAM via PI DMA (`PI_RD_LEN` / `PI_WR_LEN`) + persistence!
    let mut m_sram = N64Machine::new();
    m_sram.bus_mut().cart_save.set_save_type(N64SaveType::Sram32k);
    m_sram
        .bus_mut()
        .mem
        .write_rdram_block(0x0003_0000, b"N64_SRAM_PERSIST");
    // PI_RD_LEN: RDRAM 0x30000 -> Cart SRAM 0x0800_0100 (16 bytes)
    m_sram.bus_mut().write32(0x0460_0000, 0x0003_0000);
    m_sram.bus_mut().write32(0x0460_0004, 0x0800_0100);
    m_sram.bus_mut().write32(0x0460_0008, 15);
    assert!(m_sram.bus().cart_save.sram_dirty);
    let sram_blob = m_sram.export_media_bytes(media_slots::SAVE);
    assert_eq!(sram_blob.len(), N64_SRAM_SIZE_BYTES);
    assert_eq!(&sram_blob[0x100..0x110], b"N64_SRAM_PERSIST");
    // PI_WR_LEN: Cart SRAM 0x0800_0100 -> RDRAM 0x30100 (16 bytes)
    m_sram.bus_mut().write32(0x0460_0000, 0x0003_0100);
    m_sram.bus_mut().write32(0x0460_0004, 0x0800_0100);
    m_sram.bus_mut().write32(0x0460_000C, 15);
    assert_eq!(
        &m_sram.bus().mem.rdram[0x30100..0x30110],
        b"N64_SRAM_PERSIST"
    );

    // 7. 128 KiB FlashRAM MX29L1100 state machine (Status, Erase, Page Program, Read Array)!
    let mut m_fla = N64Machine::new();
    m_fla
        .bus_mut()
        .cart_save
        .set_save_type(N64SaveType::FlashRam128k);
    // Set Status mode -> read silicon status ID
    m_fla.bus_mut().write32(0x0801_0000, 0xE100_0000);
    assert_eq!(
        m_fla.bus_mut().read32(0x0800_0000),
        (FlashRam::DEFAULT_STATUS >> 32) as u32
    );
    // Sector erase (sector 0)
    m_fla.bus_mut().write32(0x0801_0000, 0x4B00_0000);
    m_fla.bus_mut().write32(0x0801_0000, 0x7800_0000);
    m_fla.bus_mut().write32(0x0801_0000, 0xD200_0000);
    // Write 128-byte page 2 (byte offset 256..384): 0xB4 -> PI_RD_LEN -> 0xA5000002 -> 0xD2
    let mut page_data = [0u8; 128];
    page_data[0..12].copy_from_slice(b"FLASHRAM_128");
    m_fla.bus_mut().mem.write_rdram_block(0x0004_0000, &page_data);
    m_fla.bus_mut().write32(0x0801_0000, 0xB400_0000);
    m_fla.bus_mut().write32(0x0460_0000, 0x0004_0000);
    m_fla.bus_mut().write32(0x0460_0004, 0x0800_0000);
    m_fla.bus_mut().write32(0x0460_0008, 127);
    m_fla.bus_mut().write32(0x0801_0000, 0xA500_0002);
    m_fla.bus_mut().write32(0x0801_0000, 0xD200_0000);
    assert!(m_fla.bus().cart_save.flash.dirty);

    // Read Array mode (`0xF000_0000`): halfword offset 128 == byte offset 256!
    m_fla.bus_mut().write32(0x0801_0000, 0xF000_0000);
    m_fla.bus_mut().write32(0x0460_0000, 0x0004_0200);
    m_fla.bus_mut().write32(0x0460_0004, 0x0800_0080); // 0x80 * 2 = 256
    m_fla.bus_mut().write32(0x0460_000C, 127);
    assert_eq!(&m_fla.bus().mem.rdram[0x40200..0x4020C], b"FLASHRAM_128");
    let fla_blob = m_fla.export_media_bytes(media_slots::SAVE);
    assert_eq!(fla_blob.len(), N64_FLASHRAM_SIZE_BYTES);
    assert_eq!(&fla_blob[256..268], b"FLASHRAM_128");

    // 16 Kbit EEPROM export size check
    let mut m_e16 = N64Machine::new();
    m_e16.bus_mut().pif.configure_eeprom(N64SaveType::Eeprom16k);
    assert_eq!(m_e16.export_media_bytes(media_slots::SAVE).len(), N64_EEPROM_16K_BYTES);
}

#[test]
fn gameshark_cheats_debug_inspector_and_wasmulator_n64_bridge() {
    // 1. N64 GameShark Big-Endian cheats through CheatEngine + N64Machine::sync_cheats.
    let mut m = N64Machine::new();
    let mut engine = CheatEngine::new();
    engine
        .parse_and_add(SystemId::N64, "HP8", "80005000 0063")
        .unwrap();
    engine
        .parse_and_add(SystemId::N64, "Score16BE", "81005002 1234")
        .unwrap();
    engine
        .parse_and_add(SystemId::N64, "CondWrite", "D1005002 1234\nA1005004 CAFE")
        .unwrap();
    engine
        .parse_and_add(SystemId::N64, "Repeat3", "50000302 0001\n81005010 0010")
        .unwrap();

    m.sync_cheats(engine.table());
    assert_eq!(m.bus().mem.read_rdram_u8(0x5000), 0x63);
    assert_eq!(m.bus().mem.read_rdram_u16_be(0x5002), 0x1234);
    assert_eq!(m.bus().mem.read_rdram_u16_be(0x5004), 0xCAFE);
    assert_eq!(m.bus().mem.read_rdram_u16_be(0x5010), 0x0010);
    assert_eq!(m.bus().mem.read_rdram_u16_be(0x5012), 0x0011);
    assert_eq!(m.bus().mem.read_rdram_u16_be(0x5014), 0x0012);

    // 2. DebugInspector (VR4300i cpu 0 + RSP cpu 1 + memory regions + disasm + breakpoints).
    assert_eq!(m.cpu_count(), 2);
    let regs0 = m.read_registers(0);
    assert!(regs0.iter().any(|r| r.name == "PC"));
    assert!(regs0.iter().any(|r| r.name == "COP0_STATUS"));
    assert!(regs0.iter().any(|r| r.name == "FCR0" && r.value == 0x0000_0B00));
    let regs1 = m.read_registers(1);
    assert!(regs1.iter().any(|r| r.name == "SP_PC"));
    assert!(regs1.iter().any(|r| r.name == "DP_STATUS"));

    assert_eq!(m.memory_regions().len(), 6);
    assert_eq!(m.memory_regions()[0].name, "RDRAM");
    let dis0 = m.disassemble(0, 0x8000_0400, 4);
    assert_eq!(dis0.len(), 4);
    assert!(!dis0[0].text.is_empty());
    let dis1 = m.disassemble(1, 0, 2);
    assert_eq!(dis1.len(), 2);
    let vinfo = m.inspect_video_state();
    assert_eq!(vinfo.layers.len(), 2);

    let bp_id = m.set_breakpoint(0, 0x8000_0404, BreakpointKind::Execute);
    assert_eq!(m.list_breakpoints().len(), 1);
    let mut fb = OwnedFramebuffer::new_single(640, 480);
    let mut audio = CaptureAudioSink::default();
    let input = InputFrame::neutral();
    let mut ctx = FrameContext::new(&input, &mut fb, &mut audio);
    let st = m.step_cycles(64, &mut ctx).unwrap();
    assert_eq!(st.hit_breakpoint, Some(bp_id));
    m.clear_breakpoint(bp_id);
    assert!(m.list_breakpoints().is_empty());

    // 3. WasmulatorN64 `#[wasm_bindgen]` bridge surface aligned 100% with `apps/web`.
    let mut wasm = WasmulatorN64::new();
    assert!(wasm.descriptor_json().contains("\"Nintendo 64\""));
    wasm.set_region("pal");
    assert!(wasm.bridge().machine().effective_is_pal());
    wasm.set_region("ntsc");
    assert!(!wasm.bridge().machine().effective_is_pal());
    wasm.set_n64_rsp_mode("hle");
    assert_eq!(wasm.bridge().machine().config().rsp_mode, RspMode::Hle);
    wasm.set_n64_rdp_mode("hle");
    assert_eq!(wasm.bridge().machine().video_options().rdp_mode, N64RdpMode::Hle);
    wasm.set_n64_video_options(3, true, false, true);
    assert_eq!(
        wasm.bridge().machine().video_options(),
        N64VideoOptions {
            internal_scale: 3,
            rdp_mode: N64RdpMode::Hle,
            vi_aa_divot: true,
            vi_gamma: false,
            widescreen_16x9: true,
        }
    );
    wasm.set_n64_controller_pak(0, "rumble");
    assert_eq!(
        wasm.bridge().machine().config().controller_paks[0],
        N64PakKind::Rumble
    );
    wasm.set_n64_expansion_pak(false);
    assert_eq!(wasm.bridge().machine().bus().mem.rdram.len(), N64_RDRAM_4MB);
    wasm.set_n64_config("lle", "webgpu-lle", true, 2, true, true, false);
    assert_eq!(wasm.bridge().machine().bus().mem.rdram.len(), N64_RDRAM_8MB);
    assert_eq!(wasm.bridge().machine().video_options().internal_scale, 2);

    wasm.add_cheat("N64HP", "81006000 03E7").unwrap();
    let audio_frames = wasm.run_frame(0.5, true).unwrap();
    assert!(audio_frames > 0);
    assert_eq!(
        wasm.bridge().machine().bus().mem.read_rdram_u16_be(0x6000),
        0x03E7
    );
    assert!(wasm.gpu_cmd_buffer_len() > 12);
    assert_eq!(wasm.export_media(media_slots::MEMPAK1).len(), N64_MEMPAK_SIZE_BYTES);
}

#[test]
fn mi_vi_interrupt_delivery_into_vr4300_exception_handler_and_eret() {
    use mips::*;

    // Program installed at 0x8000_0400:
    // 1. Copies a clean-room MIPS III general exception handler to 0x8000_0180:
    //    - Reads VI_V_CURRENT ack (writes 0 to 0xA440_0010 to clear MI_INTR_VI)
    //    - Increments counter at 0x8000_3200
    //    - Executes `eret`
    // 2. Configures VI_V_INTR = 0x0100 and MI_INTR_MASK = SET_VI (1 << 7)
    // 3. Enables COP0 Status = 0x3400_0401 (CU0 | CU1 | FR | IM2 | IE)
    // 4. Loops cleanly while interrupts fire each frame!
    let handler: &[u32] = &[
        lui(26, 0xA440),          // $k0 = VI base
        sw(0, 0x10, 26),          // VI_V_CURRENT = 0 (clears MI_INTR_VI)
        lui(26, 0x8000),          // $k0 = 0x8000_0000
        lw(27, 0x3200, 26),       // $k1 = [0x8000_3200]
        addiu(27, 27, 1),         // $k1 += 1
        sw(27, 0x3200, 26),       // [0x8000_3200] = $k1
        eret(),                   // return to EPC
        NOP,
    ];

    let mut code = Vec::new();
    li32(&mut code, 8, 0x8000_0180);
    for (i, &word) in handler.iter().enumerate() {
        li32(&mut code, 9, word);
        code.push(sw(9, (i * 4) as i16, 8));
    }
    // VI_V_INTR = 0x0100 (scanline 128)
    code.push(lui(10, 0xA440));
    code.push(addiu(9, 0, 0x0100));
    code.push(sw(9, 0x0C, 10));
    // MI_INTR_MASK = SET_VI (bit 7 = 0x80)
    code.push(lui(11, 0xA430));
    code.push(addiu(9, 0, 0x0080));
    code.push(sw(9, 0x0C, 11));
    // Enable VR4300i Status.IE | Status.IM2 (0x3400_0401)
    li32(&mut code, 9, 0x3400_0401);
    code.push(mtc0(9, u32::from(cop0::reg::STATUS)));
    code.push(NOP);
    // Spin loop
    code.push(beq(0, 0, -1));
    code.push(NOP);

    let rom = build_z64_rom("VI IRQ TEST", b'E', 0x8000_0400, None, &code);
    let mut m = N64Machine::new();
    m.load_rom_bytes(rom).unwrap();
    let _ = run_frames_capture(&mut m, 3, &InputFrame::neutral());
    assert_eq!(
        m.bus().mem.read_rdram_u32_be(0x3200),
        3,
        "VR4300i exception handler at 0x8000_0180 must service exactly 1 VI IRQ per frame"
    );
}

#[test]
fn vi_640x480_interlaced_rgba8888_aa_gamma_and_pi_rom_dma_cow_cheat() {
    let mut z64 = build_z64_rom(
        "PI DMA + VI TEST",
        b'E',
        0x8000_0400,
        Some(N64SaveType::Eeprom16k),
        &[mips::beq(0, 0, -1), mips::NOP],
    );
    // Place signature payload at ROM offset 0x1800
    z64[0x1800..0x1808].copy_from_slice(b"N64_PI_!");
    let v64 = convert_z64_endian(&z64, RomEndian::V64);

    let mut m = N64Machine::new();
    m.load_rom_bytes(v64).unwrap();

    // Apply a CoW ROM compare-and-replace cheat on byte 0x1807 ('!' -> '?')!
    let mut cheats = CheatEngine::new();
    cheats
        .parse_and_add(SystemId::N64, "RomPatch", "ROM:1807:3F=21")
        .unwrap();
    m.sync_cheats(cheats.table());

    // PI DMA Cart ROM 0x1000_1800 -> RDRAM 0x0005_0000 (8 bytes)
    m.bus_mut().write32(0x0460_0000, 0x0005_0000);
    m.bus_mut().write32(0x0460_0004, 0x1000_1800);
    m.bus_mut().write32(0x0460_000C, 7);
    assert_eq!(&m.bus().mem.rdram[0x50000..0x50008], b"N64_PI_?");
    assert_ne!(m.bus().mi_intr & crate::bus::mi_intr::PI, 0);

    // Configure VI for 640x480 interlaced RGBA8888 with AA/divot + gamma enabled!
    let fb_orig = 0x0010_0000usize;
    // Write a bright pixel spike at x=1, y=0 (R=200, G=100, B=50) flanked by dark pixels
    m.bus_mut()
        .mem
        .write_rdram_block(fb_orig, &[0, 0, 0, 255, 200, 100, 50, 255, 0, 0, 0, 255]);
    m.bus_mut().write32(0x0440_0000, 0x0000_004B); // RGBA8888 (3) | GAMMA (8) | SERRATE (0x40)
    m.bus_mut().write32(0x0440_0004, fb_orig as u32);
    m.bus_mut().write32(0x0440_0008, 640);
    m.bus_mut().write32(0x0440_0024, (108 << 16) | 748);
    m.bus_mut().write32(0x0440_0028, (37 << 16) | 517);
    m.bus_mut().write32(0x0440_0030, 0x0400); // 1.0 -> 640 width
    m.bus_mut().write32(0x0440_0034, 0x0400); // interlaced -> 480 height

    let mut fb = OwnedFramebuffer::new_single(640, 480);
    fb.begin_frame();
    m.bus()
        .vi
        .present_frame(&m.bus().mem.rdram, &mut fb, &m.video_options());
    let meta = fb.meta(0).unwrap();
    assert_eq!(meta.width, 640);
    assert_eq!(meta.height, 480);
    assert_eq!(meta.field, wasmulator_core_api::InterlaceField::Even);
    let px = fb.presented_pixels(0).unwrap();
    // Pixel (1, 0) was divot-smoothed (200 -> 100) then gamma-lifted (sqrt(100/255)*255 ≈ 159)
    assert!(px[4] > 140 && px[4] < 180, "expected divot+gamma R, got {}", px[4]);
}

#[test]
fn big_endian_raw_ram_cheats_parity_across_machine_and_wasm_bridge() {
    // Regression test for single-pass Big-Endian Raw RAM cheat handling on both `N64Machine`
    // and `WasmulatorN64` (`WasmMachineBridge`):
    // 1. Palindromic compare `006010:2:1234=5555` against `[0x55, 0x55]` -> BE `[0x12, 0x34]`.
    // 2. Non-matching BE compare `006014:2:1234=ABCD` against `[0xCD, 0xAB]` -> untouched `[0xCD, 0xAB]`.
    // 3. Ordering: Raw `006020:2:1234` followed by GameShark `D1006020 1234\n81006022 CAFE` ->
    //    BE `[0x12, 0x34, 0xCA, 0xFE]`.
    // 4. 32-bit Raw compare `006030:4:DEADBEEF=01020304` -> BE `[0xDE, 0xAD, 0xBE, 0xEF]`.
    let spin_rom = build_z64_rom(
        "BE CHEAT REGR",
        b'E',
        0x8000_0400,
        None,
        &[mips::beq(0, 0, -1), mips::NOP],
    );

    // A) Direct `N64Machine::sync_cheats` + `run_frame`
    let mut m = N64Machine::new();
    m.load_rom_bytes(spin_rom.clone()).unwrap();
    m.bus_mut().mem.write_rdram_block(0x6010, &[0x55, 0x55]);
    m.bus_mut().mem.write_rdram_block(0x6014, &[0xCD, 0xAB]);
    m.bus_mut()
        .mem
        .write_rdram_block(0x6030, &[0x01, 0x02, 0x03, 0x04]);

    let mut engine = CheatEngine::new();
    engine
        .parse_and_add(SystemId::N64, "Palindromic", "006010:2:1234=5555")
        .unwrap();
    engine
        .parse_and_add(SystemId::N64, "NonMatch", "006014:2:1234=ABCD")
        .unwrap();
    engine
        .parse_and_add(SystemId::N64, "Raw16", "006020:2:1234")
        .unwrap();
    engine
        .parse_and_add(SystemId::N64, "CondAfterRaw", "D1006020 1234\n81006022 CAFE")
        .unwrap();
    engine
        .parse_and_add(SystemId::N64, "Raw32", "006030:4:DEADBEEF=01020304")
        .unwrap();

    m.sync_cheats(engine.table());
    assert_eq!(&m.bus().mem.rdram[0x6010..0x6012], &[0x12, 0x34]);
    assert_eq!(&m.bus().mem.rdram[0x6014..0x6016], &[0xCD, 0xAB]);
    assert_eq!(&m.bus().mem.rdram[0x6020..0x6024], &[0x12, 0x34, 0xCA, 0xFE]);
    assert_eq!(
        &m.bus().mem.rdram[0x6030..0x6034],
        &[0xDE, 0xAD, 0xBE, 0xEF]
    );

    // Also test a manually constructed static `CheatTable` (region_id = 0, U16) against `N64Machine`!
    let mut m_static = N64Machine::new();
    m_static.load_rom_bytes(spin_rom.clone()).unwrap();
    m_static.bus_mut().mem.write_rdram_block(0x6010, &[0x55, 0x55]);
    m_static.bus_mut().mem.write_rdram_block(0x6014, &[0xCD, 0xAB]);
    let mut raw_tbl = wasmulator_core_api::CheatTable::new();
    raw_tbl.add(wasmulator_core_api::CheatEntry {
        id: 0,
        name: String::from("StaticPalindromic"),
        raw_code: String::from("006010:2:1234=5555"),
        enabled: true,
        kind: wasmulator_core_api::CheatKind::RamWrite {
            region_id: 0,
            addr: 0x6010,
            value: 0x1234,
            width: wasmulator_core_api::CheatWidth::U16,
            compare: Some(0x5555),
        },
    });
    raw_tbl.add(wasmulator_core_api::CheatEntry {
        id: 0,
        name: String::from("StaticNonMatch"),
        raw_code: String::from("006014:2:1234=ABCD"),
        enabled: true,
        kind: wasmulator_core_api::CheatKind::RamWrite {
            region_id: 0,
            addr: 0x6014,
            value: 0x1234,
            width: wasmulator_core_api::CheatWidth::U16,
            compare: Some(0xABCD),
        },
    });
    m_static.sync_cheats(&raw_tbl);
    assert_eq!(&m_static.bus().mem.rdram[0x6010..0x6012], &[0x12, 0x34]);
    assert_eq!(&m_static.bus().mem.rdram[0x6014..0x6016], &[0xCD, 0xAB]);

    // B) End-to-end `WasmulatorN64` (`WasmMachineBridge::add_cheat` + `run_frame`)
    let mut wasm = WasmulatorN64::new();
    wasm.mount_media(media_slots::CARTRIDGE, &spin_rom, false)
        .unwrap();
    wasm.debug_write_memory(0, 0x6010, &[0x55, 0x55]);
    wasm.debug_write_memory(0, 0x6014, &[0xCD, 0xAB]);
    wasm.debug_write_memory(0, 0x6030, &[0x01, 0x02, 0x03, 0x04]);

    wasm.add_cheat("Palindromic", "006010:2:1234=5555").unwrap();
    wasm.add_cheat("NonMatch", "006014:2:1234=ABCD").unwrap();
    wasm.add_cheat("Raw16", "006020:2:1234").unwrap();
    wasm.add_cheat("CondAfterRaw", "D1006020 1234\n81006022 CAFE")
        .unwrap();
    wasm.add_cheat("Raw32", "006030:4:DEADBEEF=01020304").unwrap();

    wasm.run_frame(0.5, true).unwrap();
    assert_eq!(wasm.debug_read_memory(0, 0x6010, 2), vec![0x12, 0x34]);
    assert_eq!(wasm.debug_read_memory(0, 0x6014, 2), vec![0xCD, 0xAB]);
    assert_eq!(
        wasm.debug_read_memory(0, 0x6020, 4),
        vec![0x12, 0x34, 0xCA, 0xFE]
    );
    assert_eq!(
        wasm.debug_read_memory(0, 0x6030, 4),
        vec![0xDE, 0xAD, 0xBE, 0xEF]
    );
}

#[test]
fn custom_ipl3_4k_boot_at_sp_dmem_and_sp_imem_self_modifying_jump() {
    use mips::*;

    // Build a clean-room 4 KiB (0x1000) custom-IPL3 intro ROM (like `small64`):
    // - Header word 2 (`boot_pc`) = `0x2418_0000` (`addiu $t8, $zero, 0`, NOT KSEG0/1!)
    // - Executable Cart ROM helper at `0xB000_0008..0xB000_0014` (`addiu $t8, $zero, 0; jr $ra; addiu $t8, $t8, 0x42`)
    // - Custom IPL3 at `0x0040..0x1000` (executed from SP DMEM `0xFFFF_FFFF_A400_0040`):
    //   1. Calls `0xB000_0008` in Cart ROM (`jalr`) -> sets `$t8 = 0x42`.
    //   2. Writes a tiny MIPS III subroutine byte-by-byte via `sb` into SP IMEM `0xA400_1000`:
    //      `addiu $v0, $zero, 0x1111; jr $ra; nop`
    //   3. Calls `0xA400_1000` (`jalr`), stores `$v0` (`0x1111`) at RDRAM `0xA000_4000`.
    //   4. Self-modifies SP IMEM `0xA400_1000` via `sb` with a DIFFERENT constant:
    //      `addiu $v0, $zero, 0x2222; jr $ra; nop`
    //   5. Re-calls `0xA400_1000` (`jalr`) — verifying Stage 1 / Stage 2A / Stage 2B do NOT run
    //      stale cached SP IMEM code! — and stores `$v0` (`0x2222`) at `0xA000_4004`, `$t8` (`0x42`)
    //      at `0xA000_4008`, and `$s4` (tv_type) at `0xA000_400C`.
    let mut rom = vec![0u8; 0x1000];
    rom[0..4].copy_from_slice(&[0x80, 0x37, 0x12, 0x40]);
    rom[4..8].copy_from_slice(&0x0000_000Fu32.to_be_bytes());
    // Executable Cart ROM helper placed at header offset 0x08 (`boot_pc` field = `addiu $t8, $0, 0`)!
    rom[0x08..0x0C].copy_from_slice(&addiu(24, 0, 0).to_be_bytes());
    rom[0x0C..0x10].copy_from_slice(&jr(31).to_be_bytes());
    rom[0x10..0x14].copy_from_slice(&addiu(24, 24, 0x42).to_be_bytes());
    rom[0x3E] = b'E'; // NTSC

    let emit_sb_word = |out: &mut Vec<u32>, base_reg: u32, off: i16, word: u32| {
        let bytes = word.to_be_bytes();
        for (i, &b) in bytes.iter().enumerate() {
            out.push(addiu(8, 0, i16::from(b)));
            out.push(sb(8, off + i as i16, base_reg));
        }
    };

    let mut ipl3: Vec<u32> = Vec::new();
    // 1. Call Cart ROM helper at `0xB000_0008` via `jalr $ra, $t1` (`0x0120_F809`)
    li32(&mut ipl3, 9, 0xB000_0008);
    ipl3.push((9 << 21) | (31 << 11) | 0x09); // jalr $ra, $t1
    ipl3.push(NOP);

    // $s0 = SP IMEM `0xA400_1000` derived from canonical `$t3` (`0xA400_0040 + 0x0FC0`)!
    ipl3.push(addiu(16, 11, 0x0FC0));
    // $s1 = RDRAM results buffer `0xA000_4000`
    li32(&mut ipl3, 17, 0xA000_4000);

    // 2. Write first SP IMEM routine via `sb` (`addiu $v0, $0, 0x1111; jr $ra; nop`)
    emit_sb_word(&mut ipl3, 16, 0, addiu(2, 0, 0x1111));
    emit_sb_word(&mut ipl3, 16, 4, jr(31));
    emit_sb_word(&mut ipl3, 16, 8, NOP);

    // 3. Call SP IMEM `0xA400_1000` (`jalr $ra, $s0`) -> store `$v0` at 0x4000
    ipl3.push((16 << 21) | (31 << 11) | 0x09);
    ipl3.push(NOP);
    ipl3.push(sw(2, 0, 17));

    // 4. Overwrite SP IMEM `0xA400_1000` via `sb` (`addiu $v0, $0, 0x2222; jr $ra; nop`)
    emit_sb_word(&mut ipl3, 16, 0, addiu(2, 0, 0x2222));
    emit_sb_word(&mut ipl3, 16, 4, jr(31));
    emit_sb_word(&mut ipl3, 16, 8, NOP);

    // 5. Re-call SP IMEM `0xA400_1000` -> store `$v0` (0x2222), `$t8` (0x42), `$s4` (tv_type)
    ipl3.push((16 << 21) | (31 << 11) | 0x09);
    ipl3.push(NOP);
    ipl3.push(sw(2, 4, 17));
    ipl3.push(sw(24, 8, 17));
    ipl3.push(sw(20, 12, 17));

    // Spin loop
    ipl3.push(beq(0, 0, -1));
    ipl3.push(NOP);

    for (i, &w) in ipl3.iter().enumerate() {
        let off = 0x40 + i * 4;
        rom[off..off + 4].copy_from_slice(&w.to_be_bytes());
    }

    // Verify CartridgeRom detection flags & PAL vs NTSC tv_type handoff.
    let cart = CartridgeRom::open(Box::new(MemoryBlockStorage::new_read_only(rom.clone()))).unwrap();
    assert!(!cart.has_known_cic);
    assert!(cart.has_ipl3_code);
    assert!(cart.should_run_ipl3());

    // Standard >4 KiB ROM with valid KSEG0 boot_pc must keep fast HLE boot even with custom IPL3!
    let mut big_custom = build_z64_rom("LIBDRAGON STYLE", b'E', 0x8000_0400, None, &[NOP]);
    big_custom[0x40..0x44].copy_from_slice(&0x1234_5678u32.to_be_bytes());
    let cart_big =
        CartridgeRom::open(Box::new(MemoryBlockStorage::new_read_only(big_custom))).unwrap();
    assert!(!cart_big.has_known_cic);
    assert!(cart_big.has_ipl3_code);
    assert!(!cart_big.should_run_ipl3());

    // Execute across Stage 1 IR, Stage 2A WASM-JIT, and Stage 2B Cranelift Native JIT!
    for mode in 0..3u8 {
        #[cfg(not(feature = "wasm-jit"))]
        if mode == 1 {
            continue;
        }
        #[cfg(not(feature = "native-jit"))]
        if mode == 2 {
            continue;
        }

        let mut m = N64Machine::new();
        m.load_rom_bytes(rom.clone()).unwrap();
        if mode == 1 {
            m.set_use_wasm_jit(true);
        }
        #[cfg(feature = "native-jit")]
        if mode == 2 {
            m.set_native_jit_enabled(true);
        }

        // Verify canonical PIF IPL2 -> IPL3 exit register state right after boot!
        assert_eq!(m.cpu().pc(), 0xFFFF_FFFF_A400_0040);
        assert_eq!(m.cpu().gpr(reg::T3), 0xFFFF_FFFF_A400_0040);
        assert_eq!(m.cpu().gpr(reg::S3), 0);
        assert_eq!(m.cpu().gpr(reg::S4), 1); // NTSC
        assert_eq!(m.cpu().gpr(reg::S5), 0); // Cold reset
        assert_eq!(m.cpu().gpr(reg::S6), 0x3F); // CIC-6102 seed
        assert_eq!(m.cpu().gpr(reg::S7), 0);
        assert_eq!(m.cpu().gpr(reg::SP), 0xFFFF_FFFF_A400_1FF0);
        assert_eq!(m.cpu().gpr(reg::RA), 0xFFFF_FFFF_A400_1550);
        assert_eq!(m.cpu().cop0().status(), 0x3400_0000);
        assert_eq!(
            m.cpu().cop0().read32(cop0::reg::CONFIG) & 0x00FF_FFFF,
            0x0006_E463
        );

        let mut fb = OwnedFramebuffer::new_single(640, 480);
        let mut audio = CaptureAudioSink::default();
        let input = InputFrame::neutral();
        let mut ctx = FrameContext::new(&input, &mut fb, &mut audio);
        m.step_cycles(512, &mut ctx).unwrap();

        assert_eq!(m.bus().mem.read_rdram_u32_be(0x4000), 0x1111, "mode={mode}");
        assert_eq!(
            m.bus().mem.read_rdram_u32_be(0x4004),
            0x2222,
            "mode={mode}: SP IMEM SMC must invalidate cached blocks"
        );
        assert_eq!(
            m.bus().mem.read_rdram_u32_be(0x4008),
            0x42,
            "mode={mode}: Cart ROM 0xB000_0008 execution"
        );
        assert_eq!(m.bus().mem.read_rdram_u32_be(0x400C), 1, "mode={mode}: NTSC tv_type");
    }

    // Verify PAL region passes `$s4 = 0` and Soft Reset passes `$s5 = 1`.
    let mut rom_pal = rom;
    rom_pal[0x3E] = b'X';
    let mut m_pal = N64Machine::new();
    m_pal.load_rom_bytes(rom_pal).unwrap();
    assert!(m_pal.effective_is_pal());
    assert_eq!(m_pal.cpu().pc(), 0xFFFF_FFFF_A400_0040);
    assert_eq!(m_pal.cpu().gpr(reg::S4), 0);
    assert_eq!(m_pal.cpu().gpr(reg::S5), 0);
    m_pal.reset(ResetKind::Soft);
    assert_eq!(m_pal.cpu().gpr(reg::S5), 1);
}

#[test]
fn vi_origin_write_updates_rcp_primary_fb_addr_immediately() {
    let mut m = N64Machine::new();
    m.bus_mut().rcp.begin_frame();
    assert_eq!(m.bus().rcp.frame.rtt_tracker.primary_fb_addr, 0);

    // Writing VI_ORIGIN (0x0440_0004) must immediately update `rcp.frame.rtt_tracker.primary_fb_addr`
    // BEFORE RDP commands are submitted, so HLE batches target primary `renderTargetId = 0`!
    m.bus_mut().write32(0x0440_0004, 0x0010_0000);
    assert_eq!(m.bus().rcp.frame.rtt_tracker.primary_fb_addr, 0x0010_0000);

    // Submit a fill rect targeting 0x0010_0000 and verify HLE batch resolves render_target_id == 0.
    let cmds: &[u64] = &[
        0xFF10_013F_0010_0000, // SetColorImage RGBA16 width=320 addr=0x0010_0000
        0xED00_0000_0050_03C0, // SetScissor
        0xEF30_0000_0000_0000, // SetOtherModes(Fill)
        0xF700_0000_F801_F801, // SetFillColor
        0xF604_0040_0000_0000, // FillRectangle
        0xE900_0000_0000_0000, // SyncFull
    ];
    {
        let bus = m.bus_mut();
        bus.rcp.execute_rdp_commands(cmds, &mut bus.mem);
    }
    assert!(!m.bus().rcp.frame.batches.is_empty());
    assert!(
        m.bus()
            .rcp
            .frame
            .batches
            .iter()
            .all(|b| b.render_target_id == 0),
        "draws to live VI_ORIGIN must target primary renderTargetId = 0"
    );

    // Double-buffer flip to 0x0013_0000 updates primary_fb_addr immediately too!
    m.bus_mut().write32(0x0440_0004, 0x0013_0000);
    assert_eq!(m.bus().rcp.frame.rtt_tracker.primary_fb_addr, 0x0013_0000);
}

#[test]
fn debug_inspector_dynamic_rdram_region_size_and_wasm_config_default() {
    // 1. N64Config::for_wasm() defaults to Stage 1 IR (`use_wasm_jit = false`), opt-in still works!
    let wasm_cfg = N64Config::for_wasm();
    assert!(!wasm_cfg.use_wasm_jit);

    let mut wasm = WasmulatorN64::new();
    assert!(!wasm.bridge().machine().config().use_wasm_jit);
    assert_eq!(
        wasm.bridge().machine().memory_regions()[0].size,
        N64_RDRAM_8MB as u32
    );

    // Toggling Expansion Pak off dynamically updates DebugInspector region 0 size to 4 MiB!
    wasm.set_n64_expansion_pak(false);
    assert_eq!(
        wasm.bridge().machine().memory_regions()[0].size,
        N64_RDRAM_4MB as u32
    );
    assert!(wasm
        .debug_memory_regions_json()
        .contains(&format!("\"size\":{}", N64_RDRAM_4MB)));

    // Toggling back on restores 8 MiB!
    wasm.set_n64_expansion_pak(true);
    assert_eq!(
        wasm.bridge().machine().memory_regions()[0].size,
        N64_RDRAM_8MB as u32
    );

    // Opt-in `set_use_wasm_jit(true)` remains functional.
    wasm.set_use_wasm_jit(true);
    assert!(wasm.bridge().machine().config().use_wasm_jit);
    let audio_frames = wasm.run_frame(0.5, true).unwrap();
    assert!(audio_frames > 0);
}

#[test]
fn spin_loop_fast_forward_honors_cop0_compare_timer_irq_and_3way_parity() {
    use mips::*;

    // Program at `0x8000_0400`:
    // - Installs exception handler at `0x8000_0180` that increments `[0x8000_3400]`, clears IP7 by
    //   advancing `Compare = Count + 50_000`, and executes `eret`.
    // - Arms `Compare = Count + 50_000` and enables COP0 `Status = 0x3400_8001` (`IM7 | IE`).
    // - Spins forever polling `VI_V_CURRENT` (`0xA440_0010`) — fast-forward MUST stop strictly
    //   before every `Count == Compare` boundary so all timer IRQs fire identically across
    //   Stage 1 IR, Stage 2A WASM-JIT, and Stage 2B Cranelift Native JIT!
    let handler: &[u32] = &[
        lui(26, 0x8000),
        lw(27, 0x3400, 26),
        addiu(27, 27, 1),
        sw(27, 0x3400, 26),
        mfc0(27, u32::from(cop0::reg::COUNT)),
        li_lo_addiu(27, 27, 25_000),
        mtc0(27, u32::from(cop0::reg::COMPARE)),
        eret(),
        NOP,
    ];
    fn li_lo_addiu(rt: u32, rs: u32, imm: i16) -> u32 {
        mips::addiu(rt, rs, imm)
    }

    let mut code = Vec::new();
    li32(&mut code, 8, 0x8000_0180);
    for (i, &w) in handler.iter().enumerate() {
        li32(&mut code, 9, w);
        code.push(sw(9, (i * 4) as i16, 8));
    }
    code.push(mfc0(9, u32::from(cop0::reg::COUNT)));
    code.push(addiu(9, 9, 25_000));
    code.push(mtc0(9, u32::from(cop0::reg::COMPARE)));
    li32(&mut code, 9, 0x3400_8001); // CU0 | CU1 | FR | IM7 | IE
    code.push(mtc0(9, u32::from(cop0::reg::STATUS)));
    code.push(lui(16, 0xA440));
    // Pure VI_V_CURRENT poll spin loop (`lw $t0, 0x10($s0); beq $0, $0, -2; nop`)
    code.push(lw(8, 0x10, 16));
    code.push(beq(0, 0, -2));
    code.push(NOP);

    let rom = build_z64_rom("SPIN TIMER IRQ", b'E', 0x8000_0400, None, &code);
    let mut s1 = N64Machine::new();
    s1.load_rom_bytes(rom.clone()).unwrap();
    let _ = run_frames_capture(&mut s1, 2, &InputFrame::neutral());
    let irq_count = s1.bus().mem.read_rdram_u32_be(0x3400);
    // 2 NTSC frames = ~3.128M PClock cycles = ~1.564M Count ticks -> ~62 timer IRQs!
    assert!(
        (55..=70).contains(&irq_count),
        "expected ~62 COP0 timer IRQs during VI_V_CURRENT spin, got {irq_count}"
    );

    #[cfg(feature = "wasm-jit")]
    {
        let mut s2a = N64Machine::new();
        s2a.load_rom_bytes(rom.clone()).unwrap();
        s2a.set_use_wasm_jit(true);
        let _ = run_frames_capture(&mut s2a, 2, &InputFrame::neutral());
        assert_eq!(s2a.bus().mem.read_rdram_u32_be(0x3400), irq_count);
        assert_eq!(s2a.cpu().state(), s1.cpu().state());
    }

    #[cfg(feature = "native-jit")]
    {
        let mut s2b = N64Machine::new_with_native_jit();
        s2b.load_rom_bytes(rom).unwrap();
        let _ = run_frames_capture(&mut s2b, 2, &InputFrame::neutral());
        assert_eq!(s2b.bus().mem.read_rdram_u32_be(0x3400), irq_count);
        assert_eq!(s2b.cpu().state(), s1.cpu().state());
    }
}
