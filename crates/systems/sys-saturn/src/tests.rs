// SPDX-License-Identifier: MIT
//! Comprehensive unit and integration test suite for `wasmulator-saturn` (`crates/systems/sys-saturn`).

use wasmulator_core_api::{
    button_bits, AudioSink, BreakpointKind, DebugInspector, FrameContext, GpuCommandBuffer,
    GpuCommandOpcode, InputFrame, InterlaceField, Machine, MemoryBlockStorage, PixelFormat,
    ShaderPipelineId, SystemId, VideoSink, VideoSurface, CANONICAL_SAMPLE_RATE_HZ,
};
use wasmulator_runtime::{
    load_machine_state, save_machine_state, CheatEngine, RewindBuffer, RewindConfig, SchemaPolicy,
};
use wasmulator_saturn_vdp::{
    SHADER_SATURN_VDP1_UNIFORM_SLOT0_BYTES, SHADER_SATURN_VDP1_VERTEX_STRIDE,
};

use crate::backup_cart::is_backup_ram_formatted;
use crate::cdblock::{cd_reg, cd_status, hirq};
use crate::hle_bios::SATURN_MASTER_VBR;
use crate::loader::{is_sh2_elf, SaturnIpBinInfo, SATURN_BOOT_ENTRY_PC};
use crate::machine::{SaturnMachine, SATURN_SCHEMA_VERSION};
use crate::profile::{
    firmware_ids, media_slots, SaturnCartSlot, SaturnClockSpeed, SaturnConfig, SaturnPadMode,
    SaturnRegion, SaturnVideoOptions, SATURN_BIOS_BYTES, SATURN_BUP_CART_512K_BYTES,
    SATURN_BUP_INT_BYTES, SATURN_BUTTON_BITMASK,
};
use crate::scu::{dma_factor, scu_irq, scu_reg};
use crate::smpc::{pad_state_from_input, smpc_cmd, smpc_reg};
use crate::test_rom::{
    build_sh2_elf, build_synthetic_saturn_cue_and_tracks, build_synthetic_saturn_iso, smoke_addr,
    Sh2Asm, SMOKE_EXPECTED_DSP_RESULT,
};

struct CaptureVideoSink {
    width: u16,
    height: u16,
    rgba: Vec<u8>,
    presents: u32,
}

impl CaptureVideoSink {
    fn new() -> Self {
        Self {
            width: 0,
            height: 0,
            rgba: Vec::new(),
            presents: 0,
        }
    }
}

impl VideoSink for CaptureVideoSink {
    fn surface_mut(
        &mut self,
        display_id: u8,
        width: u16,
        height: u16,
        _format: PixelFormat,
    ) -> Option<VideoSurface<'_>> {
        if display_id != 0 {
            return None;
        }
        self.width = width;
        self.height = height;
        let stride = usize::from(width) * 4;
        self.rgba.resize(stride * usize::from(height), 0);
        Some(VideoSurface {
            display_id,
            width,
            height,
            stride_bytes: stride as u32,
            format: PixelFormat::Rgba8888,
            interlaced_field: InterlaceField::Progressive,
            pixels: &mut self.rgba,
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
            self.presents += 1;
        }
    }
}

struct CaptureAudioSink {
    rate_hz: u32,
    samples: Vec<f32>,
}

impl CaptureAudioSink {
    fn new() -> Self {
        Self {
            rate_hz: CANONICAL_SAMPLE_RATE_HZ,
            samples: Vec::new(),
        }
    }

    fn peak_abs(&self) -> f32 {
        self.samples
            .iter()
            .fold(0.0f32, |acc, &s| acc.max(s.abs()))
    }
}

impl AudioSink for CaptureAudioSink {
    fn sample_rate_hz(&self) -> u32 {
        self.rate_hz
    }

    fn push_stereo_f32(&mut self, interleaved: &[f32]) {
        self.samples.extend_from_slice(interleaved);
    }

    fn buffer_fill_ratio(&self) -> f32 {
        0.5
    }
}

fn step_frame(
    m: &mut SaturnMachine,
    input: &InputFrame,
    video: &mut CaptureVideoSink,
    audio: &mut CaptureAudioSink,
    gpu: &mut GpuCommandBuffer,
) -> wasmulator_core_api::FrameStats {
    gpu.clear();
    let mut ctx = FrameContext {
        input,
        video,
        audio,
        gpu_commands: Some(gpu),
        drc_fill_ratio: 0.5,
        present_video: true,
    };
    m.run_frame(&mut ctx).expect("run_frame succeeded")
}

fn read_wram_h_u32(m: &SaturnMachine, addr: u32) -> u32 {
    let off = (addr & 0x000F_FFFF) as usize;
    u32::from_be_bytes([
        m.bus.wram_h[off],
        m.bus.wram_h[off + 1],
        m.bus.wram_h[off + 2],
        m.bus.wram_h[off + 3],
    ])
}

#[test]
fn smoke_boots_runs_all_silicon_and_emits_locked_wgp1_saturn_vdp1() {
    let mut m = SaturnMachine::new();
    assert_eq!(m.descriptor().id, SystemId::Saturn);
    assert_eq!(m.descriptor().id as u16, 17);
    assert_eq!(SATURN_BUTTON_BITMASK, 0x00C0_0BFF);

    let mut video = CaptureVideoSink::new();
    let mut audio = CaptureAudioSink::new();
    let mut gpu = GpuCommandBuffer::with_capacity(64 * 1024);
    let input = InputFrame::default();

    for _ in 0..4 {
        let stats = step_frame(&mut m, &input, &mut video, &mut audio, &mut gpu);
        assert!(stats.cycles_executed > 0);
        assert!(stats.audio_frames_produced > 0);
        assert!(stats.gpu_command_bytes > 0);
    }

    // 1. Master SH-2 frame counter advanced across frames
    let frames = read_wram_h_u32(&m, smoke_addr::FRAME_COUNT);
    assert!(frames >= 3, "expected Master SH-2 frames >= 3, got {frames}");

    // 2. Slave SH-2 woke via SMPC SSHON and handshaked via MINIT/SINIT FTI!
    assert!(m.slave_enabled(), "Slave SH-2 should be active after SSHON");
    let slave_ticks = read_wram_h_u32(&m, smoke_addr::SLAVE_TICKS);
    assert!(
        slave_ticks >= 2,
        "expected Slave SH-2 MINIT/FTI ticks >= 2, got {slave_ticks}"
    );
    assert!(m.bus.minit_pulses >= 2);
    assert!(m.bus.sinit_pulses >= 2);

    // 3. SCU DSP executed MUL + AD2 + DMA D0 writeback + ENDI IRQ!
    let dsp_res = read_wram_h_u32(&m, smoke_addr::DSP_RESULT);
    assert_eq!(
        dsp_res, SMOKE_EXPECTED_DSP_RESULT,
        "SCU DSP DMA D0 result mismatch"
    );
    let dsp_irqs = read_wram_h_u32(&m, smoke_addr::DSP_IRQ_COUNT);
    assert!(
        dsp_irqs >= 2,
        "expected SCU DSP ENDI IRQ count >= 2, got {dsp_irqs}"
    );

    // 4. Motorola 68EC000 woke via SMPC SNDON and drove live SCSP PCM audio!
    assert!(m.m68k_enabled(), "68EC000 should be active after SNDON");
    let m68k_hb = read_wram_h_u32(&m, smoke_addr::M68K_HEARTBEAT);
    assert!(
        m68k_hb > 0,
        "expected 68EC000 Sound RAM heartbeat > 0, got {m68k_hb}"
    );
    assert!(
        audio.peak_abs() > 0.05,
        "expected non-silent SCSP 48 kHz resampled audio, peak={}",
        audio.peak_abs()
    );

    // 5. SW VDP2+VDP1 composite rendered non-uniform 320x224 RGBA8888 output
    assert_eq!(video.width, 320);
    assert_eq!(video.height, 224);
    assert_eq!(video.rgba.len(), 320 * 224 * 4);
    let first_px = &video.rgba[0..4];
    let distinct = video
        .rgba
        .chunks_exact(4)
        .filter(|px| *px != first_px)
        .count();
    assert!(
        distinct > 5000,
        "expected rich VDP1+VDP2 visual output, distinct={distinct}"
    );

    // 6. Locked WGP1 command stream uses ShaderPipelineId::SaturnVdp1 (6), 48B vertices,
    //    64B Slot-0 UBO, and Virtual RTT Pass 0 (rt=1) + CaptureVirtualRtt -> Pass 1 (rt=0) + BindVirtualRtt!
    let mut saw_saturn_pipeline = false;
    let mut saw_capture_rtt = false;
    let mut saw_bind_rtt = false;
    let mut saw_48b_verts = false;
    let mut saw_64b_ubo = false;

    for cmd in gpu.iter() {
        match cmd.opcode {
            GpuCommandOpcode::BindPipeline => {
                if cmd.payload.len() >= 2 {
                    let pid = u16::from_le_bytes([cmd.payload[0], cmd.payload[1]]);
                    if pid == ShaderPipelineId::SaturnVdp1 as u16 {
                        saw_saturn_pipeline = true;
                    }
                }
            }
            GpuCommandOpcode::CaptureVirtualRtt => saw_capture_rtt = true,
            GpuCommandOpcode::BindVirtualRtt => saw_bind_rtt = true,
            GpuCommandOpcode::UploadVertices => {
                if cmd.payload.len() >= 2
                    && u16::from_le_bytes([cmd.payload[0], cmd.payload[1]])
                        == SHADER_SATURN_VDP1_VERTEX_STRIDE
                {
                    saw_48b_verts = true;
                }
            }
            GpuCommandOpcode::SetUniforms
                if cmd.payload.len() == SHADER_SATURN_VDP1_UNIFORM_SLOT0_BYTES + 8
                    && u32::from_le_bytes([
                        cmd.payload[4],
                        cmd.payload[5],
                        cmd.payload[6],
                        cmd.payload[7],
                    ]) as usize
                        == SHADER_SATURN_VDP1_UNIFORM_SLOT0_BYTES =>
            {
                saw_64b_ubo = true;
            }
            _ => {}
        }
    }
    assert!(saw_saturn_pipeline, "missing ShaderPipelineId::SaturnVdp1 (6)");
    assert!(saw_capture_rtt, "missing CaptureVirtualRtt for Pass 0 rt=1");
    assert!(saw_bind_rtt, "missing BindVirtualRtt for Pass 1 rt=0");
    assert!(saw_48b_verts, "missing 48-byte SaturnVdp1 vertices");
    assert!(saw_64b_ubo, "missing 64-byte Slot-0 uniform buffer");
}

#[test]
fn smpc_commands_rtc_region_6btn_and_3d_pad_analog_axes() {
    let mut m = SaturnMachine::new();

    // Verify default RTC epoch is in valid 1995..=2000 range.
    assert!((1995..=2000).contains(&m.bus.smpc.rtc.year));

    // Verify region area code updates (`ntsc-j` = 0x1, `ntsc-u` = 0x4, `pal` = 0xC).
    m.set_region(SaturnRegion::NtscJ);
    assert_eq!(m.bus.smpc.area_code, 0x1);
    assert_eq!(m.descriptor().native_fps_num, 60_000);
    m.set_region(SaturnRegion::Pal);
    assert_eq!(m.bus.smpc.area_code, 0xC);
    assert_eq!(m.descriptor().native_fps_num, 50);
    m.set_region(SaturnRegion::NtscU);
    assert_eq!(m.bus.smpc.area_code, 0x4);

    // Verify SETSMEM + SETTIME + INTBACK status readback.
    m.bus.write_u8_phys(0x0010_0000 + smpc_reg::IREG0, 0xAA);
    m.bus.write_u8_phys(0x0010_0000 + smpc_reg::IREG1, 0xBB);
    m.bus.write_u8_phys(0x0010_0000 + smpc_reg::IREG2, 0xCC);
    m.bus.write_u8_phys(0x0010_0000 + smpc_reg::IREG3, 0xDD);
    m.bus
        .write_u8_phys(0x0010_0000 + smpc_reg::COMREG, smpc_cmd::SETSMEM);
    assert_eq!(m.bus.smpc.smem, [0xAA, 0xBB, 0xCC, 0xDD]);

    // SETTIME: 1997-11-22 Sat 08:30:45
    let set_rtc = [0x19, 0x97, 0x6B, 0x22, 0x08, 0x30, 0x45];
    for (i, &b) in set_rtc.iter().enumerate() {
        m.bus
            .write_u8_phys(0x0010_0000 + smpc_reg::IREG0 + (i as u32) * 2, b);
    }
    m.bus
        .write_u8_phys(0x0010_0000 + smpc_reg::COMREG, smpc_cmd::SETTIME);
    assert_eq!(m.bus.smpc.rtc.year, 1997);
    assert_eq!(m.bus.smpc.rtc.month, 11);
    assert_eq!(m.bus.smpc.rtc.day, 22);
    assert_eq!(m.bus.smpc.rtc.hour, 8);
    assert_eq!(m.bus.smpc.rtc.minute, 30);
    assert_eq!(m.bus.smpc.rtc.second, 45);

    // Verify CKCHG320 / CKCHG352 clock-speed transitions.
    m.bus
        .write_u8_phys(0x0010_0000 + smpc_reg::COMREG, smpc_cmd::CKCHG320);
    assert_eq!(m.clock_speed(), SaturnClockSpeed::Clk320);
    assert_eq!(m.clock_speed().cpu_clock_hz(), 26_874_100);
    m.bus
        .write_u8_phys(0x0010_0000 + smpc_reg::COMREG, smpc_cmd::CKCHG352);
    assert_eq!(m.clock_speed(), SaturnClockSpeed::Clk352);
    assert_eq!(m.clock_speed().cpu_clock_hz(), 28_636_360);

    // Verify locked #476 6-button Saturn Control Pad bitmask (C -> C_RIGHT bit 22 distinct from R bit 9!)
    let mut input = InputFrame::default();
    input.pad_buttons[0] = button_bits::A | button_bits::C_RIGHT | button_bits::Z | button_bits::UP;
    let p0 = pad_state_from_input(&input, 0);
    assert_eq!(p0.data0 & (1 << 2), 0, "A should be active-low 0");
    assert_eq!(p0.data0 & (1 << 1), 0, "C (C_RIGHT) should be active-low 0");
    assert_eq!(p0.data0 & (1 << 4), 0, "UP should be active-low 0");
    assert_ne!(p0.data1 & (1 << 7), 0, "R shoulder must NOT be triggered by C");
    assert_eq!(p0.data1 & (1 << 4), 0, "Z should be active-low 0");

    // Verify 3D Control Pad mode (`0x16`) transmits LX/LY/RT/LT via SMPC INTBACK in live BuiltInSmoke!
    let mut m3d = SaturnMachine::new();
    m3d.set_pad_mode(SaturnPadMode::Pad3D);
    let mut in3d = InputFrame::default();
    in3d.pad_buttons[0] = button_bits::B | button_bits::START;
    in3d.pad_axes[0] = [24_576, -16_384, 0, 0, 16_384, 28_672]; // LX, LY, _, _, LT, RT
    let mut video = CaptureVideoSink::new();
    let mut audio = CaptureAudioSink::new();
    let mut gpu = GpuCommandBuffer::with_capacity(64 * 1024);
    for _ in 0..3 {
        step_frame(&mut m3d, &in3d, &mut video, &mut audio, &mut gpu);
    }

    let pad_lo = read_wram_h_u32(&m3d, smoke_addr::LAST_PAD_LO);
    let pad_hi = read_wram_h_u32(&m3d, smoke_addr::LAST_PAD_HI);
    assert_eq!((pad_lo >> 24) & 0xFF, 0xF1, "Port 1 status byte 0xF1");
    assert_eq!((pad_lo >> 16) & 0xFF, 0x16, "3D Control Pad ID 0x16");
    let d0 = ((pad_lo >> 8) & 0xFF) as u8;
    assert_eq!(d0 & 0x09, 0, "B (bit 0) and START (bit 3) active-low");
    let ax = ((pad_hi >> 24) & 0xFF) as u8;
    let ay = ((pad_hi >> 16) & 0xFF) as u8;
    let ar = ((pad_hi >> 8) & 0xFF) as u8;
    let al = (pad_hi & 0xFF) as u8;
    assert!(ax > 200, "LX positive should map > 200, got {ax}");
    assert!(ay < 80, "LY negative should map < 80, got {ay}");
    assert!(ar > 200, "RT ~28672 should map > 200, got {ar}");
    assert!((115..=140).contains(&al), "LT ~16384 should map ~128, got {al}");
}

#[test]
fn scu_direct_and_indirect_dma_and_timers() {
    let mut m = SaturnMachine::new();
    // Seed 16 bytes in WRAM-H 0x0602_0000
    for i in 0..4u32 {
        m.bus
            .write_u32_phys(0x0602_0000 + i * 4, 0x1122_3344 + i);
    }

    // 1. Direct SCU DMA Level 0: WRAM-H 0x0602_0000 -> WRAM-L 0x0021_0000 (16 bytes, immediate)
    m.bus.write_u32_phys(0x05FE_0000 + scu_reg::D0R, 0x0602_0000);
    m.bus.write_u32_phys(0x05FE_0000 + scu_reg::D0W, 0x0021_0000);
    m.bus.write_u32_phys(0x05FE_0000 + scu_reg::D0C, 16);
    m.bus.write_u32_phys(0x05FE_0000 + scu_reg::D0AD, 0x0102); // read +4, write +4
    m.bus.write_u32_phys(
        0x05FE_0000 + scu_reg::D0MD,
        u32::from(dma_factor::IMMEDIATE),
    );
    m.bus.write_u32_phys(0x05FE_0000 + scu_reg::D0EN, 0x0101);
    m.bus.service_scu(0);

    for i in 0..4u32 {
        assert_eq!(
            m.bus.read_u32_phys(0x0021_0000 + i * 4),
            0x1122_3344 + i
        );
    }
    assert_ne!(m.bus.scu.ist & scu_irq::DMA_LEVEL0, 0);

    // 2. Indirect SCU DMA Level 1: 2-entry table at 0x0602_1000
    m.bus.write_u32_phys(0x0602_1000, 8); // entry 0 count
    m.bus.write_u32_phys(0x0602_1004, 0x0022_0000); // entry 0 dst
    m.bus.write_u32_phys(0x0602_1008, 0x0602_0000); // entry 0 src (continue)
    m.bus.write_u32_phys(0x0602_100C, 8); // entry 1 count
    m.bus.write_u32_phys(0x0602_1010, 0x0022_0010); // entry 1 dst
    m.bus
        .write_u32_phys(0x0602_1014, 0x8000_0000 | 0x0602_0008); // entry 1 src (LAST)

    m.bus.write_u32_phys(0x05FE_0000 + scu_reg::D1W, 0x0602_1000);
    m.bus.write_u32_phys(0x05FE_0000 + scu_reg::D1AD, 0x0102);
    m.bus.write_u32_phys(
        0x05FE_0000 + scu_reg::D1MD,
        0x0100_0000 | u32::from(dma_factor::IMMEDIATE),
    );
    m.bus.write_u32_phys(0x05FE_0000 + scu_reg::D1EN, 0x0101);
    m.bus.service_scu(0);

    assert_eq!(m.bus.read_u32_phys(0x0022_0000), 0x1122_3344);
    assert_eq!(m.bus.read_u32_phys(0x0022_0004), 0x1122_3345);
    assert_eq!(m.bus.read_u32_phys(0x0022_0010), 0x1122_3346);
    assert_eq!(m.bus.read_u32_phys(0x0022_0014), 0x1122_3347);
    assert_ne!(m.bus.scu.ist & scu_irq::DMA_LEVEL1, 0);

    // 3. Timer 0 (scanline compare) & Timer 1
    m.bus.scu.ist = 0;
    m.bus.write_u32_phys(0x05FE_0000 + scu_reg::T0C, 42);
    m.bus.write_u32_phys(0x05FE_0000 + scu_reg::T1S, 16);
    m.bus.write_u32_phys(0x05FE_0000 + scu_reg::T1MD, 0x0101); // T1 only on T0 match
    assert_eq!(m.bus.scu.on_scanline(41), (false, false));
    assert_eq!(m.bus.scu.on_scanline(42), (true, true));
    assert_ne!(m.bus.scu.ist & scu_irq::TIMER_0, 0);
    assert_ne!(m.bus.scu.ist & scu_irq::TIMER_1, 0);
}

#[test]
fn cdblock_iso_and_cue_boot_sector_read_and_cdda_audio() {
    // Build a tiny SH-2 boot binary writing magic 0xCAFE_BABE to WRAM-H 0x0603_0000 then sleeping.
    let mut asm = Sh2Asm::new(SATURN_BOOT_ENTRY_PC);
    asm.write32(0x2603_0000, 0xCAFE_BABE);
    let lp = asm.cur_idx();
    asm.sleep();
    asm.bra_to(lp);
    asm.nop();
    let boot_bin = asm.finish();

    // 1. Mount synthetic `.iso` (PAL region area 'E') via Machine::mount_media(DISC)
    let iso = build_synthetic_saturn_iso("CLEAN ROOM SATURN ISO", "E", &boot_bin);
    let ip_info = SaturnIpBinInfo::parse(&iso).expect("valid IP.BIN");
    assert_eq!(ip_info.detected_region, Some(SaturnRegion::Pal));

    let mut m = SaturnMachine::new();
    m.mount_media(
        media_slots::DISC,
        Box::new(MemoryBlockStorage::new_read_only(iso)),
    )
    .expect("mount Saturn ISO");
    assert!(m.effective_is_pal(), "IP.BIN 'E' should auto-detect PAL");
    assert_eq!(m.descriptor().native_fps_num, 50);

    let mut video = CaptureVideoSink::new();
    let mut audio = CaptureAudioSink::new();
    let mut gpu = GpuCommandBuffer::with_capacity(64 * 1024);
    let input = InputFrame::default();
    step_frame(&mut m, &input, &mut video, &mut audio, &mut gpu);
    assert_eq!(read_wram_h_u32(&m, 0x0603_0000), 0xCAFE_BABE);

    // 2. Test CD Block commands (Authenticate, GetToc, SetCdDeviceConnection, PlayDisc data,
    //    GetSectorData, DeleteSectorData)
    // Authenticate (0xE0)
    m.bus.write_u16_phys(0x0589_0000 + cd_reg::CR1, 0xE000);
    m.bus.write_u16_phys(0x0589_0000 + cd_reg::CR4, 0x0000);
    assert_eq!(m.bus.cdblock.auth_status, 2);

    // GetToc (0x02) -> queues 408 bytes in DTR with DRDY
    m.bus.write_u16_phys(0x0589_0000 + cd_reg::CR1, 0x0200);
    m.bus.write_u16_phys(0x0589_0000 + cd_reg::CR4, 0x0000);
    assert_ne!(m.bus.cdblock.hirq & hirq::DRDY, 0);
    let trk1_toc = m.bus.read_u32_phys(0x0580_0000);
    assert_eq!(trk1_toc, (0x41u32 << 24) | 150, "Track 1 Data at FAD 150");
    // EndDataTransfer (0x06)
    m.bus.write_u16_phys(0x0589_0000 + cd_reg::CR1, 0x0600);
    m.bus.write_u16_phys(0x0589_0000 + cd_reg::CR4, 0x0000);

    // Connect CD drive -> filter 0 (partition 0), PlayDisc FAD 150 len 2
    m.bus.write_u16_phys(0x0589_0000 + cd_reg::CR1, 0x3000);
    m.bus.write_u16_phys(0x0589_0000 + cd_reg::CR3, 0x0000);
    m.bus.write_u16_phys(0x0589_0000 + cd_reg::CR4, 0x0000);

    m.bus.write_u16_phys(0x0589_0000 + cd_reg::CR1, 0x1080); // FAD start hi=0
    m.bus.write_u16_phys(0x0589_0000 + cd_reg::CR2, 150); // FAD 150 (LBA 0 IP.BIN)
    m.bus.write_u16_phys(0x0589_0000 + cd_reg::CR3, 0x0080); // FAD len hi=0
    m.bus.write_u16_phys(0x0589_0000 + cd_reg::CR4, 2); // 2 sectors
    m.bus.cdblock.step_data_frame(false);
    assert!(m.bus.cdblock.partitions[0].len() >= 2);
    assert_eq!(
        &m.bus.cdblock.partitions[0][0].data[0..15],
        b"SEGA SEGASATURN"
    );

    // GetSectorData (0x61) + DeleteSectorData (0x62)
    m.bus.write_u16_phys(0x0589_0000 + cd_reg::CR1, 0x6100);
    m.bus.write_u16_phys(0x0589_0000 + cd_reg::CR2, 0);
    m.bus.write_u16_phys(0x0589_0000 + cd_reg::CR3, 0);
    m.bus.write_u16_phys(0x0589_0000 + cd_reg::CR4, 1);
    let sig = m.bus.read_u32_phys(0x0580_0000);
    assert_eq!(sig, u32::from_be_bytes(*b"SEGA"));
    m.bus.write_u16_phys(0x0589_0000 + cd_reg::CR1, 0x6200);
    m.bus.write_u16_phys(0x0589_0000 + cd_reg::CR2, 0);
    m.bus.write_u16_phys(0x0589_0000 + cd_reg::CR3, 0);
    m.bus.write_u16_phys(0x0589_0000 + cd_reg::CR4, 2);
    assert_eq!(m.bus.cdblock.partitions[0].len(), 0);

    // 3. Mount `.cue` with Track 1 Data + Track 2 Red Book CD-DA and verify CD-DA audio routes
    //    through SCSP EXTS into 48 kHz output!
    let (cue, trk1, trk2) =
        build_synthetic_saturn_cue_and_tracks("CUE CDDA TEST", "U", &boot_bin, 8);
    let mut mc = SaturnMachine::new();
    mc.mount_cue(
        &cue,
        vec![
            Box::new(MemoryBlockStorage::new_read_only(trk1)),
            Box::new(MemoryBlockStorage::new_read_only(trk2)),
        ],
    )
    .expect("mount Saturn CUE");
    // Unmute SCSP Master Volume & EXTS slots 16/17 so CD-DA mixes cleanly into stereo output!
    mc.bus.scsp.write_reg_u16(0x400, 0x000F); // MVOL = 15
    mc.bus.scsp.write_reg_u16(16 * 0x20 + 0x16, 0x00E0); // slot 16 EFSDL=7, EFPAN=0
    mc.bus.scsp.write_reg_u16(17 * 0x20 + 0x16, 0x00E0); // slot 17 EFSDL=7, EFPAN=0

    // Play Track 2 (Audio) via CD Block PlayDisc (Track 2, Index 1)
    mc.bus.write_u16_phys(0x0589_0000 + cd_reg::CR1, 0x1000);
    mc.bus.write_u16_phys(0x0589_0000 + cd_reg::CR2, 0x0201);
    mc.bus.write_u16_phys(0x0589_0000 + cd_reg::CR3, 0xFFFF);
    mc.bus.write_u16_phys(0x0589_0000 + cd_reg::CR4, 0xFFFF);
    assert_eq!(mc.bus.cdblock.status, cd_status::PLAY);
    assert!(mc.bus.cdblock.cdda_playing);

    let mut cdda_audio = CaptureAudioSink::new();
    step_frame(&mut mc, &input, &mut video, &mut cdda_audio, &mut gpu);
    assert!(
        cdda_audio.peak_abs() > 0.05,
        "expected audible Red Book CD-DA through SCSP EXTS, peak={}",
        cdda_audio.peak_abs()
    );
}

#[test]
fn ram_carts_backup_ram_persistence_elf_loader_and_byo_bios_override() {
    let mut m = SaturnMachine::new();

    // 1. Cartridge IDs & 1 MiB / 4 MiB Extended RAM Cart mappings
    m.set_cart_slot(SaturnCartSlot::None);
    assert_eq!(m.bus.read_u8_phys(0x04FF_FFFF), 0xFF);

    m.set_cart_slot(SaturnCartSlot::Ram1M);
    assert_eq!(m.bus.read_u8_phys(0x04FF_FFFF), 0x5A);
    m.bus.write_u32_phys(0x0240_0100, 0x1111_AAAA); // bank 0
    m.bus.write_u32_phys(0x0260_0100, 0x2222_BBBB); // bank 1
    assert_eq!(m.bus.read_u32_phys(0x0240_0100), 0x1111_AAAA);
    assert_eq!(m.bus.read_u32_phys(0x0260_0100), 0x2222_BBBB);

    m.set_cart_slot(SaturnCartSlot::Ram4M);
    assert_eq!(m.bus.read_u8_phys(0x04FF_FFFF), 0x5C);
    m.bus.write_u32_phys(0x027F_FFFC, 0xDEAD_BEEF);
    assert_eq!(m.bus.read_u32_phys(0x027F_FFFC), 0xDEAD_BEEF);

    // 2. Internal 32 KiB Backup RAM (slot 1) + 512 KiB Cart Backup RAM (slot 2) persistence
    assert!(is_backup_ram_formatted(&m.export_media_bytes(media_slots::BUP_INTERNAL)));
    m.bus.write_u8_phys(0x0018_0041, 0x5A); // odd byte -> index 0x20
    assert_eq!(m.bus.read_u8_phys(0x0018_0041), 0x5A);
    assert_eq!(m.bus.read_u8_phys(0x0018_0040), 0xFF);
    assert!(m.is_persistent_dirty());
    let exported_int = m.export_media_bytes(media_slots::BUP_INTERNAL);
    assert_eq!(exported_int.len(), SATURN_BUP_INT_BYTES);
    assert_eq!(exported_int[0x20], 0x5A);

    m.set_cart_slot(SaturnCartSlot::Bup512K);
    assert_eq!(m.bus.read_u8_phys(0x04FF_FFFF), 0x21);
    m.bus
        .backup_cart
        .bup_write_file(1, b"TESTSAVE", b"SATURN", 1, 12345, b"HELLO CART BUP!")
        .expect("cart BUP write");
    let read_back = m
        .bus
        .backup_cart
        .bup_read_file(1, b"TESTSAVE")
        .expect("cart BUP read");
    assert_eq!(read_back, b"HELLO CART BUP!");
    let exported_cart = m.export_media_bytes(media_slots::BUP_CART);
    assert_eq!(exported_cart.len(), SATURN_BUP_CART_512K_BYTES);

    // Reload exported Cart Backup onto a fresh machine via slot 2
    let mut m2 = SaturnMachine::new();
    m2.mount_media(
        media_slots::BUP_CART,
        Box::new(MemoryBlockStorage::new_writable(exported_cart)),
    )
    .expect("mount cart backup slot 2");
    assert_eq!(
        m2.bus
            .backup_cart
            .bup_read_file(1, b"TESTSAVE")
            .as_deref(),
        Some(b"HELLO CART BUP!".as_slice())
    );

    // 3. Big-Endian SH-2 ELF loader (`libyaul` / Jo Engine ELF format)
    let mut asm = Sh2Asm::new(0x0600_4000);
    asm.write32(0x2604_0000, 0xABCD_1234);
    let lp = asm.cur_idx();
    asm.sleep();
    asm.bra_to(lp);
    asm.nop();
    let elf = build_sh2_elf(0x0600_4000, 0x0600_4000, &asm.finish());
    assert!(is_sh2_elf(&elf));

    let mut m_elf = SaturnMachine::new();
    m_elf
        .mount_media(
            media_slots::DISC,
            Box::new(MemoryBlockStorage::new_read_only(elf)),
        )
        .expect("mount SH-2 ELF");
    let mut video = CaptureVideoSink::new();
    let mut audio = CaptureAudioSink::new();
    let mut gpu = GpuCommandBuffer::with_capacity(64 * 1024);
    step_frame(&mut m_elf, &InputFrame::default(), &mut video, &mut audio, &mut gpu);
    assert_eq!(read_wram_h_u32(&m_elf, 0x0604_0000), 0xABCD_1234);

    // 4. Optional BYO `saturn-bios` (512 KiB) cleanly overrides HLE BIOS & reverts on clear_firmware
    let mut byo = vec![0u8; SATURN_BIOS_BYTES];
    // Reset vector: PC = 0x0000_0100, SP = 0x0600_2000
    byo[0..4].copy_from_slice(&0x0000_0100u32.to_be_bytes());
    byo[4..8].copy_from_slice(&0x0600_2000u32.to_be_bytes());
    let mut bios_code = Sh2Asm::new(0x0000_0100);
    bios_code.write32(0x2605_0000, 0xB105_5120);
    let blp = bios_code.cur_idx();
    bios_code.sleep();
    bios_code.bra_to(blp);
    bios_code.nop();
    let bbytes = bios_code.finish();
    byo[0x100..0x100 + bbytes.len()].copy_from_slice(&bbytes);

    m_elf
        .mount_firmware(firmware_ids::BIOS, byo)
        .expect("mount BYO saturn-bios");
    assert!(!m_elf.bus.hle_bios_active);
    assert_eq!(m_elf.master_cpu.pc(), 0x0000_0100);
    step_frame(&mut m_elf, &InputFrame::default(), &mut video, &mut audio, &mut gpu);
    assert_eq!(read_wram_h_u32(&m_elf, 0x0605_0000), 0xB105_5120);

    m_elf
        .clear_firmware(firmware_ids::BIOS)
        .expect("revert to HLE BIOS");
    assert!(m_elf.bus.hle_bios_active);
    assert_eq!(m_elf.master_cpu.vbr(), SATURN_MASTER_VBR);
}

#[test]
fn saturn_action_replay_cheats_apply_big_endian_to_wram_h_and_wram_l() {
    let mut m = SaturnMachine::new();
    let mut engine = CheatEngine::new();
    engine
        .parse_and_add(SystemId::Saturn, "MaxHpHigh", "16020010 03E7")
        .expect("WRAM-H 16-bit AR");
    engine
        .parse_and_add(SystemId::Saturn, "LivesHigh", "36020012 0009")
        .expect("WRAM-H 8-bit AR");
    engine
        .parse_and_add(SystemId::Saturn, "LowWord", "10200040 CAFE")
        .expect("WRAM-L 16-bit AR");
    m.sync_cheats(engine.table());

    let mut video = CaptureVideoSink::new();
    let mut audio = CaptureAudioSink::new();
    let mut gpu = GpuCommandBuffer::with_capacity(64 * 1024);
    step_frame(&mut m, &InputFrame::default(), &mut video, &mut audio, &mut gpu);

    assert_eq!(m.bus.read_u16_phys(0x0602_0010), 0x03E7);
    assert_eq!(m.bus.read_u8_phys(0x0602_0012), 0x09);
    assert_eq!(m.bus.read_u16_phys(0x0020_0040), 0xCAFE);
}

#[test]
fn savestate_split_run_determinism_and_dirty_page_rewind_roundtrip() {
    let input = InputFrame::default();
    let mut m_full = SaturnMachine::new();
    let mut m_split = SaturnMachine::new();

    let mut v_full = CaptureVideoSink::new();
    let mut a_full = CaptureAudioSink::new();
    let mut g_full = GpuCommandBuffer::with_capacity(64 * 1024);

    let mut v_split = CaptureVideoSink::new();
    let mut a_split = CaptureAudioSink::new();
    let mut g_split = GpuCommandBuffer::with_capacity(64 * 1024);

    // Run 3 frames identically, save WMLT on m_full, load into m_split, then run 3 more frames.
    for _ in 0..3 {
        step_frame(&mut m_full, &input, &mut v_full, &mut a_full, &mut g_full);
    }

    let blob = save_machine_state(&m_full, SATURN_SCHEMA_VERSION, true).expect("save_state");
    load_machine_state(
        &mut m_split,
        &blob,
        SATURN_SCHEMA_VERSION,
        SchemaPolicy::StrictExact,
        true,
    )
    .expect("load_state");

    a_full.samples.clear();
    a_split.samples.clear();
    for _ in 0..3 {
        step_frame(&mut m_full, &input, &mut v_full, &mut a_full, &mut g_full);
        step_frame(&mut m_split, &input, &mut v_split, &mut a_split, &mut g_split);
    }

    assert_eq!(m_full.master_cpu.state(), m_split.master_cpu.state());
    assert_eq!(m_full.slave_cpu.state(), m_split.slave_cpu.state());
    assert_eq!(m_full.bus.scu.dsp, m_split.bus.scu.dsp);
    assert_eq!(m_full.m68k.save_state(), m_split.m68k.save_state());
    assert_eq!(m_full.bus.wram_h, m_split.bus.wram_h);
    assert_eq!(m_full.bus.wram_l, m_split.bus.wram_l);
    assert_eq!(v_full.rgba, v_split.rgba);
    assert_eq!(a_full.samples, a_split.samples);
    assert_eq!(g_full.as_bytes(), g_split.as_bytes());

    // Dirty-Page XOR+lz4 RewindBuffer round-trip test
    let mut m_rw = SaturnMachine::new();
    let mut rw = RewindBuffer::new(RewindConfig {
        enabled: true,
        stride: 2,
        max_bytes: 32 * 1024 * 1024,
        schema_version: SATURN_SCHEMA_VERSION,
    });
    let mut vr = CaptureVideoSink::new();
    let mut ar = CaptureAudioSink::new();
    let mut gr = GpuCommandBuffer::with_capacity(64 * 1024);

    let mut frame2_counter = 0u32;
    for i in 0..6u64 {
        step_frame(&mut m_rw, &input, &mut vr, &mut ar, &mut gr);
        rw.record_machine_frame(&mut m_rw, i + 1, input)
            .expect("rewind record_machine_frame");
        if i == 1 {
            frame2_counter = read_wram_h_u32(&m_rw, smoke_addr::FRAME_COUNT);
        }
    }
    let frame6_counter = read_wram_h_u32(&m_rw, smoke_addr::FRAME_COUNT);
    assert!(frame6_counter > frame2_counter);

    let _ = rw
        .rewind_frames(4, &mut m_rw, &mut vr)
        .expect("rewind_frames");
    assert_eq!(
        read_wram_h_u32(&m_rw, smoke_addr::FRAME_COUNT),
        frame2_counter
    );
}

#[test]
fn three_way_jit_parity_ir_wasm_jit_and_native_jit() {
    let input = InputFrame::default();
    let run_with_mode = |use_wasm_jit: bool, use_native_jit: bool| {
        let cfg = SaturnConfig {
            use_wasm_jit,
            ..SaturnConfig::default()
        };
        let mut m = SaturnMachine::with_config(cfg);
        #[cfg(feature = "native-jit")]
        m.set_native_jit_enabled(use_native_jit);
        let _ = use_native_jit;

        let mut video = CaptureVideoSink::new();
        let mut audio = CaptureAudioSink::new();
        let mut gpu = GpuCommandBuffer::with_capacity(64 * 1024);
        for _ in 0..5 {
            step_frame(&mut m, &input, &mut video, &mut audio, &mut gpu);
        }
        let mut jit_hits = 0u64;
        #[cfg(feature = "wasm-jit")]
        if use_wasm_jit {
            jit_hits = m.master_wasm_jit().jit_hits() + m.slave_wasm_jit.jit_hits();
        }
        #[cfg(feature = "native-jit")]
        if use_native_jit {
            jit_hits = m.master_native_jit().jit_hits() + m.slave_native_jit.jit_hits();
        }
        (
            m.master_cpu.state().clone(),
            m.slave_cpu.state().clone(),
            m.bus.wram_h.clone(),
            video.rgba,
            audio.samples,
            gpu.as_bytes().to_vec(),
            jit_hits,
        )
    };

    let ir = run_with_mode(false, false);

    #[cfg(feature = "wasm-jit")]
    {
        let wasm_jit = run_with_mode(true, false);
        assert!(
            wasm_jit.6 > 0,
            "expected Stage 2A wasm-jit to compile and execute hot SH-2 blocks"
        );
        assert_eq!(ir.0, wasm_jit.0, "Master SH-2 IR vs wasm-jit parity");
        assert_eq!(ir.1, wasm_jit.1, "Slave SH-2 IR vs wasm-jit parity");
        assert_eq!(ir.2, wasm_jit.2, "WRAM-H IR vs wasm-jit parity");
        assert_eq!(ir.3, wasm_jit.3, "Video IR vs wasm-jit parity");
        assert_eq!(ir.4, wasm_jit.4, "Audio IR vs wasm-jit parity");
        assert_eq!(ir.5, wasm_jit.5, "WGP1 IR vs wasm-jit parity");
    }

    #[cfg(feature = "native-jit")]
    {
        let native_jit = run_with_mode(false, true);
        assert!(
            native_jit.6 > 0,
            "expected Stage 2B Cranelift native-jit to compile and execute hot SH-2 blocks"
        );
        assert_eq!(ir.0, native_jit.0, "Master SH-2 IR vs native-jit parity");
        assert_eq!(ir.1, native_jit.1, "Slave SH-2 IR vs native-jit parity");
        assert_eq!(ir.2, native_jit.2, "WRAM-H IR vs native-jit parity");
        assert_eq!(ir.3, native_jit.3, "Video IR vs native-jit parity");
        assert_eq!(ir.4, native_jit.4, "Audio IR vs native-jit parity");
        assert_eq!(ir.5, native_jit.5, "WGP1 IR vs native-jit parity");
    }
}

#[test]
fn quad_cpu_debug_inspector_and_video_options_contract() {
    let mut m = SaturnMachine::new();
    let mut video = CaptureVideoSink::new();
    let mut audio = CaptureAudioSink::new();
    let mut gpu = GpuCommandBuffer::with_capacity(64 * 1024);
    step_frame(&mut m, &InputFrame::default(), &mut video, &mut audio, &mut gpu);

    // Quad-CPU DebugInspector: 0=Master SH-2, 1=Slave SH-2, 2=SCU DSP, 3=68EC000
    assert_eq!(m.cpu_count(), 4);
    for cpu_id in 0..4u8 {
        let regs = m.read_registers(cpu_id);
        assert!(!regs.is_empty(), "cpu_id={cpu_id} registers empty");
        let dis = m.disassemble(cpu_id, if cpu_id == 2 { 0 } else if cpu_id == 3 { 0x100 } else { SATURN_BOOT_ENTRY_PC }, 4);
        assert_eq!(dis.len(), 4, "cpu_id={cpu_id} disasm count");
    }

    // Register write round-trip across all 4 CPUs
    assert!(m.write_register(0, "R3", 0x1234_5678));
    assert_eq!(m.master_cpu.gpr(3), 0x1234_5678);
    assert!(m.write_register(1, "R4", 0x8765_4321));
    assert_eq!(m.slave_cpu.gpr(4), 0x8765_4321);
    assert!(m.write_register(2, "RX", 0x0000_0077));
    assert_eq!(m.bus.scu.dsp.rx, 0x77);
    assert!(m.write_register(3, "D2", 0xDEAD_C0DE));
    assert_eq!(m.m68k.save_state().d[2], 0xDEAD_C0DE);

    // Memory regions & read/write
    assert_eq!(m.memory_regions().len(), 9);
    assert_eq!(m.write_memory(0, 0x5000, &[0xDE, 0xAD, 0xBE, 0xEF]), 4);
    let mut rb = [0u8; 4];
    assert_eq!(m.read_memory(0, 0x5000, &mut rb), 4);
    assert_eq!(rb, [0xDE, 0xAD, 0xBE, 0xEF]);

    // Video/VDP1/VDP2/SCSP/CD Block telemetry
    let vdbg = m.inspect_video_state();
    assert_eq!(vdbg.layers.len(), 7);
    assert!(vdbg.oam_summary.len() >= 4);

    // Breakpoint lifecycle
    let bp_id = m.set_breakpoint(0, SATURN_BOOT_ENTRY_PC, BreakpointKind::Execute);
    assert_eq!(m.list_breakpoints().len(), 1);
    m.clear_breakpoint(bp_id);
    assert!(m.list_breakpoints().is_empty());

    // Video options JSON contract (`1x-4x`, mesh_smooth_alpha, Bob/Weave)
    m.set_video_options(SaturnVideoOptions {
        internal_scale: 4,
        mesh_smooth_alpha: true,
        deinterlace_bob: true,
    });
    let json = m.video_options().to_json_string();
    assert!(json.contains("\"internal_scale\":4"));
    assert!(json.contains("\"mesh_smooth_alpha\":true"));
    assert!(json.contains("\"deinterlace\":\"bob\""));
    assert!(json.contains("\"deinterlace_bob\":true"));
}

#[test]
fn hle_bios_sys_and_bup_syscalls_and_multi_disc_hot_swap() {
    // Guest SH-2 program invoking Clean-Room HLE BIOS `SYS_SETSCUIM` (0x0600_0340),
    // `SYS_TASSEMAPHORE` (0x0600_0330), and `BUP_Init` (0x0600_0358)!
    let mut asm = Sh2Asm::new(SATURN_BOOT_ENTRY_PC);
    // Call SYS_SETSCUIM(0xFFFF_FFFE) via *(u32*)0x0600_0340
    asm.mov_l_const(0, 0x0600_0340);
    asm.ld_l(0, 1);
    asm.mov_l_const(4, 0xFFFF_FFFE);
    asm.jsr(1);
    asm.nop();
    // Call SYS_TASSEMAPHORE(3) twice: first returns 0 (acquired), second returns 1 (busy)
    asm.mov_l_const(0, 0x0600_0330);
    asm.ld_l(0, 1);
    asm.mov_imm(4, 3);
    asm.jsr(1);
    asm.nop();
    asm.mov_l_const(2, 0x2602_0100);
    asm.st_l(0, 2);
    asm.mov_l_const(0, 0x0600_0330);
    asm.ld_l(0, 1);
    asm.mov_imm(4, 3);
    asm.jsr(1);
    asm.nop();
    asm.mov_l_const(2, 0x2602_0104);
    asm.st_l(0, 2);
    // Call BUP_Init(0x0602_0200, 0x0602_0300, 0x0602_0400) via official `0x0600_0358`
    asm.mov_l_const(0, 0x0600_0358);
    asm.ld_l(0, 1);
    asm.mov_l_const(4, 0x0602_0200);
    asm.mov_l_const(5, 0x0602_0300);
    asm.mov_l_const(6, 0x0602_0400);
    asm.jsr(1);
    asm.nop();
    let lp = asm.cur_idx();
    asm.sleep();
    asm.bra_to(lp);
    asm.nop();
    let bin = asm.finish();

    let mut m = SaturnMachine::new();
    m.mount_media(
        media_slots::DISC,
        Box::new(MemoryBlockStorage::new_read_only(bin.clone())),
    )
    .expect("mount HLE syscall test bin");
    let mut video = CaptureVideoSink::new();
    let mut audio = CaptureAudioSink::new();
    let mut gpu = GpuCommandBuffer::with_capacity(64 * 1024);
    step_frame(&mut m, &InputFrame::default(), &mut video, &mut audio, &mut gpu);

    assert_eq!(m.bus.scu.ims, 0xFFFF_BFFE);
    assert_eq!(
        read_wram_h_u32(&m, 0x0600_0348),
        0xFFFF_BFFE,
        "SYS_GETSCUIM data shadow at 0x0600_0348"
    );
    assert_eq!(read_wram_h_u32(&m, 0x0602_0100), 0, "first semaphore acquire");
    assert_eq!(read_wram_h_u32(&m, 0x0602_0104), 1, "second semaphore busy");
    // BUP_Init stored BUP_LIB_ADDRESS at 0x0600_0354, populated jump table, and reported device 0 = internal backup
    assert_eq!(read_wram_h_u32(&m, 0x0600_0354), 0x0602_0200);
    assert_ne!(read_wram_h_u32(&m, 0x0602_0204), 0);
    assert_eq!(m.bus.read_u16_phys(0x0602_0400), 1);

    // Multi-disc hot-swap: mount Disc 1 ISO, write sentinel into WRAM-H, hot-swap to Disc 2 ISO,
    // verify WRAM-H is preserved AND CD Block latched `HIRQ.DCHG`!
    let iso1 = build_synthetic_saturn_iso("DISC ONE", "U", &bin);
    let iso2 = build_synthetic_saturn_iso("DISC TWO", "U", &bin);
    m.mount_media(
        media_slots::DISC,
        Box::new(MemoryBlockStorage::new_read_only(iso1)),
    )
    .expect("mount disc 1");
    m.bus.write_u32_phys(0x0602_5000, 0x55AA_9966);
    m.bus.cdblock.hirq &= !hirq::DCHG;
    m.swap_disc(Box::new(MemoryBlockStorage::new_read_only(iso2)))
        .expect("hot-swap to disc 2");
    assert_eq!(
        read_wram_h_u32(&m, 0x0602_5000),
        0x55AA_9966,
        "disc hot-swap must preserve WRAM-H without resetting"
    );
    assert_ne!(
        m.bus.cdblock.hirq & hirq::DCHG,
        0,
        "disc hot-swap must latch HIRQ.DCHG"
    );
}

#[test]
fn wasmulator_saturn_bridge_api_matches_web_loader_contract() {
    let mut w = crate::WasmulatorSaturn::new();
    let desc = w.descriptor_json();
    assert!(desc.contains("Sega Saturn"));
    assert!(desc.contains("saturn-bios"));

    w.set_region("pal");
    assert!(w.bridge().machine().effective_is_pal());
    w.set_region("ntsc-u");
    assert!(!w.bridge().machine().effective_is_pal());

    w.set_saturn_cart_slot("ram-1m");
    assert_eq!(w.bridge().machine().bus.backup_cart.cart_id(), 0x5A);

    w.set_saturn_pad_mode("3d-pad");
    assert_eq!(w.bridge().machine().config().pad_mode, SaturnPadMode::Pad3D);

    w.set_saturn_video_options(3, true, true);
    let vj = w.video_options_json();
    assert!(vj.contains("\"internal_scale\":3"));
    assert!(vj.contains("\"mesh_smooth_alpha\":true"));
    assert!(vj.contains("\"deinterlace\":\"bob\""));

    w.set_saturn_config("ntsc-j", "ram-4m", "standard-6btn", 2, false, false, true);
    let cfg = w.bridge().machine().config();
    assert_eq!(cfg.region, SaturnRegion::NtscJ);
    assert_eq!(cfg.cart_slot, SaturnCartSlot::Ram4M);
    assert_eq!(cfg.pad_mode, SaturnPadMode::Standard6Btn);
    assert_eq!(cfg.video.internal_scale, 2);
    assert!(!cfg.video.mesh_smooth_alpha);
    assert!(!cfg.video.deinterlace_bob);
    assert!(cfg.use_wasm_jit);

    w.set_use_wasm_jit(false);
    assert!(!w.bridge().machine().config().use_wasm_jit);

    let int_bup = w.export_media(media_slots::BUP_INTERNAL);
    assert_eq!(int_bup.len(), SATURN_BUP_INT_BYTES);

    // Run a frame through the Hybrid ABI bridge
    let audio_frames = w.run_frame(0.5, true).expect("wasm bridge run_frame");
    assert!(audio_frames > 0);
    assert!(w.gpu_cmd_buffer_len() > 12);
}

#[cfg(feature = "native-jit")]
#[test]
fn same_page_data_write_preserves_subpage_smc_isolation_in_saturn_native_jit() {
    // Master SH-2 executes a hot loop at 0x0600_4000..0x0600_4030 while writing a counter
    // to 0x2600_4800 (SAME 4 KiB WRAM-H page, disjoint 64-byte line!).
    // Per-writer SMC tracking must NOT flush Master's own 4 KiB page coarsely across quanta,
    // preserving 0 false Cranelift SMC invalidations!
    let mut asm = Sh2Asm::new(SATURN_BOOT_ENTRY_PC);
    asm.mov_l_const(2, 0x2600_4800); // same 4 KiB page (page 4) as code at 0x0600_4000!
    asm.mov_imm(3, 0);
    let lp = asm.cur_idx();
    asm.add_imm(3, 1);
    asm.st_l(3, 2);
    asm.mov_imm(4, 120);
    asm.sub_reg(3, 4);
    asm.tst_reg(4, 4);
    asm.bf_to(lp);
    let done = asm.cur_idx();
    asm.sleep();
    asm.bra_to(done);
    asm.nop();
    let bin = asm.finish();

    let mut m = SaturnMachine::new_with_native_jit();
    m.mount_media(
        media_slots::DISC,
        Box::new(MemoryBlockStorage::new_read_only(bin)),
    )
    .expect("mount mixed code+data test bin");

    let mut video = CaptureVideoSink::new();
    let mut audio = CaptureAudioSink::new();
    let mut gpu = GpuCommandBuffer::with_capacity(64 * 1024);
    step_frame(&mut m, &InputFrame::default(), &mut video, &mut audio, &mut gpu);

    assert_eq!(read_wram_h_u32(&m, 0x0600_4800), 120);
    let stats = m.master_native_jit().stats();
    assert!(
        stats.jit_hits > 0,
        "expected hot mixed-page loop to execute in Cranelift native-jit"
    );
    assert_eq!(
        stats.native_cache.smc_invalidations, 0,
        "disjoint same-page data write must incur ZERO false full-page SMC invalidations"
    );
}

#[test]
fn cdblock_reset_selector_esel_scdq_in_pause_cdda_index1_end_and_iso_subdirs() {
    use wasmulator_cdrom_drive::{ISO9660_PVD_LBA, ISO9660_STANDARD_ID, RAW_SECTOR_SIZE, USER_DATA_SIZE};

    // Build a clean-room synthetic ISO with root dir containing `0.BIN` + `TEX/` subdirectory
    // containing `SHIP.TEX` (16 bytes) so we verify `0x48 ESEL`, `SCDQ` in `PAUSE`, and `0x70..=0x74`!
    let mut asm = Sh2Asm::new(SATURN_BOOT_ENTRY_PC);
    let lp = asm.cur_idx();
    asm.sleep();
    asm.bra_to(lp);
    asm.nop();
    let boot_bin = asm.finish();

    let total_secs = 28usize;
    let mut iso = vec![0u8; total_secs * USER_DATA_SIZE];
    // LBA 0: IP.BIN
    iso[0..16].copy_from_slice(b"SEGA SEGASATURN ");
    iso[0x40] = b'U';
    iso[0xF0..0xF4].copy_from_slice(&SATURN_BOOT_ENTRY_PC.to_be_bytes());
    // LBA 16: PVD pointing to Root Dir at LBA 18 (1 sector)
    let pvd = (ISO9660_PVD_LBA as usize) * USER_DATA_SIZE;
    iso[pvd] = 0x01;
    iso[pvd + 1..pvd + 6].copy_from_slice(ISO9660_STANDARD_ID);
    iso[pvd + 6] = 1;
    iso[pvd + 128..130 + pvd].copy_from_slice(&(USER_DATA_SIZE as u16).to_le_bytes());
    // Root directory record in PVD[156..190]
    let rr = pvd + 156;
    iso[rr] = 34;
    iso[rr + 2..rr + 6].copy_from_slice(&18u32.to_le_bytes());
    iso[rr + 6..rr + 10].copy_from_slice(&18u32.to_be_bytes());
    iso[rr + 10..rr + 14].copy_from_slice(&(USER_DATA_SIZE as u32).to_le_bytes());
    iso[rr + 14..rr + 18].copy_from_slice(&(USER_DATA_SIZE as u32).to_be_bytes());
    iso[rr + 25] = 0x02;
    iso[rr + 32] = 1;
    iso[rr + 33] = 0x00;

    let write_iso_rec = |buf: &mut [u8], pos: &mut usize, name: &[u8], lba: u32, size: u32, is_dir: bool| {
        let raw_len = 33 + name.len();
        let rec_len = if (raw_len & 1) == 1 { raw_len + 1 } else { raw_len };
        let o = *pos;
        buf[o] = rec_len as u8;
        buf[o + 2..o + 6].copy_from_slice(&lba.to_le_bytes());
        buf[o + 6..o + 10].copy_from_slice(&lba.to_be_bytes());
        buf[o + 10..o + 14].copy_from_slice(&size.to_le_bytes());
        buf[o + 14..o + 18].copy_from_slice(&size.to_be_bytes());
        buf[o + 25] = if is_dir { 0x02 } else { 0x00 };
        buf[o + 32] = name.len() as u8;
        buf[o + 33..o + 33 + name.len()].copy_from_slice(name);
        *pos += rec_len;
    };

    // LBA 18: Root directory (`.`, `..`, `0.BIN;1` at LBA 20, `TEX` dir at LBA 19)
    let mut rpos = 18 * USER_DATA_SIZE;
    write_iso_rec(&mut iso, &mut rpos, &[0x00], 18, USER_DATA_SIZE as u32, true);
    write_iso_rec(&mut iso, &mut rpos, &[0x01], 18, USER_DATA_SIZE as u32, true);
    write_iso_rec(&mut iso, &mut rpos, b"0.BIN;1", 20, boot_bin.len() as u32, false);
    write_iso_rec(&mut iso, &mut rpos, b"TEX", 19, USER_DATA_SIZE as u32, true);

    // LBA 19: `TEX/` subdirectory (`.`, `..`, `SHIP.TEX;1` at LBA 22, 16 bytes)
    let mut spos = 19 * USER_DATA_SIZE;
    write_iso_rec(&mut iso, &mut spos, &[0x00], 19, USER_DATA_SIZE as u32, true);
    write_iso_rec(&mut iso, &mut spos, &[0x01], 18, USER_DATA_SIZE as u32, true);
    write_iso_rec(&mut iso, &mut spos, b"SHIP.TEX;1", 22, 16, false);

    // LBA 20: 0.BIN, LBA 22: SHIP.TEX payload
    iso[20 * USER_DATA_SIZE..20 * USER_DATA_SIZE + boot_bin.len()].copy_from_slice(&boot_bin);
    iso[22 * USER_DATA_SIZE..22 * USER_DATA_SIZE + 16].copy_from_slice(b"SATURN_TEX_DATA!");

    let mut m = SaturnMachine::new();
    m.mount_media(
        media_slots::DISC,
        Box::new(MemoryBlockStorage::new_read_only(iso)),
    )
    .expect("mount subdir ISO");

    // 1. P0-1: Command 0x48 (Reset Selector) MUST assert HIRQ.ESEL (0x0040), NOT EFLS!
    m.bus.write_u16_phys(0x0589_0000 + cd_reg::HIRQ, 0x0000);
    m.bus.write_u16_phys(0x0589_0000 + cd_reg::CR1, 0x4800);
    m.bus.write_u16_phys(0x0589_0000 + cd_reg::CR2, 0x0000);
    m.bus.write_u16_phys(0x0589_0000 + cd_reg::CR3, 0x0000);
    m.bus.write_u16_phys(0x0589_0000 + cd_reg::CR4, 0x0000);
    assert_ne!(m.bus.cdblock.hirq & hirq::ESEL, 0, "0x48 must set HIRQ.ESEL");
    assert_eq!(m.bus.cdblock.hirq & hirq::EFLS, 0, "0x48 must NOT set HIRQ.EFLS");

    // 2. P0-5: Periodic HIRQ.SCDQ (0x0400) asserted even in PAUSE mode when disc mounted!
    assert_eq!(m.bus.cdblock.status, cd_status::PAUSE);
    m.bus.write_u16_phys(0x0589_0000 + cd_reg::HIRQ, !hirq::SCDQ);
    assert_eq!(m.bus.cdblock.hirq & hirq::SCDQ, 0);
    m.bus.cdblock.step_data_frame(false);
    assert_ne!(
        m.bus.cdblock.hirq & hirq::SCDQ,
        0,
        "SCDQ must assert periodically in PAUSE mode"
    );

    // 3. P2-3: ISO9660 subdirectory navigation (`0x70 ChgDir`, `0x71 ReadDir`, `0x72`, `0x73`)
    // Root has fid 0=`.`, 1=`..`, 2=`0.BIN`, 3=`TEX`
    m.bus.write_u16_phys(0x0589_0000 + cd_reg::CR1, 0x7200);
    m.bus.write_u16_phys(0x0589_0000 + cd_reg::CR4, 0x0000);
    assert_eq!(m.bus.cdblock.cr[1], 2, "root has 2 children (0.BIN + TEX)");
    assert_eq!(m.bus.cdblock.cr[3], 2, "first file fid = 2");

    // ChgDir into `TEX` (fid = 3)
    m.bus.write_u16_phys(0x0589_0000 + cd_reg::CR1, 0x7000);
    m.bus.write_u16_phys(0x0589_0000 + cd_reg::CR3, 0x0000);
    m.bus.write_u16_phys(0x0589_0000 + cd_reg::CR4, 0x0003);
    // ReadDir (0x71) must keep active directory = `TEX` (NOT reset to root!)
    m.bus.write_u16_phys(0x0589_0000 + cd_reg::CR1, 0x7100);
    m.bus.write_u16_phys(0x0589_0000 + cd_reg::CR3, 0x0000);
    m.bus.write_u16_phys(0x0589_0000 + cd_reg::CR4, 0x0000);
    // GetFileSystemScope -> 1 child (`SHIP.TEX`)
    m.bus.write_u16_phys(0x0589_0000 + cd_reg::CR1, 0x7200);
    m.bus.write_u16_phys(0x0589_0000 + cd_reg::CR4, 0x0000);
    assert_eq!(m.bus.cdblock.cr[1], 1, "TEX subdir has 1 file (SHIP.TEX)");
    // GetFileInfo(fid = 2) -> FAD = 22 + 150 = 172, size = 16
    m.bus.write_u16_phys(0x0589_0000 + cd_reg::CR1, 0x7300);
    m.bus.write_u16_phys(0x0589_0000 + cd_reg::CR3, 0x0000);
    m.bus.write_u16_phys(0x0589_0000 + cd_reg::CR4, 0x0002);
    assert_eq!(m.bus.read_u32_phys(0x0580_0000), 22 + 150, "SHIP.TEX FAD");
    assert_eq!(m.bus.read_u32_phys(0x0580_0000), 16, "SHIP.TEX size");

    // 4. P1-1: Track-mode CD-DA with PREGAP 00:02:00 uses `index1_lba` and `end_lba`!
    let (_base_cue, trk1, mut trk2) =
        build_synthetic_saturn_cue_and_tracks("CDDA PREGAP TEST", "U", &boot_bin, 12);
    // Ensure loud audio payload across Track 2
    for i in (0..trk2.len()).step_by(4) {
        let sample: i16 = if ((i / 4) & 32) == 0 { 16_000 } else { -16_000 };
        let le = sample.to_le_bytes();
        trk2[i] = le[0];
        trk2[i + 1] = le[1];
        trk2[i + 2] = le[0];
        trk2[i + 3] = le[1];
    }
    let cue_pregap = "FILE \"track01.bin\" BINARY\n  TRACK 01 MODE1/2352\n    INDEX 01 00:00:00\n    POSTGAP 00:02:00\nFILE \"track02.bin\" BINARY\n  TRACK 02 AUDIO\n    PREGAP 00:02:00\n    INDEX 01 00:00:00\n";
    let mut mc = SaturnMachine::new();
    mc.mount_cue_track("track01.bin", trk1);
    mc.mount_cue_track("track02.bin", trk2);
    mc.load_cue_manifest(cue_pregap).expect("mount pregap cue");

    let (t2_start, t2_idx1, t2_end) = {
        let disc = mc.bus.cdblock.tray.active_disc().expect("active disc");
        let t2 = disc.toc().track(2).expect("track 2");
        (t2.start_lba, t2.index1_lba, t2.end_lba)
    };
    assert_eq!(t2_idx1, t2_start + 150, "Track 2 has 150-sector virtual pregap");
    assert_eq!(t2_end, t2_idx1 + 12, "Track 2 has 12 backed audio sectors");

    // GetToc reports Track 2 FAD at INDEX 01 (`index1_lba + 150`), NOT virtual pregap `start_lba + 150`!
    mc.bus.write_u16_phys(0x0589_0000 + cd_reg::CR1, 0x0200);
    mc.bus.write_u16_phys(0x0589_0000 + cd_reg::CR4, 0x0000);
    let _t1_toc = mc.bus.read_u32_phys(0x0580_0000);
    let t2_toc = mc.bus.read_u32_phys(0x0580_0000);
    assert_eq!(
        t2_toc,
        (0x01u32 << 24) | (t2_idx1 + 150),
        "TOC Track 2 must report INDEX 01 FAD"
    );
    mc.bus.write_u16_phys(0x0589_0000 + cd_reg::CR1, 0x0600);
    mc.bus.write_u16_phys(0x0589_0000 + cd_reg::CR4, 0x0000);

    // PlayDisc Track 2 Index 1 (0x0201) -> Track 2 Index 99 (0x0263)
    mc.bus.scsp.write_reg_u16(0x400, 0x000F);
    mc.bus.scsp.write_reg_u16(16 * 0x20 + 0x16, 0x00E0);
    mc.bus.scsp.write_reg_u16(17 * 0x20 + 0x16, 0x00E0);
    mc.bus.write_u16_phys(0x0589_0000 + cd_reg::CR1, 0x1000);
    mc.bus.write_u16_phys(0x0589_0000 + cd_reg::CR2, 0x0201);
    mc.bus.write_u16_phys(0x0589_0000 + cd_reg::CR3, 0x0F00);
    mc.bus.write_u16_phys(0x0589_0000 + cd_reg::CR4, 0x0263);
    assert_eq!(mc.bus.cdblock.start_fad, t2_idx1 + 150);
    assert_eq!(mc.bus.cdblock.end_fad, t2_end + 150);
    assert!(mc.bus.cdblock.cdda_playing);
    let mut video = CaptureVideoSink::new();
    let mut audio = CaptureAudioSink::new();
    let mut gpu = GpuCommandBuffer::with_capacity(64 * 1024);
    step_frame(&mut mc, &InputFrame::default(), &mut video, &mut audio, &mut gpu);
    assert!(
        audio.peak_abs() > 0.1,
        "Track 2 INDEX 01..99 CD-DA must play loud audio, peak={}",
        audio.peak_abs()
    );
    let _ = RAW_SECTOR_SIZE;
}

#[test]
fn hle_bios_vectors_shadows_scu_trampoline_bup_dir_and_cache_coherence() {
    use crate::hle_bios::{scu_trampoline_addr, SATURN_SLAVE_ENTRY_MAILBOX};

    assert_eq!(SATURN_SLAVE_ENTRY_MAILBOX, 0x0600_0250);

    // Guest program that:
    //  1. Enables Master SH-2 4 KiB data cache (`CCR = 0x11`) and pre-warms cache lines at
    //     `0x0600_0354` (BUP_LIB_ADDR), `0x0602_0600` (BupDir), `0x0602_0700` (read buffer)
    //  2. Calls `SYS_CHGUIPR` (`*(u32*)0x0600_0280`) with a 32-entry table
    //  3. Writes sentinel `0x0600_9999` to `0x0600_0250`, calls `SYS_SETSCUIM` (`0xFFFF_FFFE`),
    //     verifying `0x0600_0250` is untouched and `0x0600_0348` reflects new SCU IMS!
    //  4. Calls `SYS_CHGSYSCK(0)` -> verifies `*(u32*)0x0600_0324 == 0`!
    //  5. Calls `BUP_Init` (`*(u32*)0x0600_0358`), reads `*(u32*)0x0600_0354` via CACHED address,
    //     writes file `"HELLO_FILE"` with `"HELLO WORLD!"` via `BUP_Write` (`lib+16`),
    //     queries it via `BUP_Dir` (`lib+28`) into cached `0x0602_0600`, reads it via `BUP_Read`
    //     (`lib+20`) into cached `0x0602_0700`!
    //  6. Registers an `RTS`-terminated VBlank-In C handler via `SYS_SETSCUINT(0x40, fn)`,
    //     lowers `SR.IMASK = 0`, sleeps for VBlank, and records `SR` after VBlank returns!
    let mut bin = vec![0u8; 0x1000];
    let handler_pc = SATURN_BOOT_ENTRY_PC + 0x0400;

    // RTS-terminated C handler at `handler_pc`: clobbers R0..R7, PR (implicitly via inner work),
    // MACH, MACL, increments `0x2602_0800`, then exits via `RTS; NOP` (NOT `RTE`!).
    let mut h = Sh2Asm::new(handler_pc);
    h.mov_l_const(0, 0x2602_0800);
    h.ld_l(0, 1);
    h.add_imm(1, 1);
    h.st_l(1, 0);
    // Clobber volatile registers R0..R7 + MACH/MACL to prove trampoline saves & restores them!
    h.mov_l_const(0, 0xDEAD_0000);
    h.mov_l_const(1, 0xDEAD_0001);
    h.mov_l_const(2, 0xDEAD_0002);
    h.mov_l_const(3, 0xDEAD_0003);
    h.mov_l_const(4, 0xDEAD_0004);
    h.mov_l_const(5, 0xDEAD_0005);
    h.mov_l_const(6, 0xDEAD_0006);
    h.mov_l_const(7, 0xDEAD_0007);
    h.emit(0x400A); // LDS R0, MACH
    h.emit(0x411A); // LDS R1, MACL
    h.rts();
    h.nop();
    let h_bytes = h.finish();
    bin[0x0400..0x0400 + h_bytes.len()].copy_from_slice(&h_bytes);

    let mut asm = Sh2Asm::new(SATURN_BOOT_ENTRY_PC);
    // 1. Enable Master SH-2 4 KiB data cache (`CCR = 0x11` = CP | CE)
    asm.write8(0xFFFF_FE92, 0x11);
    // Pre-warm cache lines with initial zeros BEFORE syscalls mutate them!
    asm.mov_l_const(0, 0x0600_0354);
    asm.ld_l(0, 1);
    asm.mov_l_const(0, 0x0602_0600);
    asm.ld_l(0, 1);
    asm.mov_l_const(0, 0x0602_061C);
    asm.ld_l(0, 1);
    asm.mov_l_const(0, 0x0602_0700);
    asm.ld_l(0, 1);

    // 2. Call SYS_CHGUIPR (`*(u32*)0x0600_0280`) with table at `0x0602_0500`
    asm.write32(0x0602_0500, 0x0000_E1FB);
    asm.mov_l_const(0, 0x0600_0280);
    asm.ld_l(0, 1);
    asm.mov_l_const(4, 0x0602_0500);
    asm.jsr(1);
    asm.nop();

    // 3. Write sentinel to Slave mailbox `0x0600_0250`, call `SYS_SETSCUIM(0xFFFF_FFFE)`
    asm.write32(0x0600_0250, 0x0600_9999);
    asm.mov_l_const(0, 0x0600_0340);
    asm.ld_l(0, 1);
    asm.mov_l_const(4, 0xFFFF_FFFE);
    asm.jsr(1);
    asm.nop();
    // Read cached `SYS_GETSCUIM` (`0x0600_0348`) -> save to `0x2602_0810`
    asm.mov_l_const(0, 0x0600_0348);
    asm.ld_l(0, 1);
    asm.mov_l_const(2, 0x2602_0810);
    asm.st_l(1, 2);

    // 4. Call `SYS_CHGSYSCK(0)` -> read cached `0x0600_0324` -> save to `0x2602_0814`
    asm.mov_l_const(0, 0x0600_0320);
    asm.ld_l(0, 1);
    asm.mov_imm(4, 0);
    asm.jsr(1);
    asm.nop();
    asm.mov_l_const(0, 0x0600_0324);
    asm.ld_l(0, 1);
    asm.mov_l_const(2, 0x2602_0814);
    asm.st_l(1, 2);

    asm.flush_literal_pool();

    // 5. Call `BUP_Init(0x0602_0200, 0x0602_0300, 0x0602_0400)` via `0x0600_0358`
    asm.mov_l_const(0, 0x0600_0358);
    asm.ld_l(0, 1);
    asm.mov_l_const(4, 0x0602_0200);
    asm.mov_l_const(5, 0x0602_0300);
    asm.mov_l_const(6, 0x0602_0400);
    asm.jsr(1);
    asm.nop();
    // Read `BUP_LIB_ADDRESS` from CACHED `0x0600_0354` (must NOT be stale 0!) -> save to `0x2602_0818`
    asm.mov_l_const(0, 0x0600_0354);
    asm.ld_l(0, 8);
    asm.mov_l_const(2, 0x2602_0818);
    asm.st_l(8, 2);

    // Prepare BupDir input at `0x0602_0580` (`"TEST_SAVE"`, comment `"HI"`, lang=1, date=100, size=12)
    // and payload `"HELLO WORLD!"` at `0x0602_05C0`
    asm.write32(0x0602_0580, u32::from_be_bytes(*b"TEST"));
    asm.write32(0x0602_0584, u32::from_be_bytes(*b"_SAV"));
    asm.write32(0x0602_0588, u32::from_be_bytes(*b"E\0\0\0"));
    asm.write32(0x0602_058C, u32::from_be_bytes(*b"HI\0\0"));
    asm.write8(0x0602_0597, 1);
    asm.write32(0x0602_0598, 100);
    asm.write32(0x0602_059C, 12);
    asm.write32(0x0602_05C0, u32::from_be_bytes(*b"HELL"));
    asm.write32(0x0602_05C4, u32::from_be_bytes(*b"O WO"));
    asm.write32(0x0602_05C8, u32::from_be_bytes(*b"RLD!"));

    asm.flush_literal_pool();

    // Call `BUP_Write(0, 0x0602_0580, 0x0602_05C0, 0)` via `*(u32*)(lib + 16)`
    asm.ld_l_disp(8, 4, 1); // offset +16
    asm.mov_imm(4, 0);
    asm.mov_l_const(5, 0x0602_0580);
    asm.mov_l_const(6, 0x0602_05C0);
    asm.mov_imm(7, 0);
    asm.jsr(1);
    asm.nop();

    // Call `BUP_Dir(0, "TEST_SAVE", 1, 0x0602_0600)` via `*(u32*)(lib + 28)`
    asm.ld_l_disp(8, 7, 1); // offset +28
    asm.mov_imm(4, 0);
    asm.mov_l_const(5, 0x0602_0580);
    asm.mov_imm(6, 1);
    asm.mov_l_const(7, 0x0602_0600);
    asm.jsr(1);
    asm.nop();
    asm.mov_l_const(2, 0x2602_081C);
    asm.st_l(0, 2); // BUP_Dir return count (must be 1!)
    // Read CACHED `dir.datasize` at `0x0602_061C` (must be 12, NOT stale 0!)
    asm.mov_l_const(0, 0x0602_061C);
    asm.ld_l(0, 1);
    asm.mov_l_const(2, 0x2602_0820);
    asm.st_l(1, 2);

    // Call `BUP_Read(0, "TEST_SAVE", 0x0602_0700)` via `*(u32*)(lib + 20)`
    asm.ld_l_disp(8, 5, 1); // offset +20
    asm.mov_imm(4, 0);
    asm.mov_l_const(5, 0x0602_0580);
    asm.mov_l_const(6, 0x0602_0700);
    asm.jsr(1);
    asm.nop();
    // Read CACHED `"HELL"` at `0x0602_0700` (must NOT be stale 0!)
    asm.mov_l_const(0, 0x0602_0700);
    asm.ld_l(0, 1);
    asm.mov_l_const(2, 0x2602_0824);
    asm.st_l(1, 2);

    asm.flush_literal_pool();

    // 6. Register RTS-terminated handler via `SYS_SETSCUINT(0x40, handler_pc)`
    asm.mov_l_const(0, 0x0600_0300);
    asm.ld_l(0, 1);
    asm.mov_imm(4, 0x40);
    asm.mov_l_const(5, handler_pc);
    asm.jsr(1);
    asm.nop();
    // Query `SYS_GETSCUINT(0x40)` -> save to `0x2602_0828`
    asm.mov_l_const(0, 0x0600_0304);
    asm.ld_l(0, 1);
    asm.mov_imm(4, 0x40);
    asm.jsr(1);
    asm.nop();
    asm.mov_l_const(2, 0x2602_0828);
    asm.st_l(0, 2);

    // Lower SR.IMASK = 0, keep canary in R4..R7, wait for >= 2 VBlank interrupts!
    asm.mov_imm(0, 0);
    asm.ldc_sr(0);
    asm.mov_l_const(4, 0x1111_2222);
    asm.mov_l_const(5, 0x3333_4444);
    let wait = asm.cur_idx();
    asm.sleep();
    // After waking from VBlank trampoline, record current SR (must still have IMASK==0!) & canary R4!
    asm.emit(0x0002); // STC SR, R0
    asm.mov_l_const(2, 0x2602_082C);
    asm.st_l(0, 2);
    asm.mov_l_const(2, 0x2602_0830);
    asm.st_l(4, 2);
    asm.bra_to(wait);
    asm.nop();

    let main_bytes = asm.finish();
    assert!(main_bytes.len() <= 0x0400);
    bin[..main_bytes.len()].copy_from_slice(&main_bytes);

    let mut m = SaturnMachine::new();
    m.mount_media(
        media_slots::DISC,
        Box::new(MemoryBlockStorage::new_read_only(bin)),
    )
    .expect("mount HLE BIOS test bin");
    let mut video = CaptureVideoSink::new();
    let mut audio = CaptureAudioSink::new();
    let mut gpu = GpuCommandBuffer::with_capacity(64 * 1024);
    for _ in 0..3 {
        step_frame(&mut m, &InputFrame::default(), &mut video, &mut audio, &mut gpu);
    }

    assert_eq!(m.bus.hle_bios.scu_uipr[0], 0x0000_E1FB, "SYS_CHGUIPR loaded table");
    assert_eq!(
        read_wram_h_u32(&m, 0x0600_0250),
        0x0600_9999,
        "SYS_SETSCUIM must NEVER overwrite Slave mailbox 0x0600_0250"
    );
    assert_eq!(read_wram_h_u32(&m, 0x0602_0810), 0xFFFF_BFFE, "SYS_GETSCUIM shadow at 0x0600_0348");
    assert_eq!(read_wram_h_u32(&m, 0x0602_0814), 0, "SYS_GETSYSCK shadow at 0x0600_0324 = 0 (26 MHz)");
    assert_eq!(read_wram_h_u32(&m, 0x0602_0818), 0x0602_0200, "cached BUP_LIB_ADDRESS coherent");
    assert_eq!(read_wram_h_u32(&m, 0x0602_081C), 1, "BUP_Dir matched 1 file");
    assert_eq!(read_wram_h_u32(&m, 0x0602_0820), 12, "cached BupDir.datasize == 12");
    assert_eq!(
        read_wram_h_u32(&m, 0x0602_0824),
        u32::from_be_bytes(*b"HELL"),
        "cached BUP_Read buffer coherent"
    );
    assert_eq!(read_wram_h_u32(&m, 0x0602_0828), handler_pc, "SYS_GETSCUINT returns user handler");
    assert_eq!(
        read_wram_h_u32(&m, 0x0600_0100),
        scu_trampoline_addr(0x40),
        "VBR[0x40] holds BIOS SCU trampoline"
    );
    assert!(
        read_wram_h_u32(&m, 0x0602_0800) >= 2,
        "RTS-terminated VBlank handler fired >= 2 frames without deadlocking SR.IMASK!"
    );
    assert_eq!(
        read_wram_h_u32(&m, 0x0602_082C) & 0xF0,
        0,
        "SR.IMASK must remain 0 after RTE from SCU trampoline"
    );
    assert_eq!(
        read_wram_h_u32(&m, 0x0602_0830),
        0x1111_2222,
        "SCU trampoline must restore caller-saved R4 across clobbering handler"
    );
}

#[test]
fn smpc_intback_pde_bit5_pdl_bit6_and_alternating_00_80_continue() {
    let mut m = SaturnMachine::new();
    let mut input = InputFrame::default();
    input.pad_buttons[0] = button_bits::A | button_bits::C_RIGHT | button_bits::START;
    m.bus.smpc.update_input(&input);

    // Frame 1: Status + Peripheral INTBACK (`IREG0=0x01, IREG1=0x0A, IREG2=0xF0`)
    m.bus.write_u8_phys(0x0010_0000 + smpc_reg::IREG0, 0x01);
    m.bus.write_u8_phys(0x0010_0000 + smpc_reg::IREG1, 0x0A);
    m.bus.write_u8_phys(0x0010_0000 + smpc_reg::IREG2, 0xF0);
    m.bus.write_u8_phys(0x0010_0000 + smpc_reg::COMREG, smpc_cmd::INTBACK);
    // Status phase MUST assert PDE bit 5 (0x20) + PDL bit 6 (0x40) => SR == 0x60!
    assert_eq!(m.bus.read_u8_phys(0x0010_0000 + smpc_reg::SR), 0x60);

    // First continue via `IREG0 = 0x80` -> emits chunk 1 with PDL bit 6 (0x40) + bit 7 (0x80) => SR == 0xC0!
    m.bus.write_u8_phys(0x0010_0000 + smpc_reg::IREG0, 0x80);
    assert_eq!(m.bus.read_u8_phys(0x0010_0000 + smpc_reg::SR), 0xC0);
    assert_eq!(m.bus.read_u8_phys(0x0010_0000 + smpc_reg::OREG0), 0xF1);
    assert_eq!(m.bus.read_u8_phys(0x0010_0000 + smpc_reg::OREG0 + 2), 0x02);
    let d0 = m.bus.read_u8_phys(0x0010_0000 + smpc_reg::OREG0 + 4);
    assert_eq!(d0 & 0x0E, 0, "START(3), A(2), C(1) all active-low");

    // Frame 2: Switch to 3D Pad + issue INTBACK, then continue via ALTERNATING `IREG0 = 0x00`!
    m.set_pad_mode(SaturnPadMode::Pad3D);
    let mut in3d = InputFrame::default();
    in3d.pad_axes[0] = [30_000, -30_000, 0, 0, 20_000, 32_767];
    m.bus.smpc.update_input(&in3d);
    m.bus.write_u8_phys(0x0010_0000 + smpc_reg::IREG0, 0x01);
    m.bus.write_u8_phys(0x0010_0000 + smpc_reg::IREG1, 0x0A);
    m.bus.write_u8_phys(0x0010_0000 + smpc_reg::IREG2, 0xF0);
    m.bus.write_u8_phys(0x0010_0000 + smpc_reg::COMREG, smpc_cmd::INTBACK);
    assert_eq!(m.bus.read_u8_phys(0x0010_0000 + smpc_reg::SR), 0x60);

    // Alternating 0x00 continue write MUST advance to peripheral data!
    m.bus.write_u8_phys(0x0010_0000 + smpc_reg::IREG0, 0x00);
    assert_eq!(m.bus.read_u8_phys(0x0010_0000 + smpc_reg::SR), 0xC0);
    assert_eq!(m.bus.read_u8_phys(0x0010_0000 + smpc_reg::OREG0 + 2), 0x16);
    assert!(m.bus.read_u8_phys(0x0010_0000 + smpc_reg::OREG0 + 8) > 220, "3D Pad LX");
    assert!(m.bus.read_u8_phys(0x0010_0000 + smpc_reg::OREG0 + 10) < 40, "3D Pad LY");
    assert_eq!(m.bus.read_u8_phys(0x0010_0000 + smpc_reg::OREG0 + 12), 255, "3D Pad RT");
}

#[test]
fn scu_dsp_alu_d1_parallel_btm_delay_dma_stride_and_scu_dma_step2_indirect_300() {
    let mut m = SaturnMachine::new();

    // 1. SCU DSP: `AD2 ; CLR A ; MOV ALH, MC3` reads AD2 ALU output (NOT post-CLR-A zero!),
    //    `BTM` executes 1-instruction delay slot on every loop iteration, and `DMA RAM->D0`
    //    with `add_code = 2` (`+4` bytes) writes contiguous 32-bit dwords!
    // Program computes 2 iterations of `0x0003_0000 + 0x0004_0000 = 0x0007_0000` (ALH = 7),
    // saving 2 words into MD3[0..2] via BTM + delay slot, then DMA RAM->D0 (`add_code=2`) to 0x0602_2000!
    let prog: [u32; 12] = [
        (0b10 << 30) | (10 << 26) | 1,                                   // 0: MVI #1, LOP (2 iters)
        (0b10 << 30) | (11 << 26) | 3,                                   // 1: MVI #3, TOP
        (1 << 12) | (15 << 8),                                           // 2: MOV #0, CT3
        (0b10 << 30) | (4 << 26) | 0x0003_0000,                          // 3: MVI #0x30000, RX (loop top)
        (0b10 << 30) | (5 << 26) | 0x0004_0000,                          // 4: MVI #0x40000, PL
        (1 << 12) | (12 << 8),                                           // 5: MOV #0, CT0
        (0b10 << 30) | 0x0003_0000,                                      // 6: MVI #0x30000, MC0
        (1 << 12) | (12 << 8),                                           // 7: MOV #0, CT0
        (3 << 17),                                                       // 8: MOV M0, A (AC = 0x30000)
        0xE000_0000,                                                     // 9: BTM (loops back to 3 after delay slot 10!)
        (6 << 26) | (1 << 17) | (3 << 12) | (3 << 8) | 10,               // 10 (delay): AD2 ; CLR A ; MOV ALH, MC3
        (0b1111 << 28),                                                  // 11: END
    ];
    m.bus.write_u32_phys(0x05FE_0000 + scu_reg::PPAF, 0x0000_8000);
    for w in prog {
        m.bus.write_u32_phys(0x05FE_0000 + scu_reg::PPD, w);
    }
    m.bus.write_u32_phys(0x05FE_0000 + scu_reg::PPAF, 0x0001_8000);
    m.bus.service_scu(64);
    assert_eq!(m.bus.scu.dsp.data_ram[3][0], 7, "iter 0 AD2+CLR A+MOV ALH");
    assert_eq!(m.bus.scu.dsp.data_ram[3][1], 7, "iter 1 BTM delay slot wrote MD3[1]");
    assert_eq!(m.bus.scu.dsp.ac, 0, "CLR A cleared AC after ALH read ALU output");

    // Verify SCU DSP DMA RAM->D0 with `add_code = 2` writes contiguous +4B dwords (NOT +8B)!
    m.bus.scu.dsp.data_ram[3][0] = 0xAAAA_0001;
    m.bus.scu.dsp.data_ram[3][1] = 0xBBBB_0002;
    m.bus.scu.dsp.data_ram[3][2] = 0xCCCC_0003;
    let dma_prog: [u32; 4] = [
        (0b10 << 30) | (7 << 26) | (0x0602_2000 >> 2),                   // MVI WA0
        (1 << 12) | (15 << 8),                                           // MOV #0, CT3
        (0b1100 << 28) | (2 << 15) | (1 << 12) | (3 << 8) | 3,           // DMA add=2 (+4B) RAM->D0 MD3, #3
        (0b1111 << 28),                                                  // END
    ];
    m.bus.write_u32_phys(0x05FE_0000 + scu_reg::PPAF, 0x0000_8000);
    for w in dma_prog {
        m.bus.write_u32_phys(0x05FE_0000 + scu_reg::PPD, w);
    }
    m.bus.write_u32_phys(0x05FE_0000 + scu_reg::PPAF, 0x0001_8000);
    m.bus.service_scu(16);
    assert_eq!(m.bus.read_u32_phys(0x0602_2000), 0xAAAA_0001);
    assert_eq!(m.bus.read_u32_phys(0x0602_2004), 0xBBBB_0002);
    assert_eq!(m.bus.read_u32_phys(0x0602_2008), 0xCCCC_0003);
    assert_eq!(m.bus.read_u32_phys(0x0602_200C), 0, "must not overflow past 3 dwords");

    // 2. P2-2: SCU DMA `write_step == 2` (`DnAD = 0x0101`) to WRAM-L (non-B-Bus) must NOT clobber words!
    for i in 0..8u32 {
        m.bus
            .write_u16_phys(0x0602_3000 + i * 2, 0x1000 + i as u16);
    }
    m.bus.write_u32_phys(0x05FE_0000 + scu_reg::D0R, 0x0602_3000);
    m.bus.write_u32_phys(0x05FE_0000 + scu_reg::D0W, 0x0023_0000);
    m.bus.write_u32_phys(0x05FE_0000 + scu_reg::D0C, 16);
    m.bus.write_u32_phys(0x05FE_0000 + scu_reg::D0AD, 0x0101); // read +4, write +2
    m.bus
        .write_u32_phys(0x05FE_0000 + scu_reg::D0MD, u32::from(dma_factor::IMMEDIATE));
    m.bus.write_u32_phys(0x05FE_0000 + scu_reg::D0EN, 0x0101);
    m.bus.service_scu(0);
    for i in 0..8u32 {
        assert_eq!(
            m.bus.read_u16_phys(0x0023_0000 + i * 2),
            0x1000 + i as u16,
            "WRAM-L write_step==2 mismatch at halfword {i}"
        );
    }

    // 3. SCU Indirect DMA with 300 entries (> 256) completes every entry cleanly!
    for i in 0..300u32 {
        let src = 0x0603_0000 + i * 4;
        let dst = 0x0024_0000 + i * 4;
        let tbl = 0x0604_0000 + i * 12;
        m.bus.write_u32_phys(src, 0x5A00_0000 | i);
        m.bus.write_u32_phys(tbl, 4);
        m.bus.write_u32_phys(tbl + 4, dst);
        m.bus
            .write_u32_phys(tbl + 8, src | if i == 299 { 0x8000_0000 } else { 0 });
    }
    m.bus.write_u32_phys(0x05FE_0000 + scu_reg::D0W, 0x0604_0000);
    m.bus.write_u32_phys(0x05FE_0000 + scu_reg::D0AD, 0x0102);
    m.bus.write_u32_phys(
        0x05FE_0000 + scu_reg::D0MD,
        0x0100_0000 | u32::from(dma_factor::IMMEDIATE),
    );
    m.bus.write_u32_phys(0x05FE_0000 + scu_reg::D0EN, 0x0101);
    m.bus.service_scu(0);
    assert_eq!(m.bus.read_u32_phys(0x0024_0000), 0x5A00_0000);
    assert_eq!(m.bus.read_u32_phys(0x0024_0000 + 256 * 4), 0x5A00_0100);
    assert_eq!(m.bus.read_u32_phys(0x0024_0000 + 299 * 4), 0x5A00_012B);
}

#[test]
fn raw_cue_rejected_wasm_cue_manifest_builtin_smoke_spctl_and_cart_slot_auto() {
    use crate::backup_cart::format_backup_ram;
    use crate::loader::{looks_like_cue_sheet, open_auto_media};

    // 1. P0-1 (#521): Raw ASCII `.cue` sheet MUST be rejected instead of executing as FlatBin!
    let raw_cue = b"FILE \"game.bin\" BINARY\n  TRACK 01 MODE1/2352\n    INDEX 01 00:00:00\n";
    assert!(looks_like_cue_sheet(raw_cue));
    let err = open_auto_media(Box::new(MemoryBlockStorage::new_read_only(raw_cue.to_vec())));
    assert!(err.is_err(), "raw .cue text must fail open_auto_media");

    let mut m_rej = SaturnMachine::new();
    let mount_err = m_rej.mount_media(
        media_slots::DISC,
        Box::new(MemoryBlockStorage::new_read_only(raw_cue.to_vec())),
    );
    assert!(mount_err.is_err(), "mount_media(DISC, raw .cue) must return Err");

    // 2. P0-1 (#521): `WasmulatorSaturn::mount_cue_track` + `load_cue_manifest` boots multi-track `.cue`
    //    (and tolerates missing optional WAVE audio track while rejecting missing data tracks)!
    let mut asm = Sh2Asm::new(SATURN_BOOT_ENTRY_PC);
    asm.write32(0x2603_1000, 0xC0DE_CAFE);
    let lp = asm.cur_idx();
    asm.sleep();
    asm.bra_to(lp);
    asm.nop();
    let boot_bin = asm.finish();
    let (cue, trk1, trk2) =
        build_synthetic_saturn_cue_and_tracks("WASM CUE API", "U", &boot_bin, 4);

    let mut w = crate::WasmulatorSaturn::new();
    w.mount_cue_track("track01.bin", &trk1);
    w.mount_cue_track("track02.bin", &trk2);
    w.load_cue_manifest(&cue).expect("WasmulatorSaturn load_cue_manifest");
    w.run_frame(0.5, true).expect("run_frame after load_cue_manifest");
    assert_eq!(
        read_wram_h_u32(w.bridge().machine(), 0x0603_1000),
        0xC0DE_CAFE
    );

    // Optional missing WAVE audio track succeeds when Track 01 data track is staged
    let cue_missing_wav = "FILE \"track01.bin\" BINARY\n  TRACK 01 MODE1/2352\n    INDEX 01 00:00:00\nFILE \"02_MISSING.WAV\" WAVE\n  TRACK 02 AUDIO\n    INDEX 01 00:00:00\n";
    let mut mw = SaturnMachine::new();
    mw.mount_cue_track("track01.bin", trk1);
    mw.load_cue_manifest(cue_missing_wav)
        .expect("missing optional audio WAV should substitute silent audio");

    // 3. P1-2 (#521): `BuiltInSmoke` sets VDP2 SPCTL.SPCLMD (0x0020) + PRISA/PRISB so BOTH VDP1
    //    quads render in SW FB!
    let mut ms = SaturnMachine::new();
    let mut video = CaptureVideoSink::new();
    let mut audio = CaptureAudioSink::new();
    let mut gpu = GpuCommandBuffer::with_capacity(64 * 1024);
    for _ in 0..3 {
        step_frame(&mut ms, &InputFrame::default(), &mut video, &mut audio, &mut gpu);
    }
    assert_eq!(ms.bus.vdp.vdp2.reg(0xE0) & 0x0020, 0x0020, "SPCTL.SPCLMD enabled");
    assert_ne!(ms.bus.vdp.vdp2.reg(0xF0), 0, "PRISA non-zero");
    assert_ne!(ms.bus.vdp.vdp2.reg(0xF2), 0, "PRISB non-zero");

    // 4. P2-1 (#521): `CartSlot::Auto` must NOT let empty / all-zero / blank-formatted `cart_bup`
    //    override `disc_cart_hint` or the default 4 MiB RAM Cart!
    let mut ma = SaturnMachine::new();
    assert_eq!(ma.bus.backup_cart.active_cart, SaturnCartSlot::Ram4M);
    // Mount 0-byte OPFS cart backup -> must remain Ram4M!
    ma.mount_media(
        media_slots::BUP_CART,
        Box::new(MemoryBlockStorage::new_writable(Vec::new())),
    )
    .expect("mount empty cart bup");
    assert_eq!(ma.bus.backup_cart.active_cart, SaturnCartSlot::Ram4M);
    // Mount 512 KiB all-zero cart backup -> must remain Ram4M!
    ma.mount_media(
        media_slots::BUP_CART,
        Box::new(MemoryBlockStorage::new_writable(vec![0u8; SATURN_BUP_CART_512K_BYTES])),
    )
    .expect("mount zero cart bup");
    assert_eq!(ma.bus.backup_cart.active_cart, SaturnCartSlot::Ram4M);
    // Mount freshly formatted blank 512 KiB cart backup (0 files) -> must remain Ram4M!
    let mut blank_fmt = vec![0u8; SATURN_BUP_CART_512K_BYTES];
    format_backup_ram(&mut blank_fmt, 512);
    ma.mount_media(
        media_slots::BUP_CART,
        Box::new(MemoryBlockStorage::new_writable(blank_fmt)),
    )
    .expect("mount blank-formatted cart bup");
    assert_eq!(ma.bus.backup_cart.active_cart, SaturnCartSlot::Ram4M);
    // Disc hint `Ram1M` also respected over empty cart backup!
    ma.bus.backup_cart.set_disc_cart_hint(Some(SaturnCartSlot::Ram1M));
    assert_eq!(ma.bus.backup_cart.active_cart, SaturnCartSlot::Ram1M);
}
