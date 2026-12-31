// SPDX-License-Identifier: MIT
//! Comprehensive Tier 1 & Platform verification suite for `wasmulator-32x` (`SystemId::Sega32x = 30`):
//! - Clean-room `BuiltInSmoke` `.32x` boot, 180-frame Packed/Direct/RLE progression, 6-button
//!   input, Quad-CPU execution, battery SRAM persistence, and 48 kHz stereo PWM+YM2612+PSG audio
//! - `COMM0..7` lockstep handshake, `INTM`/`INTS` CMD IRQs, `HCOUNT`/`HEN` HINTs, `RV` remap,
//!   1 MiB banked ROM window, and 68k -> MD VDP deferred DMA from 32X windows
//! - Dual-bank `4 × 16-bit` 68k -> SH-2 DREQ Hardware FIFO + SH-2 DMAC `DREQ0`
//! - All 4 32X SuperVDP modes (Blank / Packed / Direct / RLE), 256-entry Line Table, `SFT` 1px
//!   shift, Hardware Auto-Fill (8-bit low-byte wrap), Overwrite Image, VBlank `FS` swap, full
//!   8-case `PRI` + Through-bit MD VDP compositing truth table, and composite/dither blend toggle
//! - Dual-channel 12-bit 32X PWM FIFOs (`PWMLCH`/`PWMRCH`/`PWMMONO`), `TM` timer IRQ, `RTP`
//!   `DREQ1`, stereo routing, and mixed YM2612 + SN76489 + PWM output
//! - Optional BYO Boot ROM (`32x-g`, `32x-m`, `32x-s`) validation, override & `clear_firmware`
//! - `Sega32xActionReplayDecoder` cheats (68k WRAM + 32X SDRAM + conditional AR + CoW ROM)
//! - Guest-only `WMLT` SaveState split-run determinism & Adaptive Dirty-Page XOR+`lz4` Rewind
//! - 3-way Dual-SH-2 JIT parity (Stage 1 IR ↔ Stage 2A `wasm-jit` ↔ Stage 2B Cranelift `native-jit`)
//! - Quad-CPU `DebugInspector` (68000, Z80, Master SH-2, Slave SH-2) & PAL/NTSC-J timing.

use std::time::Instant;

use wasmulator_32x::{
    build_synthetic_32x_smoke_rom, compute_rom_checksum, firmware_ids, irq_bit, irq_level,
    media_slots, parse_32x_region, rgb555_to_rgba, smoke_addrs, BitmapMode, MarsHeader, MarsRegs,
    Sega32xConfig, Sega32xMachine, Sega32xPwm, Sega32xRegion, Sega32xVdp, Sega32xVideoOptions,
    Sh2Asm, Wasmulator32x, SEGA32X_BOOT_G_BYTES, SEGA32X_BOOT_M_BYTES, SEGA32X_BOOT_S_BYTES,
    SEGA32X_DISPLAY_MAX_HEIGHT, SEGA32X_DISPLAY_MAX_WIDTH, SEGA32X_MEMORY_REGIONS,
    SEGA32X_NTSC_FPS_DEN, SEGA32X_NTSC_FPS_NUM, SEGA32X_PAL_FPS_DEN, SEGA32X_PAL_FPS_NUM,
    SEGA32X_SCHEMA_VERSION,
};
use wasmulator_core_api::{
    button_bits, BreakpointKind, CpuTraceRecord, DebugInspector, DebugProbe, FrameContext,
    InputFrame, Machine, MemoryBlockStorage, NullAudioSink, OwnedFramebuffer, SystemId,
    VecAudioSink,
};
use wasmulator_cpu_m68k::BusM68k;
use wasmulator_md::{
    MdAudio, MdEffectiveRegion, MdVdp, MdVideoOptions, MD_MASTER_CYCLES_PER_FM_SAMPLE,
};
use wasmulator_runtime::{
    load_machine_state, save_machine_state, CheatEngine, RewindBuffer, RewindConfig, SchemaPolicy,
    SEGA32X_CHEAT_REGION_M68K_WRAM, SEGA32X_CHEAT_REGION_SDRAM,
};

fn make_fb() -> OwnedFramebuffer {
    OwnedFramebuffer::new_single(SEGA32X_DISPLAY_MAX_WIDTH, SEGA32X_DISPLAY_MAX_HEIGHT)
}

fn read_be16(slice: &[u8], off: usize) -> u16 {
    u16::from_be_bytes([slice[off], slice[off + 1]])
}

fn read_be32(slice: &[u8], off: usize) -> u32 {
    u32::from_be_bytes([slice[off], slice[off + 1], slice[off + 2], slice[off + 3]])
}

#[test]
fn built_in_smoke_quad_cpu_180_frames_vdp_modes_comm_dreq_pwm_sram_input() {
    let mut machine = Sega32xMachine::new();
    assert_eq!(machine.descriptor().id, SystemId::Sega32x);
    assert_eq!(machine.descriptor().native_fps_num, SEGA32X_NTSC_FPS_NUM);
    assert_eq!(machine.descriptor().native_fps_den, SEGA32X_NTSC_FPS_DEN);

    let mut fb = make_fb();
    let mut audio = VecAudioSink::with_capacity_frames(2048);

    let mut snap_packed = Vec::new();
    let mut snap_direct = Vec::new();
    let mut snap_rle = Vec::new();
    let mut total_audio_frames = 0u64;
    let mut peak_l = 0.0f32;
    let mut peak_r = 0.0f32;

    for frame in 0..180u32 {
        let mut input = InputFrame::neutral();
        // Exercise 6-button pad movement on frames 10..20 (Right + Down)
        if (10..20).contains(&frame) {
            input.pad_buttons[0] = button_bits::RIGHT | button_bits::DOWN;
        }
        fb.begin_frame();
        audio.clear();
        let mut ctx = FrameContext::new(&input, &mut fb, &mut audio);
        let stats = machine.run_frame(&mut ctx).unwrap();
        assert_eq!(stats.frame_number, u64::from(frame + 1));
        assert!(stats.video_updated);
        assert!(stats.audio_frames_produced >= 750 && stats.audio_frames_produced <= 850);
        total_audio_frames += u64::from(stats.audio_frames_produced);
        for pair in audio.samples().chunks_exact(2) {
            peak_l = peak_l.max(pair[0].abs());
            peak_r = peak_r.max(pair[1].abs());
        }

        if frame == 15 {
            assert_eq!(machine.bus().vdp32x.mode, BitmapMode::PackedPixel);
            snap_packed = fb.buffer(0).unwrap().to_vec();
        } else if frame == 75 {
            assert_eq!(machine.bus().vdp32x.mode, BitmapMode::DirectColor);
            snap_direct = fb.buffer(0).unwrap().to_vec();
        } else if frame == 135 {
            assert_eq!(machine.bus().vdp32x.mode, BitmapMode::RunLength);
            snap_rle = fb.buffer(0).unwrap().to_vec();
        }
    }

    // 1. 68000 checks: MARS ID verified, frame counter advanced, Sprite 0 moved via pad, SRAM dirty
    let wram = machine.bus().md.m68k_ram();
    assert_eq!(
        read_be16(wram, (smoke_addrs::WRAM_MARS_ID_HI & 0xFFFF) as usize),
        0x4D41,
        "68k must verify 'MA' from $A130EC"
    );
    let m68k_frames = read_be16(wram, (smoke_addrs::WRAM_FRAME_COUNTER & 0xFFFF) as usize);
    assert!(
        m68k_frames >= 175,
        "expected ~180 68k VINT frames, got {m68k_frames}"
    );
    let spr_x = read_be16(wram, (smoke_addrs::WRAM_SPRITE_X & 0xFFFF) as usize);
    let spr_y = read_be16(wram, (smoke_addrs::WRAM_SPRITE_Y & 0xFFFF) as usize);
    assert!(
        spr_x > 268,
        "Player 1 RIGHT must move MD Sprite 0 X ({spr_x})"
    );
    assert!(
        spr_y > 224,
        "Player 1 DOWN must move MD Sprite 0 Y ({spr_y})"
    );

    // 2. Battery SRAM persistence check
    let cart = machine.bus().cartridge().unwrap();
    assert!(cart.is_save_dirty());
    assert_eq!(cart.sram[0], 0x32, "SRAM odd-lane magic signature 0x32");
    assert_ne!(cart.sram[1], 0, "SRAM live frame counter must advance");

    // 3. Z80 sound sub-CPU heartbeat check
    let z80_hb = machine.bus().md.z80_ram()[smoke_addrs::Z80_HEARTBEAT_ADDR as usize];
    assert!(
        z80_hb > 0 || machine.z80().cycles > 10_000,
        "Z80 driver must execute"
    );

    // 4. Master SH-2 checks: VINTs, CMD IRQs (INTM), frames, COMM1/COMM2, and 68k->SH-2 DREQ FIFO DMA!
    let sdram = machine.bus().sdram.as_slice();
    let master_frames = read_be32(sdram, (smoke_addrs::SDRAM_MASTER_FRAMES & 0x3FFFF) as usize);
    let master_vints = read_be32(sdram, (smoke_addrs::SDRAM_MASTER_VINTS & 0x3FFFF) as usize);
    let master_cmds = read_be32(sdram, (smoke_addrs::SDRAM_MASTER_CMDS & 0x3FFFF) as usize);
    assert!(master_frames >= 170, "Master SH-2 frames={master_frames}");
    assert!(master_vints >= 170, "Master SH-2 VINTs={master_vints}");
    assert!(master_cmds >= 170, "Master SH-2 CMD IRQs={master_cmds}");

    // Verify 4-word 68k -> SH-2 DREQ FIFO DMA payload landed in SDRAM @ 0x0600_2000!
    let dreq_off = (smoke_addrs::SDRAM_DREQ_DST & 0x3FFFF) as usize;
    let d0 = read_be16(sdram, dreq_off);
    let d1 = read_be16(sdram, dreq_off + 2);
    let d2 = read_be16(sdram, dreq_off + 4);
    let d3 = read_be16(sdram, dreq_off + 6);
    assert!(
        d0 >= 170,
        "DREQ word 0 should carry latest frame count, got {d0}"
    );
    assert_eq!(d1, 0x3258, "DREQ word 1 sentinel");
    assert_eq!(d2, 0xA55A, "DREQ word 2 check pattern");
    assert_eq!(d3, 0x1337, "DREQ word 3 check pattern");

    // 5. Slave SH-2 checks: COMM2->COMM3 handshake, PWM IRQs, heartbeat!
    let slave_hb = read_be32(
        sdram,
        (smoke_addrs::SDRAM_SLAVE_HEARTBEAT & 0x3FFFF) as usize,
    );
    let slave_pwm_irqs = read_be32(
        sdram,
        (smoke_addrs::SDRAM_SLAVE_PWM_IRQS & 0x3FFFF) as usize,
    );
    assert!(
        slave_hb >= 100,
        "Slave SH-2 COMM2->COMM3 handshakes={slave_hb}"
    );
    assert!(
        slave_pwm_irqs >= 1000,
        "Slave SH-2 PWM Timer IRQs={slave_pwm_irqs}"
    );
    assert_eq!(
        machine.bus().mars.comm[2],
        machine.bus().mars.comm[3],
        "Slave must echo COMM2 -> COMM3"
    );

    // 6. All 3 active SuperVDP modes rendered distinct non-blank frames & audio is clearly audible!
    assert_ne!(snap_packed, snap_direct);
    assert_ne!(snap_direct, snap_rle);
    assert_ne!(snap_packed, snap_rle);
    assert!(total_audio_frames > 140_000);
    assert!(
        peak_l > 0.10,
        "audible left stereo mix (PWM+YM2612+PSG): {peak_l}"
    );
    assert!(
        peak_r > 0.10,
        "audible right stereo mix (PWM+YM2612+PSG): {peak_r}"
    );
}

#[test]
fn mars_comm_interrupts_hcount_hen_rv_bank_and_deferred_md_vdp_dma() {
    let mut mars = MarsRegs::new();
    mars.reset(true);

    // 1. COMM0..7 bidirectional 8/16-bit access across 68k, Master SH-2, and Slave SH-2
    for i in 0..8u32 {
        let val = 0x1000u16 + (i as u16) * 0x1111;
        mars.write_m68k16(0x20 + i * 2, val);
        assert_eq!(mars.read_sh2_16(0x20 + i * 2, false, true), val);
        assert_eq!(mars.read_sh2_16(0x20 + i * 2, true, true), val);
    }
    mars.write_sh2_8(0x21, 0xAB, true); // Low byte of COMM0 from Slave SH-2
    assert_eq!(mars.read_m68k16(0x20), 0x10AB);

    // 2. INTM / INTS CMD IRQs + independent Master/Slave masks & clear registers
    mars.write_sh2_16(0x00, 0x800F, false); // Master enables V/H/C/P + FM=1
    mars.write_sh2_16(0x00, 0x8002, true); // Slave enables C only
    mars.write_m68k16(0x02, 0x0003); // Assert INTM + INTS
    assert_eq!(mars.sh2_external_irq(false), Some((irq_level::CMD, None)));
    assert_eq!(mars.sh2_external_irq(true), Some((irq_level::CMD, None)));
    // Master clears its CMD -> INTM clears while INTS stays set!
    mars.write_sh2_16(0x1A, 0, false);
    assert_eq!(mars.sh2_external_irq(false), None);
    assert_eq!(mars.read_m68k16(0x02), 0x0002);
    mars.write_sh2_16(0x1A, 0, true);
    assert_eq!(mars.read_m68k16(0x02), 0x0000);

    // 3. HCOUNT & HEN pacing (active vs VBlank)
    mars.write_sh2_16(0x00, 0x8004, false); // HEN=0, HINT enabled
    mars.write_sh2_16(0x04, 0x0002, false); // HCOUNT reload = 2 (every 3 lines)
    mars.hcount_cur = 2;
    mars.step_hcount(false); // 2 -> 1
    assert_eq!(mars.sh2_irq[0].pending & irq_bit::HINT, 0);
    mars.step_hcount(false); // 1 -> 0
    assert_eq!(mars.sh2_irq[0].pending & irq_bit::HINT, 0);
    mars.step_hcount(false); // 0 -> fire + reload 2!
    assert_ne!(mars.sh2_irq[0].pending & irq_bit::HINT, 0);
    mars.write_sh2_16(0x18, 0, false); // Clear HINT
                                       // During VBlank with HEN=0, HCOUNT reloads and does NOT fire
    mars.hcount_cur = 0;
    mars.step_hcount(true);
    assert_eq!(mars.sh2_irq[0].pending & irq_bit::HINT, 0);
    // With HEN=1, HCOUNT fires even in VBlank!
    mars.write_sh2_16(0x00, 0x8084, false); // HEN=1
    mars.hcount_cur = 0;
    mars.step_hcount(true);
    assert_ne!(mars.sh2_irq[0].pending & irq_bit::HINT, 0);

    // 4. 68k Bank Set (0xA15104 -> 1 MiB banks at 0x900000..=0x9FFFFF), RV remap, and deferred MD VDP DMA!
    let mut big_rom = vec![0u8; 4 * 1024 * 1024];
    let smoke = build_synthetic_32x_smoke_rom();
    big_rom[..smoke.len()].copy_from_slice(&smoke);
    // Place distinct 16-bit markers at start of each 1 MiB bank
    for bank in 0..4usize {
        let off = bank * 0x10_0000;
        let marker = 0xB000u16 | (bank as u16);
        big_rom[off + 0x100..off + 0x102].copy_from_slice(&marker.to_be_bytes());
    }
    let mut machine = Sega32xMachine::new();
    machine.load_cartridge_bytes(&big_rom).unwrap();

    // Check "MARS" ID at $A130EC..$A130EF
    assert_eq!(machine.bus_mut().read16(0x00A1_30EC), 0x4D41);
    assert_eq!(machine.bus_mut().read16(0x00A1_30EE), 0x5253);

    // Verify all four 1 MiB banks at 0x900000..=0x9FFFFF via Bank Set reg $A15104
    for bank in 0..4u16 {
        machine.bus_mut().write16(0x00A1_5104, bank);
        assert_eq!(
            machine.bus_mut().read16(0x0090_0100),
            0xB000 | bank,
            "1 MiB bank {bank} mismatch"
        );
    }

    // Verify writable 68k HINT vector ($000070) when RV=0 vs raw ROM when RV=1
    let orig_hint_hi = machine.bus_mut().read16(0x0000_0070);
    machine.bus_mut().write16(0x0000_0070, 0x00FF);
    machine.bus_mut().write16(0x0000_0072, 0x1234);
    assert_eq!(machine.bus_mut().read16(0x0000_0070), 0x00FF);
    assert_eq!(machine.bus_mut().read16(0x0000_0072), 0x1234);
    // Set RV=1 -> raw ROM visible at $000070
    machine.bus_mut().write16(0x00A1_5106, 0x0001);
    assert_eq!(machine.bus_mut().read16(0x0000_0070), orig_hint_hi);
    machine.bus_mut().write16(0x00A1_5106, 0x0000);

    // Verify 68k -> MD VDP deferred DMA reading straight from 32X Bank 2 (`0x900100` -> `0xB002`)!
    machine.bus_mut().write16(0x00A1_5104, 2);
    let b = machine.bus_mut();
    b.write16(0x00C0_0004, 0x8114); // R1: DMA enable
    b.write16(0x00C0_0004, 0x8F02); // R15: auto-inc = 2
    b.write16(0x00C0_0004, 0x9301); // R19: len = 1 word
    b.write16(0x00C0_0004, 0x9400); // R20
    b.write16(0x00C0_0004, 0x9580); // R21: 0x900100 >> 1 = 0x480080 -> lo=0x80
    b.write16(0x00C0_0004, 0x9600); // R22: mid=0x00
    b.write16(0x00C0_0004, 0x9748); // R23: hi=0x48 (0x48 << 17 = 0x900000)
    b.write16(0x00C0_0004, 0x4000); // VRAM write @ 0x0000
    b.write16(0x00C0_0004, 0x0080); // Trigger 68k DMA!
    assert_eq!(
        u16::from_be_bytes([b.md.vdp.vram[0], b.md.vdp.vram[1]]),
        0xB002,
        "deferred MD VDP DMA must read through 32X banked 0x900000 window"
    );
}

#[test]
fn dreq_dual_bank_fifo_and_sh2_dmac_dreq0_transfer() {
    let mut machine = Sega32xMachine::new();
    // Enable 68k->SH-2 DREQ FIFO (68S=1, DMA=1), length = 8 words (fills both 4-word banks!)
    machine.bus_mut().write16(0x00A1_5110, 8);
    machine.bus_mut().write16(0x00A1_5106, 0x0006);

    // Push first 4-word bank -> bank 0 ready (DREQ0 asserted!), bank 1 still open (FULL == 0)
    for w in [0x1111u16, 0x2222, 0x3333, 0x4444] {
        machine.bus_mut().write16(0x00A1_5112, w);
    }
    assert_eq!(machine.bus().mars.dreq_fifo.len(), 4);
    assert!(machine.bus().mars.dreq0_asserted());
    assert_eq!(
        machine.bus().mars.read_m68k16(0x06) & 0x0080,
        0,
        "FULL=0 after 4 words"
    );

    // Push second 4-word bank -> both banks full (FULL == 1)
    for w in [0x5555u16, 0x6666, 0x7777, 0x8888] {
        machine.bus_mut().write16(0x00A1_5112, w);
    }
    assert_eq!(machine.bus().mars.dreq_fifo.len(), 8);
    assert_ne!(
        machine.bus().mars.read_m68k16(0x06) & 0x0080,
        0,
        "FULL=1 after 8 words"
    );

    // Arm Master SH-2 DMAC Channel 0 (`SAR0 = 0x2000_4012`, `DAR0 = 0x2600_3000`, `TCR0 = 8`,
    // 16-bit dst-inc external DREQ0) and pump via `service_external_dma_unit`!
    {
        let st = machine.master_sh2_mut().state_mut();
        st.periph.dmac.channels[0].sar = 0x2000_4012;
        st.periph.dmac.channels[0].dar = 0x2600_3000;
        st.periph.dmac.channels[0].tcr = 8;
        st.periph.dmac.channels[0].chcr = 0x4401; // DM=1, SM=0, TS=1 (16-bit), AR=0, DE=1
        st.periph.dmac.dmaor = 1; // DME=1
    }

    machine.service_sh2_dreq();

    assert_eq!(machine.master_sh2().periph().dmac.channels[0].tcr, 0);
    assert_ne!(
        machine.master_sh2().periph().dmac.channels[0].chcr & 0x0002,
        0,
        "TE=1"
    );
    assert!(machine.bus().mars.dreq_fifo.is_empty());
    assert!(
        !machine.bus().mars.dreq_68s,
        "68S clears when DREQLEN reaches 0"
    );

    for (i, expected) in [
        0x1111u16, 0x2222, 0x3333, 0x4444, 0x5555, 0x6666, 0x7777, 0x8888,
    ]
    .iter()
    .enumerate()
    {
        assert_eq!(
            read_be16(machine.bus().sdram.as_slice(), 0x3000 + i * 2),
            *expected
        );
    }
}

#[test]
fn supervdp_all_four_modes_linetable_sft_autofill_overwrite_fs_and_pri_through_truth_table() {
    let mut md_vdp = MdVdp::new(false, MdVideoOptions::default());
    md_vdp.reset(false);
    // MD CRAM[0] (backdrop) = dark blue, CRAM[1] (opaque Plane A tile) = bright green
    md_vdp.cram[0] = 0x0E00;
    md_vdp.cram[1] = 0x00E0;
    md_vdp.rebuild_cram_luts();
    md_vdp.regs[1] = 0x44; // Display ON
    md_vdp.regs[2] = 0x30; // Plane A @ $C000
    md_vdp.regs[4] = 0x07; // Plane B @ $E000
    md_vdp.regs[7] = 0x00; // Backdrop = CRAM[0]
    md_vdp.regs[12] = 0x81; // H40 (320px)
    md_vdp.regs[16] = 0x00;
    // Tile 1 @ VRAM $0020: row 0 = [1, 1, 1, 1, 0, 0, 0, 0] -> x=0..3 opaque MD, x=4..7 MD backdrop!
    md_vdp.vram[0x0020..0x0024].copy_from_slice(&[0x11, 0x11, 0x00, 0x00]);
    md_vdp.vram[0xC000] = 0x00;
    md_vdp.vram[0xC001] = 0x01;
    let md_opaque_rgba = MdVdp::cram_word_to_rgba(0x00E0, 1);
    let md_bg_rgba = MdVdp::cram_word_to_rgba(0x0E00, 1);

    let mut v32 = Sega32xVdp::new(false, false);
    // Check NTSC bit 15 = 1 in BMR
    assert_ne!(v32.read_reg16(0x00) & 0x8000, 0);

    // Populate 32X CRAM:
    //   [1] = Pure Red, Through = 0 (`0x001F`)
    //   [2] = Pure Yellow, Through = 1 (`0x83FF`)
    //   [3] = Pure Cyan, Through = 0 (`0x7FE0`)
    v32.write_cram16(2, 0x001F);
    v32.write_cram16(4, 0x83FF);
    v32.write_cram16(6, 0x7FE0);
    let c1_rgba = rgb555_to_rgba(0x001F);
    let c2_rgba = rgb555_to_rgba(0x83FF);
    let c3_rgba = rgb555_to_rgba(0x7FE0);

    // 1. Hardware Auto-Fill + 8-bit low-byte AFSAR wrap quirk
    v32.write_reg16(0x04, 3); // AFLR = 3 -> 4 words
    v32.write_reg16(0x06, 0x01FE); // AFSAR = 0x01FE -> writes 0x01FE, 0x01FF, 0x0100, 0x0101!
    v32.write_reg16(0x08, 0xCAFE);
    assert_ne!(
        v32.read_reg16(0x0A) & 0x0002,
        0,
        "FEN busy immediately after AFDR write"
    );
    assert_eq!(v32.read_reg16(0x06), 0x0102, "AFSAR wraps low byte only");
    assert_eq!(v32.read_dram16(0x01FE * 2), 0xCAFE);
    assert_eq!(v32.read_dram16(0x01FF * 2), 0xCAFE);
    assert_eq!(v32.read_dram16(0x0100 * 2), 0xCAFE);
    assert_eq!(v32.read_dram16(0x0101 * 2), 0xCAFE);
    v32.tick_auto_fill(100);
    assert_eq!(
        v32.read_reg16(0x0A) & 0x0002,
        0,
        "FEN clears after busy cycles elapse"
    );

    // 2. Overwrite Image suppresses 0x00 bytes while committing non-zero bytes
    v32.write_dram32(0x0400, 0x1122_3344);
    v32.write_overwrite32(0x0400, 0xAA00_BB00);
    assert_eq!(v32.read_dram32(0x0400), 0xAA22_BB44);

    // 3. VBlank-synced FBCR.FS swap: during active display, writing FS=1 latches until enter_vblank!
    v32.write_reg16(0x00, 0x0001); // Packed Pixel (non-Blank)
    v32.leave_vblank();
    assert_eq!(v32.front_fb, 0);
    v32.write_reg16(0x0A, 1); // Request swap to bank 1 during active display
    assert_eq!(
        v32.front_fb, 0,
        "FS must NOT swap mid-frame during active display"
    );
    // Write Packed Pixel scanline 0 into back bank (bank 1): LineTable[0] = word 0x0100 (byte 0x0200)
    v32.write_dram16(0x0000, 0x0100);
    for (x, &idx) in [1u8, 1, 2, 2, 1, 1, 2, 2].iter().enumerate() {
        v32.write_dram8(0x0200 + x as u32, idx);
    }
    v32.enter_vblank();
    assert_eq!(v32.front_fb, 1, "FS must commit immediately at VBlank");
    v32.leave_vblank();

    // 4. Verify exhaustive 8-case (PRI × Through × md_is_backdrop) truth table in Packed Pixel mode!
    let px = |v: &Sega32xVdp, x: usize| -> [u8; 4] {
        v.framebuffer[x * 4..x * 4 + 4].try_into().unwrap()
    };
    // Case A: PRI = 0 (MD in front)
    v32.write_reg16(0x00, 0x0001); // PRI=0, Packed
    v32.render_composited_scanline(&mut md_vdp, 0, true);
    assert_eq!(px(&v32, 0), md_opaque_rgba, "PRI=0, T=0, MD opaque -> MD");
    assert_eq!(
        px(&v32, 2),
        c2_rgba,
        "PRI=0, T=1, MD opaque -> 32X (Through inverts!)"
    );
    assert_eq!(px(&v32, 4), c1_rgba, "PRI=0, T=0, MD backdrop -> 32X");
    assert_eq!(px(&v32, 6), c2_rgba, "PRI=0, T=1, MD backdrop -> 32X");

    // Case B: PRI = 1 (32X in front)
    v32.write_reg16(0x00, 0x0081); // PRI=1, Packed
    v32.render_composited_scanline(&mut md_vdp, 0, true);
    assert_eq!(px(&v32, 0), c1_rgba, "PRI=1, T=0, MD opaque -> 32X");
    assert_eq!(
        px(&v32, 2),
        md_opaque_rgba,
        "PRI=1, T=1, MD opaque -> MD shows through"
    );
    assert_eq!(px(&v32, 4), c1_rgba, "PRI=1, T=0, MD backdrop -> 32X");
    assert_eq!(
        px(&v32, 6),
        md_bg_rgba,
        "PRI=1, T=1, MD backdrop -> MD backdrop shows through"
    );

    // 5. Verify SFT 1-pixel horizontal left shift in Packed Pixel mode
    v32.write_reg16(0x02, 1); // SFT = 1 -> x=1 now samples pixel index 2 (Through=1 -> MD opaque!)
    v32.render_composited_scanline(&mut md_vdp, 0, true);
    assert_eq!(
        px(&v32, 1),
        md_opaque_rgba,
        "SFT=1 must shift scanline 1 pixel left"
    );
    v32.write_reg16(0x02, 0);

    // 6. Mode 00: Blank passes pure MD VDP through unmodified
    v32.write_reg16(0x00, 0x0000);
    v32.render_composited_scanline(&mut md_vdp, 0, true);
    assert_eq!(px(&v32, 0), md_opaque_rgba);
    assert_eq!(px(&v32, 4), md_bg_rgba);

    // 7. Mode 10: Direct Color 15bpp RGB555 + Through bit
    v32.front_fb = 0; // Back bank is 1
    v32.write_dram16(0x0000, 0x0200); // Line 0 -> word 0x0200 (byte 0x0400)
    v32.write_dram16(0x0400, 0x001F); // x=0: Red, T=0
    v32.write_dram16(0x0402, 0x801F); // x=1: Red, T=1 (transparent under PRI=1 -> MD opaque)
    v32.front_fb = 1;
    v32.write_reg16(0x00, 0x0082); // PRI=1, Direct Color
    v32.render_composited_scanline(&mut md_vdp, 0, true);
    assert_eq!(px(&v32, 0), c1_rgba);
    assert_eq!(px(&v32, 1), md_opaque_rgba);

    // 8. Mode 11: Hardware RLE decoder (`(len+1)` runs)
    v32.front_fb = 0;
    v32.write_dram16(0x0000, 0x0300); // Line 0 -> word 0x0300 (byte 0x0600)
    v32.write_dram16(0x0600, 0x0303); // Run of 4px (3+1) of CRAM[3] (Cyan, T=0)
    v32.write_dram16(0x0602, 0x0302); // Run of 4px (3+1) of CRAM[2] (Yellow, T=1)
    v32.write_dram16(0x0604, 0xFF01); // Remaining 256px of CRAM[1]
    v32.write_dram16(0x0606, 0xFF01);
    v32.front_fb = 1;
    v32.write_reg16(0x00, 0x0083); // PRI=1, RLE
    v32.render_composited_scanline(&mut md_vdp, 0, true);
    for x in 0..4 {
        assert_eq!(px(&v32, x), c3_rgba, "RLE run 0 pixel {x}");
    }
    for x in 4..8 {
        assert_eq!(
            px(&v32, x),
            md_bg_rgba,
            "RLE run 1 T=1 pixel {x} reveals MD backdrop"
        );
    }
    assert_eq!(px(&v32, 8), c1_rgba, "RLE run 2 pixel 8");

    // 9. Optional composite/dither blend toggle averages adjacent differing pixels
    let crisp_x8 = px(&v32, 8);
    v32.composite_blend = true;
    v32.render_composited_scanline(&mut md_vdp, 0, true);
    let blended_x8 = px(&v32, 8);
    assert_ne!(
        crisp_x8, blended_x8,
        "composite blend must smooth transition at x=7..8"
    );
}

#[test]
fn pwm_dual_channel_fifos_irq_dreq1_and_md_audio_stereo_mix() {
    let mut pwm = Sega32xPwm::new();
    // Initial FIFOs empty (bit 14 = 1, bit 15 = 0)
    assert_eq!(pwm.read_reg16(0x04), 0x4000);
    assert_eq!(pwm.read_reg16(0x06), 0x4000);
    assert_eq!(pwm.read_reg16(0x08), 0x4000);

    // Push 3 entries to Left FIFO via PWMLCH -> FULL=1, EMPTY=0
    pwm.write_reg16(0x04, 800);
    pwm.write_reg16(0x04, 900);
    pwm.write_reg16(0x04, 200);
    assert_eq!(
        pwm.read_reg16(0x04),
        0x8000,
        "Left FIFO full after 3 writes"
    );
    assert_eq!(
        pwm.read_reg16(0x08),
        0x8000,
        "Mono status reports FULL when either FIFO full"
    );

    // Push 2 entries to Right FIFO via PWMRCH
    pwm.write_reg16(0x06, 150);
    pwm.write_reg16(0x06, 850);
    assert_eq!(pwm.read_reg16(0x06), 0x0000);

    // Configure PWMCYCLE = 1001 (period = 1000 SH-2 clocks), TM=2, RTP=1, LMD=01 (L), RMD=01 (R)
    pwm.write_reg16(0x02, 1001);
    pwm.write_reg16(0x00, 0x0285);
    assert!(!pwm.tick(1000), "TM=2 should not fire IRQ on cycle 1");
    let (l1, r1) = pwm.current_stereo_f32();
    assert!(
        l1 > 0.2,
        "high Left pulse (800/1000) -> positive L sample: {l1}"
    );
    assert!(
        r1 < -0.2,
        "low Right pulse (150/1000) -> negative R sample: {r1}"
    );

    // Cycle 2 fires PWM IRQ and asserts DREQ1 (RTP=1 & FIFO has space)!
    assert!(pwm.tick(1000), "TM=2 must fire IRQ on cycle 2");
    assert!(
        pwm.dreq1_asserted(),
        "RTP=1 must assert DREQ1 when FIFOs are not full"
    );

    // Mix 32X PWM stereo signal into MdAudio (YM2612 + SN76489 + 48 kHz Sinc DrcResampler)
    let mut md_audio = MdAudio::new(MdEffectiveRegion::NtscU, true);
    md_audio.write_psg(0x88);
    md_audio.write_psg(0x0C);
    md_audio.write_psg(0x94);
    for step in 0..200u32 {
        let pulse_l = if (step & 4) != 0 { 900 } else { 100 };
        let pulse_r = if (step & 8) != 0 { 850 } else { 150 };
        pwm.write_reg16(0x04, pulse_l);
        pwm.write_reg16(0x06, pulse_r);
        let _ = pwm.tick(432);
        let (pl, pr) = pwm.current_stereo_f32();
        md_audio.advance_master_cycles_with_external(MD_MASTER_CYCLES_PER_FM_SAMPLE, pl, pr);
    }
    let mut sink = VecAudioSink::with_capacity_frames(1024);
    let frames = md_audio.flush_audio(&mut sink, 0.5);
    assert!(frames > 150);
    let max_l = sink
        .samples()
        .chunks_exact(2)
        .fold(0.0f32, |a, s| a.max(s[0].abs()));
    let max_r = sink
        .samples()
        .chunks_exact(2)
        .fold(0.0f32, |a, s| a.max(s[1].abs()));
    assert!(
        max_l > 0.15 && max_r > 0.15,
        "mixed stereo peak L={max_l} R={max_r}"
    );
}

#[test]
fn byo_boot_rom_validation_override_and_clear_to_hle() {
    let mut machine = Sega32xMachine::new();

    // Reject wrong sizes and unknown slot keys
    assert!(machine
        .mount_firmware(firmware_ids::BOOT_G, vec![0; 128])
        .is_err());
    assert!(machine
        .mount_firmware(firmware_ids::BOOT_M, vec![0; 1024])
        .is_err());
    assert!(machine
        .mount_firmware(firmware_ids::BOOT_S, vec![0; 2048])
        .is_err());
    assert!(machine
        .mount_firmware("invalid-slot", vec![0; 256])
        .is_err());

    // Clean-room synthetic BYO boot ROMs writing recognizable sentinels:
    let mut byo_g = vec![0u8; SEGA32X_BOOT_G_BYTES];
    byo_g[0..4].copy_from_slice(&0x00FF_FE00u32.to_be_bytes());
    byo_g[4..8].copy_from_slice(&0x0000_0400u32.to_be_bytes());
    byo_g[0x78..0x7C].copy_from_slice(&0x0000_0A00u32.to_be_bytes());

    let mut byo_m = vec![0u8; SEGA32X_BOOT_M_BYTES];
    byo_m[0..4].copy_from_slice(&0x0000_0010u32.to_be_bytes());
    byo_m[4..8].copy_from_slice(&0x0603_FF00u32.to_be_bytes());
    for (off, w) in [
        (0x10, 0xD003u16),
        (0x12, 0xD104),
        (0x14, 0x2011),
        (0x16, 0x001B),
        (0x18, 0xAFFD),
        (0x1A, 0x0009),
    ] {
        byo_m[off..off + 2].copy_from_slice(&w.to_be_bytes());
    }
    byo_m[0x20..0x24].copy_from_slice(&0x2000_402Cu32.to_be_bytes());
    byo_m[0x24..0x28].copy_from_slice(&0x0000_BEEFu32.to_be_bytes());

    let mut byo_s = vec![0u8; SEGA32X_BOOT_S_BYTES];
    byo_s[0..4].copy_from_slice(&0x0000_0010u32.to_be_bytes());
    byo_s[4..8].copy_from_slice(&0x0603_F800u32.to_be_bytes());
    for (off, w) in [
        (0x10, 0xD003u16),
        (0x12, 0xD104),
        (0x14, 0x2011),
        (0x16, 0x001B),
        (0x18, 0xAFFD),
        (0x1A, 0x0009),
    ] {
        byo_s[off..off + 2].copy_from_slice(&w.to_be_bytes());
    }
    byo_s[0x20..0x24].copy_from_slice(&0x2000_402Eu32.to_be_bytes());
    byo_s[0x24..0x28].copy_from_slice(&0x0000_CAFEu32.to_be_bytes());

    machine.mount_firmware(firmware_ids::BOOT_G, byo_g).unwrap();
    machine.mount_firmware(firmware_ids::BOOT_M, byo_m).unwrap();
    machine.mount_firmware(firmware_ids::BOOT_S, byo_s).unwrap();
    assert!(
        !machine.bus().mars.aden,
        "with BYO 32x-g, ADEN starts 0 until 68k sets it"
    );

    let mut fb = make_fb();
    let mut audio = VecAudioSink::with_capacity_frames(2048);
    let input = InputFrame::neutral();
    for _ in 0..3 {
        fb.begin_frame();
        audio.clear();
        let mut ctx = FrameContext::new(&input, &mut fb, &mut audio);
        machine.run_frame(&mut ctx).unwrap();
    }
    assert!(machine.bus().mars.aden);
    assert_eq!(
        machine.bus().mars.comm[6],
        0xBEEF,
        "BYO 32x-m must run on Master SH-2"
    );
    assert_eq!(
        machine.bus().mars.comm[7],
        0xCAFE,
        "BYO 32x-s must run on Slave SH-2"
    );

    // Clear all 3 BYO slots -> reverts cleanly to HLE boot
    machine.clear_firmware(firmware_ids::BOOT_G).unwrap();
    machine.clear_firmware(firmware_ids::BOOT_M).unwrap();
    machine.clear_firmware(firmware_ids::BOOT_S).unwrap();
    assert!(machine.bus().mars.aden);
    for _ in 0..4 {
        fb.begin_frame();
        audio.clear();
        let mut ctx = FrameContext::new(&input, &mut fb, &mut audio);
        machine.run_frame(&mut ctx).unwrap();
    }
    let master_frames = read_be32(
        machine.bus().sdram.as_slice(),
        (smoke_addrs::SDRAM_MASTER_FRAMES & 0x3FFFF) as usize,
    );
    assert!(
        master_frames >= 2,
        "HLE boot resumes cleanly after clear_firmware"
    );
}

#[test]
fn sega32x_action_replay_cheats_wram_sdram_conditional_and_cow_rom() {
    let mut machine = Sega32xMachine::new();
    let mut engine = CheatEngine::new();

    // 1. 68k WRAM PAR (BE 16-bit)
    engine
        .parse_and_add(SystemId::Sega32x, "M68kHp", "FF0040:03E7")
        .unwrap();
    // 2. 32X SDRAM PAR (BE 32-bit)
    engine
        .parse_and_add(SystemId::Sega32x, "SdramScore", "06003100:12345678")
        .unwrap();
    // 3. Conditional 12-hex SH-2 Action Replay (if SDRAM[0x3100] == 0x1234 -> write 0x7777 @ 0x3104)
    engine
        .parse_and_add(
            SystemId::Sega32x,
            "CondSdram",
            "D6003100 1234\n16003104 7777",
        )
        .unwrap();
    // 4. CoW ROM patch (Mega Drive PAR ROM) visible to BOTH 68k and SH-2 without mutating cart.rom!
    engine
        .parse_and_add(SystemId::Sega32x, "RomPatch", "0003C0:5A5A")
        .unwrap();

    machine.sync_cheats(engine.table());

    // Verify 68k WRAM & SDRAM Big-Endian writes via DebugInspector
    let mut wram_out = [0u8; 2];
    machine.read_memory(SEGA32X_CHEAT_REGION_M68K_WRAM, 0x0040, &mut wram_out);
    assert_eq!(wram_out, [0x03, 0xE7]);

    let mut sdram_out = [0u8; 6];
    machine.read_memory(SEGA32X_CHEAT_REGION_SDRAM, 0x3100, &mut sdram_out);
    assert_eq!(sdram_out, [0x12, 0x34, 0x56, 0x78, 0x77, 0x77]);

    // Verify CoW ROM patch on BOTH 68k (`0x8803C0`) and SH-2 (`0x0200_03C0`) while raw `cart.rom` stays untouched!
    assert_eq!(machine.bus().cartridge().unwrap().rom[0x3C0], b'M');
    assert_eq!(machine.bus_mut().read16(0x0088_03C0), 0x5A5A);
    assert_eq!(machine.bus_mut().sh2_read16(0x0200_03C0, false), 0x5A5A);
}

#[test]
fn savestate_split_run_determinism_and_dirty_page_rewind_round_trip() {
    let input_for = |f: u32| -> InputFrame {
        let mut inp = InputFrame::neutral();
        if f.is_multiple_of(5) {
            inp.pad_buttons[0] = button_bits::RIGHT;
        } else if f.is_multiple_of(7) {
            inp.pad_buttons[0] = button_bits::DOWN | button_bits::A;
        }
        inp
    };

    // --- Part A: SaveState Split-Run Determinism (`run(60)` == `save(30) + load + run(30)`) ---
    let mut m_full = Sega32xMachine::new();
    let mut fb_full = make_fb();
    let mut audio_full = VecAudioSink::with_capacity_frames(2048);

    let mut saved_blob = Vec::new();
    for f in 0..60u32 {
        let inp = input_for(f);
        fb_full.begin_frame();
        audio_full.clear();
        let mut ctx = FrameContext::new(&inp, &mut fb_full, &mut audio_full);
        m_full.run_frame(&mut ctx).unwrap();
        if f == 29 {
            saved_blob = save_machine_state(&m_full, SEGA32X_SCHEMA_VERSION, true).unwrap();
            assert!(
                saved_blob.len() < 256 * 1024,
                "compressed SaveState should be lean (no ROM bytes!), got {} B",
                saved_blob.len()
            );
        }
    }

    let mut m_split = Sega32xMachine::new();
    load_machine_state(
        &mut m_split,
        &saved_blob,
        SEGA32X_SCHEMA_VERSION,
        SchemaPolicy::StrictExact,
        true,
    )
    .unwrap();

    let mut fb_split = make_fb();
    let mut audio_split = VecAudioSink::with_capacity_frames(2048);
    for f in 30..60u32 {
        let inp = input_for(f);
        fb_split.begin_frame();
        audio_split.clear();
        let mut ctx = FrameContext::new(&inp, &mut fb_split, &mut audio_split);
        m_split.run_frame(&mut ctx).unwrap();
    }

    assert_eq!(
        fb_full.buffer(0).unwrap(),
        fb_split.buffer(0).unwrap(),
        "SaveState split-run video must be 100% bit-exact"
    );
    assert_eq!(
        audio_full.samples(),
        audio_split.samples(),
        "SaveState split-run 48 kHz audio must be 100% bit-exact"
    );
    assert_eq!(m_full.master_sh2(), m_split.master_sh2());
    assert_eq!(m_full.slave_sh2(), m_split.slave_sh2());
    assert_eq!(m_full.bus().sdram, m_split.bus().sdram);

    // --- Part B: Adaptive Dirty-Page XOR+LZ4 Rewind Round-Trip (`stride = 2`) ---
    let mut m_rw = Sega32xMachine::new();
    let mut rewind = RewindBuffer::new(RewindConfig {
        enabled: true,
        stride: 2,
        max_bytes: 64 * 1024 * 1024,
        schema_version: SEGA32X_SCHEMA_VERSION,
    });
    let mut fb_rw = make_fb();
    let mut audio_rw = VecAudioSink::with_capacity_frames(2048);

    let mut target_fb = Vec::new();
    let mut target_audio = Vec::new();

    for f in 0..40u32 {
        let inp = input_for(f);
        fb_rw.begin_frame();
        audio_rw.clear();
        let mut ctx = FrameContext::new(&inp, &mut fb_rw, &mut audio_rw);
        let stats = m_rw.run_frame(&mut ctx).unwrap();
        rewind
            .record_machine_frame(&mut m_rw, stats.frame_number, inp)
            .unwrap();
        if f == 39 {
            target_fb = fb_rw.buffer(0).unwrap().to_vec();
            target_audio = audio_rw.samples().to_vec();
        }
    }

    // Rewind 15 frames and replay the exact same 15 inputs!
    let rewound_to = rewind.rewind_frames(15, &mut m_rw, &mut fb_rw).unwrap();
    assert_eq!(rewound_to, 25);

    for f in 25..40u32 {
        let inp = input_for(f);
        fb_rw.begin_frame();
        audio_rw.clear();
        let mut ctx = FrameContext::new(&inp, &mut fb_rw, &mut audio_rw);
        m_rw.run_frame(&mut ctx).unwrap();
    }

    assert_eq!(
        fb_rw.buffer(0).unwrap(),
        target_fb.as_slice(),
        "Dirty-Page XOR+LZ4 Rewind replay video must be 100% bit-exact"
    );
    assert_eq!(
        audio_rw.samples(),
        target_audio.as_slice(),
        "Dirty-Page XOR+LZ4 Rewind replay audio must be 100% bit-exact"
    );
}

#[test]
fn three_way_dual_sh2_jit_parity_stage1_ir_wasm_jit_native_jit() {
    let run_frames = |m: &mut Sega32xMachine, frames: u32| -> (Vec<u8>, Vec<f32>, Vec<u8>) {
        let mut fb = make_fb();
        let mut audio = VecAudioSink::with_capacity_frames(2048);
        for f in 0..frames {
            let mut inp = InputFrame::neutral();
            if f == 10 {
                inp.pad_buttons[0] = button_bits::RIGHT | button_bits::B;
            }
            fb.begin_frame();
            audio.clear();
            let mut ctx = FrameContext::new(&inp, &mut fb, &mut audio);
            m.run_frame(&mut ctx).unwrap();
        }
        let st = save_machine_state(m, SEGA32X_SCHEMA_VERSION, false).unwrap();
        (fb.buffer(0).unwrap().to_vec(), audio.samples().to_vec(), st)
    };

    // 1. Stage 1 IR Superblock Cache (`DecodedBlockCache`)
    let mut m_ir = Sega32xMachine::new();
    m_ir.set_use_wasm_jit(false);
    #[cfg(feature = "native-jit")]
    m_ir.set_use_native_jit(false);
    let (fb_ir, aud_ir, st_ir) = run_frames(&mut m_ir, 30);
    assert!(!fb_ir.is_empty() && !aud_ir.is_empty() && !st_ir.is_empty());

    // 2. Stage 2A `wasm-jit` (`Sh2WasmJitBackend`)
    #[cfg(feature = "wasm-jit")]
    {
        let mut m_wasm = Sega32xMachine::new();
        m_wasm.set_use_wasm_jit(true);
        #[cfg(feature = "native-jit")]
        m_wasm.set_use_native_jit(false);
        let (fb_wasm, aud_wasm, st_wasm) = run_frames(&mut m_wasm, 30);

        assert_eq!(
            fb_ir, fb_wasm,
            "Stage 1 IR vs Stage 2A wasm-jit framebuffer mismatch"
        );
        assert_eq!(
            aud_ir, aud_wasm,
            "Stage 1 IR vs Stage 2A wasm-jit audio mismatch"
        );
        assert_eq!(m_ir.master_sh2(), m_wasm.master_sh2());
        assert_eq!(m_ir.slave_sh2(), m_wasm.slave_sh2());
        assert_eq!(
            st_ir, st_wasm,
            "Stage 1 IR vs Stage 2A wasm-jit SaveState mismatch"
        );
        assert!(
            m_wasm.master_wasm_jit().jit_hits() > 0 || m_wasm.slave_wasm_jit().jit_hits() > 0,
            "Stage 2A wasm-jit must compile & execute hot SH-2 blocks"
        );
    }

    // 3. Stage 2B Cranelift `native-jit` (`Sh2NativeJitBackend`)
    #[cfg(feature = "native-jit")]
    {
        let mut m_native = Sega32xMachine::new();
        m_native.set_use_wasm_jit(false);
        m_native.set_use_native_jit(true);
        let (fb_native, aud_native, st_native) = run_frames(&mut m_native, 30);

        assert_eq!(
            fb_ir, fb_native,
            "Stage 1 IR vs Stage 2B native-jit framebuffer mismatch"
        );
        assert_eq!(
            aud_ir, aud_native,
            "Stage 1 IR vs Stage 2B native-jit audio mismatch"
        );
        assert_eq!(m_ir.master_sh2(), m_native.master_sh2());
        assert_eq!(m_ir.slave_sh2(), m_native.slave_sh2());
        assert_eq!(
            st_ir, st_native,
            "Stage 1 IR vs Stage 2B native-jit SaveState mismatch"
        );
        if m_native.master_native_jit().is_native_active() {
            assert!(
                m_native.master_native_jit().jit_hits() > 0
                    || m_native.slave_native_jit().jit_hits() > 0,
                "Stage 2B Cranelift native-jit must compile & execute hot SH-2 blocks"
            );
        }
    }
}

#[test]
fn quad_cpu_debug_inspector_regions_pal_ntscj_and_battery_save_persistence() {
    let mut machine = Sega32xMachine::new();
    let mut fb = make_fb();
    let mut audio = VecAudioSink::with_capacity_frames(2048);
    let input = InputFrame::neutral();
    for _ in 0..5 {
        fb.begin_frame();
        audio.clear();
        let mut ctx = FrameContext::new(&input, &mut fb, &mut audio);
        machine.run_frame(&mut ctx).unwrap();
    }

    // 1. Quad-CPU DebugInspector verification
    assert_eq!(machine.cpu_count(), 4);
    assert_eq!(machine.memory_regions().len(), SEGA32X_MEMORY_REGIONS.len());
    assert_eq!(machine.memory_regions()[0].name, "WRAM_68K");
    assert_eq!(machine.memory_regions()[1].name, "SDRAM_32X");

    for cpu_id in 0..4u8 {
        let regs = machine.read_registers(cpu_id);
        assert!(regs.len() >= 18, "cpu {cpu_id} registers present");
        let pc = regs.iter().find(|r| r.name == "PC").unwrap().value;
        let dis = machine.disassemble(cpu_id, pc, 4);
        assert_eq!(dis.len(), 4);
        assert!(!dis[0].text.is_empty());
    }

    // Register writes on Master (2) and Slave (3) SH-2
    assert!(machine.write_register(2, "R3", 0xDEAD_BEEF));
    assert_eq!(machine.master_sh2().gpr(3), 0xDEAD_BEEF);
    assert!(machine.write_register(3, "R4", 0xCAFE_BABE));
    assert_eq!(machine.slave_sh2().gpr(4), 0xCAFE_BABE);

    // Structured VideoDebugSnapshot telemetry (COMM0..7, DREQ, 32X VDP, PWM)
    let vdbg = machine.inspect_video_state();
    assert_eq!(vdbg.palettes_rgba.len(), 256 + 64);
    assert!(vdbg.layers.len() >= 5);
    assert!(vdbg.extra_registers.iter().any(|r| r.name == "COMM0"));
    assert!(vdbg.extra_registers.iter().any(|r| r.name == "DREQ_CTL"));
    assert!(vdbg.extra_registers.iter().any(|r| r.name == "VDP32X_BMR"));
    assert!(vdbg.extra_registers.iter().any(|r| r.name == "PWM_CTRL"));

    // Breakpoint management across CPUs
    let bp_id = machine.set_breakpoint(2, 0x0600_0200, BreakpointKind::Execute);
    assert_eq!(machine.list_breakpoints().len(), 1);
    machine.clear_breakpoint(bp_id);
    assert!(machine.list_breakpoints().is_empty());

    // 2. PAL (49.70 Hz, BMR bit 15 = 0) & NTSC-J (overseas = 0) region switching
    assert_eq!(parse_32x_region("pal"), Sega32xRegion::Pal);
    assert!(machine.set_region(Sega32xRegion::Pal));
    assert_eq!(machine.descriptor().native_fps_num, SEGA32X_PAL_FPS_NUM);
    assert_eq!(machine.descriptor().native_fps_den, SEGA32X_PAL_FPS_DEN);
    assert_eq!(
        machine.bus().vdp32x.read_reg16(0x00) & 0x8000,
        0,
        "PAL BMR bit 15 == 0"
    );

    assert!(machine.set_region(Sega32xRegion::NtscJ));
    assert_eq!(machine.descriptor().native_fps_num, SEGA32X_NTSC_FPS_NUM);
    assert_eq!(
        machine.bus_mut().read8(0x00A1_0001) & 0xC0,
        0x00,
        "NTSC-J $A10001 must report OVERSEAS=0, PAL=0"
    );

    // 3. Battery SRAM persistence round-trip via media slot 1 (`media_slots::SAVE`)
    let mut m_save = Sega32xMachine::with_config(Sega32xConfig {
        region: Sega32xRegion::NtscU,
        video_options: Sega32xVideoOptions {
            composite_blend: false,
        },
        ..Sega32xConfig::default()
    });
    let save_backing = MemoryBlockStorage::new_writable(vec![0u8; 8192]);
    m_save
        .mount_media(media_slots::SAVE, Box::new(save_backing))
        .unwrap();
    for _ in 0..10 {
        fb.begin_frame();
        audio.clear();
        let mut ctx = FrameContext::new(&input, &mut fb, &mut audio);
        m_save.run_frame(&mut ctx).unwrap();
    }
    m_save.flush_persistent_storage().unwrap();
    let exported = m_save.export_media_bytes(media_slots::SAVE);
    assert_eq!(exported[0], 0x32);
    assert!(exported[1] >= 8);

    // Cold-boot new machine and mount exported save bytes -> persisted bytes restored!
    let mut m_reload = Sega32xMachine::new();
    m_reload
        .mount_media(
            media_slots::SAVE,
            Box::new(MemoryBlockStorage::new_writable(exported.clone())),
        )
        .unwrap();
    assert_eq!(m_reload.export_media_bytes(media_slots::SAVE), exported);
}

#[test]
fn wasmulator_32x_hybrid_abi_and_control_endpoints() {
    let mut w = Wasmulator32x::new();
    let desc = w.descriptor_json();
    assert!(desc.contains("Sega 32X"));
    assert!(desc.contains("32x-g"));
    assert!(desc.contains("32x-m"));
    assert!(desc.contains("32x-s"));
    assert_eq!(w.video_options_json(), "{\"composite_blend\":false}");

    w.set_32x_video_options(true);
    assert_eq!(w.video_options_json(), "{\"composite_blend\":true}");
    w.set_video_options(false);
    assert_eq!(w.video_options_json(), "{\"composite_blend\":false}");

    w.set_pad_mode(false);
    w.set_use_wasm_jit(false);
    w.set_region("pal");
    assert!(w
        .descriptor_json()
        .contains(&SEGA32X_PAL_FPS_NUM.to_string()));
    w.set_32x_config("ntsc-u", true, false, false);
    assert!(w
        .descriptor_json()
        .contains(&SEGA32X_NTSC_FPS_NUM.to_string()));

    // Run frames through Hybrid ABI bridge + exercise SaveState, Rewind, Cheats, and Export Media
    w.set_rewind_config(true, 64, 2);
    for _ in 0..8 {
        let samples = w.run_frame(0.5, true).unwrap();
        assert!(
            samples >= 700,
            "expected >= 700 audio frames/samples, got {samples}"
        );
    }
    assert_eq!(w.frame_number(), 8);
    assert_eq!(w.video_width(0), 320);
    assert_eq!(w.video_height(0), 224);
    assert!(!w.export_media(media_slots::SAVE).is_empty());

    let cheat_id = w.add_cheat("SdramHp", "06003200:0063").unwrap();
    assert!(w.cheats_json().contains("SdramHp"));
    let _ = w.run_frame(0.5, false).unwrap();
    let rd = w.debug_read_memory(SEGA32X_CHEAT_REGION_SDRAM, 0x3200, 2);
    assert_eq!(rd, vec![0x00, 0x63]);
    assert!(w.remove_cheat(cheat_id));

    let st = w.save_state(true).unwrap();
    let frame_before_rw = w.frame_number();
    let rw_frame = w.rewind_frames(2).unwrap();
    assert!(rw_frame < frame_before_rw);
    w.load_state(&st, true).unwrap();
    assert!(w.run_frame(0.5, true).unwrap() >= 700);
    assert_eq!(w.frame_number(), frame_before_rw + 1);
    assert!(w.clear_firmware("unknown-slot").is_err());
    assert!(w.clear_firmware(firmware_ids::BOOT_M).is_ok());
    assert!(w.debug_memory_regions_json().contains("SDRAM_32X"));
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
fn step_instruction_debug_probe_step_cycles_and_release_throughput() {
    let mut machine = Sega32xMachine::new();
    let mut fb = make_fb();
    let mut audio = NullAudioSink::new();
    let input = InputFrame::neutral();

    let dis = machine.disassemble(0, machine.m68k().pc, 2);
    let next_pc = dis[1].addr;
    let bp_id = machine.set_breakpoint(0, next_pc, BreakpointKind::Execute);
    let mut probe = TraceCollector::default();
    {
        let mut ctx = FrameContext::new(&input, &mut fb, &mut audio);
        let st = machine
            .step_instruction(&mut ctx, Some(&mut probe))
            .unwrap();
        assert_eq!(st.instructions_executed, 1);
        assert_eq!(st.hit_breakpoint, Some(bp_id));
    }
    assert_eq!(probe.records.len(), 1);
    assert!(probe.mem_hits > 0);
    machine.clear_breakpoint(bp_id);

    {
        let mut ctx = FrameContext::new(&input, &mut fb, &mut audio);
        let st = machine.step_cycles(200, &mut ctx).unwrap();
        assert!(st.cycles_executed >= 200);
        assert!(st.instructions_executed > 0);
    }

    // Release-mode native throughput check (docs/systems/32x.md: >= 10x realtime / >= 600 FPS)
    if !cfg!(debug_assertions) {
        let mut bench = Sega32xMachine::new();
        let mut v_audio = VecAudioSink::with_capacity_frames(2048);
        let t0 = Instant::now();
        let frames = 120u32;
        for _ in 0..frames {
            fb.begin_frame();
            v_audio.clear();
            let mut ctx = FrameContext::new(&input, &mut fb, &mut v_audio);
            bench.run_frame(&mut ctx).unwrap();
        }
        let secs = t0.elapsed().as_secs_f64();
        let fps = f64::from(frames) / secs.max(1e-6);
        assert!(
            fps >= 600.0,
            "release native Sega 32X throughput {fps:.1} FPS below 600 FPS (10x realtime)"
        );
    }
}

#[test]
fn icd_mars_hle_handshake_comm8_checksum_m_ok_s_ok_and_32x_g_vectors() {
    // Synthesize a clean-room `ICD_MARS`-protocol `.32x` ROM exercising:
    // 1. Cold start holding SH-2s in reset (`ADEN=0, RES=0, REN=1`).
    // 2. 68k verifying `REN=1` while `RES=0`, setting `ADEN=1, RES=0`, then `RES 0->1`.
    // 3. HLE `32x-m` copying SDRAM, writing 16-bit ROM checksum to `COMM8`, waiting for 68k to
    //    verify `COMM8 == ROM[0x18E]` and clear `COMM8 = 0`, writing `'M_OK'` to `COMM0..2`, and
    //    jumping to `master_entry_pc` with `VBR = master_vbr` and `SR = 0xF0`.
    // 4. HLE `32x-s` syncing on `COMM8`, writing `'S_OK'` to `COMM4..6`, and jumping to
    //    `slave_entry_pc` with `VBR = slave_vbr` and `SR = 0xF0`.
    // 5. HLE `32x-g` vector table mapping `i = 2..=63` (`0x78` VBlank -> `0x0088_02AE`) cleanly!
    const ROM_SIZE: usize = 65_536;
    const MASTER_ENTRY: u32 = 0x0600_0100;
    const SLAVE_ENTRY: u32 = 0x0600_0200;
    const MASTER_VBR: u32 = 0x0600_0040;
    const SLAVE_VBR: u32 = 0x0600_0080;

    let mut rom = vec![0u8; ROM_SIZE];
    let put16 = |buf: &mut [u8], off: usize, v: u16| {
        buf[off..off + 2].copy_from_slice(&v.to_be_bytes());
    };
    let put32 = |buf: &mut [u8], off: usize, v: u32| {
        buf[off..off + 4].copy_from_slice(&v.to_be_bytes());
    };

    // Vectors: SP = 0x0100_0000, Reset & all exception slots = 0x0000_03F0 (like real 32X ROMs)
    put32(&mut rom, 0x00, 0x0100_0000);
    for i in 1..64usize {
        put32(&mut rom, i * 4, 0x0000_03F0);
    }

    // Standard header
    rom[0x100..0x110].copy_from_slice(b"SEGA 32X        ");
    put32(&mut rom, 0x1A0, 0x0000_0000);
    put32(&mut rom, 0x1A4, (ROM_SIZE - 1) as u32);
    rom[0x1F0..0x1F3].copy_from_slice(b"JUE");

    // 68k 6-byte jump table at 0x0200 (VBlank vector 0x78 -> 0x0088_02AE -> JMP $00880880)
    put16(&mut rom, 0x200, 0x4EF9);
    put32(&mut rom, 0x202, 0x0088_0800);
    put16(&mut rom, 0x2AE, 0x4EF9);
    put32(&mut rom, 0x2B0, 0x0088_0880);

    // MARS header (`0x3C0..0x3EF`)
    rom[0x3C0..0x3D0].copy_from_slice(b"CLEAN ICD TEST  ");
    put32(&mut rom, 0x3D4, 0x0000_2000); // SDRAM src
    put32(&mut rom, 0x3D8, 0x0600_0000); // SDRAM dst
    put32(&mut rom, 0x3DC, 0x0000_0400); // SDRAM len
    put32(&mut rom, 0x3E0, MASTER_ENTRY);
    put32(&mut rom, 0x3E4, SLAVE_ENTRY);
    put32(&mut rom, 0x3E8, MASTER_VBR);
    put32(&mut rom, 0x3EC, SLAVE_VBR);

    // 68k ICD_MARS entry at 0x03F0
    let mut c3f0: Vec<u16> = Vec::new();
    // MOVE.L #0, $00A15128 (clear COMM8..10)
    c3f0.extend_from_slice(&[0x23FC, 0x0000, 0x0000, 0x00A1, 0x5128]);
    // BTST #7, $00A15101; BEQ -10 (verify REN == 1 while RES == 0)
    c3f0.extend_from_slice(&[0x0839, 0x0007, 0x00A1, 0x5101, 0x67F6]);
    // MOVE.B #$01, $00A15101 (ADEN=1, RES=0)
    c3f0.extend_from_slice(&[0x13FC, 0x0001, 0x00A1, 0x5101]);
    // BTST #7, $00A15101; BEQ -10 (verify REN stays 1 after writing RES=0!)
    c3f0.extend_from_slice(&[0x0839, 0x0007, 0x00A1, 0x5101, 0x67F6]);
    // JMP $00880440
    c3f0.extend_from_slice(&[0x4EF9, 0x0088, 0x0440]);
    for (idx, &w) in c3f0.iter().enumerate() {
        put16(&mut rom, 0x3F0 + idx * 2, w);
    }

    // 68k handshake + VBlank setup at 0x0440 (executed via $0088_0440)
    let mut c440: Vec<u16> = Vec::new();
    // Clear COMM0..6
    c440.extend_from_slice(&[0x23FC, 0x0000, 0x0000, 0x00A1, 0x5120]);
    c440.extend_from_slice(&[0x23FC, 0x0000, 0x0000, 0x00A1, 0x5124]);
    // Release SH-2s: ADEN=1, RES=1 (`RES 0->1`)
    c440.extend_from_slice(&[0x13FC, 0x0003, 0x00A1, 0x5101]);
    // Load expected checksum ROM[0x18E] into D6
    c440.extend_from_slice(&[0x3C39, 0x0088, 0x018E]);
    // Poll COMM8 ($A15128) until non-zero
    c440.extend_from_slice(&[0x3439, 0x00A1, 0x5128, 0x67F8]);
    // Compare COMM8 == D6; hang if mismatch (`CMP.W D6, D2; BEQ +2; BRA -2`)
    c440.extend_from_slice(&[0xB446, 0x6702, 0x60FE]);
    // Clear COMM8..14 -> releases HLE 32x-m & 32x-s!
    c440.extend_from_slice(&[0x23FC, 0x0000, 0x0000, 0x00A1, 0x5128]);
    c440.extend_from_slice(&[0x23FC, 0x0000, 0x0000, 0x00A1, 0x512C]);
    // Wait for COMM0..2 == 'M_OK' (`0x4D5F_4F4B`)
    c440.extend_from_slice(&[0x0CB9, 0x4D5F, 0x4F4B, 0x00A1, 0x5120, 0x66F4]);
    // Record M_OK marker at WRAM $FF0100
    c440.extend_from_slice(&[0x33FC, 0x1111, 0x00FF, 0x0100]);
    // Wait for COMM4..6 == 'S_OK' (`0x535F_4F4B`)
    c440.extend_from_slice(&[0x0CB9, 0x535F, 0x4F4B, 0x00A1, 0x5124, 0x66F4]);
    // Record S_OK marker at WRAM $FF0102
    c440.extend_from_slice(&[0x33FC, 0x2222, 0x00FF, 0x0102]);
    // Enable MD VDP VINT ($C00004 = $8164) & unmask 68k IRQs (`STOP #$2000; BRA -6`)
    c440.extend_from_slice(&[0x33FC, 0x8164, 0x00C0, 0x0004, 0x4E72, 0x2000, 0x60FA]);
    for (idx, &w) in c440.iter().enumerate() {
        put16(&mut rom, 0x440 + idx * 2, w);
    }

    // 68k VBlank ISR at 0x0880 (entered via HLE 32x-g vector 0x78 -> 0x0088_02AE)
    put16(&mut rom, 0x880, 0x5279); // ADDQ.W #1, $00FF0104
    put32(&mut rom, 0x882, 0x00FF_0104);
    put16(&mut rom, 0x886, 0x4E73); // RTE

    // Master SH-2 code in SDRAM image (`0x2100` -> `0x0600_0100`):
    // Records entry SR -> 0x2600_0300, entry VBR -> 0x2600_0304, sentinel -> 0x2600_0308, then SLEEP
    let mut m_asm = Sh2Asm::new(MASTER_ENTRY);
    m_asm.mov_l_imm(1, 0x2600_0300);
    m_asm.w16(0x0002); // STC SR, R0
    m_asm.mov_l_store(0, 1);
    m_asm.w16(0x0022); // STC VBR, R0
    m_asm.mov_l_store_disp(0, 1, 1);
    m_asm.mov_l_imm(0, 0x4D41_5253);
    m_asm.mov_l_store_disp(0, 2, 1);
    let m_halt = m_asm.pc();
    m_asm.sleep();
    m_asm.bra_to(m_halt);
    m_asm.nop();
    m_asm.flush_literals();
    rom[0x2100..0x2100 + m_asm.buf.len()].copy_from_slice(&m_asm.buf);

    // Slave SH-2 code in SDRAM image (`0x2200` -> `0x0600_0200`):
    // Records entry SR -> 0x2600_0310, entry VBR -> 0x2600_0314, sentinel -> 0x2600_0318, then SLEEP
    let mut s_asm = Sh2Asm::new(SLAVE_ENTRY);
    s_asm.mov_l_imm(1, 0x2600_0310);
    s_asm.w16(0x0002); // STC SR, R0
    s_asm.mov_l_store(0, 1);
    s_asm.w16(0x0022); // STC VBR, R0
    s_asm.mov_l_store_disp(0, 1, 1);
    s_asm.mov_l_imm(0, 0x534C_5621);
    s_asm.mov_l_store_disp(0, 2, 1);
    let s_halt = s_asm.pc();
    s_asm.sleep();
    s_asm.bra_to(s_halt);
    s_asm.nop();
    s_asm.flush_literals();
    rom[0x2200..0x2200 + s_asm.buf.len()].copy_from_slice(&s_asm.buf);

    // Compute and write valid 16-bit ROM checksum at 0x18E
    let csum = compute_rom_checksum(&rom);
    assert_ne!(csum, 0);
    put16(&mut rom, 0x18E, csum);

    let hdr = MarsHeader::parse(&rom);
    assert!(hdr.is_32x);
    assert!(hdr.has_icd_mars, "must detect ICD_MARS protocol ROM");
    assert_eq!(hdr.rom_checksum, csum);

    let mut machine = Sega32xMachine::new();
    machine.load_cartridge_bytes(&rom).unwrap();

    // At cold reset (before 68k runs), SH-2s must be held in reset with REN=1!
    assert!(!machine.bus().mars.aden);
    assert!(!machine.bus().mars.res);
    assert!(machine.bus().mars.ren);
    assert!(!machine.bus().mars.sh2_running());

    // Run 6 frames with ZERO BYO boot ROMs
    let mut fb = make_fb();
    let mut audio = NullAudioSink::new();
    let input = InputFrame::neutral();
    for _ in 0..6 {
        fb.begin_frame();
        let mut ctx = FrameContext::new(&input, &mut fb, &mut audio);
        machine.run_frame(&mut ctx).unwrap();
    }

    // Verify full 68k <-> Master SH-2 <-> Slave SH-2 handshake succeeded!
    let wram = machine.bus().md.m68k_ram();
    assert_eq!(read_be16(wram, 0x0100), 0x1111, "68k observed 'M_OK'");
    assert_eq!(read_be16(wram, 0x0102), 0x2222, "68k observed 'S_OK'");
    assert!(
        read_be16(wram, 0x0104) >= 4,
        "68k VBlank IRQ must route via HLE 32x-g vector 0x78 -> 0x0088_02AE, got {}",
        read_be16(wram, 0x0104)
    );

    // Verify Master & Slave SH-2 entry SR == 0xF0, VBR == header VBR, and SDRAM execution!
    let sdram = machine.bus().sdram.as_slice();
    assert_eq!(read_be32(sdram, 0x0300) & 0xF0, 0xF0, "Master entry SR=0xF0");
    assert_eq!(read_be32(sdram, 0x0304), MASTER_VBR, "Master entry VBR");
    assert_eq!(read_be32(sdram, 0x0308), 0x4D41_5253, "Master ran SDRAM");
    assert_eq!(read_be32(sdram, 0x0310) & 0xF0, 0xF0, "Slave entry SR=0xF0");
    assert_eq!(read_be32(sdram, 0x0314), SLAVE_VBR, "Slave entry VBR");
    assert_eq!(read_be32(sdram, 0x0318), 0x534C_5621, "Slave ran SDRAM");

    // Verify HLE 32x-g vector table directly (`0x78` -> `0x0088_02AE`, `0x08` -> `0x0088_0206`)
    let vblank_hi = machine.bus_mut().read16(0x0000_0078);
    let vblank_lo = machine.bus_mut().read16(0x0000_007A);
    assert_eq!(
        (u32::from(vblank_hi) << 16) | u32::from(vblank_lo),
        0x0088_02AE
    );
    let buserr_hi = machine.bus_mut().read16(0x0000_0008);
    let buserr_lo = machine.bus_mut().read16(0x0000_000A);
    assert_eq!(
        (u32::from(buserr_hi) << 16) | u32::from(buserr_lo),
        0x0088_0206
    );
    // When RV=1, 0x78 reverts to raw cartridge ROM (`0x0000_03F0`)
    machine.bus_mut().write16(0x00A1_5106, 0x0001);
    let raw_hi = machine.bus_mut().read16(0x0000_0078);
    let raw_lo = machine.bus_mut().read16(0x0000_007A);
    assert_eq!((u32::from(raw_hi) << 16) | u32::from(raw_lo), 0x0000_03F0);
}

#[test]
fn mars_ren_status_is_independent_of_res() {
    let mut mars = MarsRegs::new();
    mars.reset_boot(false, false);
    assert!(mars.ren, "REN starts 1 even while RES=0");
    assert!(!mars.res);
    assert!(!mars.sh2_running());
    assert_ne!(mars.read_m68k16(0x00) & 0x0080, 0, "bit 7 REN == 1");
    assert_eq!(mars.read_m68k16(0x00) & 0x0002, 0, "bit 1 RES == 0");

    // Writing ADEN=1, RES=0 via both 8-bit and 16-bit accesses keeps REN=1!
    mars.write_m68k8(0x01, 0x01);
    assert!(mars.aden);
    assert!(!mars.res);
    assert!(mars.ren, "8-bit write with RES=0 must keep REN=1");
    assert!(!mars.sh2_running());

    mars.write_m68k16(0x00, 0x0001);
    assert!(!mars.res);
    assert!(mars.ren, "16-bit write with RES=0 must keep REN=1");
    assert!(!mars.sh2_reset_strobe);

    // Transitioning RES 0 -> 1 asserts sh2_reset_strobe and starts SH-2s!
    mars.write_m68k8(0x01, 0x03);
    assert!(mars.res);
    assert!(mars.ren);
    assert!(mars.sh2_reset_strobe);
    assert!(mars.sh2_running());
}

#[cfg(feature = "native-jit")]
#[test]
fn sdram_subpage_64b_smc_isolation_prevents_same_page_data_thrash() {
    // Mirrors Tideline GT: hot Master SH-2 code at `0x0600_38C4` (page 3, sub-page 35) while
    // Slave SH-2 repeatedly writes per-frame sync data to `0x2600_3940` (SAME 4 KiB page 3,
    // disjoint 64-byte sub-page 37). Must incur ZERO false Cranelift SMC invalidations!
    // Then Slave writes directly to `0x2600_38C4` (sub-page 35) -> MUST invalidate!
    const ROM_SIZE: usize = 65_536;
    const CODE_ADDR: u32 = 0x0600_38C4;
    const DATA_ADDR: u32 = 0x2600_3940;
    const SLAVE_CODE: u32 = 0x0600_4000;

    let mut rom = vec![0u8; ROM_SIZE];
    let put16 = |buf: &mut [u8], off: usize, v: u16| {
        buf[off..off + 2].copy_from_slice(&v.to_be_bytes());
    };
    let put32 = |buf: &mut [u8], off: usize, v: u32| {
        buf[off..off + 4].copy_from_slice(&v.to_be_bytes());
    };

    put32(&mut rom, 0x00, 0x00FF_FE00);
    put32(&mut rom, 0x04, 0x0000_0400);
    rom[0x100..0x110].copy_from_slice(b"SEGA 32X        ");
    rom[0x3C0..0x3D0].copy_from_slice(b"SMC SUBPAGE TEST");
    put32(&mut rom, 0x3D4, 0x0000_2000);
    put32(&mut rom, 0x3D8, 0x0600_0000);
    put32(&mut rom, 0x3DC, 0x0000_5000);
    put32(&mut rom, 0x3E0, CODE_ADDR);
    put32(&mut rom, 0x3E4, SLAVE_CODE);
    put32(&mut rom, 0x3E8, 0x0600_0000);
    put32(&mut rom, 0x3EC, 0x0600_0000);

    // 68k: idle loop (`BRA -2`)
    put16(&mut rom, 0x400, 0x60FE);

    // Master SH-2 hot loop at 0x0600_38C4 (within sub-page 0x0600_38C0..=0x0600_38FF):
    // Increments R5 in a tight loop and writes R5 to 0x2600_3944 (same page, disjoint sub-page 37!)
    let mut m_asm = Sh2Asm::new(CODE_ADDR);
    m_asm.mov_imm(5, 0);
    m_asm.mov_l_imm(6, DATA_ADDR + 4);
    let m_loop = m_asm.pc();
    m_asm.add_imm(5, 1);
    m_asm.mov_l_store(5, 6);
    m_asm.bra_to(m_loop);
    m_asm.nop();
    m_asm.flush_literals();
    assert!(
        m_asm.pc() <= 0x0600_3900,
        "Master code + literals must stay inside sub-page 35 (0x38C0..0x38FF)"
    );
    rom[0x2000 + 0x38C4..0x2000 + 0x38C4 + m_asm.buf.len()].copy_from_slice(&m_asm.buf);

    // Slave SH-2 loop at 0x0600_4000: repeatedly writes a counter to DATA_ADDR (`0x2600_3940`)
    let mut s_asm = Sh2Asm::new(SLAVE_CODE);
    s_asm.mov_imm(2, 0);
    s_asm.mov_l_imm(3, DATA_ADDR);
    let s_loop = s_asm.pc();
    s_asm.add_imm(2, 1);
    s_asm.mov_l_store(2, 3);
    s_asm.bra_to(s_loop);
    s_asm.nop();
    s_asm.flush_literals();
    rom[0x2000 + 0x4000..0x2000 + 0x4000 + s_asm.buf.len()].copy_from_slice(&s_asm.buf);

    let mut machine = Sega32xMachine::new();
    machine.set_use_native_jit(true);
    machine.load_cartridge_bytes(&rom).unwrap();

    let mut fb = make_fb();
    let mut audio = NullAudioSink::new();
    let input = InputFrame::neutral();
    for _ in 0..3 {
        fb.begin_frame();
        let mut ctx = FrameContext::new(&input, &mut fb, &mut audio);
        machine.run_frame(&mut ctx).unwrap();
    }

    assert!(
        read_be32(machine.bus().sdram.as_slice(), 0x3940) > 100,
        "Slave must hammer same-page data at 0x0600_3940"
    );
    assert!(
        read_be32(machine.bus().sdram.as_slice(), 0x3944) > 100,
        "Master must hammer same-page data at 0x0600_3944"
    );

    if machine.master_native_jit().is_native_active() {
        let stats = machine.master_native_jit().stats();
        assert!(stats.jit_hits > 0, "Master hot loop must compile in NJIT");
        assert_eq!(
            stats.native_cache.smc_invalidations, 0,
            "disjoint 64B sub-page writes on the same 4 KiB page must cause ZERO SMC invalidations"
        );

        // Now write directly into Master's active code sub-page (0x0600_38C4) as Slave -> MUST invalidate!
        let nop_word = 0x0009u16;
        machine.bus_mut().sh2_write16(CODE_ADDR + 4, nop_word, true);
        fb.begin_frame();
        let mut ctx = FrameContext::new(&input, &mut fb, &mut audio);
        machine.run_frame(&mut ctx).unwrap();

        assert!(
            machine.master_native_jit().stats().native_cache.smc_invalidations > 0,
            "same-64B-subpage code write MUST invalidate Master's compiled block"
        );
    }
}

#[test]
fn pwm_single_channel_dreq1_paces_one_unit_per_tm_pulse() {
    let mut machine = Sega32xMachine::new();
    // Configure Left-only PWM (`LMD = 01`, `RMD = 00`, `RTP = 1`, `TM = 1`), PWMCYCLE = 101 (period = 100)
    machine.bus_mut().pwm.write_reg16(0x02, 101);
    machine.bus_mut().pwm.write_reg16(0x00, 0x0181);
    assert!(
        !machine.bus().pwm.dreq1_asserted(),
        "DREQ1 not asserted before TM pulse"
    );

    // Populate 16 source samples in SDRAM at 0x0600_3400
    for i in 0..16usize {
        let w = (0x0100 + i * 16) as u16;
        machine.bus_mut().sdram[0x3400 + i * 2..0x3400 + i * 2 + 2]
            .copy_from_slice(&w.to_be_bytes());
    }

    // Arm Slave SH-2 DMAC Channel 1 (`SAR1 = 0x2600_3400`, `DAR1 = 0x2000_4034` PWMLCH,
    // `TCR1 = 16`, 16-bit src-inc dst-fixed external DREQ1)
    {
        let st = machine.slave_sh2_mut().state_mut();
        st.periph.dmac.channels[1].sar = 0x2600_3400;
        st.periph.dmac.channels[1].dar = 0x2000_4034;
        st.periph.dmac.channels[1].tcr = 16;
        st.periph.dmac.channels[1].chcr = 0x1401; // SM=1 (src inc), DM=0 (dst fixed), TS=1 (16-bit), DE=1
        st.periph.dmac.dmaor = 1;
    }

    // Tick ONE TM pulse -> DREQ1 asserts -> service_sh2_dreq transfers EXACTLY 1 word (no runaway!)
    assert!(machine.bus_mut().pwm.tick(100));
    assert!(machine.bus().pwm.dreq1_asserted());
    machine.service_sh2_dreq();

    assert_eq!(
        machine.slave_sh2().periph().dmac.channels[1].tcr,
        15,
        "single-channel RTP must pace 1 DMAC transfer per TM pulse (not drain TCR1!)"
    );
    assert!(
        !machine.bus().pwm.dreq1_asserted(),
        "DREQ1 must clear after servicing the TM pulse"
    );
    assert_eq!(machine.bus().pwm.left_fifo.len(), 1);
    assert!(machine.bus().pwm.right_fifo.is_empty());

    // Also verify filling only the active Left FIFO clears DREQ1 even when Right FIFO is empty!
    assert!(machine.bus_mut().pwm.tick(100)); // pops 1 (len 0), asserts DREQ1
    assert!(machine.bus().pwm.dreq1_asserted());
    machine.bus_mut().pwm.write_reg16(0x04, 0x0110);
    machine.bus_mut().pwm.write_reg16(0x04, 0x0120);
    machine.bus_mut().pwm.write_reg16(0x04, 0x0130); // Left FIFO now FULL (3/3)
    assert!(
        !machine.bus().pwm.dreq1_asserted(),
        "DREQ1 must deassert when all active channels (LMD=01, RMD=00) are full"
    );
}

#[test]
fn step_instruction_advances_sh2_autofill_and_pwm() {
    let mut machine = Sega32xMachine::new();
    let mut fb = make_fb();
    let mut audio = NullAudioSink::new();
    let input = InputFrame::neutral();

    // Trigger a short SuperVDP Auto-Fill (`AFLR = 3` -> `fen_busy_cycles = 7 + 3*4 = 19`) and enable PWM
    machine.bus_mut().vdp32x.write_reg16(0x04, 3);
    machine.bus_mut().vdp32x.write_reg16(0x06, 0x0100);
    machine.bus_mut().vdp32x.write_reg16(0x08, 0xABCD);
    assert!(machine.bus().vdp32x.fen_busy_cycles > 0);
    machine.bus_mut().pwm.write_reg16(0x02, 50);
    machine.bus_mut().pwm.write_reg16(0x00, 0x0105);

    let m_cyc_before = machine.master_sh2().cycles();
    let s_cyc_before = machine.slave_sh2().cycles();

    for _ in 0..8 {
        let mut ctx = FrameContext::new(&input, &mut fb, &mut audio);
        let st = machine.step_instruction(&mut ctx, None).unwrap();
        assert_eq!(st.instructions_executed, 1);
    }

    assert_eq!(
        machine.bus().vdp32x.fen_busy_cycles,
        0,
        "step_instruction must drain SuperVDP Auto-Fill fen_busy_cycles instead of freezing"
    );
    assert!(
        machine.master_sh2().cycles() > m_cyc_before,
        "step_instruction must advance Master SH-2"
    );
    assert!(
        machine.slave_sh2().cycles() > s_cyc_before,
        "step_instruction must advance Slave SH-2"
    );
}

#[test]
fn supervdp_dram_ignores_8bit_zero_writes_while_allowing_16bit_and_32bit_zero() {
    let mut v32 = Sega32xVdp::new(false, false);
    v32.write_dram16(0x0400, 0x1234);
    assert_eq!(v32.read_dram16(0x0400), 0x1234);

    // 8-bit 0x00 writes to normal DRAM must be ignored (per real 32X SuperVDP hardware)
    v32.write_dram8(0x0400, 0x00);
    v32.write_dram8(0x0401, 0x00);
    assert_eq!(
        v32.read_dram16(0x0400),
        0x1234,
        "8-bit 0x00 writes to normal DRAM must be ignored"
    );

    // Non-zero 8-bit writes still commit normally
    v32.write_dram8(0x0400, 0x56);
    assert_eq!(v32.read_dram16(0x0400), 0x5634);

    // 16-bit and 32-bit writes DO store 0x00 into normal DRAM
    v32.write_dram16(0x0400, 0x0000);
    assert_eq!(v32.read_dram16(0x0400), 0x0000);

    v32.write_dram32(0x0404, 0xDEAD_BEEF);
    v32.write_dram32(0x0404, 0x0000_0000);
    assert_eq!(v32.read_dram32(0x0404), 0x0000_0000);
}
