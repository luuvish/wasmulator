// SPDX-License-Identifier: MIT
//! Comprehensive Tier 1–3 verification suite for Nintendo Virtual Boy (`wasmulator-vb`).

use alloc::boxed::Box;
use alloc::vec;
use alloc::vec::Vec;
use wasmulator_core_api::{
    BreakpointKind, CheatEntry, CheatKind, CheatTable, CpuTraceRecord, DebugInspector, DebugProbe,
    FrameContext, InputFrame, Machine, MemoryBlockStorage, NullAudioSink, OwnedFramebuffer,
    ResetKind, SystemId, VecAudioSink,
};
use wasmulator_cpu_v810::V810Bus;
use wasmulator_runtime::{
    load_machine_state, save_machine_state, CheatEngine, RewindBuffer, RewindConfig, SchemaPolicy,
};

use crate::bus::{
    DIRTY_PAGE_VIP_DRAM_BASE, VB_MAIN_RAM_PAGES, VB_MAIN_RAM_TRACKED_BYTES, VB_WRAM_BYTES,
};
use crate::input::{
    encode_vb_button_mask_to_hw, encode_vb_gamepad_serial, scr_bits, vb_hw_pad_bits,
    VB_GAMEPAD_READ_CYCLES,
};
use crate::machine::{VbMachine, VB_SCHEMA_VERSION};
use crate::profile::{
    media_slots, vb_button_bits, VbConfig, VbEyeSelect, VbStereoMode, VB_CYCLES_PER_FRAME,
    VB_DESCRIPTOR, VB_DISPLAY_HEIGHT, VB_DISPLAY_MAX_HEIGHT, VB_DISPLAY_MAX_WIDTH,
    VB_DISPLAY_WIDTH, VB_SBS_DISPLAY_WIDTH,
};
use crate::smoke_rom::{build_synthetic_smoke_rom, smoke_addrs, SMOKE_ROM_BYTES};
use crate::sram::{VbSram, VB_SRAM_DEFAULT_BYTES, VB_SRAM_MAX_BYTES};
use crate::timer::{tcr_bits, VB_TIMER_PERIOD_100US, VB_TIMER_PERIOD_20US};
use crate::vip::{
    dp_bits, vip_irq, VbVip, VIP_DRAM_BYTES, VRAM_COLTABLE_L_OFFSET, VRAM_COLTABLE_R_OFFSET,
    VRAM_OAM_OFFSET, VRAM_WORLDS_OFFSET,
};
use crate::vsu::{VbVsu, VSU_CYCLES_PER_SAMPLE, VSU_NOISE_TAP_BITS};

#[cfg(feature = "wasm")]
use crate::wasm_api::WasmulatorVb;

fn run_frames(
    m: &mut VbMachine,
    count: usize,
    input: &InputFrame,
) -> (OwnedFramebuffer, VecAudioSink) {
    let mut fb = OwnedFramebuffer::new_single(VB_DISPLAY_MAX_WIDTH, VB_DISPLAY_MAX_HEIGHT);
    let mut audio = VecAudioSink::with_capacity_frames(2048);
    for _ in 0..count {
        fb.begin_frame();
        audio.clear();
        let mut ctx = FrameContext::new(input, &mut fb, &mut audio);
        m.run_frame(&mut ctx).unwrap();
    }
    (fb, audio)
}

fn read_wram_u32(m: &VbMachine, addr: u32) -> u32 {
    let off = (addr & 0xFFFF) as usize;
    u32::from_le_bytes([
        m.bus().wram[off],
        m.bus().wram[off + 1],
        m.bus().wram[off + 2],
        m.bus().wram[off + 3],
    ])
}

#[test]
fn descriptor_and_profile_contracts() {
    let desc = &VB_DESCRIPTOR;
    assert_eq!(desc.id, SystemId::Vb);
    assert_eq!(desc.id as u16, 22);
    assert!((desc.native_fps() - 50.2715).abs() < 0.0005);
    assert!(!desc.supports_gpu_3d);
    assert!(desc.supports_save_state);
    assert_eq!(desc.default_rewind_stride, 1);
    assert!(desc.firmware_slots.is_empty());
    assert_eq!(desc.displays.len(), 1);
    assert_eq!(desc.displays[0].max_width, 768);
    assert_eq!(desc.displays[0].max_height, 224);
    assert_eq!(desc.media_slots.len(), 2);
    assert_eq!(desc.media_slots[0].slot_id, media_slots::CART);
    assert_eq!(desc.media_slots[1].slot_id, media_slots::SRAM);

    assert_eq!(
        VbStereoMode::try_from_slug("anaglyph-red-cyan"),
        Some(VbStereoMode::AnaglyphRedCyan)
    );
    assert_eq!(
        VbStereoMode::try_from_slug("2d-red"),
        Some(VbStereoMode::MonochromeRed)
    );
    assert_eq!(
        VbStereoMode::try_from_slug("2d-grayscale"),
        Some(VbStereoMode::Grayscale)
    );
    assert_eq!(
        VbStereoMode::try_from_slug("sbs-3d"),
        Some(VbStereoMode::SideBySide3d)
    );
    assert_eq!(
        VbStereoMode::try_from_slug("anaglyph-red-blue"),
        Some(VbStereoMode::AnaglyphRedBlue)
    );
    assert_eq!(VbStereoMode::try_from_slug("invalid"), None);
    assert_eq!(
        VbStereoMode::SideBySide3d.output_dimensions(),
        (VB_SBS_DISPLAY_WIDTH, VB_DISPLAY_HEIGHT)
    );
    assert_eq!(
        VbStereoMode::AnaglyphRedCyan.output_dimensions(),
        (VB_DISPLAY_WIDTH, VB_DISPLAY_HEIGHT)
    );

    assert_eq!(VbEyeSelect::from_slug("right"), VbEyeSelect::Right);
    assert_eq!(VbEyeSelect::from_slug("left"), VbEyeSelect::Left);
    assert_eq!(VbConfig::normalize_anaglyph_ghosting(180), 100);
    assert_eq!(VbConfig::normalize_parallax_scale(350), 200);
}

#[test]
fn bus_27bit_mirroring_char_ram_and_rom_reset_vector() {
    let mut m = VbMachine::new();

    // Region 5 WRAM mirrors across entire 16 MiB range (`$0500_0000..$05FF_FFFF`) and upper 5 bits.
    m.bus_mut().write32(0x0500_1234, 0xDEAD_BEEF);
    assert_eq!(m.bus_mut().read32(0x05FF_1234), 0xDEAD_BEEF);
    assert_eq!(m.bus_mut().read32(0x8501_1234), 0xDEAD_BEEF);

    // Region 0 Character RAM contiguous mirror `$78000..$7FFFF` aliases `$06000/$0E000/$16000/$1E000`.
    m.bus_mut().write16(0x0007_8002, 0x1234); // Char Table 0 + 2
    assert_eq!(m.bus_mut().read16(0x0000_6002), 0x1234);
    m.bus_mut().write16(0x0007_A004, 0x5678); // Char Table 1 + 4
    assert_eq!(m.bus_mut().read16(0x0000_E004), 0x5678);
    m.bus_mut().write16(0x0007_C006, 0x9ABC); // Char Table 2 + 6
    assert_eq!(m.bus_mut().read16(0x0001_6006), 0x9ABC);
    m.bus_mut().write16(0x0007_E008, 0xDEF0); // Char Table 3 + 8
    assert_eq!(m.bus_mut().read16(0x0001_E008), 0xDEF0);

    // Region 7 ROM mirrors `$FFFF_FFF0` to the end of the mounted ROM (`SMOKE_ROM_BYTES - 0x10`).
    let rom = build_synthetic_smoke_rom();
    assert_eq!(rom.len(), SMOKE_ROM_BYTES);
    let expected_reset_word = u32::from_le_bytes([
        rom[SMOKE_ROM_BYTES - 16],
        rom[SMOKE_ROM_BYTES - 15],
        rom[SMOKE_ROM_BYTES - 14],
        rom[SMOKE_ROM_BYTES - 13],
    ]);
    assert_eq!(m.bus().peek32_bus(0xFFFF_FFF0), expected_reset_word);
    assert_eq!(m.bus().peek32_bus(0x07FF_FFF0), expected_reset_word);
    assert_eq!(m.bus().cart.header.title, "WASMULATOR VB SMOKE");
}

#[test]
fn gamepad_serial_dual_dpad_mapping_and_irq() {
    // Verify all 14 locked Dual-D-Pad button bits map 1:1 to hardware 16-bit serial bits + signature.
    let pairs = [
        (vb_button_bits::L_UP, vb_hw_pad_bits::L_UP),
        (vb_button_bits::L_DOWN, vb_hw_pad_bits::L_DOWN),
        (vb_button_bits::L_LEFT, vb_hw_pad_bits::L_LEFT),
        (vb_button_bits::L_RIGHT, vb_hw_pad_bits::L_RIGHT),
        (vb_button_bits::R_UP, vb_hw_pad_bits::R_UP),
        (vb_button_bits::R_DOWN, vb_hw_pad_bits::R_DOWN),
        (vb_button_bits::R_LEFT, vb_hw_pad_bits::R_LEFT),
        (vb_button_bits::R_RIGHT, vb_hw_pad_bits::R_RIGHT),
        (vb_button_bits::A, vb_hw_pad_bits::A),
        (vb_button_bits::B, vb_hw_pad_bits::B),
        (vb_button_bits::L, vb_hw_pad_bits::L),
        (vb_button_bits::R, vb_hw_pad_bits::R),
        (vb_button_bits::START, vb_hw_pad_bits::START),
        (vb_button_bits::SELECT, vb_hw_pad_bits::SELECT),
    ];
    for (in_bit, hw_bit) in pairs {
        let encoded = encode_vb_button_mask_to_hw(in_bit);
        assert_eq!(encoded, vb_hw_pad_bits::SIGNATURE | hw_bit);
    }

    // Analog Right Stick -> R-Pad fallback.
    let mut inp = InputFrame::neutral();
    inp.set_axis(0, 2, -25_000); // RX left -> R_LEFT
    inp.set_axis(0, 3, 25_000); // RY down -> R_DOWN
    let hw = encode_vb_gamepad_serial(&inp);
    assert_ne!(hw & vb_hw_pad_bits::R_LEFT, 0);
    assert_ne!(hw & vb_hw_pad_bits::R_DOWN, 0);

    // Hardware serial read (`HW_SI`) raises `SI_STAT` for 640 cycles then fires Level 0 IRQ when unmasked.
    let mut m = VbMachine::new();
    inp.set_button(0, vb_button_bits::A | vb_button_bits::START, true);
    m.bus_mut().gamepad.latch_input(&inp);
    m.bus_mut().write8(0x0200_0028, scr_bits::HW_SI); // K_INT_INH = 0
    assert_ne!(m.bus_mut().read8(0x0200_0028) & scr_bits::SI_STAT, 0);
    assert!(!m.bus().gamepad.irq_active());

    m.bus_mut().gamepad.tick(VB_GAMEPAD_READ_CYCLES);
    assert_eq!(m.bus_mut().read8(0x0200_0028) & scr_bits::SI_STAT, 0);
    assert!(m.bus().gamepad.irq_active());
    assert_eq!(m.bus().pending_irq(), Some((0, 0xFFFF_FE00)));
    let data = u16::from(m.bus_mut().read8(0x0200_0010))
        | (u16::from(m.bus_mut().read8(0x0200_0014)) << 8);
    assert_ne!(data & vb_hw_pad_bits::A, 0);
    assert_ne!(data & vb_hw_pad_bits::START, 0);
}

#[test]
fn hardware_timer_20us_and_100us_and_irq_priority() {
    let mut m = VbMachine::new();

    // 20 us mode (400 cycles/tick), reload = 5 -> zero after 2000 cycles!
    m.bus_mut().write8(0x0200_0018, 5); // TLR
    m.bus_mut().write8(0x0200_001C, 0); // THR
    m.bus_mut().write8(
        0x0200_0020,
        tcr_bits::T_ENB | tcr_bits::T_INT | tcr_bits::T_CLK_SEL | tcr_bits::Z_STAT_CLR,
    );
    assert_eq!(m.bus().timer.tick_period_cycles(), VB_TIMER_PERIOD_20US);
    m.bus_mut().timer.tick(VB_TIMER_PERIOD_20US * 4);
    assert!(!m.bus().timer.irq_active());
    m.bus_mut().timer.tick(VB_TIMER_PERIOD_20US);
    assert!(m.bus().timer.irq_active());
    assert_eq!(m.bus().pending_irq(), Some((1, 0xFFFF_FE10)));

    // 100 us mode (2000 cycles/tick), clear Z-Stat via Z_STAT_CLR.
    m.bus_mut().write8(0x0200_0018, 2);
    m.bus_mut().write8(
        0x0200_0020,
        tcr_bits::T_ENB | tcr_bits::T_INT | tcr_bits::Z_STAT_CLR,
    );
    assert_eq!(m.bus().timer.tick_period_cycles(), VB_TIMER_PERIOD_100US);
    assert!(!m.bus().timer.irq_active());
    m.bus_mut().timer.tick(VB_TIMER_PERIOD_100US * 2);
    assert!(m.bus().timer.irq_active());

    // Verify Hardware IRQ Priority: VIP (Level 4) > Timer (Level 1) > Gamepad (Level 0).
    m.bus_mut().gamepad.irq_pending = true;
    m.bus_mut().gamepad.scr = 0; // unmask gamepad IRQ
    assert_eq!(m.bus().pending_irq(), Some((1, 0xFFFF_FE10))); // Timer beats Gamepad

    m.bus_mut().vip.intenb = vip_irq::XPEND;
    m.bus_mut().vip.intpnd = vip_irq::XPEND;
    assert_eq!(m.bus().pending_irq(), Some((4, 0xFFFF_FE40))); // VIP beats Timer & Gamepad
}

#[test]
fn vip_all_world_types_parallax_scale_and_coltable_shading() {
    let mut vip = VbVip::new();
    let mut dirty = wasmulator_runtime::DirtyPageBitset::new(VB_MAIN_RAM_PAGES);

    vip.dpctrl = dp_bits::DISP;
    vip.disp_fb = 0;
    vip.draw_fb = 0;
    vip.brt1 = 32;
    vip.brt2 = 64;
    vip.brt3 = 32;
    vip.gplt[0] = 0xE4;
    vip.jplt[0] = 0xE4;
    vip.bkcol = 0;

    // Upload solid 8×8 Tile 1 (shade 1), Tile 2 (shade 2), Tile 3 (shade 3) into Char Table 0.
    for row in 0..8usize {
        let base1 = 0x6000 + 16 + row * 2;
        vip.dram[base1..base1 + 2].copy_from_slice(&0x5555u16.to_le_bytes()); // shade 1
        let base2 = 0x6000 + 32 + row * 2;
        vip.dram[base2..base2 + 2].copy_from_slice(&0xAAAAu16.to_le_bytes()); // shade 2
        let base3 = 0x6000 + 48 + row * 2;
        vip.dram[base3..base3 + 2].copy_from_slice(&0xFFFFu16.to_le_bytes()); // shade 3
    }

    // BGMap 0: Tile 1 at tile (2, 0) -> x = 16..24, y = 0..8
    vip.vram[2 * 2..2 * 2 + 2].copy_from_slice(&0x0001u16.to_le_bytes());
    // BGMap 1 ($2000): Tile 2 at tile (4, 0) -> x = 32..40, y = 0..8
    vip.vram[0x2000 + 4 * 2..0x2000 + 4 * 2 + 2].copy_from_slice(&0x0002u16.to_le_bytes());

    // World 31: Normal BG (`BGM=0`, BGMap 0), GX=10, GP=4, GY=0, W=63, H=7
    let w31 = VRAM_WORLDS_OFFSET + 31 * 32;
    vip.vram[w31..w31 + 2].copy_from_slice(&0xC000u16.to_le_bytes()); // LON|RON|Normal|BG0
    vip.vram[w31 + 2..w31 + 4].copy_from_slice(&10u16.to_le_bytes()); // GX=10
    vip.vram[w31 + 4..w31 + 6].copy_from_slice(&4u16.to_le_bytes()); // GP=+4
    vip.vram[w31 + 6..w31 + 8].copy_from_slice(&0u16.to_le_bytes()); // GY=0
    vip.vram[w31 + 14..w31 + 16].copy_from_slice(&63u16.to_le_bytes()); // W=63
    vip.vram[w31 + 16..w31 + 18].copy_from_slice(&7u16.to_le_bytes()); // H=7

    // World 30: DUMMY (`LON=0, RON=0, END=0`) — must be skipped!
    let w30 = VRAM_WORLDS_OFFSET + 30 * 32;
    vip.vram[w30..w30 + 2].copy_from_slice(&0x0000u16.to_le_bytes());

    // World 29: H-Bias BG (`BGM=1`, BGMap 1), GY=8, W=127, H=7, Param at VRAM `$10000` (PARAM_BASE=0x8000)
    let w29 = VRAM_WORLDS_OFFSET + 29 * 32;
    vip.vram[w29..w29 + 2].copy_from_slice(&0xD001u16.to_le_bytes()); // LON|RON|HBias|BG1
    vip.vram[w29 + 6..w29 + 8].copy_from_slice(&8u16.to_le_bytes()); // GY=8
    vip.vram[w29 + 14..w29 + 16].copy_from_slice(&127u16.to_le_bytes()); // W=127
    vip.vram[w29 + 16..w29 + 18].copy_from_slice(&7u16.to_le_bytes()); // H=7
    vip.vram[w29 + 18..w29 + 20].copy_from_slice(&0x8000u16.to_le_bytes());
    // H-Bias row 0: Left offset = -4, Right offset = +4
    vip.vram[0x10000..0x10002].copy_from_slice(&(-4i16).to_le_bytes());
    vip.vram[0x10002..0x10004].copy_from_slice(&4i16.to_le_bytes());

    // World 28: Affine BG (`BGM=2`, BGMap 1), GY=16, W=127, H=7, Param at VRAM `$11000` (PARAM_BASE=0x8800)
    let w28 = VRAM_WORLDS_OFFSET + 28 * 32;
    vip.vram[w28..w28 + 2].copy_from_slice(&0xE001u16.to_le_bytes());
    vip.vram[w28 + 6..w28 + 8].copy_from_slice(&16u16.to_le_bytes()); // GY=16
    vip.vram[w28 + 14..w28 + 16].copy_from_slice(&127u16.to_le_bytes());
    vip.vram[w28 + 16..w28 + 18].copy_from_slice(&7u16.to_le_bytes());
    vip.vram[w28 + 18..w28 + 20].copy_from_slice(&0x8800u16.to_le_bytes());
    // Affine row 0: mx = 32<<3 (256), mp = 2, my = 0, dx = 256 (0.5x = 2x zoom!), dy = 0
    vip.vram[0x11000..0x11002].copy_from_slice(&(32i16 << 3).to_le_bytes());
    vip.vram[0x11002..0x11004].copy_from_slice(&2i16.to_le_bytes());
    vip.vram[0x11004..0x11006].copy_from_slice(&0i16.to_le_bytes());
    vip.vram[0x11006..0x11008].copy_from_slice(&256i16.to_le_bytes());
    vip.vram[0x11008..0x1100A].copy_from_slice(&0i16.to_le_bytes());

    // World 27: OBJ World (`BGM=3`), SPT3 = 0, SPT2 = 0x3FF -> draws OBJ 0 (Tile 3 at JX=100, JP=5, JY=24)
    let w27 = VRAM_WORLDS_OFFSET + 27 * 32;
    vip.vram[w27..w27 + 2].copy_from_slice(&0xF000u16.to_le_bytes());
    vip.spt[3] = 0;
    vip.spt[2] = 0x03FF;
    vip.vram[VRAM_OAM_OFFSET..VRAM_OAM_OFFSET + 2].copy_from_slice(&100u16.to_le_bytes()); // JX=100
    vip.vram[VRAM_OAM_OFFSET + 2..VRAM_OAM_OFFSET + 4]
        .copy_from_slice(&(0xC000u16 | 5).to_le_bytes()); // LON|RON|JP=+5
    vip.vram[VRAM_OAM_OFFSET + 4..VRAM_OAM_OFFSET + 6].copy_from_slice(&24u16.to_le_bytes()); // JY=24
    vip.vram[VRAM_OAM_OFFSET + 6..VRAM_OAM_OFFSET + 8].copy_from_slice(&0x0003u16.to_le_bytes()); // Tile 3

    // World 26: END (`0x0040`)
    let w26 = VRAM_WORLDS_OFFSET + 26 * 32;
    vip.vram[w26..w26 + 2].copy_from_slice(&0x0040u16.to_le_bytes());

    // Render blocks 0..4 at 100% parallax.
    for sb in 0..4 {
        vip.render_block(sb, 100, &mut dirty, DIRTY_PAGE_VIP_DRAM_BASE);
    }

    // 1) Normal BG: tile at src_x=16..24, GX=10, GP=+4 -> Left eye at x=22..30, Right eye at x=30..38!
    assert_eq!(vip.get_fb_pixel(0, 0, 22, 0), 1);
    assert_eq!(vip.get_fb_pixel(1, 0, 22, 0), 0);
    assert_eq!(vip.get_fb_pixel(1, 0, 30, 0), 1);
    assert_eq!(vip.get_fb_pixel(0, 0, 30, 0), 0);

    // 2) H-Bias BG row 0 (`y=8`): Left samples `x-4` (tile at 36..44), Right samples `x+4` (tile at 28..36)!
    assert_eq!(vip.get_fb_pixel(0, 0, 38, 8), 2);
    assert_eq!(vip.get_fb_pixel(1, 0, 30, 8), 2);
    assert_eq!(vip.get_fb_pixel(0, 0, 30, 8), 0);

    // 3) Affine BG row 0 (`y=16`): 2x zoomed tile (16 screen pixels wide), shifted by `mp=2` between eyes!
    assert_eq!(vip.get_fb_pixel(0, 0, 12, 16), 2);
    assert_eq!(vip.get_fb_pixel(1, 0, 12, 16), 2);
    assert_eq!(vip.get_fb_pixel(0, 0, 17, 16), 2);
    assert_eq!(vip.get_fb_pixel(1, 0, 17, 16), 0);

    // 4) OBJ 0 (`y=24`): JX=100, JP=5 -> Left at x=95..103, Right at x=105..113!
    assert_eq!(vip.get_fb_pixel(0, 0, 96, 24), 3);
    assert_eq!(vip.get_fb_pixel(1, 0, 96, 24), 0);
    assert_eq!(vip.get_fb_pixel(1, 0, 108, 24), 3);
    assert_eq!(vip.get_fb_pixel(0, 0, 108, 24), 0);

    // 5) parallax_scale == 0 flattens Left & Right eyes identically!
    for sb in 0..4 {
        vip.render_block(sb, 0, &mut dirty, DIRTY_PAGE_VIP_DRAM_BASE);
    }
    assert_eq!(vip.get_fb_pixel(0, 0, 100, 24), 3);
    assert_eq!(vip.get_fb_pixel(1, 0, 100, 24), 3);
    assert_eq!(vip.get_fb_pixel(0, 0, 96, 24), 0);

    // 6) parallax_scale == 200 doubles disparity (`JP=5 -> 10`: Left at 90..98, Right at 110..118)!
    for sb in 0..4 {
        vip.render_block(sb, 200, &mut dirty, DIRTY_PAGE_VIP_DRAM_BASE);
    }
    assert_eq!(vip.get_fb_pixel(0, 0, 91, 24), 3);
    assert_eq!(vip.get_fb_pixel(1, 0, 115, 24), 3);
    assert_eq!(vip.get_fb_pixel(0, 0, 100, 24), 0);

    // 7) Verify BRT1..3 base levels & Column-Table shading (`0xFE` full vs `0x7F` half intensity).
    assert_eq!(vip.base_brightness_levels(), [0, 64, 128, 255]);
    vip.coltable_l_written = true;
    vip.coltable_r_written = true;
    vip.vram[VRAM_COLTABLE_L_OFFSET] = 0x7F; // cols 0..3 at ~50%
    vip.vram[VRAM_COLTABLE_L_OFFSET + 2] = 0xFE; // cols 4..7 at 100%
    vip.vram[VRAM_COLTABLE_R_OFFSET] = 0xFE;
    assert_eq!(vip.column_table_gain(0, 0), 128);
    assert_eq!(vip.column_table_gain(0, 4), 255);
}

#[test]
fn vip_all_five_stereo_modes_and_anaglyph_ghosting() {
    let mut vip = VbVip::new();
    vip.dpctrl = dp_bits::DISP;
    vip.disp_fb = 0;
    vip.brt1 = 32;
    vip.brt2 = 64;
    vip.brt3 = 32;

    // Pixel (10, 10): Left = shade 3 (255), Right = shade 0 (0)
    vip.set_fb_pixel(0, 0, 10, 10, 3);
    // Pixel (20, 10): Left = shade 0 (0), Right = shade 2 (128)
    vip.set_fb_pixel(1, 0, 20, 10, 2);
    // Pixel (30, 10): Left = shade 3 (255), Right = shade 2 (128) — tests ghosting balance!
    vip.set_fb_pixel(0, 0, 30, 10, 3);
    vip.set_fb_pixel(1, 0, 30, 10, 2);

    let mut fb = OwnedFramebuffer::new_single(VB_DISPLAY_MAX_WIDTH, VB_DISPLAY_MAX_HEIGHT);
    let px_at = |fb: &OwnedFramebuffer, w: usize, x: usize, y: usize| -> [u8; 4] {
        let buf = fb.buffer(0).unwrap();
        let off = (y * w + x) * 4;
        [buf[off], buf[off + 1], buf[off + 2], buf[off + 3]]
    };

    // 1. Anaglyph Red/Cyan (`ghosting = 0` vs `ghosting = 100`)
    vip.present_to_sink(&mut fb, VbConfig::default());
    assert_eq!(fb.meta(0).unwrap().width, 384);
    assert_eq!(fb.meta(0).unwrap().height, 224);
    assert_eq!(px_at(&fb, 384, 10, 10), [255, 0, 0, 255]);
    assert_eq!(px_at(&fb, 384, 20, 10), [0, 128, 128, 255]);
    assert_eq!(px_at(&fb, 384, 30, 10), [255, 128, 128, 255]);

    vip.present_to_sink(
        &mut fb,
        VbConfig {
            stereo_mode: VbStereoMode::AnaglyphRedCyan,
            eye_select: VbEyeSelect::Left,
            anaglyph_ghosting: 100,
            parallax_scale: 100,
        },
    );
    assert_eq!(px_at(&fb, 384, 30, 10), [223, 64, 64, 255]);

    // 2. Anaglyph Red/Blue
    vip.present_to_sink(
        &mut fb,
        VbConfig {
            stereo_mode: VbStereoMode::AnaglyphRedBlue,
            eye_select: VbEyeSelect::Left,
            anaglyph_ghosting: 0,
            parallax_scale: 100,
        },
    );
    assert_eq!(px_at(&fb, 384, 10, 10), [255, 0, 0, 255]);
    assert_eq!(px_at(&fb, 384, 20, 10), [0, 0, 128, 255]);

    // 3. 2D Monochrome Red (Left vs Right eye select)
    vip.present_to_sink(
        &mut fb,
        VbConfig {
            stereo_mode: VbStereoMode::MonochromeRed,
            eye_select: VbEyeSelect::Left,
            anaglyph_ghosting: 0,
            parallax_scale: 100,
        },
    );
    assert_eq!(px_at(&fb, 384, 10, 10), [255, 0, 0, 255]);
    assert_eq!(px_at(&fb, 384, 20, 10), [0, 0, 0, 255]);

    vip.present_to_sink(
        &mut fb,
        VbConfig {
            stereo_mode: VbStereoMode::MonochromeRed,
            eye_select: VbEyeSelect::Right,
            anaglyph_ghosting: 0,
            parallax_scale: 100,
        },
    );
    assert_eq!(px_at(&fb, 384, 10, 10), [0, 0, 0, 255]);
    assert_eq!(px_at(&fb, 384, 20, 10), [128, 0, 0, 255]);

    // 4. 2D Grayscale (Right eye select)
    vip.present_to_sink(
        &mut fb,
        VbConfig {
            stereo_mode: VbStereoMode::Grayscale,
            eye_select: VbEyeSelect::Right,
            anaglyph_ghosting: 0,
            parallax_scale: 100,
        },
    );
    assert_eq!(px_at(&fb, 384, 20, 10), [128, 128, 128, 255]);

    // 5. Side-by-Side 3D (`768×224`, Left half 0..384, Right half 384..768)
    vip.present_to_sink(
        &mut fb,
        VbConfig {
            stereo_mode: VbStereoMode::SideBySide3d,
            eye_select: VbEyeSelect::Left,
            anaglyph_ghosting: 0,
            parallax_scale: 100,
        },
    );
    assert_eq!(fb.meta(0).unwrap().width, 768);
    assert_eq!(fb.meta(0).unwrap().height, 224);
    assert_eq!(px_at(&fb, 768, 10, 10), [255, 0, 0, 255]); // Left eye (10,10)
    assert_eq!(px_at(&fb, 768, 384 + 10, 10), [0, 0, 0, 255]); // Right eye (10,10)
    assert_eq!(px_at(&fb, 768, 20, 10), [0, 0, 0, 255]); // Left eye (20,10)
    assert_eq!(px_at(&fb, 768, 384 + 20, 10), [128, 0, 0, 255]); // Right eye (20,10)
}

#[test]
fn vsu_six_channels_sweep_modulation_noise_and_sstop() {
    let mut vsu = VbVsu::new();

    // Load square wave into Wave RAM 0 (`0..16` = 63, `16..32` = 0).
    for i in 0..32u32 {
        vsu.write8(i * 4, if i < 16 { 63 } else { 0 });
    }
    // Load Modulation Table (`+16`, `-16`, ...).
    for i in 0..32u32 {
        vsu.write8(0x280 + i * 4, if (i & 1) == 0 { 16 } else { (-16i8) as u8 });
    }

    // Channel 1: Panned strictly Left (`L=15, R=0`), 440 Hz (`0x69D`), Env=15.
    vsu.write8(0x404, 0xF0);
    vsu.write8(0x408, 0x9D);
    vsu.write8(0x40C, 0x06);
    vsu.write8(0x410, 0xF0);
    vsu.write8(0x418, 0x00);
    vsu.write8(0x400, 0x80);

    // Advance one full video frame and verify non-silent Left-only stereo output at 48 kHz!
    vsu.advance_cycles(VB_CYCLES_PER_FRAME);
    let mut sink = VecAudioSink::with_capacity_frames(2048);
    let produced = vsu.flush_audio(&mut sink, 0.5);
    assert!(
        (produced as i32 - 955).abs() <= 4,
        "expected ~955 stereo frames/frame at 48 kHz, got {produced}"
    );
    let max_l = sink
        .samples()
        .iter()
        .step_by(2)
        .map(|s| s.abs())
        .fold(0.0f32, f32::max);
    let max_r = sink
        .samples()
        .iter()
        .skip(1)
        .step_by(2)
        .map(|s| s.abs())
        .fold(0.0f32, f32::max);
    assert!(max_l > 0.05, "left channel should have audio energy");
    assert!(max_r < 1e-6, "right channel should remain silent");

    // Channel 5 Hardware Frequency Sweep (upward) modifies `current_freq`.
    vsu.write8(0x504, 0x0F); // Right only
    vsu.write8(0x508, 0x00);
    vsu.write8(0x50C, 0x04); // freq = 0x400 (1024)
    vsu.write8(0x510, 0xF0);
    vsu.write8(0x514, 0x10); // Sweep enable, sweep mode (bit 6 = 0)
    vsu.write8(0x518, 0x00);
    vsu.write8(0x51C, 0x1A); // Fast clock, interval=1, dir=UP(8), shift=2 (+256)
    vsu.write8(0x500, 0x80);
    vsu.advance_cycles(25_000);
    assert_eq!(vsu.channels[4].current_freq, 1024 + 256);

    // Channel 5 Modulation Table mode applies signed `mod_ram[0] = +16`.
    vsu.write8(0x514, 0x70); // Mod mode + repeat + enable
    vsu.write8(0x500, 0x80);
    vsu.advance_cycles(25_000);
    assert_eq!(vsu.channels[4].current_freq, 1024 + 16);

    // Channel 6 8-tap LFSR Noise: verify distinct LFSR states across taps.
    let mut states = Vec::new();
    for tap_idx in 0..VSU_NOISE_TAP_BITS.len() as u8 {
        let mut nv = VbVsu::new();
        nv.write8(0x544, 0xFF);
        nv.write8(0x548, 0xFE);
        nv.write8(0x54C, 0x07); // fast noise clock
        nv.write8(0x550, 0xF0);
        nv.write8(0x554, tap_idx << 4);
        nv.write8(0x540, 0x80);
        nv.advance_cycles(VSU_CYCLES_PER_SAMPLE * 32);
        states.push(nv.channels[5].lfsr);
    }
    assert!(states.iter().any(|&s| s != states[0]));

    // `$580` SSTOP halts all 6 channels immediately.
    vsu.write8(0x580, 0x01);
    assert!(vsu.channels.iter().all(|ch| !ch.enabled));
}

#[test]
fn smoke_rom_runs_v810_fpu_bitstring_worlds_irqs_inputs_sram_and_audio() {
    let mut m = VbMachine::new();
    let mut inp = InputFrame::neutral();
    inp.set_button(
        0,
        vb_button_bits::L_RIGHT
            | vb_button_bits::L_DOWN
            | vb_button_bits::R_LEFT
            | vb_button_bits::R_UP
            | vb_button_bits::A
            | vb_button_bits::START,
        true,
    );

    let (fb, audio) = run_frames(&mut m, 8, &inp);

    let frames = read_wram_u32(&m, smoke_addrs::FRAME_COUNT);
    let gamestarts = read_wram_u32(&m, smoke_addrs::VIP_GAMESTART_COUNT);
    let xpends = read_wram_u32(&m, smoke_addrs::VIP_XPEND_COUNT);
    let timer_irqs = read_wram_u32(&m, smoke_addrs::TIMER_IRQ_COUNT);
    let pad_word = read_wram_u32(&m, smoke_addrs::GAMEPAD_STATE) as u16;
    let fpu_res = read_wram_u32(&m, smoke_addrs::FPU_RESULT);
    let lpad_x = read_wram_u32(&m, smoke_addrs::LPAD_X) as i32;
    let lpad_y = read_wram_u32(&m, smoke_addrs::LPAD_Y) as i32;
    let rpad_x = read_wram_u32(&m, smoke_addrs::RPAD_X) as i32;
    let rpad_y = read_wram_u32(&m, smoke_addrs::RPAD_Y) as i32;

    assert!(
        frames >= 6,
        "smoke ROM should advance frames (got {frames})"
    );
    assert!(gamestarts >= 6, "VIP GAMESTART IRQs must fire");
    assert!(xpends >= 6, "VIP XPEND IRQs must fire");
    assert!(timer_irqs >= 16, "Level 1 Timer IRQs must fire");

    // Verify exact IEEE-754 FPU result: trunc(float(frames) * 1.5 + 10.0).
    let expected_fpu = ((frames as f32) * 1.5f32 + 10.0f32) as u32;
    assert_eq!(fpu_res, expected_fpu);

    // Verify Dual-D-Pad hardware serial register + sprite movement.
    assert_ne!(pad_word & vb_hw_pad_bits::L_RIGHT, 0);
    assert_ne!(pad_word & vb_hw_pad_bits::L_DOWN, 0);
    assert_ne!(pad_word & vb_hw_pad_bits::R_LEFT, 0);
    assert_ne!(pad_word & vb_hw_pad_bits::R_UP, 0);
    assert_ne!(pad_word & vb_hw_pad_bits::A, 0);
    assert_ne!(pad_word & vb_hw_pad_bits::START, 0);
    assert!(lpad_x > 120 && lpad_y > 96);
    assert!(rpad_x < 240 && rpad_y < 96);

    // Verify direct V810 Bitstring (`MOVBSU`/`ORBSU`) wireframe bar at L x=188 / R x=196, y=80..95!
    let disp_fb = m.bus().vip.disp_fb;
    for y in 80..96 {
        assert_eq!(m.bus().vip.get_fb_pixel(0, disp_fb, 188, y), 3);
        assert_eq!(m.bus().vip.get_fb_pixel(1, disp_fb, 196, y), 3);
    }

    // Verify non-black stereoscopic anaglyph video with distinct Left (Red) & Right (Cyan) pixels.
    let pixels = fb.buffer(0).unwrap();
    let mut red_only = 0usize;
    let mut cyan_only = 0usize;
    for px in pixels.chunks_exact(4) {
        if px[0] > 0 && px[1] == 0 {
            red_only += 1;
        }
        if px[0] == 0 && px[1] > 0 && px[2] > 0 {
            cyan_only += 1;
        }
    }
    assert!(
        red_only > 100 && cyan_only > 100,
        "expected rich stereo disparity (red_only={red_only}, cyan_only={cyan_only})"
    );

    // Verify VSU 6-channel stereo audio output is non-silent.
    let peak = audio
        .samples()
        .iter()
        .map(|s| s.abs())
        .fold(0.0f32, f32::max);
    assert!(peak > 0.02, "expected non-silent VSU stereo audio");

    // Verify Cartridge Battery SRAM persistence written by guest V810 code!
    assert!(m.bus().sram.dirty);
    assert_eq!(m.bus().sram.read32(0), 0x5642_534D); // "VBSM"
    assert_eq!(m.bus().sram.read32(4), frames);
}

#[test]
fn savestate_wmlt_bit_exact_split_run_and_zero_rom_bytes() {
    let mut continuous = VbMachine::new();
    let mut split = VbMachine::new();

    let mut inp = InputFrame::neutral();
    inp.set_button(0, vb_button_bits::L_RIGHT | vb_button_bits::B, true);

    // Run both machines for 4 frames identically.
    let _ = run_frames(&mut continuous, 4, &inp);
    let _ = run_frames(&mut split, 4, &inp);

    // Serialize `split` into compressed WMLT SaveState and verify compact size (zero ROM bytes!).
    let wmlt = save_machine_state(&split, VB_SCHEMA_VERSION, true).unwrap();
    assert!(
        wmlt.len() < 32 * 1024,
        "compressed WMLT should be compact (got {} bytes)",
        wmlt.len()
    );

    // Restore into a fresh VbMachine and run 4 more frames on both -> must be 100% bit-exact!
    let mut resumed = VbMachine::new();
    load_machine_state(
        &mut resumed,
        &wmlt,
        VB_SCHEMA_VERSION,
        SchemaPolicy::StrictExact,
        true,
    )
    .unwrap();

    inp.set_button(0, vb_button_bits::R_DOWN | vb_button_bits::A, true);
    let (fb_cont, aud_cont) = run_frames(&mut continuous, 4, &inp);
    let (fb_res, aud_res) = run_frames(&mut resumed, 4, &inp);

    assert_eq!(fb_cont.buffer(0), fb_res.buffer(0));
    assert_eq!(aud_cont.samples().len(), aud_res.samples().len());
    for (i, (a, b)) in aud_cont
        .samples()
        .iter()
        .zip(aud_res.samples().iter())
        .enumerate()
    {
        assert_eq!(a.to_bits(), b.to_bits(), "audio drift at sample {i}");
    }
    assert_eq!(continuous.cpu(), resumed.cpu());
    assert_eq!(continuous.bus().wram, resumed.bus().wram);
    assert_eq!(continuous.bus().vip.dram, resumed.bus().vip.dram);

    // Verify large 2 MiB cartridge ROM does NOT bloat SaveState bytes!
    let mut big_rom = vec![0xA5u8; 2 * 1024 * 1024];
    let smoke = build_synthetic_smoke_rom();
    let tail = big_rom.len() - smoke.len();
    big_rom[tail..].copy_from_slice(&smoke);
    let mut big_m = VbMachine::new();
    big_m.load_rom_bytes(&big_rom).unwrap();
    let big_wmlt = save_machine_state(&big_m, VB_SCHEMA_VERSION, true).unwrap();
    assert!(
        big_wmlt.len() < 16 * 1024,
        "2 MiB ROM must never be serialized into WMLT (got {} bytes)",
        big_wmlt.len()
    );
}

#[test]
fn rewind_stride1_dirty_page_round_trip() {
    let mut m = VbMachine::new();
    let mut rewind = RewindBuffer::new(RewindConfig {
        enabled: true,
        stride: 1,
        max_bytes: 8 * 1024 * 1024,
        schema_version: VB_SCHEMA_VERSION,
    });
    let mut fb = OwnedFramebuffer::new_single(VB_DISPLAY_MAX_WIDTH, VB_DISPLAY_MAX_HEIGHT);
    let mut audio = NullAudioSink::default();

    let mut inp = InputFrame::neutral();
    inp.set_button(0, vb_button_bits::L_RIGHT, true);

    let mut frame3_wram = Vec::new();
    let mut frame3_count = 0u32;

    for f in 1..=8u64 {
        fb.begin_frame();
        let mut ctx = FrameContext::new(&inp, &mut fb, &mut audio);
        m.run_frame(&mut ctx).unwrap();
        rewind.record_machine_frame(&mut m, f, inp).unwrap();
        if f == 3 {
            frame3_wram = m.bus().wram.to_vec();
            frame3_count = read_wram_u32(&m, smoke_addrs::FRAME_COUNT);
        }
    }

    assert_eq!(rewind.stats().stride, 1);
    assert!(rewind.stats().total_frames_rewindable >= 7);

    // Rewind 5 frames (frame 8 -> frame 3) and assert exact WRAM & frame-counter restoration!
    let landed = rewind.rewind_frames(5, &mut m, &mut fb).unwrap();
    assert_eq!(landed, 3);
    assert_eq!(read_wram_u32(&m, smoke_addrs::FRAME_COUNT), frame3_count);
    assert_eq!(m.bus().wram.as_slice(), frame3_wram.as_slice());
}

#[test]
fn cheats_wram_sram_and_rom_cow_sync() {
    let mut m = VbMachine::new();
    let mut table = CheatTable::new();

    // WRAM 8-bit & 16-bit cheats decoded via canonical `VbCheatDecoder`.
    let k1 = CheatEngine::decode_for_system(SystemId::Vb, "05001234:42").unwrap();
    let k2 = CheatEngine::decode_for_system(SystemId::Vb, "05000200:16:1234").unwrap();
    let k3 = CheatEngine::decode_for_system(SystemId::Vb, "SRAM:0020:16:BEEF").unwrap();

    table.add(CheatEntry {
        id: 0,
        name: "WRAM8".into(),
        raw_code: "05001234:42".into(),
        enabled: true,
        kind: k1,
    });
    table.add(CheatEntry {
        id: 0,
        name: "WRAM16".into(),
        raw_code: "05000200:16:1234".into(),
        enabled: true,
        kind: k2,
    });
    table.add(CheatEntry {
        id: 0,
        name: "SRAM16".into(),
        raw_code: "SRAM:0020:16:BEEF".into(),
        enabled: true,
        kind: k3,
    });
    // CoW ROM patch cheat at offset 0x0100.
    let orig_rom_byte = m.bus().cart.read8(0x0700_0100);
    let patched_byte = orig_rom_byte ^ 0x5A;
    table.add(CheatEntry {
        id: 0,
        name: "ROM_COW".into(),
        raw_code: "ROM".into(),
        enabled: true,
        kind: CheatKind::RomCompareReplace {
            addr: 0x0700_0100,
            value: patched_byte,
            compare: Some(orig_rom_byte),
        },
    });

    m.sync_cheats(&table);
    assert_eq!(m.bus().wram[0x1234], 0x42);
    assert_eq!(
        u16::from_le_bytes([m.bus().wram[0x0200], m.bus().wram[0x0201]]),
        0x1234
    );
    assert_eq!(m.bus().sram.read16(0x0020), 0xBEEF);
    assert_eq!(m.bus().cart.read8(0x0700_0100), patched_byte);
    // Underlying original ROM remains pristine.
    assert_eq!(m.bus().cart.rom[0x0100], orig_rom_byte);
}

#[test]
fn sram_slot1_autogrow_flush_and_reload_persistence() {
    // 1. Auto-growing SRAM write above 8 KiB expands `active_len` to 16 KiB / 64 KiB cleanly.
    let mut sram = VbSram::new();
    assert_eq!(sram.active_len, VB_SRAM_DEFAULT_BYTES);
    sram.write32(0x3000, 0xCAFE_BABE); // 12 KiB offset -> grows to 16 KiB
    assert_eq!(sram.active_len, 16 * 1024);
    sram.write8(0xF000, 0x77); // 60 KiB offset -> grows to 64 KiB
    assert_eq!(sram.active_len, VB_SRAM_MAX_BYTES);
    assert!(sram.dirty);

    // 2. Mount writable Slot 1 storage, run smoke ROM, flush, and reload into a fresh VbMachine.
    let mut m1 = VbMachine::new();
    let store = MemoryBlockStorage::new_writable(vec![0u8; VB_SRAM_DEFAULT_BYTES]);
    m1.mount_media(media_slots::SRAM, Box::new(store)).unwrap();
    let _ = run_frames(&mut m1, 4, &InputFrame::neutral());
    assert!(m1.bus().sram.dirty);
    m1.flush_persistent_storage().unwrap();
    assert!(!m1.bus().sram.dirty);

    let saved = m1.export_media_bytes(media_slots::SRAM);
    assert_eq!(saved.len(), VB_SRAM_DEFAULT_BYTES);
    assert_eq!(&saved[0..4], &0x5642_534Du32.to_le_bytes());

    let mut m2 = VbMachine::new();
    m2.load_persistent_data(&saved).unwrap();
    assert_eq!(m2.bus().sram.read32(0), 0x5642_534D);
    assert_eq!(m2.bus().sram.read32(4), m1.bus().sram.read32(4));
}

struct TraceCollector {
    traces: Vec<CpuTraceRecord>,
    mem_writes: usize,
}

impl DebugProbe for TraceCollector {
    fn on_cpu_trace(&mut self, record: &CpuTraceRecord) {
        self.traces.push(*record);
    }

    fn on_memory_access(&mut self, _cpu_id: u8, _addr: u32, _value: u32, is_write: bool) {
        if is_write {
            self.mem_writes += 1;
        }
    }
}

#[test]
fn debug_inspector_registers_disasm_memory_video_and_breakpoints() {
    let mut m = VbMachine::new();
    let _ = run_frames(&mut m, 4, &InputFrame::neutral());

    let insp = m.inspector().unwrap();
    assert_eq!(insp.cpu_count(), 1);
    let regs = insp.read_registers(0);
    assert!(regs.iter().any(|r| r.name == "PC"));
    assert!(regs.iter().any(|r| r.name == "PSW"));
    assert!(regs.iter().any(|r| r.name == "FPU_FLAGS"));
    assert!(regs.iter().any(|r| r.name == "R31"));
    assert!(insp.write_register(0, "R10", 0x1357_9BDF));
    assert!(!insp.write_register(0, "R0", 0x1234)); // R0 hardwired 0

    let disasm = insp.disassemble(0, 0xFFFF_FFF0, 2);
    assert_eq!(disasm.len(), 2);
    assert!(disasm[0].text.starts_with("jr "));

    let regions = insp.memory_regions();
    assert_eq!(regions.len(), 6);
    assert_eq!(regions[0].name, "WRAM");
    assert_eq!(regions[0].size, VB_WRAM_BYTES as u32);
    assert_eq!(regions[1].name, "SRAM");
    assert_eq!(regions[2].size, VIP_DRAM_BYTES as u32);

    assert_eq!(insp.write_memory(0, 0x200, &[0xAA, 0xBB]), 2);
    let mut buf = [0u8; 2];
    assert_eq!(insp.read_memory(0, 0x200, &mut buf), 2);
    assert_eq!(buf, [0xAA, 0xBB]);

    let snap = insp.inspect_video_state();
    assert_eq!(snap.tile_atlas_width, 128);
    assert_eq!(snap.tile_atlas_height, 128);
    assert!(!snap.layers.is_empty());
    assert!(!snap.oam_summary.is_empty());
    assert!(snap.extra_registers.iter().any(|r| r.name == "VIP_DPCTRL"));
    assert!(snap.extra_registers.iter().any(|r| r.name == "VSU_CH1"));

    // Breakpoint + DebugProbe tracing on reset vector.
    m.reset(ResetKind::Hard);
    let bp_id = m.set_breakpoint(0, 0x07FF_C000, BreakpointKind::Execute);
    assert_eq!(m.list_breakpoints().len(), 1);

    let mut fb = OwnedFramebuffer::new_single(VB_DISPLAY_MAX_WIDTH, VB_DISPLAY_MAX_HEIGHT);
    let mut audio = NullAudioSink::default();
    let inp = InputFrame::neutral();
    let mut probe = TraceCollector {
        traces: Vec::new(),
        mem_writes: 0,
    };
    let mut ctx = FrameContext::new(&inp, &mut fb, &mut audio);
    let st = m.step_instruction(&mut ctx, Some(&mut probe)).unwrap();
    assert_eq!(st.instructions_executed, 1);
    assert_eq!(st.hit_breakpoint, Some(bp_id));
    assert_eq!(probe.traces.len(), 1);
    assert_eq!(probe.traces[0].pc, 0xFFFF_FFF0);
    m.clear_breakpoint(bp_id);
    assert!(m.list_breakpoints().is_empty());

    // Sanity check MAIN_RAM tracked byte constant matches 80 pages.
    assert_eq!(VB_MAIN_RAM_TRACKED_BYTES, VB_MAIN_RAM_PAGES * 4096);
}

#[cfg(feature = "wasm")]
#[test]
fn wasm_abi_bridge_all_vb_methods_and_sbs_dimensions() {
    let mut core = WasmulatorVb::new();
    assert!(core.descriptor_json().contains("\"Nintendo Virtual Boy\""));
    assert_eq!(core.input_buffer_len(), 128);
    assert_eq!(core.video_buffer_len(0), 768 * 224 * 4);

    // Default anaglyph-red-cyan -> 384×224
    let _ = core.run_frame(0.5, true).unwrap();
    assert_eq!(core.video_width(0), 384);
    assert_eq!(core.video_height(0), 224);

    // Switch dynamically to Side-by-Side 3D -> 768×224!
    core.set_vb_stereo_mode("sbs-3d");
    core.set_vb_eye_select("right");
    core.set_vb_anaglyph_ghosting(40);
    core.set_vb_parallax_scale(150);
    let _ = core.run_frame(0.5, true).unwrap();
    assert_eq!(core.video_width(0), 768);
    assert_eq!(core.video_height(0), 224);
    assert!(core.video_options_json().contains("\"sbs-3d\""));
    assert!(core
        .video_options_json()
        .contains("\"anaglyph_ghosting\":40"));
    assert!(core.video_options_json().contains("\"parallax_scale\":150"));

    // Atomic set_vb_config back to 2d-grayscale -> 384×224
    core.set_vb_config("2d-grayscale", "left", 10, 100);
    let _ = core.run_frame(0.5, true).unwrap();
    assert_eq!(core.video_width(0), 384);
    assert_eq!(core.video_height(0), 224);

    // Export Cartridge ROM & Battery SRAM via `export_media`.
    assert_eq!(core.export_media(media_slots::CART).len(), SMOKE_ROM_BYTES);
    assert_eq!(
        core.export_media(media_slots::SRAM).len(),
        VB_SRAM_DEFAULT_BYTES
    );

    // WMLT SaveState round-trip through WASM ABI bridge.
    let state = core.save_state(true).unwrap();
    core.run_frame(0.5, true).unwrap();
    assert_eq!(core.frame_number(), 4);
    core.load_state(&state, true).unwrap();
    assert_eq!(core.bridge().machine().frame_number, 3);
    core.run_frame(0.5, true).unwrap();
    assert_eq!(core.frame_number(), 4);
}

#[test]
fn vip_overplane_multibgmap_four_spt_groups_sbhit_and_timeerr() {
    let mut vip = VbVip::new();
    let mut dirty = wasmulator_runtime::DirtyPageBitset::new(VB_MAIN_RAM_PAGES);

    vip.dpctrl = dp_bits::DISP | dp_bits::SYNCE | dp_bits::RE;
    vip.xpctrl = crate::vip::xp_bits::XPEN | (5u16 << crate::vip::xp_bits::SBCMP_SHIFT);
    vip.intenb = vip_irq::GAMESTART | vip_irq::SBHIT | vip_irq::XPEND | vip_irq::TIMEERR;
    vip.gplt[0] = 0xE4;
    vip.jplt[0] = 0xE4;

    // Tile 1 = shade 1, Tile 2 = shade 2, Tile 3 = shade 3 (non-symmetric left half = 3, right = 1)
    for row in 0..8usize {
        let b1 = 0x6000 + 16 + row * 2;
        vip.dram[b1..b1 + 2].copy_from_slice(&0x5555u16.to_le_bytes());
        let b2 = 0x6000 + 32 + row * 2;
        vip.dram[b2..b2 + 2].copy_from_slice(&0xAAAAu16.to_le_bytes());
        let b3 = 0x6000 + 48 + row * 2;
        // Left 4 pixels shade 3 (0xFF), right 4 pixels shade 1 (0x55) -> tests HFlip!
        vip.dram[b3..b3 + 2].copy_from_slice(&0x55FFu16.to_le_bytes());
    }

    // Multi-BGMap (`SCX=1, SCY=0` -> 1024×512 spanning BGMap 0 & BGMap 1) + OVER (`0x0080`):
    // BGMap 1 (`$2000`, x = 512..1023) cell (0,0) = Tile 2
    vip.vram[0x2000..0x2002].copy_from_slice(&0x0002u16.to_le_bytes());
    let w31 = VRAM_WORLDS_OFFSET + 31 * 32;
    vip.vram[w31..w31 + 2].copy_from_slice(&(0xC000u16 | (1 << 10) | 0x0080).to_le_bytes()); // SCX=1, OVER=1
    vip.vram[w31 + 8..w31 + 10].copy_from_slice(&512u16.to_le_bytes()); // MX = 512 -> BGMap 1!
    vip.vram[w31 + 14..w31 + 16].copy_from_slice(&63u16.to_le_bytes());
    vip.vram[w31 + 16..w31 + 18].copy_from_slice(&15u16.to_le_bytes());
    vip.vram[w31 + 20..w31 + 22].copy_from_slice(&0x0001u16.to_le_bytes()); // OVERPLANE = Tile 1

    // World 30: OVER out-of-bounds test (MX = -8 -> negative src_x hits overplane Tile 1!)
    let w30 = VRAM_WORLDS_OFFSET + 30 * 32;
    vip.vram[w30..w30 + 2].copy_from_slice(&(0xC000u16 | 0x0080).to_le_bytes());
    vip.vram[w30 + 2..w30 + 4].copy_from_slice(&64u16.to_le_bytes()); // GX = 64
    vip.vram[w30 + 8..w30 + 10].copy_from_slice(&((-8i16) as u16).to_le_bytes()); // MX = -8
    vip.vram[w30 + 14..w30 + 16].copy_from_slice(&7u16.to_le_bytes());
    vip.vram[w30 + 16..w30 + 18].copy_from_slice(&7u16.to_le_bytes());
    vip.vram[w30 + 20..w30 + 22].copy_from_slice(&0x0001u16.to_le_bytes());

    // 2 OBJ Worlds testing SPT3 (`obj 2`) and SPT2 (`obj 1` with HFlip!)
    let w29 = VRAM_WORLDS_OFFSET + 29 * 32;
    vip.vram[w29..w29 + 2].copy_from_slice(&0xF000u16.to_le_bytes());
    let w28 = VRAM_WORLDS_OFFSET + 28 * 32;
    vip.vram[w28..w28 + 2].copy_from_slice(&0xF000u16.to_le_bytes());
    let w27 = VRAM_WORLDS_OFFSET + 27 * 32;
    vip.vram[w27..w27 + 2].copy_from_slice(&0x0040u16.to_le_bytes()); // END

    vip.spt[3] = 2; // Group 3 draws OBJ 2
    vip.spt[2] = 1; // Group 2 draws OBJ 1
    vip.spt[1] = 0x03FF; // sentinel

    // OBJ 2 (normal Tile 3 at x=120, y=0 -> left px = 3, right px = 1)
    let o2 = VRAM_OAM_OFFSET + 2 * 8;
    vip.vram[o2..o2 + 2].copy_from_slice(&120u16.to_le_bytes());
    vip.vram[o2 + 2..o2 + 4].copy_from_slice(&0xC000u16.to_le_bytes());
    vip.vram[o2 + 4..o2 + 6].copy_from_slice(&0u16.to_le_bytes());
    vip.vram[o2 + 6..o2 + 8].copy_from_slice(&0x0003u16.to_le_bytes());

    // OBJ 1 (H-flipped Tile 3 at x=140, y=0 -> left px = 1, right px = 3)
    let o1 = VRAM_OAM_OFFSET + 8;
    vip.vram[o1..o1 + 2].copy_from_slice(&140u16.to_le_bytes());
    vip.vram[o1 + 2..o1 + 4].copy_from_slice(&0xC000u16.to_le_bytes());
    vip.vram[o1 + 4..o1 + 6].copy_from_slice(&0u16.to_le_bytes());
    vip.vram[o1 + 6..o1 + 8].copy_from_slice(&0x2003u16.to_le_bytes()); // HFlip!

    // Drive VIP frame start + SBHIT at block 5 + TIMEERR if next GAMESTART hits while xp_busy!
    vip.begin_frame();
    assert_ne!(vip.intpnd & vip_irq::GAMESTART, 0);
    assert!(vip.xp_busy);

    // Advance partway (past block 5, before block 27) -> SBHIT fires, XPEND not yet!
    vip.sync_to_frame_cycle(40_000, 100, &mut dirty, DIRTY_PAGE_VIP_DRAM_BASE);
    assert_ne!(vip.intpnd & vip_irq::SBHIT, 0);
    assert_eq!(vip.intpnd & vip_irq::XPEND, 0);

    let dfb = vip.draw_fb;
    assert_eq!(vip.get_fb_pixel(0, dfb, 0, 0), 2); // Multi-BGMap 1 Tile 2!
    assert_eq!(vip.get_fb_pixel(0, dfb, 64, 0), 1); // Overplane Tile 1!
    assert_eq!(vip.get_fb_pixel(0, dfb, 120, 0), 3); // OBJ 2 left half
    assert_eq!(vip.get_fb_pixel(0, dfb, 127, 0), 1); // OBJ 2 right half
    assert_eq!(vip.get_fb_pixel(0, dfb, 140, 0), 1); // OBJ 1 H-flipped left half
    assert_eq!(vip.get_fb_pixel(0, dfb, 147, 0), 3); // OBJ 1 H-flipped right half

    // Calling begin_frame() while xp_busy triggers TIMEERR & XPSTTS.OVERTIME!
    vip.begin_frame();
    assert_ne!(vip.intpnd & vip_irq::TIMEERR, 0);
    assert_ne!(vip.read_xpstts() & crate::vip::xp_bits::OVERTIME, 0);
}

#[test]
fn vsu_interval_autostop_envelope_repeat_and_sweep_underflow() {
    let mut vsu = VbVsu::new();
    for i in 0..32u32 {
        vsu.write8(i * 4, 48);
    }

    // 1. Interval auto-stop (`SxINT = 0x80 | 0x20 | 0x01` -> stops after 2 × 76,800 = 153,600 cyc).
    vsu.write8(0x404, 0xFF);
    vsu.write8(0x410, 0xF0);
    vsu.write8(0x400, 0xA1);
    assert!(vsu.channels[0].enabled);
    vsu.advance_cycles(160_000);
    assert!(!vsu.channels[0].enabled);

    // 2. Envelope decay with repeat (`SxEV0 = 0x20` initial=2, dir=decay, step=1; `SxEV1 = 0x03` en+repeat).
    vsu.write8(0x444, 0xFF);
    vsu.write8(0x450, 0x20);
    vsu.write8(0x454, 0x03);
    vsu.write8(0x440, 0x80);
    assert_eq!(vsu.channels[1].env_level, 2);
    vsu.advance_cycles(307_200 * 2); // 2 -> 1 -> 0
    assert_eq!(vsu.channels[1].env_level, 0);
    vsu.advance_cycles(307_200); // repeat reloads initial level 2!
    assert_eq!(vsu.channels[1].env_level, 2);

    // 3. Channel 5 downward sweep underflow disables channel cleanly.
    vsu.write8(0x504, 0xFF);
    vsu.write8(0x508, 0x01); // freq = 1
    vsu.write8(0x50C, 0x00);
    vsu.write8(0x510, 0xF0);
    vsu.write8(0x514, 0x10); // sweep enable, sweep mode
    vsu.write8(0x51C, 0x10); // fast clock, interval=1, dir=DOWN(0), shift=0 (delta=freq)
    vsu.write8(0x500, 0x80);
    vsu.advance_cycles(20_000); // 1 - 1 = 0 (still valid)
    assert_eq!(vsu.channels[4].current_freq, 0);
    // Test upward sweep overflow (`freq = 1600`, shift=1 -> +800 = 2400 > 2047 -> disables!)
    vsu.write8(0x508, 0x40);
    vsu.write8(0x50C, 0x06); // freq = 0x640 = 1600
    vsu.write8(0x51C, 0x19); // fast clock, interval=1, dir=UP(8), shift=1
    vsu.write8(0x500, 0x80);
    vsu.advance_cycles(20_000);
    assert!(!vsu.channels[4].enabled);
}

#[test]
fn step_cycles_completes_frames_cleanly_with_smoke_rom() {
    let mut m = VbMachine::new();
    let mut fb = OwnedFramebuffer::new_single(VB_DISPLAY_MAX_WIDTH, VB_DISPLAY_MAX_HEIGHT);
    let mut audio = NullAudioSink::default();
    let inp = InputFrame::neutral();
    let mut completed = 0usize;

    for _ in 0..4 {
        let mut cyc = 0u32;
        while cyc < VB_CYCLES_PER_FRAME {
            let mut ctx = FrameContext::new(&inp, &mut fb, &mut audio);
            let st = m.step_cycles(4_000, &mut ctx).unwrap();
            cyc = cyc.saturating_add(st.cycles_executed);
            if st.frame_completed {
                completed += 1;
            }
        }
    }
    assert!(completed >= 3);
    assert!(read_wram_u32(&m, smoke_addrs::FRAME_COUNT) >= 2);
}
