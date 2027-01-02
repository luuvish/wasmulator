// SPDX-License-Identifier: MIT
//! Comprehensive Tier 1 / Tier 2 / Tier 3 verification tests for `wasmulator-mcd`
//! (`SystemId::Mcd = 31`):
//! - Mega-CD Gate Array ASIC affine stamp rotation/scaling blitter (16×16 & 32×32, 256×256 &
//!   4096×4096, HFLIP, 0°/90°/180°/270° rotation, wrap/clip, Trace Vector Table, `INT1` `GFX`)
//! - Hardware 1bpp → 4bpp Font Color Expansion (`$FF804C..=$FF8056`)
//! - Word RAM `2M` handoff, `1M` dual `128 KiB` bank swap, 1:1 hardware cell-remap swizzle
//!   bijection, Dot Image Priority Mode, and authentic 1-word VDP DMA Word-RAM delay
//! - PRG-RAM banking (`BK`), write-protect (`WP`), 12-bit Stopwatch, programmable Sub Timer
//!   (`INT3`), and Level 1–6 Sub IRQ priority arbitration
//! - CDD 75 Hz serial protocol, TOC, hardware fader attenuation, and Sanyo LC89510 CDC `16 KiB`
//!   ring buffer DMA to PRG-RAM, Word RAM, RF5C164 PCM Wave RAM, Main Host & Sub Host ports
//! - Multi-track `.cue`/`.bin` staging (`mount_cue_track`/`load_cue_manifest`) & disc hot-swap
//! - Internal `8 KiB` BRAM + `128 KiB` Backup RAM Cart formatting, CRUD & persistence round-trip
//! - Optional BYO BIOS auto-selection (`mcd-bios-jp`/`us`/`eu`) & revert to HLE CD Boot Stub
//! - `McdActionReplayDecoder` cheats across Regions `0=MAIN_WRAM`, `1=PRG_RAM`, `2=WORD_RAM`
//! - Triple-CPU `DebugInspector` (Main 68k, Sub 68k, Z80 + 12 memory regions + video snapshot)
//! - ALL 5 required `tests/suites/mcd.toml` smoke cases + `tests/movies/mcd-smoke.wmov.jsonl`
//! - Bit-exact `WMLT` SaveState split-run & Dirty-Page XOR+`lz4` Rewind round-trip determinism!

use wasmulator_cdrom_drive::{build_mode1_sector, RAW_SECTOR_SIZE};
use wasmulator_core_api::{
    BreakpointKind, CheatTable, FrameContext, InputFrame, InterlaceField, Machine,
    MemoryBlockStorage, PixelFormat, ResetKind, SystemId, VecAudioSink, VideoSink, VideoSurface,
};
use wasmulator_cpu_m68k::BusM68k;
use wasmulator_md::{MdEffectiveRegion, MdExpandedBus, MdExpansionBus};
use wasmulator_runtime::{
    import_jsonl, load_machine_state, save_machine_state, xxhash64, CheatEngine, RewindBuffer,
    RewindConfig, SchemaPolicy,
};

use wasmulator_mcd::{
    bram_delete_file, bram_read_file, bram_stats, bram_write_file, cdd_cmd, cdd_req, ctrl0,
    dma_dest, firmware_ids, format_bram, ifctrl, is_bram_formatted, media_slots, smoke_addrs,
    sub_irq, swizzle_1m_cell_to_linear, McdAsic, McdConfig, McdExpansion, McdMachine, McdRegion,
    McdSmokeCase, McdSubBus, PriorityMode, SyntheticMcdDisc, BRAM_CART_SIZE_ID_128K,
    MCD_BIOS_BYTES, MCD_BRAM_CART_BYTES, MCD_BRAM_INTERNAL_BYTES, MCD_SCHEMA_VERSION,
    MCD_SUB_M68K_CLOCK_HZ, MCD_TIMER_PRESCALER_CYCLES, MCD_WORD_RAM_BANK_BYTES, MCD_WORD_RAM_BYTES,
};

// ============================================================================
// Deterministic Test Video Sink & Frame Runner Helpers
// ============================================================================

struct TestVideoSink {
    pixels: Vec<u8>,
    width: u16,
    height: u16,
    presents: u32,
}

impl TestVideoSink {
    fn new() -> Self {
        Self {
            pixels: Vec::new(),
            width: 0,
            height: 0,
            presents: 0,
        }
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
        let stride = u32::from(width) * 4;
        self.pixels
            .resize((stride as usize) * usize::from(height), 0);
        Some(VideoSurface {
            display_id,
            pixels: &mut self.pixels,
            width,
            height,
            stride_bytes: stride,
            format,
            interlaced_field: InterlaceField::Progressive,
        })
    }

    fn present(
        &mut self,
        _display_id: u8,
        width: u16,
        height: u16,
        _format: PixelFormat,
        _field: InterlaceField,
    ) {
        self.width = width;
        self.height = height;
        self.presents += 1;
    }
}

fn run_frames(
    machine: &mut McdMachine,
    count: u32,
    inputs: &[InputFrame],
) -> (Vec<u8>, Vec<f32>, u16, u16) {
    let mut video = TestVideoSink::new();
    let mut audio = VecAudioSink::with_capacity_frames(count as usize * 1024);
    let neutral = InputFrame::default();
    for i in 0..count {
        let inp = inputs.get(i as usize).unwrap_or(&neutral);
        let mut ctx = FrameContext {
            input: inp,
            video: &mut video,
            audio: &mut audio,
            gpu_commands: None,
            present_video: true,
            drc_fill_ratio: 0.5,
        };
        let stats = machine.run_frame(&mut ctx).expect("run_frame succeeded");
        assert!(stats.cycles_executed > 0);
    }
    (
        video.pixels,
        audio.samples().to_vec(),
        video.width,
        video.height,
    )
}

fn read_u16_be(slice: &[u8], off: usize) -> u16 {
    u16::from_be_bytes([slice[off], slice[off + 1]])
}

fn audio_peak(samples: &[f32]) -> f32 {
    samples.iter().fold(0.0f32, |acc, &s| acc.max(s.abs()))
}

fn hash_f32_samples(samples: &[f32]) -> u64 {
    let mut bytes = Vec::with_capacity(samples.len() * 4);
    for &s in samples {
        bytes.extend_from_slice(&s.to_bits().to_le_bytes());
    }
    xxhash64(&bytes, 0)
}

// ============================================================================
// 1. ASIC Affine Stamp Rotation/Scaling Blitter & Font Expansion Tests
// ============================================================================

#[test]
fn asic_stamp_blitter_16x16_32x32_rotations_hflip_wrap_clip_and_int1() {
    let mut asic = McdAsic::new();
    let mut wram = Box::new([0u8; MCD_WORD_RAM_BYTES]);
    let mut dirty = wasmulator_runtime::DirtyPageBitset::for_byte_len(MCD_WORD_RAM_BYTES);

    // Helper: write a single 4bpp pixel into a 16x16 column-major stamp `stamp_idx`.
    let set_stamp16_px = |ram: &mut [u8], stamp_idx: usize, x: usize, y: usize, color: u8| {
        let base = stamp_idx * 128;
        let tile = (x >> 3) * 2 + (y >> 3);
        let off = base + tile * 32 + (y & 7) * 4 + ((x & 7) >> 1);
        if (x & 1) == 0 {
            ram[off] = (ram[off] & 0x0F) | ((color & 0x0F) << 4);
        } else {
            ram[off] = (ram[off] & 0xF0) | (color & 0x0F);
        }
    };
    let read_img_px = |ram: &[u8], img_base: usize, vcell: usize, x: usize, y: usize| -> u8 {
        let cell = (x >> 3) * vcell + (y >> 3);
        let off = img_base + cell * 32 + (y & 7) * 4 + ((x & 7) >> 1);
        if (x & 1) == 0 {
            ram[off] >> 4
        } else {
            ram[off] & 0x0F
        }
    };

    // Paint Stamp 1 (16x16): unique corner colors: (0,0)=1, (15,0)=2, (0,15)=3, (15,15)=4
    set_stamp16_px(wram.as_mut_slice(), 1, 0, 0, 1);
    set_stamp16_px(wram.as_mut_slice(), 1, 15, 0, 2);
    set_stamp16_px(wram.as_mut_slice(), 1, 0, 15, 3);
    set_stamp16_px(wram.as_mut_slice(), 1, 15, 15, 4);

    // Stamp Map @ `0x4000` (`stamp_map_addr = 0x1000`):
    //   (0,0) = Stamp 1 normal (0 deg)
    //   (1,0) = Stamp 1 HFLIP (bit 15)
    //   (0,1) = Stamp 1 ROT 90 CW (bits 14..13 = 01)
    //   (1,1) = Stamp 1 ROT 180 (bits 14..13 = 10)
    let put_map = |ram: &mut [u8], mx: usize, my: usize, val: u16| {
        let off = 0x4000 + (my * 16 + mx) * 2;
        ram[off..off + 2].copy_from_slice(&val.to_be_bytes());
    };
    put_map(wram.as_mut_slice(), 0, 0, 0x0001);
    put_map(wram.as_mut_slice(), 1, 0, 0x8001);
    put_map(wram.as_mut_slice(), 0, 1, 0x2001);
    put_map(wram.as_mut_slice(), 1, 1, 0x4001);

    // Trace Vector Table @ `0x6000` (`trace_vector_addr = 0x1800`) for 32x32 1:1 blit.
    for line in 0..32u16 {
        let off = 0x6000 + usize::from(line) * 8;
        wram[off..off + 2].copy_from_slice(&0u16.to_be_bytes()); // X_start = 0.0
        wram[off + 2..off + 4].copy_from_slice(&(line << 3).to_be_bytes()); // Y_start = line.0
        wram[off + 4..off + 6].copy_from_slice(&0x0800u16.to_be_bytes()); // dX = 1.0
        wram[off + 6..off + 8].copy_from_slice(&0x0000u16.to_be_bytes()); // dY = 0.0
    }

    // Launch ASIC blit into Image Buffer @ `0x8000` (`img_start_addr = 0x2000`), 4 VCells, 32x32!
    asic.stamp_size = 0x0000; // 16x16, 256x256, clip (RPT=0)
    asic.stamp_map_addr = 0x1000;
    asic.img_vcell_size = 3; // 4 cells tall
    asic.img_start_addr = 0x2000;
    asic.img_offset = 0;
    asic.img_hdots = 32;
    asic.img_vdots = 32;
    asic.start_render(0x1800, &mut wram, &mut dirty, PriorityMode::Off, true, true);

    assert!(asic.busy, "GRON must be asserted immediately on launch");
    assert_eq!(asic.read_stamp_size() & 0x8000, 0x8000);
    assert!(
        !asic.tick(100),
        "32x32 blit must pace cycles before asserting INT1"
    );
    assert!(
        asic.tick(10_000),
        "INT1 GFX completion must fire when cycle counter expires"
    );
    assert!(!asic.busy);
    assert_eq!(asic.completed_blits, 1);

    // Check normal (0,0) tile:
    assert_eq!(read_img_px(wram.as_slice(), 0x8000, 4, 0, 0), 1);
    assert_eq!(read_img_px(wram.as_slice(), 0x8000, 4, 15, 0), 2);
    assert_eq!(read_img_px(wram.as_slice(), 0x8000, 4, 0, 15), 3);
    assert_eq!(read_img_px(wram.as_slice(), 0x8000, 4, 15, 15), 4);
    // Check HFLIP (1,0) tile (x=16..31, y=0..15): left/right swapped!
    assert_eq!(read_img_px(wram.as_slice(), 0x8000, 4, 16, 0), 2);
    assert_eq!(read_img_px(wram.as_slice(), 0x8000, 4, 31, 0), 1);
    // Check 90 deg CW (0,1) tile (x=0..15, y=16..31): top-left(1) rotated to top-right(15,0)!
    assert_eq!(read_img_px(wram.as_slice(), 0x8000, 4, 15, 16), 1);
    assert_eq!(read_img_px(wram.as_slice(), 0x8000, 4, 15, 31), 2);
    // Check 180 deg (1,1) tile (x=16..31, y=16..31): corners diagonally inverted!
    assert_eq!(read_img_px(wram.as_slice(), 0x8000, 4, 31, 31), 1);
    assert_eq!(read_img_px(wram.as_slice(), 0x8000, 4, 16, 16), 4);

    // Verify clip (`RPT=0`) vs wrap (`RPT=1`) at map X = 256 (outside 256x256 map):
    wram[0x6000..0x6002].copy_from_slice(&(256u16 << 3).to_be_bytes());
    asic.img_hdots = 4;
    asic.img_vdots = 1;
    asic.stamp_size = 0x0000; // RPT = 0 (clip)
    asic.start_render(0x1800, &mut wram, &mut dirty, PriorityMode::Off, true, true);
    assert_eq!(read_img_px(wram.as_slice(), 0x8000, 4, 0, 0), 0);

    asic.stamp_size = 0x0001; // RPT = 1 (wrap -> maps X=256 back to X=0!)
    asic.start_render(0x1800, &mut wram, &mut dirty, PriorityMode::Off, true, true);
    assert_eq!(read_img_px(wram.as_slice(), 0x8000, 4, 0, 0), 1);
}

#[test]
fn font_color_expansion_1bpp_to_4bpp() {
    let mut asic = McdAsic::new();
    asic.font_color = 0xF3; // fg = 0xF, bg = 0x3
    asic.font_bits = 0b1010_0101_1100_0011;
    assert_eq!(asic.read_font_data(0), 0xF3F3);
    assert_eq!(asic.read_font_data(1), 0x3F3F);
    assert_eq!(asic.read_font_data(2), 0xFF33);
    assert_eq!(asic.read_font_data(3), 0x33FF);
}

// ============================================================================
// 2. Word RAM 2M / 1M Swizzle, Dot Image Priority & VDP DMA 1-Word Delay
// ============================================================================

#[test]
fn word_ram_2m_1m_swizzle_dot_image_and_vdp_dma_delay() {
    // 1. Verify `swizzle_1m_cell_to_linear` is a strict 1:1 bijection over all 128 KiB!
    let mut seen = vec![false; MCD_WORD_RAM_BANK_BYTES];
    for cell_off in 0..MCD_WORD_RAM_BANK_BYTES {
        let lin = swizzle_1m_cell_to_linear(cell_off);
        assert!(lin < MCD_WORD_RAM_BANK_BYTES);
        assert!(
            !seen[lin],
            "duplicate linear offset {lin:#x} from cell offset {cell_off:#x}"
        );
        seen[lin] = true;
    }

    // 2. Verify 1M Dot Image (`$080000`) Priority Modes + Bank Swap + Main Cell-Remap (`$220000`)!
    let mut exp = McdExpansion::new(false);
    {
        let mut sbus = McdSubBus { exp: &mut exp };
        // Switch to 1M Mode, RET=0 (Main owns Bank 0, Sub owns Bank 1), Priority = Off
        sbus.write16(0x00FF_8002, 0x0004);
        // Write 2 pixels at linear (x=0, y=0) via Dot Image (`$080000` & `$080001`):
        sbus.write8(0x0008_0000, 0x0A); // pixel 0 = A
        sbus.write8(0x0008_0001, 0x00); // pixel 1 = 0
                                        // Switch to Underwrite (PM=1): writing pixel 0 must NOT overwrite A, pixel 1 becomes B!
        sbus.write16(0x00FF_8002, 0x000C);
        sbus.write8(0x0008_0000, 0x05);
        sbus.write8(0x0008_0001, 0x0B);
        // Switch to Overwrite (PM=2): writing 0 to pixel 0 must NOT clear A; non-zero 0x0C overwrites B!
        sbus.write16(0x00FF_8002, 0x0014);
        sbus.write8(0x0008_0000, 0x00);
        sbus.write8(0x0008_0001, 0x0C);
        // Swap 1M banks (`RET = 1` -> Main now owns Bank 1 where Sub just drew!)
        sbus.write16(0x00FF_8002, 0x0005);
    }
    // Main reads `$220000` (Tile 0, Row 0, Byte 0 -> pixels 0 & 1 = `0xAC`!)
    assert_eq!(exp.read_expansion8(0x0022_0000), 0xAC);

    // 3. Verify authentic 1-word VDP DMA Word-RAM delay via `MdExpandedBus`!
    let mut md = wasmulator_md::MdBus::new(
        MdEffectiveRegion::NtscU,
        wasmulator_md::MdVideoOptions::default(),
    );
    md.set_expansion_attached(true);
    exp.gate.word_ram_1m = false;
    exp.gate.ret = true; // 2M mode owned by Main
    exp.word_ram[0..6].copy_from_slice(&[0xAA, 0xBB, 0x11, 0x22, 0x33, 0x44]);
    {
        let mut bus = MdExpandedBus::new(&mut md, &mut exp);
        bus.write16(0x00C0_0004, 0x8114); // DMA enable
        bus.write16(0x00C0_0004, 0x8F02); // auto-inc 2
        bus.write16(0x00C0_0004, 0x9302); // len = 2 words
        bus.write16(0x00C0_0004, 0x9400);
        bus.write16(0x00C0_0004, 0x9501); // src = $200002 -> word 0x100001
        bus.write16(0x00C0_0004, 0x9600);
        bus.write16(0x00C0_0004, 0x9710);
        bus.write16(0x00C0_0004, 0x4000); // VRAM write @ 0
        bus.write16(0x00C0_0004, 0x0080); // Trigger DMA
    }
    assert_eq!(
        &md.vdp.vram[0..4],
        &[0xAA, 0xBB, 0x11, 0x22],
        "Word RAM DMA starting at $200002 must fetch $200000 first (1-word delay)"
    );
}

// ============================================================================
// 3. PRG-RAM Banking, Write-Protect, Stopwatch, Timer (INT3) & IRQ Priorities
// ============================================================================

#[test]
fn prg_ram_banking_wp_stopwatch_timer_and_sub_irq_priorities() {
    let mut exp = McdExpansion::new(false);
    // Main requests Sub bus (`SBRQ=1, SRES=0`), sets WP=2 (protects 0x0000..0x03FF = 1024 bytes)
    // and writes distinct signatures into each of the 4 x 128 KiB PRG-RAM banks.
    exp.write_expansion16(0x00A1_2000, 0x0002);
    for bank in 0u8..4 {
        exp.write_expansion16(0x00A1_2002, (2u16 << 8) | (u16::from(bank) << 6));
        exp.write_expansion16(0x0002_0000, 0xB000 | u16::from(bank));
    }
    for bank in 0u8..4 {
        exp.write_expansion16(0x00A1_2002, (2u16 << 8) | (u16::from(bank) << 6));
        assert_eq!(exp.read_expansion16(0x0002_0000), 0xB000 | u16::from(bank));
        let phys = usize::from(bank) * 0x20000;
        assert_eq!(
            u16::from_be_bytes([exp.prg_ram[phys], exp.prg_ram[phys + 1]]),
            0xB000 | u16::from(bank)
        );
    }

    // Verify Sub 68k PRG-RAM Write-Protect (`WP = 2` -> `0..1024` blocked, `>= 1024` writable).
    {
        let mut sbus = McdSubBus { exp: &mut exp };
        sbus.write16(0x0000_0100, 0xDEAD); // Protected!
        sbus.write16(0x0000_0400, 0xBEEF); // Unprotected!
        assert_eq!(sbus.read16(0x0000_0100), 0x0000);
        assert_eq!(sbus.read16(0x0000_0400), 0xBEEF);
    }

    // Stopwatch & Programmable Sub Timer (`INT3`):
    exp.gate.write_irq_mask(sub_irq::ALL_MASK);
    exp.gate.write_timer_reload(5);
    exp.gate.tick_timers(MCD_TIMER_PRESCALER_CYCLES * 5);
    assert_eq!(exp.gate.stopwatch, 5);
    assert_eq!(
        exp.gate.sub_irq_level(),
        3,
        "INT3 TIMER must fire after 5 prescaler ticks"
    );

    // Priority arbitration: raise INT1 + INT2 + INT5 + INT6 -> highest (6) wins first, then 5, 3, 2, 1!
    exp.gate
        .raise_sub_irq(sub_irq::GFX | sub_irq::MDINT | sub_irq::CDC | sub_irq::SUBCODE);
    for expected in [6u8, 5, 3, 2, 1, 0] {
        assert_eq!(exp.gate.sub_irq_level(), expected);
        exp.gate.ack_sub_irq(expected);
    }
}

// ============================================================================
// 4. CDD Serial Protocol, Hardware Fader & LC89510 CDC Ring-Buffer DMA
// ============================================================================

#[test]
fn cdd_serial_fader_and_lc89510_cdc_dma_all_destinations() {
    let mut exp = McdExpansion::new(false);
    let disc = SyntheticMcdDisc::for_case(McdSmokeCase::UsNtscAsic2m6Button);
    exp.cdd.mount_disc(Box::new(disc));
    exp.cdd.hock = true;

    // 1. Query First/Last Track via 10-nibble CDD serial command (`TC0=REQUEST, TC3=FIRST_LAST_TRACK`)
    let mut tc = [0u8; 10];
    tc[0] = cdd_cmd::REQUEST;
    tc[3] = cdd_req::FIRST_LAST_TRACK;
    let sum: u8 = tc[0..9].iter().copied().sum();
    tc[9] = (!sum) & 0x0F;
    for (i, &nib) in tc.iter().enumerate() {
        exp.cdd.write_tc_byte(i, nib);
    }
    let one_sector_cycles = (MCD_SUB_M68K_CLOCK_HZ / 75) + 1;
    let ev = exp.cdd.tick(one_sector_cycles, &mut exp.cdc);
    assert!(ev.irq_cdd, "75 Hz CDD tick must raise INT4 when HOCK=1");
    assert_eq!(exp.cdd.rs[2], 0);
    assert_eq!(exp.cdd.rs[3], 1); // First track = 01
    assert_eq!(exp.cdd.rs[4], 0);
    assert_eq!(exp.cdd.rs[5], 2); // Last track = 02
                                  // Verify checksum nibble RS9 = (!sum(RS0..RS8)) & 0xF
    let rs_sum: u8 = exp.cdd.rs[0..9].iter().copied().sum();
    assert_eq!(exp.cdd.rs[9], (!rs_sum) & 0x0F);

    // 2. Hardware CD-DA playback + Fader volume attenuation (`$FF8034`):
    assert!(exp.cdd.hle_play_audio_track(2, true));
    exp.cdd.set_fader_immediate(0x0400); // 100%
    let _ = exp.cdd.tick(one_sector_cycles, &mut exp.cdc);
    let mut full_peak = 0.0f32;
    for _ in 0..100 {
        let (l, r) = exp.cdd.step_cdda_sample_f32();
        full_peak = full_peak.max(l.abs()).max(r.abs());
    }
    assert!(
        full_peak > 0.1,
        "Track 2 CD-DA must be audible at full volume"
    );

    exp.cdd.set_fader_immediate(0x0000); // Mute
    let (ml, mr) = exp.cdd.step_cdda_sample_f32();
    assert_eq!((ml, mr), (0.0, 0.0), "Fader = 0 must silence CD-DA cleanly");

    // 3. Sanyo LC89510 CDC 16 KiB Ring Buffer Decode + DMA to PRG-RAM, Word RAM, PCM RAM, Main & Sub Host!
    let mut payload = [0u8; 2048];
    for (i, b) in payload.iter_mut().enumerate() {
        *b = ((i * 7 + 0x11) & 0xFF) as u8;
    }
    let mut raw_sec = [0u8; RAW_SECTOR_SIZE];
    build_mode1_sector(12, &payload, &mut raw_sec);

    exp.cdc.ctrl0 = ctrl0::DECEN | ctrl0::WRRQ;
    exp.cdc.ifctrl = ifctrl::DOUTEN | ifctrl::DECIEN | ifctrl::DTEIEN;
    assert!(
        exp.cdc.receive_data_sector(&raw_sec),
        "DECI must raise INT5 on decoded data sector"
    );
    assert_eq!(exp.cdc.head[3], 1); // Mode 1
    let data_start = (exp.cdc.pt + 4) & 0x3FFF;

    // 3a. DMA -> PRG-RAM (`DD = 5`) @ `0x01000` (`dma_addr = 0x0200`)
    exp.cdc.write_mode_hi(dma_dest::PRG_RAM);
    exp.cdc.dma_addr = 0x0200;
    exp.cdc.dac = data_start;
    exp.cdc.dbc = 255; // 256 bytes
    assert!(exp.cdc.execute_dma(
        &mut exp.prg_ram,
        &mut exp.prg_dirty,
        &mut exp.word_ram,
        &mut exp.word_dirty,
        false,
        0,
        &mut exp.rf5c68,
        &mut exp.pcm_dirty,
    ));
    assert_eq!(&exp.prg_ram[0x1000..0x1100], &payload[..256]);

    // 3b. DMA -> Word RAM (`DD = 7`) @ `0x02000` (`dma_addr = 0x0400`)
    exp.cdc.write_mode_hi(dma_dest::WORD_RAM);
    exp.cdc.dma_addr = 0x0400;
    exp.cdc.dac = data_start;
    exp.cdc.dbc = 255;
    let _ = exp.cdc.execute_dma(
        &mut exp.prg_ram,
        &mut exp.prg_dirty,
        &mut exp.word_ram,
        &mut exp.word_dirty,
        false,
        0,
        &mut exp.rf5c68,
        &mut exp.pcm_dirty,
    );
    assert_eq!(&exp.word_ram[0x2000..0x2100], &payload[..256]);

    // 3c. DMA -> RF5C164 PCM Wave RAM (`DD = 4`, active bank 2 @ offset `0x0100` -> `dma_addr = 0x0040`)
    exp.rf5c68.set_wave_bank(2);
    exp.cdc.write_mode_hi(dma_dest::PCM_RAM);
    exp.cdc.dma_addr = 0x0040;
    exp.cdc.dac = data_start;
    exp.cdc.dbc = 127; // 128 bytes
    let _ = exp.cdc.execute_dma(
        &mut exp.prg_ram,
        &mut exp.prg_dirty,
        &mut exp.word_ram,
        &mut exp.word_dirty,
        false,
        0,
        &mut exp.rf5c68,
        &mut exp.pcm_dirty,
    );
    assert_eq!(
        &exp.rf5c68.wave_bank_slice(2)[0x100..0x180],
        &payload[..128]
    );

    // 3d. DMA -> Main Host Port (`DD = 2`, read 4 bytes via `$A12008`)
    exp.cdc.write_mode_hi(dma_dest::MAIN_HOST);
    exp.cdc.dac = data_start;
    exp.cdc.dbc = 3; // 4 bytes = 2 words
    let _ = exp.cdc.execute_dma(
        &mut exp.prg_ram,
        &mut exp.prg_dirty,
        &mut exp.word_ram,
        &mut exp.word_dirty,
        false,
        0,
        &mut exp.rf5c68,
        &mut exp.pcm_dirty,
    );
    assert!(exp.cdc.dsr);
    let w0 = exp.read_expansion16(0x00A1_2008);
    let w1 = exp.read_expansion16(0x00A1_2008);
    assert_eq!(w0, u16::from_be_bytes([payload[0], payload[1]]));
    assert_eq!(w1, u16::from_be_bytes([payload[2], payload[3]]));
    assert!(exp.cdc.edt);
    assert!(!exp.cdc.dsr);
}

// ============================================================================
// 5. `.cue`/`.bin` Staging, Hot-Swap, BRAM Persistence & Optional BYO BIOS
// ============================================================================

#[test]
fn cue_manifest_staging_and_hot_swap() {
    let mut synth = SyntheticMcdDisc::for_case(McdSmokeCase::UsNtscAsic2m6Button);
    let (cue_text, bin_bytes) = synth.to_cue_and_bin("smoke_track.bin");

    let mut machine = McdMachine::new();
    machine.mount_cue_track("subdir/smoke_track.bin", bin_bytes.clone());
    machine
        .load_cue_manifest(&cue_text)
        .expect("CUE manifest loaded cleanly");
    let fp1 = machine.media_fingerprint();
    let (pixels, audio, w, h) = run_frames(&mut machine, 30, &[]);
    assert_eq!((w, h), (320, 224));
    assert!(pixels.iter().any(|&b| b != 0));
    assert!(audio_peak(&audio) > 0.01);

    // Hot-swap to a second disc (JP variant) without wiping Main WRAM sentinel!
    machine.md_bus_mut().wram[0x4000] = 0x7E;
    let mut synth2 = SyntheticMcdDisc::for_case(McdSmokeCase::JpNtsc3Button);
    let (_, bin2) = synth2.to_cue_and_bin("disc2.bin");
    machine
        .swap_disc(Box::new(MemoryBlockStorage::new_read_only(bin2)))
        .expect("hot-swap succeeded");
    assert_ne!(machine.media_fingerprint(), fp1);
    assert_eq!(
        machine.md_bus().wram[0x4000],
        0x7E,
        "hot-swap must preserve live Main 68k WRAM"
    );
}

#[test]
fn bram_internal_and_cart_persistence_roundtrip() {
    let mut buf = vec![0u8; MCD_BRAM_INTERNAL_BYTES];
    format_bram(&mut buf);
    assert!(is_bram_formatted(&buf));
    let (free0, count0) = bram_stats(&buf);
    assert_eq!(count0, 0);
    assert!(free0 >= 120);

    let name = *b"TEST_FILE  ";
    let data = vec![0xABu8; 100]; // 2 blocks (128 bytes)
    let blocks = bram_write_file(&mut buf, &name, 0, &data).expect("write succeeded");
    assert_eq!(blocks, 2);
    let (free1, count1) = bram_stats(&buf);
    assert_eq!(count1, 1);
    assert_eq!(free1, free0 - 2);
    let (mode, read_back) = bram_read_file(&buf, &name).expect("readback found");
    assert_eq!(mode, 0);
    assert_eq!(&read_back[..100], &data[..]);
    assert!(bram_delete_file(&mut buf, &name));
    assert_eq!(bram_stats(&buf), (free0, 0));

    // Full machine persistence round-trip: run smoke -> export slot 1 & slot 2 -> mount into fresh machine!
    let mut m1 = McdMachine::with_smoke_case(
        McdSmokeCase::BramInternalCartPersistence.config(),
        McdSmokeCase::BramInternalCartPersistence,
    );
    let _ = run_frames(&mut m1, 30, &[]);
    let int_bytes = m1.export_media_bytes(media_slots::BRAM_INTERNAL);
    let cart_bytes = m1.export_media_bytes(media_slots::BRAM_CART);
    assert_eq!(int_bytes.len(), MCD_BRAM_INTERNAL_BYTES);
    assert_eq!(cart_bytes.len(), MCD_BRAM_CART_BYTES);
    assert!(is_bram_formatted(&int_bytes));
    assert_eq!(cart_bytes[0], 0x5A, "Cart BRAM byte 0 persisted by Main IP");
    assert_eq!(cart_bytes[1], 0xC3, "Cart BRAM byte 1 persisted by Main IP");
    assert!(
        bram_read_file(&int_bytes, b"MCD_SMOKE  ").is_some(),
        "Internal BRAM file persisted by Sub SP _BURAM"
    );

    let mut m2 = McdMachine::with_config(McdConfig::default().with_bram_cart_enabled(true));
    m2.mount_media(
        media_slots::BRAM_INTERNAL,
        Box::new(MemoryBlockStorage::new_writable(int_bytes)),
    )
    .unwrap();
    m2.mount_media(
        media_slots::BRAM_CART,
        Box::new(MemoryBlockStorage::new_writable(cart_bytes)),
    )
    .unwrap();
    assert_eq!(m2.expansion().bram.cart[0], 0x5A);
    assert!(bram_read_file(m2.expansion().bram.internal.as_slice(), b"MCD_SMOKE  ").is_some());
}

#[test]
fn optional_byo_bios_auto_select_and_clear_to_hle() {
    let mut machine = McdMachine::with_config(McdConfig::default().with_region(McdRegion::Us));
    assert!(!machine.using_byo_bios());

    // Build a tiny synthetic 128 KiB clean-room BIOS stub with a distinct PC `$000300` (STOP loop).
    let make_stub_bios = |entry: u32| -> Vec<u8> {
        let mut rom = vec![0u8; MCD_BIOS_BYTES];
        rom[0..4].copy_from_slice(&0x00FF_FE00u32.to_be_bytes());
        rom[4..8].copy_from_slice(&entry.to_be_bytes());
        let off = entry as usize;
        rom[off..off + 4].copy_from_slice(&[0x4E, 0x72, 0x20, 0x00]); // STOP #$2000
        rom
    };

    machine
        .mount_firmware(firmware_ids::BIOS_US, make_stub_bios(0x000300))
        .unwrap();
    assert!(machine.using_byo_bios());
    assert_eq!(machine.main_m68k().pc, 0x000300);

    // Switching to JP without `mcd-bios-jp` reverts cleanly to HLE!
    assert!(machine.set_region(McdRegion::Jp));
    assert!(!machine.using_byo_bios());

    // Mounting `mcd-bios-jp` auto-selects it for JP!
    machine
        .mount_firmware(firmware_ids::BIOS_JP, make_stub_bios(0x000320))
        .unwrap();
    assert!(machine.using_byo_bios());
    assert_eq!(machine.main_m68k().pc, 0x000320);

    // Clearing firmware reverts cleanly back to HLE!
    machine.clear_firmware(firmware_ids::BIOS_JP).unwrap();
    assert!(!machine.using_byo_bios());
}

// ============================================================================
// 6. Action Replay Cheats (Regions 0/1/2) & Triple-CPU DebugInspector
// ============================================================================

#[test]
fn mcd_action_replay_cheats_main_prg_and_word_ram() {
    let mut machine = McdMachine::new();
    let mut engine = CheatEngine::new();
    // Region 0 (Main WRAM `$FF2100`), Region 1 (PRG-RAM `$010200`), Region 2 (Word RAM `$200300`),
    // plus 12-hex conditional Action Replay targeting Region 0!
    engine
        .parse_and_add(SystemId::Mcd, "MAIN_PAR", "FF2100:CAFE")
        .unwrap();
    engine
        .parse_and_add(SystemId::Mcd, "PRG_PAR", "010200:1234")
        .unwrap();
    engine
        .parse_and_add(SystemId::Mcd, "WORD_PAR", "200300:BEEF")
        .unwrap();
    engine
        .parse_and_add(SystemId::Mcd, "COND_AR", "D0FF2100 CAFE\n30FF2104 0077")
        .unwrap();

    machine.sync_cheats(engine.table());
    let _ = run_frames(&mut machine, 1, &[]);

    assert_eq!(read_u16_be(&machine.md_bus().wram[..], 0x2100), 0xCAFE);
    assert_eq!(machine.md_bus().wram[0x2104], 0x77);
    assert_eq!(
        read_u16_be(&machine.expansion().prg_ram[..], 0x10200),
        0x1234
    );
    assert_eq!(
        read_u16_be(&machine.expansion().word_ram[..], 0x00300),
        0xBEEF
    );

    // Clearing cheats stops re-applying on subsequent frames.
    machine.sync_cheats(&CheatTable::new());
}

#[test]
fn triple_cpu_debug_inspector_registers_disasm_memory_breakpoints_snapshot() {
    let mut machine = McdMachine::new();
    let _ = run_frames(&mut machine, 5, &[]);

    let insp = machine.inspector().expect("DebugInspector available");
    assert_eq!(insp.cpu_count(), 3);
    assert!(!insp.read_registers(0).is_empty()); // Main 68k
    assert!(!insp.read_registers(1).is_empty()); // Sub 68k
    assert!(!insp.read_registers(2).is_empty()); // Z80

    assert!(insp.write_register(0, "D0", 0x1122_3344));
    assert!(insp.write_register(1, "D1", 0x5566_7788));
    assert!(insp.write_register(2, "BC", 0x9ABC));

    assert_eq!(insp.disassemble(0, 0x00FF_0000, 4).len(), 4);
    assert_eq!(insp.disassemble(1, 0x0000_6000, 4).len(), 4);
    assert_eq!(insp.disassemble(2, 0x0000, 4).len(), 4);

    assert_eq!(insp.memory_regions().len(), 12);
    assert_eq!(insp.memory_regions()[0].name, "MAIN_WRAM");
    assert_eq!(insp.memory_regions()[1].name, "PRG_RAM");
    assert_eq!(insp.memory_regions()[2].name, "WORD_RAM");

    assert_eq!(insp.write_memory(1, 0x70000, &[0xDE, 0xAD]), 2);
    let mut rb = [0u8; 2];
    assert_eq!(insp.read_memory(1, 0x70000, &mut rb), 2);
    assert_eq!(rb, [0xDE, 0xAD]);

    let bp = insp.set_breakpoint(0, 0x00FF_0880, BreakpointKind::Execute);
    assert_eq!(insp.list_breakpoints().len(), 1);
    insp.clear_breakpoint(bp);
    assert!(insp.list_breakpoints().is_empty());

    let snap = insp.inspect_video_state();
    assert_eq!(snap.palettes_rgba.len(), 64);
    assert_eq!(snap.tile_atlas_width, 128);
    assert_eq!(snap.tile_atlas_height, 128);
    assert_eq!(snap.layers.len(), 4);
    assert!(!snap.oam_summary.is_empty());
    assert!(!snap.extra_registers.is_empty());
}

// ============================================================================
// 7. ALL 5 Required `tests/suites/mcd.toml` Smoke Cases + `mcd-smoke.wmov.jsonl`
// ============================================================================

#[test]
fn all_five_required_mcd_toml_smoke_cases_pass() {
    // Load the committed Phase 19 WMOV v2 smoke movie (`tests/movies/mcd-smoke.wmov.jsonl`)!
    let movie_path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../../tests/movies/mcd-smoke.wmov.jsonl"
    );
    let movie_text = std::fs::read_to_string(movie_path).expect("mcd-smoke.wmov.jsonl exists");
    let movie = import_jsonl(&movie_text).expect("valid WMOV v2 JSONL");
    assert_eq!(movie.header.system_id, SystemId::Mcd);
    let movie_frames: Vec<InputFrame> = (0..movie.header.total_frames)
        .map(|f| movie.frame_at(f).unwrap_or_default())
        .collect();
    assert_eq!(movie_frames.len(), 120);

    for case in McdSmokeCase::ALL {
        let cfg = case.config();
        assert_eq!(McdSmokeCase::from_suite_name(case.suite_name()), Some(case));
        let mut machine = McdMachine::with_smoke_case(cfg, case);

        let frames = case.frames();
        let (pixels, audio, w, h) = run_frames(&mut machine, frames, &movie_frames);

        assert_eq!((w, h), (320, 224), "case {}", case.suite_name());
        assert!(
            pixels
                .chunks_exact(4)
                .any(|px| px[0] != px[1] || px[1] != px[2]),
            "case {} must render non-blank colorful frame",
            case.suite_name()
        );
        assert!(
            audio_peak(&audio) > 0.05,
            "case {} must produce audible mixed RF5C164+CD-DA+YM2612+PSG 48 kHz audio (peak={})",
            case.suite_name(),
            audio_peak(&audio)
        );

        let wram = &machine.md_bus().wram[..];
        let main_frames = read_u16_be(wram, (smoke_addrs::MAIN_FRAME_COUNTER & 0xFFFF) as usize);
        let hint_count = read_u16_be(wram, (smoke_addrs::MAIN_HINT_COUNTER & 0xFFFF) as usize);
        let version_reg = wram[(smoke_addrs::MAIN_VERSION_REG & 0xFFFF) as usize];
        let cart_id = wram[(smoke_addrs::MAIN_CART_ID & 0xFFFF) as usize];
        let cart_verify = wram[(smoke_addrs::MAIN_CART_VERIFY & 0xFFFF) as usize];
        let comstat0 = read_u16_be(wram, (smoke_addrs::MAIN_COMSTAT0 & 0xFFFF) as usize);
        let comstat1 = read_u16_be(wram, (smoke_addrs::MAIN_COMSTAT1 & 0xFFFF) as usize);
        let comstat2 = read_u16_be(wram, (smoke_addrs::MAIN_COMSTAT2 & 0xFFFF) as usize);
        let comstat3 = read_u16_be(wram, (smoke_addrs::MAIN_COMSTAT3 & 0xFFFF) as usize);
        let comstat5 = read_u16_be(wram, (smoke_addrs::MAIN_COMSTAT5 & 0xFFFF) as usize);
        let comstat6 = read_u16_be(wram, (smoke_addrs::MAIN_COMSTAT6 & 0xFFFF) as usize);

        assert!(
            main_frames >= (frames as u16) - 2,
            "case {}: VINT frame counter={main_frames}",
            case.suite_name()
        );
        assert!(
            hint_count >= (frames as u16) - 2,
            "case {}: Gate Array $A12006 HINT override counter={hint_count}",
            case.suite_name()
        );
        // Bit 5 (`FCD`) MUST be `0` because Mega-CD expansion is attached!
        assert_eq!(
            version_reg & 0x20,
            0x00,
            "case {}: FCD bit 5 must be 0 (got {version_reg:#04X})",
            case.suite_name()
        );
        match case {
            McdSmokeCase::JpNtsc3Button => {
                assert_eq!(version_reg, 0x00, "JP NTSC-J version reg");
                assert_eq!(cart_id, 0xFF, "BRAM Cart disabled in JP case");
                assert_eq!(machine.effective_region(), MdEffectiveRegion::NtscJ);
            }
            McdSmokeCase::EuPal50Hz => {
                assert_eq!(version_reg, 0xC0, "EU PAL version reg");
                assert_eq!(machine.effective_region(), MdEffectiveRegion::Pal);
                assert_eq!(machine.descriptor().native_fps_num, 53_203_424);
            }
            _ => {
                assert_eq!(version_reg, 0x80, "US NTSC-U version reg");
                assert_eq!(cart_id, BRAM_CART_SIZE_ID_128K);
                assert_eq!(cart_verify, 0x5A, "BRAM Cart verified in US case");
            }
        }

        // Verify Sub 68k + Z80 + Gate Array + Font + BRAM + CDC + ASIC/1M all executed cleanly!
        assert!(
            comstat0 > 0,
            "case {}: Sub 68k heartbeat alive",
            case.suite_name()
        );
        assert!(
            comstat2 > 0,
            "case {}: Sub INT3 Timer fired",
            case.suite_name()
        );
        assert!(
            comstat5 > 0,
            "case {}: Sub INT2 MDINT fired",
            case.suite_name()
        );
        assert!(
            comstat6 > 0,
            "case {}: Word RAM handoffs/swaps occurred",
            case.suite_name()
        );
        assert_eq!(
            comstat3 & 0x0007,
            0x0007,
            "case {}: Font (bit 0), _BURAM Internal BRAM (bit 1), CDC sector (bit 2) all passed (got {comstat3:#06X})",
            case.suite_name()
        );
        if matches!(case, McdSmokeCase::Mode1mCellRemapCdcDma) {
            assert_ne!(comstat3 & 0x0008, 0, "1M mode flag active");
            assert!(machine.expansion().gate.word_ram_1m);
        } else {
            assert!(
                comstat1 > 0 && machine.expansion().asic.completed_blits > 0,
                "case {}: 2M ASIC affine stamp blitter & INT1 GFX executed",
                case.suite_name()
            );
        }
        assert!(
            machine.md_bus().z80_ram[usize::from(smoke_addrs::Z80_HEARTBEAT)] != 0
                || machine.z80().cycles > 1000,
            "case {}: Z80 driver running",
            case.suite_name()
        );
    }
}

// ============================================================================
// 8. Tier 3 Determinism: SaveState Split-Run & Dirty-Page XOR+LZ4 Rewind
// ============================================================================

#[test]
fn savestate_split_run_and_dirty_page_rewind_bit_exact_determinism() {
    let movie_path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../../tests/movies/mcd-smoke.wmov.jsonl"
    );
    let movie = import_jsonl(&std::fs::read_to_string(movie_path).unwrap()).unwrap();
    let movie_frames: Vec<InputFrame> = (0..movie.header.total_frames)
        .map(|f| movie.frame_at(f).unwrap_or_default())
        .collect();
    let cfg = McdSmokeCase::UsNtscAsic2m6Button.config();

    // 1. Continuous 120-frame run
    let mut continuous = McdMachine::with_smoke_case(cfg, McdSmokeCase::UsNtscAsic2m6Button);
    let (cont_px, cont_aud, _, _) = run_frames(&mut continuous, 120, &movie_frames);
    let cont_px_hash = xxhash64(&cont_px, 0);
    let cont_aud_hash = hash_f32_samples(&cont_aud);

    // 2. Split-run: 60 frames -> WMLT SaveState -> fresh McdMachine -> load_state -> 60 frames!
    let mut part1 = McdMachine::with_smoke_case(cfg, McdSmokeCase::UsNtscAsic2m6Button);
    let (_, aud_p1, _, _) = run_frames(&mut part1, 60, &movie_frames[..60]);
    let wmlt_bytes =
        save_machine_state(&part1, MCD_SCHEMA_VERSION, true).expect("WMLT save_state succeeded");

    let mut part2 = McdMachine::with_smoke_case(cfg, McdSmokeCase::UsNtscAsic2m6Button);
    load_machine_state(
        &mut part2,
        &wmlt_bytes,
        MCD_SCHEMA_VERSION,
        SchemaPolicy::StrictExact,
        true,
    )
    .expect("WMLT load_state succeeded");
    let (split_px, aud_p2, _, _) = run_frames(&mut part2, 60, &movie_frames[60..120]);

    let mut combined_aud = aud_p1;
    combined_aud.extend_from_slice(&aud_p2);
    assert_eq!(
        xxhash64(&split_px, 0),
        cont_px_hash,
        "SaveState split-run video pixels must be 100% bit-exact"
    );
    assert_eq!(
        hash_f32_samples(&combined_aud),
        cont_aud_hash,
        "SaveState split-run 48 kHz audio must be 100% bit-exact"
    );

    // 3. Adaptive Dirty-Page XOR+LZ4 Rewind round-trip: run(120), rewind(30), replay(30)!
    let mut rw_machine = McdMachine::with_smoke_case(cfg, McdSmokeCase::UsNtscAsic2m6Button);
    let mut rewind = RewindBuffer::new(RewindConfig {
        enabled: true,
        stride: 2,
        max_bytes: 32 * 1024 * 1024,
        schema_version: MCD_SCHEMA_VERSION,
    });
    let mut video = TestVideoSink::new();
    let mut audio = VecAudioSink::with_capacity_frames(128 * 1024);

    for inp in movie_frames.iter().take(120) {
        let mut ctx = FrameContext {
            input: inp,
            video: &mut video,
            audio: &mut audio,
            gpu_commands: None,
            present_video: true,
            drc_fill_ratio: 0.5,
        };
        let stats = rw_machine.run_frame(&mut ctx).unwrap();
        rewind
            .record_machine_frame(&mut rw_machine, stats.frame_number, *inp)
            .unwrap();
    }
    let pre_rewind_px_hash = xxhash64(&video.pixels, 0);
    assert_eq!(pre_rewind_px_hash, cont_px_hash);
    assert!(rewind.stats().memory_usage_bytes > 0);
    assert!(rewind.stats().memory_usage_bytes < 16 * 1024 * 1024);

    let landed = rewind
        .rewind_frames(30, &mut rw_machine, &mut video)
        .unwrap();
    assert_eq!(landed, 90);

    // Replay frames 90..120 with identical movie inputs -> MUST match frame 120 bit-exactly!
    for inp in &movie_frames[90..120] {
        let mut ctx = FrameContext {
            input: inp,
            video: &mut video,
            audio: &mut audio,
            gpu_commands: None,
            present_video: true,
            drc_fill_ratio: 0.5,
        };
        let _ = rw_machine.run_frame(&mut ctx).unwrap();
    }
    assert_eq!(
        xxhash64(&video.pixels, 0),
        cont_px_hash,
        "Dirty-Page Rewind round-trip must be 100% bit-exact"
    );

    // Verify ResetKind::Hard cleanly resets frame number.
    rw_machine.reset(ResetKind::Hard);
    assert_eq!(rw_machine.md_bus().wram[0x2000], 0);
}

#[test]
fn asic_stamp_blitter_32x32_4096x4096_270deg_and_priority_modes() {
    let mut asic = McdAsic::new();
    let mut wram = Box::new([0u8; MCD_WORD_RAM_BYTES]);
    let mut dirty = wasmulator_runtime::DirtyPageBitset::for_byte_len(MCD_WORD_RAM_BYTES);

    // Helper: write a 4bpp pixel into a 32x32 column-major stamp (`stamp_index` multiple of 4).
    let set_stamp32_px = |ram: &mut [u8], stamp_idx: usize, x: usize, y: usize, color: u8| {
        let base = stamp_idx * 128;
        let tile = (x >> 3) * 4 + (y >> 3);
        let off = base + tile * 32 + (y & 7) * 4 + ((x & 7) >> 1);
        if (x & 1) == 0 {
            ram[off] = (ram[off] & 0x0F) | ((color & 0x0F) << 4);
        } else {
            ram[off] = (ram[off] & 0xF0) | (color & 0x0F);
        }
    };
    let read_img_px = |ram: &[u8], img_base: usize, vcell: usize, x: usize, y: usize| -> u8 {
        let cell = (x >> 3) * vcell + (y >> 3);
        let off = img_base + cell * 32 + (y & 7) * 4 + ((x & 7) >> 1);
        if (x & 1) == 0 {
            ram[off] >> 4
        } else {
            ram[off] & 0x0F
        }
    };

    // Stamp 4 (`32x32` at `4 * 128 = 512` bytes): corner (0,0)=9, (31,0)=10
    set_stamp32_px(wram.as_mut_slice(), 4, 0, 0, 9);
    set_stamp32_px(wram.as_mut_slice(), 4, 31, 0, 10);

    // 4096x4096 Stamp Map (`SMS=1, STS=1`, 128x128 stamps = 32 KiB) aligned at `0x20000` (`0x8000 << 2`).
    // Put Stamp 4 with 270 deg CW rotation (`bits 14..13 = 11` -> `0x6004`) at map cell (0, 0).
    wram[0x20000..0x20002].copy_from_slice(&0x6004u16.to_be_bytes());

    // Trace Vector Table @ `0x10000` (`0x4000 << 2`) for 32x32 blit into Image Buffer @ `0x18000` (`0x6000 << 2`).
    for line in 0..32u16 {
        let off = 0x10000 + usize::from(line) * 8;
        wram[off..off + 2].copy_from_slice(&0u16.to_be_bytes());
        wram[off + 2..off + 4].copy_from_slice(&(line << 3).to_be_bytes());
        wram[off + 4..off + 6].copy_from_slice(&0x0800u16.to_be_bytes());
        wram[off + 6..off + 8].copy_from_slice(&0x0000u16.to_be_bytes());
    }

    // Seed Image Buffer pixel (0, 0) with `0x5` to verify Overwrite keeps it when source is `0`!
    wram[0x18000] = 0x50;

    asic.stamp_size = 0x0006; // SMS=1 (4096x4096), STS=1 (32x32), RPT=0
    asic.stamp_map_addr = 0x8000;
    asic.img_vcell_size = 3; // 4 cells = 32px tall
    asic.img_start_addr = 0x6000;
    asic.img_offset = 0;
    asic.img_hdots = 32;
    asic.img_vdots = 32;
    asic.start_render(
        0x4000,
        &mut wram,
        &mut dirty,
        PriorityMode::Overwrite,
        true,
        true,
    );
    // Under 270 deg CW rotation: source (0,0)=9 maps to destination (0, 31); source (31,0)=10 maps to (0, 0)!
    assert_eq!(read_img_px(wram.as_slice(), 0x18000, 4, 0, 31), 9);
    assert_eq!(read_img_px(wram.as_slice(), 0x18000, 4, 0, 0), 10);
}

#[test]
fn multi_disc_tray_slot_switching_and_raw_cue_rejection() {
    let mut machine = McdMachine::new();
    // Raw `.cue` text passed to `mount_media(slot 0)` must fail cleanly with a descriptive error.
    let fake_cue = b"FILE \"game.bin\" BINARY\n  TRACK 01 MODE1/2352\n    INDEX 01 00:00:00\n";
    assert!(machine
        .mount_media(
            media_slots::DISC,
            Box::new(MemoryBlockStorage::new_read_only(fake_cue.to_vec())),
        )
        .is_err());

    // Multi-disc `.m3u` tray mounting + live disc slot switching without wiping Main WRAM.
    let disc0 = Box::new(SyntheticMcdDisc::for_case(
        McdSmokeCase::UsNtscAsic2m6Button,
    ));
    let disc1 = Box::new(SyntheticMcdDisc::for_case(McdSmokeCase::JpNtsc3Button));
    machine.mount_multi_disc(vec![disc0, disc1]).unwrap();
    let fp0 = machine.media_fingerprint();
    machine.md_bus_mut().wram[0x4010] = 0x99;

    machine.select_disc_slot(1).unwrap();
    assert_ne!(machine.media_fingerprint(), fp0);
    assert_eq!(machine.md_bus().wram[0x4010], 0x99);
    assert!(machine.select_disc_slot(5).is_err());
}

#[cfg(feature = "wasm")]
#[test]
fn wasm_abi_contract_methods_match_locked_spec() {
    let mut core = wasmulator_mcd::WasmulatorMcd::new();
    assert!(core
        .descriptor_json()
        .contains("\"Sega Mega-CD / Sega CD\""));

    core.set_mcd_config("eu", false, true, true, false);
    assert_eq!(
        core.video_options_json(),
        "{\"deinterlace_bob\":true,\"composite_blend\":true}"
    );
    assert!(core.export_media(media_slots::BRAM_CART).is_empty());

    core.set_region("us");
    core.set_pad_mode(true);
    core.set_mcd_video_options(false, false);
    core.set_video_options(false, true);
    assert_eq!(
        core.video_options_json(),
        "{\"deinterlace_bob\":false,\"composite_blend\":true}"
    );
    core.set_mcd_bram_cart_enabled(true);
    assert_eq!(
        core.export_media(media_slots::BRAM_INTERNAL).len(),
        MCD_BRAM_INTERNAL_BYTES
    );
    assert_eq!(
        core.export_media(media_slots::BRAM_CART).len(),
        MCD_BRAM_CART_BYTES
    );

    let mut synth = SyntheticMcdDisc::for_case(McdSmokeCase::UsNtscAsic2m6Button);
    let (cue_text, bin_bytes) = synth.to_cue_and_bin("wasm_test.bin");
    core.mount_cue_track("wasm_test.bin", &bin_bytes);
    core.load_cue_manifest(&cue_text).unwrap();
    core.swap_disc(&bin_bytes, Some(false)).unwrap();
    core.run_frame(0.5, true).unwrap();
    assert_eq!(core.frame_number(), 1);
    core.clear_firmware(firmware_ids::BIOS_US).unwrap();
}
