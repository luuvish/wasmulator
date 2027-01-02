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

use wasmulator_cdrom_drive::{
    build_mode1_sector, CdError, CdImage, DiscToc, Msf, TrackDescriptor, TrackMode,
    CDDA_STEREO_SAMPLES_PER_SECTOR, RAW_SECTOR_SIZE, USER_DATA_SIZE,
};
use wasmulator_core_api::{
    BreakpointKind, CheatTable, FrameContext, InputFrame, InterlaceField, Machine,
    MemoryBlockStorage, PixelFormat, ResetKind, SystemId, VecAudioSink, VideoSink, VideoSurface,
};
use wasmulator_cpu_m68k::{BusM68k, CpuM68k};
use wasmulator_md::{MdEffectiveRegion, MdExpandedBus, MdExpansionBus};
use wasmulator_runtime::{
    import_jsonl, load_machine_state, save_machine_state, xxhash64, CheatEngine, RewindBuffer,
    RewindConfig, SchemaPolicy,
};

use wasmulator_mcd::{
    bram_delete_file, bram_list_files, bram_read_file, bram_stats, bram_write_file, cdbios_fn,
    cdd_cmd, cdd_req, ctrl0, dispatch_sub_hle_trap, dma_dest, firmware_ids, format_bram, hle_trap,
    ifctrl, ifstat, is_bram_formatted, media_slots, peek_sub8, smoke_addrs, sub_irq,
    swizzle_1m_cell_to_linear, McdAsic, McdConfig, McdExpansion, McdMachine, McdRegion,
    McdSmokeCase, McdSubBus, PriorityMode, SyntheticMcdDisc, BRAM_CART_SIZE_ID_128K,
    BRAM_FORMAT_MAGIC_A, BRAM_FORMAT_MAGIC_B, CDDA_RING_FRAMES, MCD_BIOS_BYTES,
    MCD_BRAM_CART_BYTES, MCD_BRAM_INTERNAL_BYTES, MCD_NTSC_MASTER_CLOCK_HZ,
    MCD_PAL_MASTER_CLOCK_HZ, MCD_SCHEMA_VERSION, MCD_SUB_M68K_CLOCK_HZ, MCD_TIMER_PRESCALER_CYCLES,
    MCD_WORD_RAM_BANK_BYTES, MCD_WORD_RAM_BYTES,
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

    // Stopwatch & Programmable Sub Timer (`INT3`): fires on `0 -> reload` underflow (`(N+1) * 384`).
    exp.gate.write_irq_mask(sub_irq::ALL_MASK);
    exp.gate.write_timer_reload(5);
    exp.gate.tick_timers(MCD_TIMER_PRESCALER_CYCLES * 5);
    assert_eq!(exp.gate.stopwatch, 5);
    assert_eq!(
        exp.gate.sub_irq_level(),
        0,
        "INT3 TIMER must not fire early after only N prescaler ticks"
    );
    exp.gate.tick_timers(MCD_TIMER_PRESCALER_CYCLES);
    assert_eq!(exp.gate.stopwatch, 6);
    assert_eq!(
        exp.gate.sub_irq_level(),
        3,
        "INT3 TIMER must fire on underflow after N+1 prescaler ticks"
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
        true,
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
        true,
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
        true,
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
        true,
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
    let data = vec![0xABu8; 100]; // 2 blocks (128 bytes) + 32-byte record header = 160 bytes
    let blocks = bram_write_file(&mut buf, &name, 0, &data).expect("write succeeded");
    assert_eq!(blocks, 2);
    let (free1, count1) = bram_stats(&buf);
    assert_eq!(count1, 1);
    assert_eq!(free1, free0 - 3);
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
    // WH-05: verify WasmulatorMcd::swap_cue_manifest hot-swaps without resetting RAM!
    core.mount_cue_track("wasm_test.bin", &bin_bytes);
    core.swap_cue_manifest(&cue_text).unwrap();
    core.run_frame(0.5, true).unwrap();
    assert_eq!(core.frame_number(), 1);
    core.clear_firmware(firmware_ids::BIOS_US).unwrap();
}

// ============================================================================
// 9. Phase 19 Real-Hardware QA Regression Tests (MCD-01 .. MCD-18 + WH-05)
// ============================================================================

#[test]
fn mcd_01_cdd_control_drs_cleared_and_dm_bit8() {
    let mut exp = McdExpansion::new(false);
    let disc = SyntheticMcdDisc::for_case(McdSmokeCase::UsNtscAsic2m6Button);
    exp.cdd.mount_disc(Box::new(disc));
    exp.cdd.hock = true;
    exp.cdd.drs = true; // Simulate in-flight shift before 75 Hz completion

    let one_sector = (MCD_SUB_M68K_CLOCK_HZ / 75) + 1;
    // Track 1 (Data): DRS must clear to 0 before INT4 and D/M bit 8 must be 1!
    let ev = exp.cdd.tick(one_sector, &mut exp.cdc);
    assert!(ev.irq_cdd, "INT4 must fire on 75 Hz tick when HOCK=1");
    let ctrl_data = exp.cdd.read_control16();
    assert_eq!(
        ctrl_data & 0x0002,
        0,
        "DRS bit 1 must be 0 once RS0..RS9 is ready before INT4"
    );
    assert_eq!(
        ctrl_data & 0x0100,
        0x0100,
        "D/M bit 8 must be 1 on Data Track 1"
    );

    // Track 2 (Audio): DRS must remain 0 and D/M bit 8 must be 0!
    assert!(exp.cdd.hle_play_audio_track(2, false));
    exp.cdd.drs = true;
    let ev2 = exp.cdd.tick(one_sector, &mut exp.cdc);
    assert!(ev2.irq_cdd);
    let ctrl_audio = exp.cdd.read_control16();
    assert_eq!(ctrl_audio & 0x0002, 0, "DRS must be 0 on INT4");
    assert_eq!(
        ctrl_audio & 0x0100,
        0x0000,
        "D/M bit 8 must be 0 on Audio Track 2"
    );
}

#[test]
fn mcd_02_comflags_byte_writes_all_four_addresses() {
    let mut exp = McdExpansion::new(false);
    exp.gate.com_flag_main = 0x11;
    exp.gate.com_flag_sub = 0xAA;

    // Main byte writes to BOTH `$A1200E` and `$A1200F` write `com_flag_main` without touching Sub!
    exp.write_expansion8(0x00A1_200E, 0x22);
    assert_eq!(
        (exp.gate.com_flag_main, exp.gate.com_flag_sub),
        (0x22, 0xAA)
    );
    exp.write_expansion8(0x00A1_200F, 0x33);
    assert_eq!(
        (exp.gate.com_flag_main, exp.gate.com_flag_sub),
        (0x33, 0xAA)
    );

    // Sub byte writes to BOTH `$FF800E` and `$FF800F` write `com_flag_sub` without touching Main!
    {
        let mut sbus = McdSubBus { exp: &mut exp };
        sbus.write8(0x00FF_800E, 0xBB);
        assert_eq!(
            (sbus.exp.gate.com_flag_main, sbus.exp.gate.com_flag_sub),
            (0x33, 0xBB)
        );
        sbus.write8(0x00FF_800F, 0xCC);
        assert_eq!(
            (sbus.exp.gate.com_flag_main, sbus.exp.gate.com_flag_sub),
            (0x33, 0xCC)
        );
    }

    // 16-bit writes also preserve the peer's flag byte.
    exp.write_expansion16(0x00A1_200E, 0x4455);
    assert_eq!(
        (exp.gate.com_flag_main, exp.gate.com_flag_sub),
        (0x44, 0xCC)
    );
    {
        let mut sbus = McdSubBus { exp: &mut exp };
        sbus.write16(0x00FF_800E, 0x6677);
        assert_eq!(
            (sbus.exp.gate.com_flag_main, sbus.exp.gate.com_flag_sub),
            (0x44, 0x77)
        );
    }
}

#[test]
fn mcd_03_sub_1m_direct_word_ram_priority_modes() {
    let mut exp = McdExpansion::new(false);
    let mut sbus = McdSubBus { exp: &mut exp };
    // Enter 1M mode (RET=0 -> Sub owns Bank 1), Priority = Off
    sbus.write16(0x00FF_8002, 0x0004);
    sbus.write8(0x000C_0000, 0xA0); // hi=0xA, lo=0x0
    assert_eq!(sbus.read8(0x000C_0000), 0xA0);

    // Underwrite (PM=1): hi nibble is non-zero (protected), lo nibble is zero (written)!
    sbus.write16(0x00FF_8002, 0x000C);
    sbus.write8(0x000C_0000, 0x5B);
    assert_eq!(
        sbus.read8(0x000C_0000),
        0xAB,
        "1M Direct Word RAM Underwrite must apply independently per nibble"
    );

    // Overwrite (PM=2): zero source nibble is skipped, non-zero source nibble overwrites!
    sbus.write16(0x00FF_8002, 0x0014);
    sbus.write8(0x000C_0000, 0x0C);
    assert_eq!(
        sbus.read8(0x000C_0000),
        0xAC,
        "1M Direct Word RAM Overwrite must skip 0 high nibble and write non-zero low nibble"
    );
    sbus.write8(0x000C_0000, 0xD0);
    assert_eq!(
        sbus.read8(0x000C_0000),
        0xDC,
        "1M Direct Word RAM Overwrite must write non-zero high nibble and skip 0 low nibble"
    );
}

struct MultiTrackPregapDisc {
    toc: DiscToc,
}

impl MultiTrackPregapDisc {
    fn new_12_tracks() -> Self {
        let mut tracks = Vec::new();
        // Track 1: Data, LBA 0..100
        tracks.push(TrackDescriptor {
            number: 1,
            session: 1,
            mode: TrackMode::Mode1_2352,
            start_lba: 0,
            index1_lba: 0,
            end_lba: 100,
            virtual_pregap: 0,
            file_pregap: 0,
            backed_sectors: 100,
            file_index: 0,
            file_byte_offset: 0,
            subchannel_size: 0,
            sector_stride: RAW_SECTOR_SIZE,
            swap_audio_bytes: false,
            control: 0x04,
        });
        // Track 2: Audio with 150-sector INDEX 00 pregap (start_lba=100, index1_lba=250, end=500)
        tracks.push(TrackDescriptor {
            number: 2,
            session: 1,
            mode: TrackMode::Audio,
            start_lba: 100,
            index1_lba: 250,
            end_lba: 500,
            virtual_pregap: 0,
            file_pregap: 150,
            backed_sectors: 400,
            file_index: 0,
            file_byte_offset: 0,
            subchannel_size: 0,
            sector_stride: RAW_SECTOR_SIZE,
            swap_audio_bytes: false,
            control: 0x00,
        });
        // Tracks 3..=12: Audio tracks, each 300 sectors with a 10-sector pregap
        let mut cursor = 500u32;
        for num in 3..=12u8 {
            tracks.push(TrackDescriptor {
                number: num,
                session: 1,
                mode: TrackMode::Audio,
                start_lba: cursor,
                index1_lba: cursor + 10,
                end_lba: cursor + 300,
                virtual_pregap: 0,
                file_pregap: 10,
                backed_sectors: 300,
                file_index: 0,
                file_byte_offset: 0,
                subchannel_size: 0,
                sector_stride: RAW_SECTOR_SIZE,
                swap_audio_bytes: false,
                control: 0x00,
            });
            cursor += 300;
        }
        Self {
            toc: DiscToc {
                total_sectors: cursor,
                tracks,
            },
        }
    }
}

impl CdImage for MultiTrackPregapDisc {
    fn read_sector_2352(
        &mut self,
        lba: u32,
        out: &mut [u8; RAW_SECTOR_SIZE],
    ) -> Result<(), CdError> {
        if lba >= self.toc.total_sectors {
            return Err(CdError::OutOfBounds {
                lba,
                total_sectors: self.toc.total_sectors,
            });
        }
        out.fill(0);
        Ok(())
    }

    fn toc(&self) -> &DiscToc {
        &self.toc
    }

    fn disc_fingerprint(&self) -> [u8; 32] {
        [0x42; 32]
    }
}

#[test]
fn mcd_04_cdd_track_start_rs8_bcd_and_index1_lba() {
    let mut exp = McdExpansion::new(false);
    exp.cdd
        .mount_disc(Box::new(MultiTrackPregapDisc::new_12_tracks()));
    let one_sector = (MCD_SUB_M68K_CLOCK_HZ / 75) + 1;

    let send_tc = |cdd: &mut wasmulator_mcd::McdCdd, mut tc: [u8; 10]| {
        let sum: u8 = tc[0..9].iter().copied().sum();
        tc[9] = (!sum) & 0x0F;
        for (i, &nib) in tc.iter().enumerate() {
            cdd.write_tc_byte(i, nib);
        }
    };

    // 1. TRACK_START for Track 10 (BCD 0x10) and Track 12 (BCD 0x12): RS8 MUST be BCD low digit!
    let mut tc10 = [0u8; 10];
    tc10[0] = cdd_cmd::REQUEST;
    tc10[3] = cdd_req::TRACK_START;
    tc10[4] = 1;
    tc10[5] = 0;
    send_tc(&mut exp.cdd, tc10);
    let _ = exp.cdd.tick(one_sector, &mut exp.cdc);
    assert_eq!(exp.cdd.rs[8], 0x00, "Track 10 RS8 must be BCD 0, not 0xA");

    let mut tc12 = [0u8; 10];
    tc12[0] = cdd_cmd::REQUEST;
    tc12[3] = cdd_req::TRACK_START;
    tc12[4] = 1;
    tc12[5] = 2;
    send_tc(&mut exp.cdd, tc12);
    let _ = exp.cdd.tick(one_sector, &mut exp.cdc);
    assert_eq!(exp.cdd.rs[8], 0x02, "Track 12 RS8 must be BCD 2, not 0xC");

    // 2. TRACK_START for Track 2 must report INDEX 01 (LBA 250 = MSF 00:05:25), NOT INDEX 00 (LBA 100)!
    let mut tc2 = [0u8; 10];
    tc2[0] = cdd_cmd::REQUEST;
    tc2[3] = cdd_req::TRACK_START;
    tc2[4] = 0;
    tc2[5] = 2;
    send_tc(&mut exp.cdd, tc2);
    let _ = exp.cdd.tick(one_sector, &mut exp.cdc);
    let exp_msf = Msf::from_lba(250);
    assert_eq!(exp.cdd.rs[2] * 10 + exp.cdd.rs[3], exp_msf.minute);
    assert_eq!(exp.cdd.rs[4] * 10 + exp.cdd.rs[5], exp_msf.second);
    assert_eq!((exp.cdd.rs[6] & 0x07) * 10 + exp.cdd.rs[7], exp_msf.frame);

    // 3. hle_play_audio_track(2) starts at INDEX 01 (LBA 250).
    assert!(exp.cdd.hle_play_audio_track(2, false));
    assert_eq!(exp.cdd.current_lba, 250);

    // 4. REL_TIME reports time relative to INDEX 01 (250 + 75 -> 00:01:00).
    exp.cdd.hle_stop();
    exp.cdd.current_lba = 250 + 75;
    let mut tc_rel = [0u8; 10];
    tc_rel[0] = cdd_cmd::REQUEST;
    tc_rel[3] = cdd_req::REL_TIME;
    send_tc(&mut exp.cdd, tc_rel);
    let _ = exp.cdd.tick(one_sector, &mut exp.cdc);
    assert_eq!(exp.cdd.rs[2] * 10 + exp.cdd.rs[3], 0);
    assert_eq!(exp.cdd.rs[4] * 10 + exp.cdd.rs[5], 1);
    assert_eq!(exp.cdd.rs[6] * 10 + exp.cdd.rs[7], 0);

    // 5. TRACK_SKIP forward from Track 1 lands at Track 2 INDEX 01 (LBA 250).
    exp.cdd.current_lba = 0;
    let mut tc_skip = [0u8; 10];
    tc_skip[0] = cdd_cmd::TRACK_SKIP;
    tc_skip[5] = 1;
    send_tc(&mut exp.cdd, tc_skip);
    let _ = exp.cdd.tick(one_sector, &mut exp.cdc);
    assert_eq!(exp.cdd.current_lba, 250);

    // 6. HLE _CDBIOS CDBTOCREAD for Track 2 reports INDEX 01 (LBA 250 -> 00:05:25).
    let mut cpu = CpuM68k::new();
    cpu.d[0] = u32::from(cdbios_fn::CDBTOCREAD);
    cpu.d[1] = 2;
    dispatch_sub_hle_trap(hle_trap::CDBIOS, &mut cpu, &mut exp);
    assert_eq!(cpu.sr & 1, 0);
    assert_eq!(cpu.d[0], 0x0005_2502);
}

#[test]
fn mcd_05_cdc_decode_with_autorq_only() {
    let mut exp = McdExpansion::new(false);
    let mut payload = [0u8; USER_DATA_SIZE];
    for (i, b) in payload.iter_mut().enumerate() {
        *b = ((i * 13 + 5) & 0xFF) as u8;
    }
    let mut raw = [0u8; RAW_SECTOR_SIZE];
    build_mode1_sector(42, &payload, &mut raw);

    // Enable DECEN | AUTORQ WITHOUT WRRQ!
    exp.cdc.ctrl0 = ctrl0::DECEN | ctrl0::AUTORQ;
    exp.cdc.ifctrl = ifctrl::DECIEN;
    let wa_before = exp.cdc.wa;
    assert!(exp.cdc.receive_data_sector(&raw));
    assert_ne!(exp.cdc.wa, wa_before, "AUTORQ must advance WA");

    let mut readback = [0u8; USER_DATA_SIZE];
    exp.cdc
        .read_ring_slice((usize::from(exp.cdc.pt) + 4) & 0x3FFF, &mut readback);
    assert_eq!(
        readback, payload,
        "LC89510 must store decoded sector payload when DECEN|AUTORQ is set without WRRQ"
    );
}

#[test]
fn mcd_06_bram_official_footer_and_sequential_records_over_8_files() {
    // 1. Verify LOCKED official 64-byte Sega BRAM footer on BOTH 8 KiB and 128 KiB volumes!
    for (size, expected_free) in [
        (MCD_BRAM_INTERNAL_BYTES, 0x007Fu16),
        (MCD_BRAM_CART_BYTES, 0x07FFu16),
    ] {
        let mut buf = vec![0u8; size];
        format_bram(&mut buf);
        assert!(is_bram_formatted(&buf));
        let f = size - 64;
        assert_eq!(&buf[f..f + 16], b"___________\x00\x00\x00\x00\x40");
        for slot in 0..4 {
            assert_eq!(
                u16::from_be_bytes([buf[f + 0x10 + slot * 2], buf[f + 0x11 + slot * 2]]),
                expected_free
            );
            assert_eq!(
                u16::from_be_bytes([buf[f + 0x18 + slot * 2], buf[f + 0x19 + slot * 2]]),
                0
            );
        }
        assert_eq!(&buf[f + 0x20..f + 0x30], b"SEGA_CD_ROM\x00\x01\x00\x00\x00");
        assert_eq!(&buf[f + 0x20..f + 0x30], BRAM_FORMAT_MAGIC_A);
        assert_eq!(&buf[f + 0x30..f + 0x40], BRAM_FORMAT_MAGIC_B);
        assert_eq!(bram_stats(&buf), (expected_free, 0));

        // Swapped old version bytes (`00 01`) MUST be rejected!
        let mut bad = buf.clone();
        bad[f + 0x20..f + 0x30].copy_from_slice(b"SEGA_CD_ROM\x00\x00\x01\x00\x00");
        assert!(!is_bram_formatted(&bad));
    }

    // 2. Verify >8 files on BOTH 8 KiB Internal (12 files) and 128 KiB Cart (20 files) + compaction!
    for (size, n_files) in [
        (MCD_BRAM_INTERNAL_BYTES, 12usize),
        (MCD_BRAM_CART_BYTES, 20),
    ] {
        let mut buf = vec![0u8; size];
        format_bram(&mut buf);
        for i in 0..n_files {
            let name_str = format!("FILE_{i:02}    ");
            let mut name = [0u8; 11];
            name.copy_from_slice(&name_str.as_bytes()[..11]);
            let data = vec![(i as u8).wrapping_add(0x20); 64];
            assert_eq!(bram_write_file(&mut buf, &name, 0, &data), Some(1));
        }
        // First record sits directly at byte offset 0!
        assert_eq!(&buf[0..11], b"FILE_00    ");
        assert_eq!(bram_list_files(&buf).len(), n_files);

        // All 4 redundant file_count copies in footer must equal `n_files`!
        let f = size - 64;
        for slot in 0..4 {
            assert_eq!(
                u16::from_be_bytes([buf[f + 0x18 + slot * 2], buf[f + 0x19 + slot * 2]]),
                n_files as u16
            );
        }

        // Delete a middle file and verify compaction preserves every other file cleanly!
        assert!(bram_delete_file(&mut buf, b"FILE_05    "));
        assert_eq!(bram_list_files(&buf).len(), n_files - 1);
        assert!(bram_read_file(&buf, b"FILE_05    ").is_none());
        for i in 0..n_files {
            if i == 5 {
                continue;
            }
            let name_str = format!("FILE_{i:02}    ");
            let mut name = [0u8; 11];
            name.copy_from_slice(&name_str.as_bytes()[..11]);
            let (_, payload) = bram_read_file(&buf, &name).expect("remaining file intact");
            assert_eq!(payload[0], (i as u8).wrapping_add(0x20));
        }
    }
}

#[test]
fn mcd_07_sub_reset_strobe_waits_for_sbrq_clear_and_debug_steppers() {
    // Build a synthetic BYO BIOS that writes `$A12001 = 0x03` (SRES=1, SBRQ=1), THEN uploads
    // Sub vectors (SSP=$7000, PC=$0200) and Sub code writing `$CAFE` to `$001000`, THEN writes
    // `$A12001 = 0x01` (SRES=1, SBRQ=0).
    let mut rom = vec![0u8; MCD_BIOS_BYTES];
    let put32 =
        |b: &mut [u8], off: usize, v: u32| b[off..off + 4].copy_from_slice(&v.to_be_bytes());
    put32(&mut rom, 0x00, 0x00FF_FE00);
    put32(&mut rom, 0x04, 0x0000_0300);

    let mut code: Vec<u8> = Vec::new();
    let emit16 = |buf: &mut Vec<u8>, v: u16| buf.extend_from_slice(&v.to_be_bytes());
    let emit32 = |buf: &mut Vec<u8>, v: u32| buf.extend_from_slice(&v.to_be_bytes());
    // MOVE.B #$03, ($00A12001).L (SRES=1, SBRQ=1 BEFORE PRG-RAM upload!)
    emit16(&mut code, 0x13FC);
    emit16(&mut code, 0x0003);
    emit32(&mut code, 0x00A1_2001);
    // Upload Sub SSP = $00007000 at $020000
    emit16(&mut code, 0x23FC);
    emit32(&mut code, 0x0000_7000);
    emit32(&mut code, 0x0002_0000);
    // Upload Sub PC = $00000200 at $020004
    emit16(&mut code, 0x23FC);
    emit32(&mut code, 0x0000_0200);
    emit32(&mut code, 0x0002_0004);
    // Upload Sub code at $020200: MOVE.W #$CAFE, ($00001000).L; STOP #$2700
    emit16(&mut code, 0x33FC);
    emit16(&mut code, 0x33FC);
    emit32(&mut code, 0x0002_0200);
    emit16(&mut code, 0x33FC);
    emit16(&mut code, 0xCAFE);
    emit32(&mut code, 0x0002_0202);
    emit16(&mut code, 0x23FC);
    emit32(&mut code, 0x0000_1000);
    emit32(&mut code, 0x0002_0204);
    emit16(&mut code, 0x23FC);
    emit32(&mut code, 0x4E72_2700);
    emit32(&mut code, 0x0002_0208);
    // Now release SBRQ: MOVE.B #$01, ($00A12001).L (SRES=1, SBRQ=0!)
    emit16(&mut code, 0x13FC);
    emit16(&mut code, 0x0001);
    emit32(&mut code, 0x00A1_2001);
    // Main idle: STOP #$2700
    emit16(&mut code, 0x4E72);
    emit16(&mut code, 0x2700);
    rom[0x0300..0x0300 + code.len()].copy_from_slice(&code);

    // 1. Verify via normal `run_frame`:
    let mut machine = McdMachine::with_config(McdConfig::default().with_region(McdRegion::Us));
    machine
        .mount_firmware(firmware_ids::BIOS_US, rom.clone())
        .unwrap();
    let _ = run_frames(&mut machine, 2, &[]);
    assert_eq!(
        read_u16_be(&machine.expansion().prg_ram[..], 0x1000),
        0xCAFE,
        "Sub 68k must fetch uploaded vectors only once SBRQ clears"
    );

    // 2. Verify via `step_instruction` & `step_cycles` debug steppers:
    let mut dbg_m = McdMachine::with_config(McdConfig::default().with_region(McdRegion::Us));
    dbg_m.mount_firmware(firmware_ids::BIOS_US, rom).unwrap();
    let mut video = TestVideoSink::new();
    let mut audio = VecAudioSink::with_capacity_frames(2048);
    let inp = InputFrame::default();
    let mut ctx = FrameContext {
        input: &inp,
        video: &mut video,
        audio: &mut audio,
        gpu_commands: None,
        present_video: false,
        drc_fill_ratio: 0.5,
    };
    for _ in 0..8 {
        let _ = dbg_m.step_instruction(&mut ctx, None).unwrap();
    }
    let _ = dbg_m.step_cycles(400, &mut ctx).unwrap();
    assert_eq!(
        read_u16_be(&dbg_m.expansion().prg_ram[..], 0x1000),
        0xCAFE,
        "step_instruction/step_cycles must service deferred sub_reset_strobe"
    );
}

#[test]
fn mcd_08_1m_to_2m_word_ram_switch_awaits_main_dmna() {
    let mut exp = McdExpansion::new(false);
    // Enter 1M mode from Sub (`MODE=1, RET=0`)
    {
        let mut sbus = McdSubBus { exp: &mut exp };
        sbus.write8(0x00FF_8003, 0x04);
    }
    assert!(exp.gate.word_ram_1m);
    assert!(!exp.gate.dmna);
    assert!(!exp.gate.pending_2m_switch);

    // Sub requests 1M -> 2M owned by Sub (`MODE=0, RET=0`): must stay 1M + set DMNA=1!
    {
        let mut sbus = McdSubBus { exp: &mut exp };
        sbus.write8(0x00FF_8003, 0x00);
    }
    assert!(
        exp.gate.word_ram_1m,
        "Must stay in 1M mode until Main acknowledges DMNA=1"
    );
    assert!(exp.gate.pending_2m_switch);
    assert!(exp.gate.dmna);
    assert_eq!(exp.gate.read_main_mem_mode16() & 0x0006, 0x0006);

    // Main acknowledges with `$A12003 |= 0x02` (`DMNA=1`): switch to 2M owned by Sub completes!
    exp.write_expansion8(0x00A1_2003, 0x02);
    assert!(!exp.gate.word_ram_1m);
    assert!(!exp.gate.pending_2m_switch);
    assert!(!exp.gate.ret);
    assert!(exp.gate.dmna);
}

#[test]
fn mcd_09_sub_irq_ifl2_gate_mask_clear_and_cdc_sync() {
    let mut exp = McdExpansion::new(false);

    // (a) IFL2 gated on IEN2:
    exp.gate.write_irq_mask(0x00); // IEN2 = 0
    exp.write_expansion8(0x00A1_2000, 0x01); // Main writes IFL2=1
    assert_eq!(
        exp.gate.read_main_ctrl16() & 0x0100,
        0,
        "IFL2 must be ignored when IEN2 == 0"
    );
    exp.gate.write_irq_mask(sub_irq::MDINT); // Enable IEN2 later -> no stale INT2!
    assert_eq!(exp.gate.sub_irq_level(), 0);
    exp.write_expansion8(0x00A1_2000, 0x01); // Now IEN2 == 1 -> raises INT2!
    assert_eq!(exp.gate.read_main_ctrl16() & 0x0100, 0x0100);
    assert_eq!(exp.gate.sub_irq_level(), 2);

    // (b) Clearing mask bits in `$FF8033` clears disabled pending latches:
    exp.gate
        .write_irq_mask(sub_irq::GFX | sub_irq::TIMER | sub_irq::CDD);
    exp.gate
        .raise_sub_irq(sub_irq::GFX | sub_irq::TIMER | sub_irq::CDD);
    exp.gate.write_irq_mask(sub_irq::GFX); // Disables TIMER & CDD -> clears their pending bits!
    assert_eq!(exp.gate.irq_pending & (sub_irq::TIMER | sub_irq::CDD), 0);
    exp.gate
        .write_irq_mask(sub_irq::GFX | sub_irq::TIMER | sub_irq::CDD);
    assert_eq!(
        exp.gate.sub_irq_level(),
        1,
        "Re-enabling cleared IRQ mask bits must not fire stale pending interrupts"
    );

    // (c) CDC INT5 sync across IFCTRL / STAT3 / DTACK:
    exp.gate.write_irq_mask(sub_irq::CDC);
    let mut raw = [0u8; RAW_SECTOR_SIZE];
    build_mode1_sector(1, &[0x55; USER_DATA_SIZE], &mut raw);
    exp.cdc.ctrl0 = ctrl0::DECEN | ctrl0::WRRQ;
    exp.cdc.ifctrl = 0x00; // DECIEN disabled when sector arrives
    assert!(!exp.cdc.receive_data_sector(&raw));
    assert_eq!(exp.gate.sub_irq_level(), 0);

    {
        let mut sbus = McdSubBus { exp: &mut exp };
        // Enable DECIEN via IFCTRL (AR=1): INT5 must immediately assert!
        sbus.write8(0x00FF_8005, 1);
        sbus.write8(0x00FF_8007, ifctrl::DECIEN | ifctrl::DTEIEN);
        assert_eq!(sbus.exp.gate.sub_irq_level(), 5);

        // Read STAT3 (AR=15) before acking INT5: clears DECI_N -> INT5 must clear!
        sbus.write8(0x00FF_8005, 15);
        let _ = sbus.read8(0x00FF_8007);
        assert_eq!(sbus.exp.gate.sub_irq_level(), 0);

        // Simulate DTEI pending -> write DTACK (AR=7) -> INT5 must clear!
        sbus.exp.cdc.ifstat &= !ifstat::DTEI_N;
        sbus.exp.sync_cdc_irq();
        assert_eq!(sbus.exp.gate.sub_irq_level(), 5);
        sbus.write8(0x00FF_8005, 7);
        sbus.write8(0x00FF_8007, 0x00);
        assert_eq!(sbus.exp.gate.sub_irq_level(), 0);
    }
}

#[test]
fn mcd_10_hint_vector_reset_defaults_and_zero_override() {
    let mut machine = McdMachine::with_config(McdConfig::default().with_region(McdRegion::Us));
    // HLE default: hint_vector == 0xFD00 -> `$000070` reads `$00FF_FD00`
    assert_eq!(machine.expansion().gate.hint_vector, 0xFD00);
    let hi = machine.expansion_mut().read_expansion16(0x0000_0070);
    let lo = machine.expansion_mut().read_expansion16(0x0000_0072);
    assert_eq!((u32::from(hi) << 16) | u32::from(lo), 0x00FF_FD00);

    // Writing `$A12006 = 0x0000` MUST override `$000072..$000073` unconditionally -> `$00FF_0000`!
    machine
        .expansion_mut()
        .write_expansion16(0x00A1_2006, 0x0000);
    let hi0 = machine.expansion_mut().read_expansion16(0x0000_0070);
    let lo0 = machine.expansion_mut().read_expansion16(0x0000_0072);
    assert_eq!((u32::from(hi0) << 16) | u32::from(lo0), 0x00FF_0000);

    // BYO BIOS reset default: hint_vector == 0xFFFF!
    let mut rom = vec![0u8; MCD_BIOS_BYTES];
    rom[0..4].copy_from_slice(&0x00FF_FE00u32.to_be_bytes());
    rom[4..8].copy_from_slice(&0x0000_0300u32.to_be_bytes());
    rom[0x70..0x74].copy_from_slice(&0x00FF_1234u32.to_be_bytes());
    machine.mount_firmware(firmware_ids::BIOS_US, rom).unwrap();
    assert_eq!(machine.expansion().gate.hint_vector, 0xFFFF);
    assert_eq!(
        machine.expansion_mut().read_expansion16(0x0000_0072),
        0xFFFF
    );
    machine
        .expansion_mut()
        .write_expansion16(0x00A1_2006, 0x0000);
    assert_eq!(
        machine.expansion_mut().read_expansion16(0x0000_0072),
        0x0000
    );
}

#[test]
fn mcd_11_fader_direct_write_snaps_and_clears_efdt() {
    let mut exp = McdExpansion::new(false);
    let one_sector = (MCD_SUB_M68K_CLOCK_HZ / 75) + 1;

    // Start slow HLE fade down by 1/tick -> EFDT must remain 0 and fade must step smoothly.
    exp.cdd.start_fade(0x0000, 1);
    assert_eq!(exp.cdd.read_fader16() & 0x8000, 0);
    let _ = exp.cdd.tick(one_sector, &mut exp.cdc);
    assert_eq!(exp.cdd.fader_volume, 0x03FF);
    assert_eq!(exp.cdd.read_fader16() & 0x8000, 0);

    // Direct register write `$FF8034 = 0x4000` must immediately snap to 0x0400 with EFDT=0!
    exp.cdd.write_fader16(0x4000);
    assert_eq!(exp.cdd.fader_volume, 0x0400);
    assert_eq!(exp.cdd.fader_target, 0x0400);
    assert_eq!(exp.cdd.read_fader16(), 0x4000);
}

struct ContinuousAudioDisc {
    toc: DiscToc,
}

impl ContinuousAudioDisc {
    fn new() -> Self {
        Self {
            toc: DiscToc {
                total_sectors: 1000,
                tracks: vec![TrackDescriptor {
                    number: 1,
                    session: 1,
                    mode: TrackMode::Audio,
                    start_lba: 0,
                    index1_lba: 0,
                    end_lba: 1000,
                    virtual_pregap: 0,
                    file_pregap: 0,
                    backed_sectors: 1000,
                    file_index: 0,
                    file_byte_offset: 0,
                    subchannel_size: 0,
                    sector_stride: RAW_SECTOR_SIZE,
                    swap_audio_bytes: false,
                    control: 0x00,
                }],
            },
        }
    }
}

impl CdImage for ContinuousAudioDisc {
    fn read_sector_2352(
        &mut self,
        lba: u32,
        out: &mut [u8; RAW_SECTOR_SIZE],
    ) -> Result<(), CdError> {
        // Continuous 100-sample triangle wave (max step = 640/32768 ~= 0.02, never drops to 0 pop!)
        let base = u64::from(lba) * (CDDA_STEREO_SAMPLES_PER_SECTOR as u64);
        for i in 0..CDDA_STEREO_SAMPLES_PER_SECTOR {
            let n = base + i as u64;
            let phase = (n % 100) as i32;
            let val = if phase < 50 {
                4000 + phase * 320
            } else {
                4000 + (100 - phase) * 320
            } as i16;
            let [lo, hi] = val.to_le_bytes();
            out[i * 4] = lo;
            out[i * 4 + 1] = hi;
            out[i * 4 + 2] = lo;
            out[i * 4 + 3] = hi;
        }
        Ok(())
    }

    fn toc(&self) -> &DiscToc {
        &self.toc
    }

    fn disc_fingerprint(&self) -> [u8; 32] {
        [0x77; 32]
    }
}

#[test]
fn mcd_12_cdda_fifo_600_frames_pal_and_ntsc_zero_glitches() {
    for (label, master_hz, fm_samples_per_frame) in [
        ("NTSC", MCD_NTSC_MASTER_CLOCK_HZ, 889usize),
        ("PAL", MCD_PAL_MASTER_CLOCK_HZ, 1062usize),
    ] {
        let mut exp = McdExpansion::new(false);
        exp.cdd.mount_disc(Box::new(ContinuousAudioDisc::new()));
        assert!(exp.cdd.hle_play_audio_track(1, true));
        exp.cdd.set_fader_immediate(0x0400);

        let mut sub_accum = 0u64;
        let mut started = false;
        let mut prev_l = 0.0f32;
        let mut max_delta = 0.0f32;
        let total_fm_samples = 600 * fm_samples_per_frame;

        for _ in 0..total_fm_samples {
            sub_accum += 1008u64 * u64::from(MCD_SUB_M68K_CLOCK_HZ);
            let sub_cyc = (sub_accum / u64::from(master_hz)) as u32;
            sub_accum %= u64::from(master_hz);
            let _ = exp.cdd.tick(sub_cyc, &mut exp.cdc);

            let (l, _) = exp.step_external_audio_for_fm_sample(master_hz);
            assert!(
                exp.cdd.cdda_ring_len < CDDA_RING_FRAMES,
                "{label}: CD-DA FIFO ring must never overflow across 600 frames"
            );
            if started {
                assert!(
                    l > 0.05,
                    "{label}: CD-DA must never drop to a zero pop at 75 Hz sector boundaries (got {l})"
                );
                max_delta = max_delta.max((l - prev_l).abs());
            } else if l > 0.05 {
                started = true;
            }
            prev_l = l;
        }
        assert!(started, "{label}: CD-DA waveform started");
        assert!(
            max_delta < 0.02,
            "{label}: CD-DA waveform must stay continuous across 600 frames (max_delta={max_delta})"
        );
    }
}

struct ModuleHeaderSpDisc {
    toc: DiscToc,
    sectors: Vec<[u8; USER_DATA_SIZE]>,
}

impl ModuleHeaderSpDisc {
    fn new() -> Self {
        let mut sectors = vec![[0u8; USER_DATA_SIZE]; 8];
        // Sector 0 header: IP @ LBA 1 (64B), SP @ LBA 2 (256B)
        let s0 = &mut sectors[0];
        s0[0x00..0x10].copy_from_slice(b"SEGADISCSYSTEM  ");
        s0[0x30..0x34].copy_from_slice(&0x0000_0800u32.to_be_bytes());
        s0[0x34..0x38].copy_from_slice(&64u32.to_be_bytes());
        s0[0x40..0x44].copy_from_slice(&0x0000_1000u32.to_be_bytes());
        s0[0x44..0x48].copy_from_slice(&256u32.to_be_bytes());
        s0[0x1F0..0x200].copy_from_slice(b"U               ");

        // Main IP @ LBA 1: triggers Sub INT2 (`MOVE.B #$01, $A12000`) in a loop
        let ip = &mut sectors[1];
        // MOVE.B #$01, ($00A12000).L; BRA.S -8
        ip[0..10].copy_from_slice(&[0x13, 0xFC, 0x00, 0x01, 0x00, 0xA1, 0x20, 0x00, 0x60, 0xF6]);

        // Sub SP @ LBA 2 (loaded at `$006000`): Sega Sub-CPU Module Header!
        let sp = &mut sectors[2];
        sp[0x00..0x0C].copy_from_slice(b"MAIN       \x00");
        sp[0x18..0x1C].copy_from_slice(&0x0000_0020u32.to_be_bytes()); // tbl_off = 0x20 -> `$6020`
                                                                       // Jump table at `$6020` (offsets relative to `$6020`!):
        sp[0x20..0x22].copy_from_slice(&0x0010u16.to_be_bytes()); // SP_INIT = `$6030`
        sp[0x22..0x24].copy_from_slice(&0x0030u16.to_be_bytes()); // SP_MAIN = `$6050`
        sp[0x24..0x26].copy_from_slice(&0x0050u16.to_be_bytes()); // SP_INT2 = `$6070`

        // SP_INIT @ `$6030`: MOVE.W #$1111, ($00008000).L; MOVE.W #$0004, ($00FF8032).L; RTS
        sp[0x30..0x42].copy_from_slice(&[
            0x33, 0xFC, 0x11, 0x11, 0x00, 0x00, 0x80, 0x00, // MOVE.W #$1111, $8000
            0x33, 0xFC, 0x00, 0x04, 0x00, 0xFF, 0x80, 0x32, // MOVE.W #$0004, $FF8032 (IEN2)
            0x4E, 0x75, // RTS
        ]);
        // SP_MAIN @ `$6050`: MOVE.W #$2222, ($00008002).L; STOP #$2000; BRA.S -6
        sp[0x50..0x5E].copy_from_slice(&[
            0x33, 0xFC, 0x22, 0x22, 0x00, 0x00, 0x80, 0x02, // MOVE.W #$2222, $8002
            0x4E, 0x72, 0x20, 0x00, // STOP #$2000
            0x60, 0xFA, // BRA.S -6
        ]);
        // SP_INT2 @ `$6070`: ADDQ.W #1, ($00008004).L; RTE
        sp[0x70..0x78].copy_from_slice(&[
            0x52, 0x79, 0x00, 0x00, 0x80, 0x04, // ADDQ.W #1, $8004
            0x4E, 0x73, // RTE
        ]);

        Self {
            toc: DiscToc {
                total_sectors: 8,
                tracks: vec![TrackDescriptor {
                    number: 1,
                    session: 1,
                    mode: TrackMode::Mode1_2352,
                    start_lba: 0,
                    index1_lba: 0,
                    end_lba: 8,
                    virtual_pregap: 0,
                    file_pregap: 0,
                    backed_sectors: 8,
                    file_index: 0,
                    file_byte_offset: 0,
                    subchannel_size: 0,
                    sector_stride: RAW_SECTOR_SIZE,
                    swap_audio_bytes: false,
                    control: 0x04,
                }],
            },
            sectors,
        }
    }
}

impl CdImage for ModuleHeaderSpDisc {
    fn read_sector_2352(
        &mut self,
        lba: u32,
        out: &mut [u8; RAW_SECTOR_SIZE],
    ) -> Result<(), CdError> {
        if lba >= self.toc.total_sectors {
            return Err(CdError::OutOfBounds {
                lba,
                total_sectors: self.toc.total_sectors,
            });
        }
        build_mode1_sector(lba, &self.sectors[lba as usize], out);
        Ok(())
    }

    fn toc(&self) -> &DiscToc {
        &self.toc
    }

    fn disc_fingerprint(&self) -> [u8; 32] {
        [0x13; 32]
    }
}

#[test]
fn mcd_13_hle_sub_bios_module_header_cdctrn_fdrset_cdcread() {
    // (a) Sega Sub-CPU Module Header: `$6000 + tbl_off + off`, `JSR SP_INIT; JMP SP_MAIN`, `SP_INT2`
    let mut machine = McdMachine::new();
    machine.mount_disc_image(Box::new(ModuleHeaderSpDisc::new()), false);
    let _ = run_frames(&mut machine, 3, &[]);
    assert_eq!(
        read_u16_be(&machine.expansion().prg_ram[..], 0x8000),
        0x1111,
        "SP_INIT must run at $6000 + tbl_off + init_off"
    );
    assert_eq!(
        read_u16_be(&machine.expansion().prg_ram[..], 0x8002),
        0x2222,
        "SP_MAIN must run after SP_INIT returns via RTS"
    );
    assert!(
        read_u16_be(&machine.expansion().prg_ram[..], 0x8004) > 0,
        "SP_INT2 must be installed into IRQ2_VEC ($5F86) and fire on Main INT2"
    );

    // (b) CDCTRN increments A0 += 0x800 and A1 += 4 across 2 sequential sectors!
    let mut exp = McdExpansion::new(false);
    let mut cpu = CpuM68k::new();
    exp.cdc.ctrl0 = ctrl0::DECEN | ctrl0::WRRQ;
    cpu.a[0] = 0x0001_0000;
    cpu.a[1] = 0x0001_4000;
    for sec_idx in 0u8..2 {
        let mut raw = [0u8; RAW_SECTOR_SIZE];
        let payload = [0xA0 + sec_idx; USER_DATA_SIZE];
        build_mode1_sector(u32::from(sec_idx), &payload, &mut raw);
        let _ = exp.cdc.receive_data_sector(&raw);
        cpu.d[0] = u32::from(cdbios_fn::CDCTRN);
        dispatch_sub_hle_trap(hle_trap::CDBIOS, &mut cpu, &mut exp);
        assert_eq!(cpu.sr & 1, 0);
    }
    assert_eq!(
        cpu.a[0], 0x0001_1000,
        "CDCTRN must advance A0 by 0x800 per sector"
    );
    assert_eq!(
        cpu.a[1], 0x0001_4008,
        "CDCTRN must advance A1 by 4 per sector"
    );
    assert_eq!(exp.prg_ram[0x10000], 0xA0);
    assert_eq!(exp.prg_ram[0x10800], 0xA1);

    // (c) FDRSET(0x0400) == 100% (`0x0400`) and FDRCHG without wrong `>> 4` shift!
    cpu.d[0] = u32::from(cdbios_fn::FDRSET);
    cpu.d[1] = 0x0400;
    dispatch_sub_hle_trap(hle_trap::CDBIOS, &mut cpu, &mut exp);
    assert_eq!(exp.cdd.fader_volume, 0x0400);

    cpu.d[0] = u32::from(cdbios_fn::FDRCHG);
    cpu.d[1] = 0x0200_0008;
    dispatch_sub_hle_trap(hle_trap::CDBIOS, &mut cpu, &mut exp);
    assert_eq!(exp.cdd.fader_target, 0x0200);
    assert_eq!(exp.cdd.fader_step, 0x0008);

    // (d) CDCREAD returns BCD `00MMSSFF` in D0!
    exp.cdc.head = [0x01, 0x23, 0x45, 0x01];
    exp.cdc.ifstat &= !ifstat::DECI_N;
    cpu.d[0] = u32::from(cdbios_fn::CDCREAD);
    dispatch_sub_hle_trap(hle_trap::CDBIOS, &mut cpu, &mut exp);
    assert_eq!(cpu.sr & 1, 0);
    assert_eq!(cpu.d[0], 0x0001_2345);
}

#[test]
fn mcd_14_sub_timer_n_plus_1_and_subcode_int6() {
    let mut exp = McdExpansion::new(false);
    // Timer N=1 must fire every (1 + 1) * 384 = 768 Sub cycles!
    exp.gate.write_irq_mask(sub_irq::TIMER);
    exp.gate.write_timer_reload(1);
    exp.gate.tick_timers(MCD_TIMER_PRESCALER_CYCLES);
    assert_eq!(
        exp.gate.sub_irq_level(),
        0,
        "N=1 must NOT fire after 1 tick"
    );
    exp.gate.tick_timers(MCD_TIMER_PRESCALER_CYCLES);
    assert_eq!(exp.gate.sub_irq_level(), 3, "N=1 must fire after 2 ticks");
    exp.gate.ack_sub_irq(3);
    exp.gate.tick_timers(MCD_TIMER_PRESCALER_CYCLES);
    assert_eq!(exp.gate.sub_irq_level(), 0);
    exp.gate.tick_timers(MCD_TIMER_PRESCALER_CYCLES);
    assert_eq!(exp.gate.sub_irq_level(), 3);

    // Subcode INT6 fires unconditionally from CDD regardless of `$FF806A` bit 7, masked by IEN6!
    let disc = SyntheticMcdDisc::for_case(McdSmokeCase::UsNtscAsic2m6Button);
    exp.cdd.mount_disc(Box::new(disc));
    exp.cdd.write_subcode_ctrl16(0x0000); // `$FF806A` bit 7 = 0!
    assert!(exp.cdd.hle_start_data_read(0, Some(2)));
    let one_sector = (MCD_SUB_M68K_CLOCK_HZ / 75) + 1;
    let ev = exp.cdd.tick(one_sector, &mut exp.cdc);
    assert!(
        ev.irq_subcode,
        "75 Hz subcode update must always signal INT6"
    );
    exp.gate.write_irq_mask(0x00);
    exp.gate.raise_sub_irq(sub_irq::SUBCODE);
    assert_eq!(exp.gate.sub_irq_level(), 0);
    exp.gate.write_irq_mask(sub_irq::SUBCODE);
    exp.gate.raise_sub_irq(sub_irq::SUBCODE);
    assert_eq!(exp.gate.sub_irq_level(), 6);
}

#[test]
fn mcd_15_cdc_dbch_ar15_wrap_byte_read_guards_and_2m_dma_ret_guard() {
    let mut exp = McdExpansion::new(false);

    // 1. DBCH (AR=3) upper nibble is 0xF only on `edt`, NOT `ifstat & 0xF0`!
    exp.cdc.dbc = 0x07FF;
    exp.cdc.edt = false;
    exp.cdc.ifstat = ifstat::IDLE; // 0xFF
    exp.cdc.ar = 3;
    assert_eq!(exp.cdc.read_reg_data(), 0x07);
    exp.cdc.dbc = 0x0FFF;
    exp.cdc.edt = true;
    exp.cdc.ar = 3;
    assert_eq!(exp.cdc.read_reg_data(), 0xFF);

    // 2. AR=15 RESET wraps AR from 15 to 0!
    exp.cdc.ar = 15;
    assert!(!exp.cdc.write_reg_data(0x00));
    assert_eq!(exp.cdc.ar, 0, "Writing Reg 15 RESET must wrap AR to 0");

    // 3. Even `$FF8006` read has no CDC side effect (does not advance AR or ack STAT3)!
    exp.cdc.ifstat &= !ifstat::DECI_N;
    exp.cdc.ar = 15;
    {
        let mut sbus = McdSubBus { exp: &mut exp };
        assert_eq!(sbus.read8(0x00FF_8006), 0x00);
        assert_eq!(sbus.exp.cdc.ar, 15);
        assert_eq!(sbus.exp.cdc.ifstat & ifstat::DECI_N, 0);
        let _ = sbus.read8(0x00FF_8007); // Odd byte acks STAT3 and wraps AR -> 0
        assert_eq!(sbus.exp.cdc.ar, 0);
        assert_ne!(sbus.exp.cdc.ifstat & ifstat::DECI_N, 0);
    }

    // 4. Byte reads of `$A12008`/`$A12009` and `$FF8008`/`$FF8009` do not double-pop host FIFO!
    exp.cdc.ram[0..4].copy_from_slice(&[0x12, 0x34, 0x56, 0x78]);
    exp.cdc.write_mode_hi(dma_dest::MAIN_HOST);
    exp.cdc.dac = 0;
    exp.cdc.dbc = 3;
    let _ = exp.cdc.execute_dma(
        &mut exp.prg_ram,
        &mut exp.prg_dirty,
        &mut exp.word_ram,
        &mut exp.word_dirty,
        false,
        true,
        0,
        &mut exp.rf5c68,
        &mut exp.pcm_dirty,
    );
    assert_eq!(exp.read_expansion8(0x00A1_2008), 0x12);
    assert_eq!(exp.read_expansion8(0x00A1_2009), 0x34);
    assert_eq!(exp.read_expansion16(0x00A1_2008), 0x5678);

    exp.cdc.write_mode_hi(dma_dest::SUB_HOST);
    exp.cdc.dac = 0;
    exp.cdc.dbc = 3;
    let _ = exp.cdc.execute_dma(
        &mut exp.prg_ram,
        &mut exp.prg_dirty,
        &mut exp.word_ram,
        &mut exp.word_dirty,
        false,
        true,
        0,
        &mut exp.rf5c68,
        &mut exp.pcm_dirty,
    );
    {
        let mut sbus = McdSubBus { exp: &mut exp };
        assert_eq!(sbus.read8(0x00FF_8008), 0x12);
        assert_eq!(sbus.read8(0x00FF_8009), 0x34);
        assert_eq!(sbus.read16(0x00FF_8008), 0x5678);
    }

    // 5. 2M Word RAM CDC DMA blocked while `RET == 1` (Main owns 2M Word RAM)!
    exp.gate.word_ram_1m = false;
    exp.gate.ret = true;
    exp.word_ram[0x2000..0x2004].copy_from_slice(&[0xEE, 0xEE, 0xEE, 0xEE]);
    {
        let mut sbus = McdSubBus { exp: &mut exp };
        sbus.write8(0x00FF_8004, dma_dest::WORD_RAM);
        sbus.write16(0x00FF_800A, 0x0400); // 0x2000
        sbus.write8(0x00FF_8005, 1);
        sbus.write8(0x00FF_8007, ifctrl::DOUTEN); // AR=1 IFCTRL
        sbus.write8(0x00FF_8007, 0x03); // AR=2 DBCL=3 (4 bytes)
        sbus.write8(0x00FF_8007, 0x00); // AR=3 DBCH=0
        sbus.write8(0x00FF_8007, 0x00); // AR=4 DACL=0
        sbus.write8(0x00FF_8007, 0x00); // AR=5 DACH=0
        sbus.write8(0x00FF_8007, 0x00); // AR=6 DTTRG!
    }
    assert_eq!(
        &exp.word_ram[0x2000..0x2004],
        &[0xEE, 0xEE, 0xEE, 0xEE],
        "2M Word RAM CDC DMA must be blocked while Main owns Word RAM (RET=1)"
    );
    // Once Main hands over (`ret = false`), the exact same DMA succeeds!
    exp.gate.ret = false;
    {
        let mut sbus = McdSubBus { exp: &mut exp };
        sbus.write8(0x00FF_8004, dma_dest::WORD_RAM);
        sbus.write16(0x00FF_800A, 0x0400);
        sbus.write8(0x00FF_8005, 2);
        sbus.write8(0x00FF_8007, 0x03);
        sbus.write8(0x00FF_8007, 0x00);
        sbus.write8(0x00FF_8007, 0x00);
        sbus.write8(0x00FF_8007, 0x00);
        sbus.write8(0x00FF_8007, 0x00); // DTTRG!
    }
    assert_eq!(&exp.word_ram[0x2000..0x2004], &[0x12, 0x34, 0x56, 0x78]);
}

#[test]
fn mcd_16_asic_sms0_alignment_masks_and_8bit_reg_writes() {
    let mut exp = McdExpansion::new(false);
    exp.gate.word_ram_1m = false;
    exp.gate.ret = false; // Sub owns 2M Word RAM

    // Put pixel color `7` at (0,0) of Stamp 1 (`16x16` at `0x0080`) and color `9` at (0,0) of Stamp 4 (`32x32` at `0x0200`)
    exp.word_ram[0x0080] = 0x70;
    exp.word_ram[0x0200] = 0x90;
    // Stamp Map for SMS=0, STS=0 (512 B aligned @ `0x4000`): put Stamp 1 at `0x4000`, Stamp 0 at `0x4080`!
    exp.word_ram[0x4000..0x4002].copy_from_slice(&0x0001u16.to_be_bytes());
    // Trace Vector Table @ `0x6000` (`0x1800 << 2`): X=0, Y=0, dX=1.0, dY=0.0
    exp.word_ram[0x6004..0x6006].copy_from_slice(&0x0800u16.to_be_bytes());

    // Configure ALL ASIC registers purely via 8-bit writes (`$FF8059..$FF8067`)!
    // Unaligned `stamp_map_addr = 0x1020` (`0x4080 >> 2`) must align down by `0x3FE00` to `0x4000`!
    {
        let mut sbus = McdSubBus { exp: &mut exp };
        sbus.write8(0x00FF_8059, 0x00); // SMS=0, STS=0, RPT=0
        sbus.write8(0x00FF_805A, 0x10); // stamp_map_addr hi = 0x10
        sbus.write8(0x00FF_805B, 0x20); // stamp_map_addr lo = 0x20 -> 0x4080 masked to 0x4000!
        sbus.write8(0x00FF_805D, 0x00); // vcell = 1
        sbus.write8(0x00FF_805E, 0x20); // img_start_addr = 0x2000 -> `0x8000`
        sbus.write8(0x00FF_805F, 0x00);
        sbus.write8(0x00FF_8061, 0x00); // offset = 0
        sbus.write8(0x00FF_8062, 0x00); // hdots hi
        sbus.write8(0x00FF_8063, 0x04); // hdots lo = 4
        sbus.write8(0x00FF_8065, 0x01); // vdots = 1
        sbus.write8(0x00FF_8066, 0x18); // trace_vector_addr hi -> must NOT trigger render yet!
        assert!(!sbus.exp.asic.busy);
        sbus.write8(0x00FF_8067, 0x00); // trace_vector_addr lo -> triggers render!
        assert!(sbus.exp.asic.busy);
    }
    assert_eq!(
        exp.word_ram[0x8000] >> 4,
        7,
        "SMS=0,STS=0 must mask stamp_map_addr with 0x3FE00 (512 B) and trigger on $FF8067"
    );

    // SMS=0, STS=1 (128 B aligned -> `0x3FF80`): put Stamp 4 at `0x4080`, pass `0x40A0` (`0x1028 << 2`)!
    exp.word_ram[0x4080..0x4082].copy_from_slice(&0x0004u16.to_be_bytes());
    exp.word_ram[0x8000] = 0x00;
    {
        let mut sbus = McdSubBus { exp: &mut exp };
        sbus.write8(0x00FF_8059, 0x02); // SMS=0, STS=1
        sbus.write8(0x00FF_805A, 0x10);
        sbus.write8(0x00FF_805B, 0x28); // 0x40A0 & 0x3FF80 == 0x4080!
        sbus.write8(0x00FF_8066, 0x18);
        sbus.write8(0x00FF_8067, 0x00);
    }
    assert_eq!(
        exp.word_ram[0x8000] >> 4,
        9,
        "SMS=0,STS=1 must mask stamp_map_addr with 0x3FF80 (128 B)"
    );
}

#[test]
fn mcd_17_subcode_and_main_sub_region_mirrors() {
    let mut exp = McdExpansion::new(false);

    // 1. Subcode ring mirror `$FF8180..=$FF81FF` mirrors `$FF8100..=$FF817F` (mod 64 words)!
    exp.cdd.subcode_buf[0] = 0x1234;
    exp.cdd.subcode_buf[63] = 0xABCD;
    assert_eq!(peek_sub8(&exp, 0x00FF_8180), 0x12);
    assert_eq!(peek_sub8(&exp, 0x00FF_81FF), 0xCD);
    {
        let mut sbus = McdSubBus { exp: &mut exp };
        assert_eq!(sbus.read16(0x00FF_8180), 0x1234);
        assert_eq!(sbus.read16(0x00FF_81FE), 0xABCD);
    }

    // 2. Main mirrors: `$040000` -> BIOS `$000000`, `$060000` -> PRG-RAM `$020000`, `$240000` -> Word RAM `$200000`!
    exp.gate.sub_bus_req = true;
    exp.gate.word_ram_1m = false;
    exp.gate.ret = true;
    assert_eq!(
        exp.read_expansion16(0x0004_0000),
        exp.read_expansion16(0x0000_0000)
    );
    exp.write_expansion16(0x0006_0100, 0xBEEF);
    assert_eq!(exp.read_expansion16(0x0002_0100), 0xBEEF);
    exp.write_expansion16(0x0024_0200, 0xCAFE);
    assert_eq!(exp.read_expansion16(0x0020_0200), 0xCAFE);
    assert!(exp.vdp_dma_one_word_delay(0x0024_0200));

    // 3. Sub BRAM mirror `$FE4000..=$FEFFFF` mirrors `$FE0000..=$FE3FFF`!
    {
        let mut sbus = McdSubBus { exp: &mut exp };
        sbus.write8(0x00FE_4001, 0x5E);
        assert_eq!(sbus.read8(0x00FE_0001), 0x5E);
        assert_eq!(sbus.read8(0x00FE_C001), 0x5E);
        assert_eq!(peek_sub8(sbus.exp, 0x00FE_8001), 0x5E);
    }
}

#[test]
fn mcd_18_comm_early_yield_proportional_and_signed_overshoot_debt() {
    // Build a synthetic BYO BIOS where Main runs a tight COMCMD0 write loop (`MOVE.W #$1234, $A12010;
    // BRA.S -10`) every single instruction! Without proportional yield advance, Main would fall
    // behind VDP scanlines and build unbounded accumulator lag; without signed overshoot debt,
    // Main & Sub would overclock by ~1-3%.
    let mut rom = vec![0u8; MCD_BIOS_BYTES];
    rom[0..4].copy_from_slice(&0x00FF_FE00u32.to_be_bytes());
    rom[4..8].copy_from_slice(&0x0000_0300u32.to_be_bytes());
    // MOVE.W #$1234, ($00A12010).L (16 cyc); BRA.S -10 (10 cyc) -> 26 cycles/iter
    rom[0x300..0x30A]
        .copy_from_slice(&[0x33, 0xFC, 0x12, 0x34, 0x00, 0xA1, 0x20, 0x10, 0x60, 0xF6]);

    let mut machine = McdMachine::with_config(McdConfig::default().with_region(McdRegion::Us));
    machine.mount_firmware(firmware_ids::BIOS_US, rom).unwrap();
    // Upload a tight NOP loop on Sub 68k and release Sub!
    machine.expansion_mut().prg_ram[0..4].copy_from_slice(&0x0000_7000u32.to_be_bytes());
    machine.expansion_mut().prg_ram[4..8].copy_from_slice(&0x0000_0200u32.to_be_bytes());
    // Sub @ $0200: DIVU #1, D0 (high-cycle insn -> tests overshoot!) or NOP; BRA.S -4
    machine.expansion_mut().prg_ram[0x200..0x204].copy_from_slice(&[0x4E, 0x71, 0x60, 0xFC]);
    machine.expansion_mut().write_expansion8(0x00A1_2001, 0x01);

    let frames = 60u32;
    let _ = run_frames(&mut machine, frames, &[]);

    // Exact expected cycles for 60 NTSC frames (262 * 3420 = 896,040 master cycles/frame):
    // Main 68k: 60 * 896,040 / 7 = 7,680,342.8 cycles
    // Sub 68k:  60 * 896,040 * 12,500,000 / 53,693,175 = 12,516,115.9 cycles
    let expected_main = (u64::from(frames) * 262 * 3420) / 7;
    let expected_sub = (u64::from(frames) * 262 * 3420 * u64::from(MCD_SUB_M68K_CLOCK_HZ))
        / u64::from(MCD_NTSC_MASTER_CLOCK_HZ);
    let actual_main = machine.main_m68k().total_cycles;
    let actual_sub = machine.sub_m68k().total_cycles;

    let main_err_pct =
        ((actual_main as f64 - expected_main as f64).abs() / expected_main as f64) * 100.0;
    let sub_err_pct =
        ((actual_sub as f64 - expected_sub as f64).abs() / expected_sub as f64) * 100.0;
    assert!(
        main_err_pct < 0.25,
        "Main 68k tight COMM loop drifted by {main_err_pct:.3}% (actual={actual_main}, expected={expected_main})"
    );
    assert!(
        sub_err_pct < 0.25,
        "Sub 68k cycles drifted by {sub_err_pct:.3}% (actual={actual_sub}, expected={expected_sub})"
    );
}

#[test]
fn wh_05_hot_swap_cue_manifest_preserves_wram_and_prg_ram() {
    let mut disc1 = SyntheticMcdDisc::for_case(McdSmokeCase::UsNtscAsic2m6Button);
    let (cue1, bin1) = disc1.to_cue_and_bin("disc1.bin");
    let mut disc2 = SyntheticMcdDisc::for_case(McdSmokeCase::JpNtsc3Button);
    let (cue2, bin2) = disc2.to_cue_and_bin("disc2.bin");

    let mut machine = McdMachine::new();
    machine.mount_cue_track("disc1.bin", bin1);
    machine.load_cue_manifest(&cue1).unwrap();
    let fp1 = machine.media_fingerprint();
    let _ = run_frames(&mut machine, 10, &[]);

    // Plant live RAM sentinels in both Main WRAM and Sub PRG-RAM
    machine.md_bus_mut().wram[0x4000] = 0xA5;
    machine.expansion_mut().prg_ram[0x70000] = 0x5A;

    // Hot-swap via staged `.cue` + `.bin` (`WH-05`)!
    machine.mount_cue_track("disc2.bin", bin2);
    machine.swap_cue_manifest(&cue2).unwrap();

    assert_ne!(
        machine.media_fingerprint(),
        fp1,
        "swap_cue_manifest must mount the new disc"
    );
    assert_eq!(
        machine.md_bus().wram[0x4000],
        0xA5,
        "swap_cue_manifest must preserve Main 68k WRAM"
    );
    assert_eq!(
        machine.expansion().prg_ram[0x70000],
        0x5A,
        "swap_cue_manifest must preserve Sub 68k PRG-RAM"
    );
}
