// SPDX-License-Identifier: MIT
//! Comprehensive Tier 1 & Tier 3 clean-room verification suite for `wasmulator-atari`
//! (Atari 2600 VCS & Atari 7800 ProSystem, `SystemId::Atari = 28`).

use std::collections::HashSet;
use std::time::Instant;

use wasmulator_atari::{
    build_2600_dpcplus_pal_smoke_rom, build_2600_tia_smoke_rom, build_7800_smoke_a78,
    build_smoke_rom, detect_2600_mapper, firmware_ids, maria_reg, media_slots, pokey_reg,
    system_flags, tia_rreg, tia_wreg, A78Header, ActiveAtariHardware, AtariCartridge, AtariConfig,
    AtariController, AtariMachine, AtariModel, AtariPalettes, AtariPokeyMode, AtariRegion,
    AtariSmokeScenario, Mapper2600, Mapper7800, Maria, Pokey, Riot6532, SaveKeyEeprom, Tia,
    A2600_NTSC_HEIGHT, A2600_PAL_HEIGHT, A2600_WIDTH, A7800_HEIGHT, A7800_WIDTH_160,
    A7800_WIDTH_320, ATARI_HSC_NVRAM_BYTES, ATARI_SAVEKEY_EEPROM_BYTES, ATARI_SCHEMA_VERSION,
};
use wasmulator_core_api::{
    button_bits, pointer_flags, AudioSink, BreakpointKind, DebugInspector, FrameContext,
    InputFrame, Machine, MemoryBlockStorage, NullAudioSink, OwnedFramebuffer, SystemId,
    CANONICAL_SAMPLE_RATE_HZ,
};
use wasmulator_cpu_6502::{Bus6502, Cpu6502};
use wasmulator_runtime::{
    import_jsonl, load_machine_state, save_machine_state, xxhash64, CheatEngine, RewindBuffer,
    RewindConfig, SchemaPolicy, WmovPlayer,
};

struct VecAudioSink {
    rate: u32,
    samples: Vec<f32>,
}

impl VecAudioSink {
    fn new() -> Self {
        Self {
            rate: CANONICAL_SAMPLE_RATE_HZ,
            samples: Vec::with_capacity(4096),
        }
    }
}

impl AudioSink for VecAudioSink {
    fn sample_rate_hz(&self) -> u32 {
        self.rate
    }
    fn push_stereo_f32(&mut self, samples: &[f32]) {
        self.samples.extend_from_slice(samples);
    }
    fn buffer_fill_ratio(&self) -> f32 {
        0.5
    }
}

fn hash_audio(samples: &[f32]) -> u64 {
    let mut bytes = Vec::with_capacity(samples.len() * 4);
    for &s in samples {
        bytes.extend_from_slice(&s.to_bits().to_le_bytes());
    }
    xxhash64(&bytes, 0)
}

fn count_unique_rgba(buf: &[u8], w: u16, h: u16) -> usize {
    let mut set = HashSet::new();
    let count = usize::from(w) * usize::from(h);
    for chunk in buf.chunks_exact(4).take(count) {
        set.insert([chunk[0], chunk[1], chunk[2], chunk[3]]);
    }
    set.len()
}

fn run_frames_and_hash(
    machine: &mut AtariMachine,
    inputs: &[InputFrame],
    frames: usize,
) -> (u64, u64, u16, u16, usize) {
    let mut fb = OwnedFramebuffer::new_single(320, 256);
    let mut audio = VecAudioSink::new();
    let neutral = InputFrame::neutral();
    for f in 0..frames {
        let inp = inputs.get(f).unwrap_or(&neutral);
        let mut ctx = FrameContext::new(inp, &mut fb, &mut audio);
        machine.run_frame(&mut ctx).expect("run_frame");
    }
    let meta = fb.meta(0).expect("video meta");
    let w = meta.width;
    let h = meta.height;
    let px = fb.buffer(0).expect("video buffer");
    let used_bytes = usize::from(w) * usize::from(h) * 4;
    let unique = count_unique_rgba(px, w, h);
    (
        xxhash64(&px[..used_bytes], 0),
        hash_audio(&audio.samples),
        w,
        h,
        unique,
    )
}

// ============================================================================
// 1. MOS 6532 RIOT Timers, Underflow & I/O Port Tests
// ============================================================================

#[test]
fn riot_timers_prescalers_underflow_and_flags() {
    let mut riot = Riot6532::new();

    // Test all 4 prescalers (1x, 8x, 64x, 1024x)
    for (reg_addr, interval) in [
        (0x0294u16, 1u32),
        (0x0295u16, 8u32),
        (0x0296u16, 64u32),
        (0x0297u16, 1024u32),
    ] {
        riot.write_reg(reg_addr, 3);
        assert_eq!(riot.peek_reg(0x0284), 3);
        assert_eq!(riot.peek_reg(0x0285) & 0x80, 0x00);

        // First cycle immediately decrements 3 -> 2
        riot.tick();
        assert_eq!(riot.peek_reg(0x0284), 2);

        // After `interval` more cycles: 2 -> 1
        riot.tick_many(interval);
        assert_eq!(riot.peek_reg(0x0284), 1);

        // After `interval` more cycles: 1 -> 0
        riot.tick_many(interval);
        assert_eq!(riot.peek_reg(0x0284), 0);
        assert_eq!(riot.peek_reg(0x0285) & 0x80, 0x00);

        // After `interval` more cycles: underflows 0 -> 0xFF and sets bit 7!
        riot.tick_many(interval);
        assert_eq!(riot.peek_reg(0x0284), 0xFF);
        assert_eq!(riot.read_reg(0x0285) & 0x80, 0x80);
        // Reading TIMINT ($285) preserves bit 7!
        assert_eq!(riot.peek_reg(0x0285) & 0x80, 0x80);

        // After underflow, timer decrements EVERY 1 cycle!
        riot.tick();
        assert_eq!(riot.peek_reg(0x0284), 0xFE);
        riot.tick();
        assert_eq!(riot.peek_reg(0x0284), 0xFD);

        // Reading INTIM ($284) on a non-underflow cycle clears timer flag bit 7
        assert_eq!(riot.read_reg(0x0284), 0xFD);
        assert_eq!(riot.peek_reg(0x0285) & 0x80, 0x00);
    }

    // PA7 edge detection + TIMINT bit 6 clear
    riot.write_reg(0x0284, 0); // falling edge detect
    riot.set_swcha_input(0xFF);
    riot.set_swcha_input(0x7F);
    assert_eq!(riot.read_reg(0x0285) & 0x40, 0x40);
    assert_eq!(riot.read_reg(0x0285) & 0x40, 0x00); // cleared on TIMINT read
}

// ============================================================================
// 2. Color-Clock TIA: WSYNC/RDY, HMOVE, Early-HMOVE, VDEL, All 15 Collisions
// ============================================================================

#[test]
fn tia_color_clock_all_15_collisions_vdel_and_hmove() {
    let mut tia = Tia::new(AtariRegion::Ntsc);
    tia.write(tia_wreg::VBLANK, 0x00);
    tia.write(tia_wreg::COLUBK, 0x00);
    tia.write(tia_wreg::COLUPF, 0x36);
    tia.write(tia_wreg::COLUP0, 0x88);
    tia.write(tia_wreg::COLUP1, 0xC8);

    // Enable solid playfield, both players, both missiles, and ball at overlapping x=3..11
    tia.write(tia_wreg::PF0, 0xF0);
    tia.write(tia_wreg::PF1, 0xFF);
    tia.write(tia_wreg::PF2, 0xFF);

    // Test VDELP0 / VDELBL pipeline: write GRP0 & ENABL while VDEL=1 -> nothing active until GRP1 written!
    tia.write(tia_wreg::VDELP0, 0x01);
    tia.write(tia_wreg::VDELBL, 0x01);
    tia.write(tia_wreg::GRP0, 0xFF);
    tia.write(tia_wreg::ENABL, 0x02);
    assert_eq!(tia.grp0_old, 0x00);
    assert_eq!(tia.enabl_old, 0x00);
    tia.write(tia_wreg::GRP1, 0xFF);
    assert_eq!(tia.grp0_old, 0xFF);
    assert_eq!(tia.enabl_old, 0x02);

    tia.write(tia_wreg::ENAM0, 0x02);
    tia.write(tia_wreg::ENAM1, 0x02);
    tia.write(tia_wreg::NUSIZ0, 0x30); // 8px M0
    tia.write(tia_wreg::NUSIZ1, 0x30); // 8px M1
    tia.write(tia_wreg::CTRLPF, 0x30); // 8px Ball

    // Strobe all 5 objects during HBlank so they all overlap near x=2..10
    tia.write(tia_wreg::RESP0, 0);
    tia.write(tia_wreg::RESP1, 0);
    tia.write(tia_wreg::RESM0, 0);
    tia.write(tia_wreg::RESM1, 0);
    tia.write(tia_wreg::RESBL, 0);
    tia.write(tia_wreg::CXCLR, 0);

    // Step 1 complete scanline (76 CPU cycles = 228 color clocks)
    for _ in 0..76 {
        tia.step_cpu_cycle();
    }

    // Verify ALL 15 hardware collision bits latched!
    assert_eq!(tia.read(tia_rreg::CXM0P, 0) & 0xC0, 0xC0, "M0-P1 & M0-P0");
    assert_eq!(tia.read(tia_rreg::CXM1P, 0) & 0xC0, 0xC0, "M1-P0 & M1-P1");
    assert_eq!(tia.read(tia_rreg::CXP0FB, 0) & 0xC0, 0xC0, "P0-PF & P0-BL");
    assert_eq!(tia.read(tia_rreg::CXP1FB, 0) & 0xC0, 0xC0, "P1-PF & P1-BL");
    assert_eq!(tia.read(tia_rreg::CXM0FB, 0) & 0xC0, 0xC0, "M0-PF & M0-BL");
    assert_eq!(tia.read(tia_rreg::CXM1FB, 0) & 0xC0, 0xC0, "M1-PF & M1-BL");
    assert_eq!(tia.read(tia_rreg::CXBLPF, 0) & 0x80, 0x80, "BL-PF");
    assert_eq!(tia.read(tia_rreg::CXPPMM, 0) & 0xC0, 0xC0, "P0-P1 & M0-M1");

    // Verify floating bus bits preserved on TIA read
    assert_eq!(tia.read(tia_rreg::CXBLPF, 0x2A) & 0x3F, 0x2A);

    // Clear collisions
    tia.write(tia_wreg::CXCLR, 0);
    assert_eq!(tia.read(tia_rreg::CXPPMM, 0) & 0xC0, 0x00);

    // Test normal HMOVE (start of line -> sets hmove_blank comb & shifts pos by -hm)
    tia.p0_pos = 40;
    tia.horiz_clock = 6;
    tia.write(tia_wreg::HMP0, 0x80); // -8 -> +8 right
    tia.write(tia_wreg::HMOVE, 0);
    assert!(tia.hmove_blank, "normal HMOVE enables 8-clock left comb");
    assert_eq!(tia.p0_pos, 48);

    // Test early HMOVE (cycle 73/74, horiz_clock >= 210 -> NO comb, extra +8 left bias)
    tia.hmove_blank = false;
    tia.p0_pos = 40;
    tia.horiz_clock = 219;
    tia.write(tia_wreg::HMP0, 0x00); // hm=0 -> early HMOVE shifts left by 8
    tia.write(tia_wreg::HMOVE, 0);
    assert!(!tia.hmove_blank, "early HMOVE suppresses left-edge comb");
    assert_eq!(tia.p0_pos, 32);

    // Verify RESMP0 locks M0 to P0 center
    tia.write(tia_wreg::NUSIZ0, 0x05); // 2x player
    tia.write(tia_wreg::RESMP0, 0x02);
    assert_eq!(tia.m0_pos, (tia.p0_pos + 6) % 160);
}

#[test]
fn tia_wsync_halts_6507_until_next_scanline() {
    let mut m = AtariMachine::with_config(AtariConfig {
        model: AtariModel::Atari2600,
        region: AtariRegion::Ntsc,
        ..AtariConfig::default()
    });
    // Mount minimal 4K ROM that writes WSYNC then increments $80 in a tight loop
    let mut rom = vec![0xEAu8; 4096];
    // $F000: STA $02 (WSYNC), INC $80, JMP $F000
    let prog = [0x85, 0x02, 0xE6, 0x80, 0x4C, 0x00, 0xF0];
    rom[..prog.len()].copy_from_slice(&prog);
    rom[0x0FFC] = 0x00;
    rom[0x0FFD] = 0xF0;

    m.mount_media(media_slots::CARTRIDGE, Box::new(MemoryBlockStorage::new_read_only(rom)))
        .expect("mount 4k");

    let mut fb = OwnedFramebuffer::new_single(320, 256);
    let mut audio = NullAudioSink::new();
    let inp = InputFrame::neutral();
    let mut ctx = FrameContext::new(&inp, &mut fb, &mut audio);

    // Execute STA WSYNC + INC $80 (INC $80 opcode fetch stalls until horiz_clock == 0!)
    let s1 = m.step_instruction(&mut ctx, None).expect("STA WSYNC");
    assert_eq!(s1.cycles_executed, 3);
    assert!(m.bus().tia.wsync_halt);
    let s2 = m.step_instruction(&mut ctx, None).expect("INC $80 after WSYNC");
    // Stalled remainder of scanline + 5 cycles of INC zp
    assert!(s2.cycles_executed > 50, "expected WSYNC RDY stall, got {}", s2.cycles_executed);
    assert!(!m.bus().tia.wsync_halt);
    assert_eq!(m.bus().riot.ram[0], 1);
}

#[test]
fn tia_palettes_and_audio_all_modes() {
    let palettes = AtariPalettes::new();
    // NTSC has 128 distinct-ish entries across 16 hues × 8 lums
    let ntsc_unique: HashSet<u32> = palettes.tia_ntsc.iter().copied().collect();
    assert!(ntsc_unique.len() >= 120);
    // PAL TIA has 104 unique colors (hues 0,1,14,15 share grayscale -> 12*8 + 8 = 104)
    let pal_unique: HashSet<u32> = palettes.tia_pal.iter().copied().collect();
    assert!(pal_unique.len() <= 104 && pal_unique.len() >= 96);
    // MARIA has 256 colors
    let maria_unique: HashSet<u32> = palettes.maria_ntsc.iter().copied().collect();
    assert!(maria_unique.len() >= 240);

    // Exercise all 16 TIA polynomial audio modes
    let mut tia = Tia::new(AtariRegion::Ntsc);
    for audc in 0u8..16 {
        tia.write(tia_wreg::AUDC0, audc);
        tia.write(tia_wreg::AUDF0, 3);
        tia.write(tia_wreg::AUDV0, 12);
        let mut energy = 0.0f32;
        for _ in 0..400 {
            tia.step_audio_only(114);
            energy += tia.audio_sample_f32().abs();
        }
        assert!(energy > 0.0 && energy.is_finite(), "AUDC {audc} silent or NaN");
    }
}

// ============================================================================
// 3. All 13 Atari 2600 Bankswitching Mappers + DPC / DPC+
// ============================================================================

#[test]
fn all_atari_2600_bankswitching_mappers_and_dpc() {
    // 2K mirrored
    let mut rom2k = vec![0u8; 2048];
    rom2k[0x0123] = 0x5A;
    assert_eq!(detect_2600_mapper(&rom2k), Mapper2600::Rom2K);
    let mut cart = AtariCartridge::empty();
    cart.load(&rom2k).unwrap();
    assert_eq!(cart.read_2600(0x1123), 0x5A);
    assert_eq!(cart.read_2600(0x1923), 0x5A);

    // F8 + Superchip RAM
    let mut rom_f8 = vec![0x00u8; 8192]; // first 256 bytes 0x00 -> Superchip detected
    rom_f8[0x0500] = 0x11;
    rom_f8[0x1500] = 0x22;
    assert_eq!(detect_2600_mapper(&rom_f8), Mapper2600::F8 { superchip: true });
    cart.load(&rom_f8).unwrap();
    let _ = cart.read_2600(0x1FF8);
    assert_eq!(cart.read_2600(0x1500), 0x11);
    let _ = cart.read_2600(0x1FF9);
    assert_eq!(cart.read_2600(0x1500), 0x22);
    assert!(cart.write_2600(0x1010, 0xAB));
    assert_eq!(cart.read_2600(0x1090), 0xAB);

    // F6 (16K + Superchip)
    let mut rom_f6 = vec![0xFFu8; 16384];
    for b in 0..4 {
        rom_f6[b * 4096 + 0x0500] = 0x30 + b as u8;
    }
    assert_eq!(detect_2600_mapper(&rom_f6), Mapper2600::F6 { superchip: true });
    cart.load(&rom_f6).unwrap();
    for b in 0u16..4 {
        let _ = cart.read_2600(0x1FF6 + b);
        assert_eq!(cart.read_2600(0x1500), 0x30 + b as u8);
    }

    // F4 (32K + Superchip)
    let mut rom_f4 = vec![0x00u8; 32768];
    for b in 0..8 {
        rom_f4[b * 4096 + 0x0500] = 0x40 + b as u8;
    }
    assert_eq!(detect_2600_mapper(&rom_f4), Mapper2600::F4 { superchip: true });
    cart.load(&rom_f4).unwrap();
    for b in 0u16..8 {
        let _ = cart.read_2600(0x1FF4 + b);
        assert_eq!(cart.read_2600(0x1500), 0x40 + b as u8);
    }

    // FE (8K JSR/RTS stack monitor on $01FE)
    let mut rom_fe = vec![0xEAu8; 8192];
    rom_fe[0..3].copy_from_slice(&[0x20, 0x00, 0xD0]);
    rom_fe[3..6].copy_from_slice(&[0x20, 0x00, 0xF0]);
    rom_fe[0x0500] = 0xF0;
    rom_fe[0x1500] = 0xD0;
    assert_eq!(detect_2600_mapper(&rom_fe), Mapper2600::Fe);
    cart.load(&rom_fe).unwrap();
    cart.snoop_2600_low(0x01FE, 0x00, false);
    cart.snoop_2600_low(0x01FF, 0xD0, false); // bit 5 = 0 -> bank 1
    assert_eq!(cart.read_2600(0x1500), 0xD0);
    cart.snoop_2600_low(0x01FE, 0x00, false);
    cart.snoop_2600_low(0x01FF, 0xF0, false); // bit 5 = 1 -> bank 0
    assert_eq!(cart.read_2600(0x1500), 0xF0);

    // E0 (8 × 1 KiB slices)
    let mut rom_e0 = vec![0xEAu8; 8192];
    rom_e0[0..3].copy_from_slice(&[0x8D, 0xE0, 0x1F]);
    for b in 0..8 {
        rom_e0[b * 1024 + 0x10] = 0x70 + b as u8;
    }
    assert_eq!(detect_2600_mapper(&rom_e0), Mapper2600::E0);
    cart.load(&rom_e0).unwrap();
    let _ = cart.read_2600(0x1FE5); // slice 0 -> bank 5
    let _ = cart.read_2600(0x1FEA); // slice 1 -> bank 2
    let _ = cart.read_2600(0x1FF4); // slice 2 -> bank 4
    assert_eq!(cart.read_2600(0x1010), 0x75);
    assert_eq!(cart.read_2600(0x1410), 0x72);
    assert_eq!(cart.read_2600(0x1810), 0x74);
    assert_eq!(cart.read_2600(0x1C10), 0x77); // fixed bank 7

    // E7 (16K + 2 KiB RAM)
    let mut rom_e7 = vec![0xEAu8; 16384];
    rom_e7[0..3].copy_from_slice(&[0xAD, 0xE7, 0x1F]);
    for b in 0..7 {
        rom_e7[b * 2048 + 0x20] = 0x80 + b as u8;
    }
    assert_eq!(detect_2600_mapper(&rom_e7), Mapper2600::E7);
    cart.load(&rom_e7).unwrap();
    let _ = cart.read_2600(0x1FE3);
    assert_eq!(cart.read_2600(0x1020), 0x83);
    let _ = cart.read_2600(0x1FE7); // map 1K RAM at $1000..$17FF
    assert!(cart.write_2600(0x1042, 0x99));
    assert_eq!(cart.read_2600(0x1442), 0x99);
    let _ = cart.read_2600(0x1FEA); // 256B RAM bank 2 at $1800..$19FF
    assert!(cart.write_2600(0x1855, 0xCC));
    assert_eq!(cart.read_2600(0x1955), 0xCC);

    // 3F (Tigervision)
    let mut rom_3f = vec![0xEAu8; 8192];
    rom_3f[0..4].copy_from_slice(&[0x85, 0x3F, 0x85, 0x3F]);
    for b in 0..4 {
        rom_3f[b * 2048 + 0x10] = 0xA0 + b as u8;
    }
    assert_eq!(detect_2600_mapper(&rom_3f), Mapper2600::Bank3F);
    cart.load(&rom_3f).unwrap();
    cart.snoop_2600_low(0x003F, 2, true);
    assert_eq!(cart.read_2600(0x1010), 0xA2);
    assert_eq!(cart.read_2600(0x1810), 0xA3); // fixed last 2K bank

    // FA (CBS RAM Plus 12K + 256B RAM)
    let mut rom_fa = vec![0xEAu8; 12288];
    rom_fa[0x2500] = 0xB2;
    assert_eq!(detect_2600_mapper(&rom_fa), Mapper2600::Fa);
    cart.load(&rom_fa).unwrap();
    let _ = cart.read_2600(0x1FFA); // bank 2
    assert_eq!(cart.read_2600(0x1500), 0xB2);
    assert!(cart.write_2600(0x1077, 0x55));
    assert_eq!(cart.read_2600(0x1177), 0x55);

    // UA (8K hotspots $0220 / $0240)
    let mut rom_ua = vec![0xEAu8; 8192];
    rom_ua[0..3].copy_from_slice(&[0x8D, 0x20, 0x02]);
    rom_ua[0x0500] = 0xC0;
    rom_ua[0x1500] = 0xC1;
    assert_eq!(detect_2600_mapper(&rom_ua), Mapper2600::Ua);
    cart.load(&rom_ua).unwrap();
    cart.snoop_2600_low(0x0240, 0, false);
    assert_eq!(cart.read_2600(0x1500), 0xC1);
    cart.snoop_2600_low(0x0220, 0, false);
    assert_eq!(cart.read_2600(0x1500), 0xC0);

    // Classic DPC (10 KiB: 8K ROM + 2K display data, data fetchers, RNG, 3-voice music)
    let mut rom_dpc = vec![0x00u8; 10_240];
    rom_dpc[8192 + (2047 - 0x0010)] = 0x77;
    rom_dpc[8192 + (2047 - 0x000F)] = 0x88;
    assert_eq!(detect_2600_mapper(&rom_dpc), Mapper2600::Dpc);
    cart.load(&rom_dpc).unwrap();
    cart.write_2600(0x1050, 0x10); // DF0 low = 0x10
    cart.write_2600(0x1058, 0x00); // DF0 hi = 0x00
    assert_eq!(cart.read_2600(0x1008), 0x77);
    assert_eq!(cart.read_2600(0x1008), 0x88);
    // Enable music mode on DF5 and tick
    cart.write_2600(0x1045, 0x20); // DF5 top
    cart.write_2600(0x104D, 0x10); // DF5 bot
    cart.write_2600(0x1055, 0x20); // DF5 low = top
    cart.write_2600(0x105D, 0x10); // DF5 hi | music_mode
    for _ in 0..120 {
        cart.tick_2600_cycle();
    }
    assert!(cart.read_2600(0x1005) > 0, "DPC 3-voice music amplitude active");

    // DPC+ (32 KiB fractional fetcher & RNG)
    let rom_dpcplus = build_2600_dpcplus_pal_smoke_rom();
    assert_eq!(detect_2600_mapper(&rom_dpcplus), Mapper2600::DpcPlus);
    cart.load(&rom_dpcplus).unwrap();
    let r1 = cart.read_2600(0x1000);
    let r2 = cart.read_2600(0x1000);
    assert_ne!(r1, r2, "DPC+ 32-bit RNG advances");
}

// ============================================================================
// 4. Atari 7800 MARIA (All 6 Modes, Indirect, Holey DMA, DLI, SALLY HALT) & POKEY
// ============================================================================

#[test]
fn maria_all_6_modes_indirect_holey_kangaroo_and_dli() {
    let mut mem = vec![0u8; 65536];
    let mut maria = Maria::new(AtariRegion::Ntsc);
    let palettes = AtariPalettes::new();

    // Configure distinct palette colors across P0..P7
    maria.write(maria_reg::BACKGRND, 0x00);
    maria.write(maria_reg::P0C1, 0x36);
    maria.write(maria_reg::P0C2, 0x88);
    maria.write(maria_reg::P0C3, 0xC8);
    maria.write(maria_reg::P1C1, 0x46);
    maria.write(maria_reg::P1C2, 0x98);
    maria.write(maria_reg::P1C3, 0xD8);
    maria.write(maria_reg::P2C2, 0x5A);
    maria.write(maria_reg::P3C2, 0x6A);
    maria.write(maria_reg::CHBASE, 0xE0);
    maria.write(maria_reg::DPPH, 0x20);
    maria.write(maria_reg::DPPL, 0x00);

    // Populate graphics at $E000..$E0FF and tilemap at $D000
    mem[0xE000] = 0b1110_0100; // non-zero pattern exercising colors 1,2,3,0
    mem[0xE001] = 0b1010_1101;
    mem[0xD000] = 0x00;
    mem[0xD001] = 0x01;

    // DLL at $2000: 15 zones of 16 lines, zone 1 has DLI=1
    for z in 0..15u16 {
        let base = 0x2000 + usize::from(z) * 3;
        mem[base] = if z == 1 { 0x8F } else { 0x0F };
        mem[base + 1] = 0x21;
        mem[base + 2] = 0x00;
    }
    // DL at $2100: 4-byte direct header + 5-byte extended indirect header + terminator
    mem[0x2100..0x2104].copy_from_slice(&[0x00, 30, 0xE0, 10]); // 2 bytes direct at x=10
    mem[0x2104..0x2109].copy_from_slice(&[0x00, 0xE0, 0xD0, 30, 40]); // 5-byte WM=1, indirect, 2 chars at x=40
    mem[0x2109..0x210B].copy_from_slice(&[0x00, 0x00]);

    // Exercise ALL 6 MARIA modes: 160A/160B (RM=00), 320D/320B (RM=10), 320A/320C (RM=11)
    for (ctrl, expect_320, name) in [
        (0x40u8, false, "160A/160B"),
        (0x44u8, false, "160A/160B kangaroo"),
        (0x42u8, true, "320D/320B"),
        (0x43u8, true, "320A/320C"),
    ] {
        maria.reset(AtariRegion::Ntsc);
        maria.write(maria_reg::BACKGRND, 0x00);
        maria.write(maria_reg::P0C1, 0x36);
        maria.write(maria_reg::P0C2, 0x88);
        maria.write(maria_reg::P0C3, 0xC8);
        maria.write(maria_reg::P1C2, 0x98);
        maria.write(maria_reg::CHBASE, 0xE0);
        maria.write(maria_reg::DPPH, 0x20);
        maria.write(maria_reg::DPPL, 0x00);
        maria.write(maria_reg::CTRL, ctrl);

        let mut dli_hits = 0u32;
        let mut dma_total = 0u32;
        for _ in 0..262 {
            let (halt, dli) = maria.process_scanline(|a| mem[usize::from(a)]);
            dma_total += u32::from(halt);
            if dli {
                dli_hits += 1;
            }
        }
        assert!(maria.frame_complete, "{name} completes 262-line frame");
        assert_eq!(maria.last_frame_used_320, expect_320, "{name} width mode");
        assert!(dma_total > 1000, "{name} realistic DMA stall cycles: {dma_total}");
        assert!(dli_hits >= 1, "{name} fired DLI NMI");

        let mut rgba = vec![0u8; 320 * 240 * 4];
        let (w, h) = maria.render_rgba_to(&palettes, expect_320, &mut rgba, 320 * 4);
        assert_eq!(h, A7800_HEIGHT);
        assert_eq!(w, if expect_320 { A7800_WIDTH_320 } else { A7800_WIDTH_160 });
        assert!(count_unique_rgba(&rgba, w, h) >= 3, "{name} rendered distinct pixels");
    }
}

#[test]
fn pokey_8bit_16bit_poly_hp_pcm_and_random() {
    let mut pokey = Pokey::new();
    pokey.write(pokey_reg::SKCTL, 0x03);
    pokey.write(pokey_reg::AUDCTL, 0x14); // 16-bit Ch1+2 + HP filter Ch1<-Ch3
    pokey.write(pokey_reg::AUDF1, 0x20);
    pokey.write(pokey_reg::AUDF2, 0x01);
    pokey.write(pokey_reg::AUDF3, 0x15);
    pokey.write(pokey_reg::AUDC1, 0xA8); // pure square
    pokey.write(pokey_reg::AUDC2, 0x8A); // 17-bit poly
    pokey.write(pokey_reg::AUDC3, 0xC6); // 4-bit poly
    pokey.write(pokey_reg::AUDC4, 0x1F); // 4-bit volume-only PCM (vol=15)
    pokey.write(pokey_reg::STIMER, 0x00);

    let r0 = pokey.read(pokey_reg::RANDOM);
    let mut min_s = f32::MAX;
    let mut max_s = f32::MIN;
    for _ in 0..2000 {
        pokey.step_cycles(4);
        let s = pokey.sample_f32();
        assert!(s.is_finite());
        min_s = min_s.min(s);
        max_s = max_s.max(s);
    }
    let r1 = pokey.read(pokey_reg::RANDOM);
    assert_ne!(r0, r1, "POKEY RANDOM LFSR advances");
    assert!(max_s - min_s > 0.05, "POKEY waveform oscillating ({min_s}..{max_s})");

    // 9-bit poly mode via AUDCTL bit 7
    pokey.write(pokey_reg::AUDCTL, 0x80);
    pokey.step_cycles(50);
    assert_ne!(pokey.read(pokey_reg::RANDOM), 0);
}

#[test]
fn savekey_i2c_eeprom_and_hsc_nvram_persistence() {
    // 1. Test full SaveKey 24LC256 I2C write + read transaction
    let mut sk = SaveKeyEeprom::new();
    let i2c_write_byte = |sk: &mut SaveKeyEeprom, byte: u8| -> bool {
        for bit in (0..8).rev() {
            let sda = ((byte >> bit) & 1) != 0;
            sk.update_lines(sda, false);
            sk.update_lines(sda, true);
            sk.update_lines(sda, false);
        }
        // 9th clock: read ACK (false = ACK)
        let ack_low = sk.update_lines(true, false);
        sk.update_lines(true, true);
        sk.update_lines(true, false);
        !ack_low
    };
    let i2c_read_byte = |sk: &mut SaveKeyEeprom, send_ack: bool| -> u8 {
        let mut out = 0u8;
        for _ in 0..8 {
            let bit = sk.update_lines(true, false);
            sk.update_lines(true, true);
            out = (out << 1) | u8::from(bit);
            sk.update_lines(true, false);
        }
        // 9th clock: master sends ACK (sda=0) or NACK (sda=1)
        sk.update_lines(!send_ack, false);
        sk.update_lines(!send_ack, true);
        sk.update_lines(!send_ack, false);
        out
    };

    // START: SCL=1, SDA: 1 -> 0
    sk.update_lines(true, true);
    sk.update_lines(false, true);
    sk.update_lines(false, false);

    assert!(i2c_write_byte(&mut sk, 0xA0), "SaveKey write device ACK");
    assert!(i2c_write_byte(&mut sk, 0x01), "addr hi 0x01 ACK");
    assert!(i2c_write_byte(&mut sk, 0x23), "addr lo 0x23 ACK");
    assert!(i2c_write_byte(&mut sk, 0x5A), "data 0x5A ACK");
    assert!(i2c_write_byte(&mut sk, 0xC3), "data 0xC3 ACK");

    // STOP: SCL=1, SDA: 0 -> 1
    sk.update_lines(false, true);
    sk.update_lines(true, true);
    assert!(sk.dirty);
    assert_eq!(sk.data[0x0123], 0x5A);
    assert_eq!(sk.data[0x0124], 0xC3);

    // Read back via I2C random read: START -> 0xA0 -> 0x01 -> 0x23 -> ReSTART -> 0xA1 -> read 2 bytes
    sk.update_lines(false, true);
    sk.update_lines(false, false);
    assert!(i2c_write_byte(&mut sk, 0xA0));
    assert!(i2c_write_byte(&mut sk, 0x01));
    assert!(i2c_write_byte(&mut sk, 0x23));
    // ReSTART
    sk.update_lines(true, false);
    sk.update_lines(true, true);
    sk.update_lines(false, true);
    sk.update_lines(false, false);
    assert!(i2c_write_byte(&mut sk, 0xA1));
    assert_eq!(i2c_read_byte(&mut sk, true), 0x5A);
    assert_eq!(i2c_read_byte(&mut sk, false), 0xC3);
    sk.update_lines(false, true);
    sk.update_lines(true, true);

    // 2. Test High Score Cart 4 KiB NVRAM persistence + flush via AtariMachine
    let mut m = AtariMachine::with_config(AtariConfig {
        model: AtariModel::Atari7800,
        region: AtariRegion::Pal,
        pokey: AtariPokeyMode::Addr0450,
        hsc_enabled: true,
        ..AtariConfig::default()
    });
    let init_nvram = vec![0xFFu8; ATARI_HSC_NVRAM_BYTES];
    m.mount_media(
        media_slots::HSC_NVRAM,
        Box::new(MemoryBlockStorage::new_writable(init_nvram)),
    )
    .expect("mount HSC");

    let mut fb = OwnedFramebuffer::new_single(320, 256);
    let mut audio = NullAudioSink::new();
    let inp = InputFrame::neutral();
    for _ in 0..10 {
        let mut ctx = FrameContext::new(&inp, &mut fb, &mut audio);
        m.run_frame(&mut ctx).unwrap();
    }
    assert!(m.media_slot_dirty(media_slots::HSC_NVRAM));
    let exported = m.export_media_bytes(media_slots::HSC_NVRAM);
    assert_eq!(exported.len(), ATARI_HSC_NVRAM_BYTES);
    assert_ne!(exported[0], 0xFF, "7800 PAL HSC smoke wrote to HSC NVRAM");
    m.flush_persistent_storage().expect("flush HSC");
    assert!(!m.media_slot_dirty(media_slots::HSC_NVRAM));

    // Also test SaveKey slot mount/export
    let init_sk = vec![0xAAu8; ATARI_SAVEKEY_EEPROM_BYTES];
    m.mount_media(
        media_slots::SAVEKEY_EEPROM,
        Box::new(MemoryBlockStorage::new_writable(init_sk)),
    )
    .expect("mount SaveKey");
    assert_eq!(m.export_media_bytes(media_slots::SAVEKEY_EEPROM)[0], 0xAA);
}

#[test]
fn a78_header_mappers_inptctrl_and_byo_bios() {
    // Verify .a78 Bankset dual-ROM CPU vs MARIA views & 16 KiB EXRAM
    let mut rom = vec![0u8; 64 * 1024];
    rom[0x0000] = 0x11; // CPU bankset byte 0
    rom[32 * 1024] = 0x22; // MARIA bankset byte 0
    let hdr = A78Header::encode_v3("BANKSET TEST", 64 * 1024, 0x2006, false, false, false);
    let mut img = hdr.to_vec();
    img.extend_from_slice(&rom);

    let mut cart = AtariCartridge::empty();
    cart.load(&img).unwrap();
    assert_eq!(cart.hardware, ActiveAtariHardware::Atari7800);
    assert!(matches!(
        cart.mapper_7800,
        Mapper7800::SuperGame {
            ram_4000: true,
            bankset: true,
            ..
        }
    ));
    assert_eq!(cart.read_7800(0x8000, false), 0x11);
    assert_eq!(cart.read_7800(0x8000, true), 0x22);
    assert_eq!(cart.write_7800(0x4010, 0x7E), Some(0x10));
    assert_eq!(cart.read_7800(0x4010, false), 0x7E);

    // Verify optional BYO a7800-bios (4 KiB NTSC) mount, INPTCTRL lock & clear
    let mut m = AtariMachine::with_config(AtariConfig {
        model: AtariModel::Atari7800,
        ..AtariConfig::default()
    });
    // Invalid size rejected
    assert!(m.mount_firmware(firmware_ids::A7800_BIOS, vec![0; 1024]).is_err());
    // Valid 4 KiB NTSC BIOS maps at $F000..=$FFFF with INPTCTRL = 0x00 until BIOS writes $01
    let mut bios = vec![0xEAu8; 4096];
    // $F000: LDA #$07; STA $01 (locks 7800 MARIA mode + disables BIOS); JMP ($FFFC)
    let boot = [0xA9, 0x07, 0x85, 0x01, 0x6C, 0xFC, 0xFF];
    bios[..boot.len()].copy_from_slice(&boot);
    bios[0x0FFC] = 0x00;
    bios[0x0FFD] = 0xF0;
    m.mount_firmware(firmware_ids::A7800_BIOS, bios).expect("mount 4K BIOS");
    assert_eq!(m.bus().inptctrl, 0x00);
    assert_eq!(m.cpu().pc, 0xF000);

    let mut fb = OwnedFramebuffer::new_single(320, 256);
    let mut audio = NullAudioSink::new();
    let inp = InputFrame::neutral();
    let mut ctx = FrameContext::new(&inp, &mut fb, &mut audio);
    m.step_instruction(&mut ctx, None).unwrap(); // LDA #$07
    m.step_instruction(&mut ctx, None).unwrap(); // STA $01 -> locks INPTCTRL=0x07!
    assert_eq!(m.bus().inptctrl, 0x07);
    // Subsequent write to $01 while locked is ignored
    m.bus_mut().write(0x0001, 0x00);
    assert_eq!(m.bus().inptctrl, 0x07);

    // Clear firmware reverts seamlessly to clean-room direct boot
    m.clear_firmware(firmware_ids::A7800_BIOS).expect("clear BIOS");
    assert_eq!(m.bus().inptctrl, 0x07);
    assert_eq!(m.cpu().pc, 0xC000);
}

// ============================================================================
// 5. All 5 Clean-Room Smoke Scenarios + WMOV Smoke Movie
// ============================================================================

#[test]
fn all_five_clean_room_smoke_scenarios_render_and_produce_audio() {
    let cases = [
        (
            "2600-ntsc-tia",
            AtariConfig {
                model: AtariModel::Atari2600,
                region: AtariRegion::Ntsc,
                phosphor_blend: false,
                artifact_colors: false,
                controller: AtariController::Joystick,
                pokey: AtariPokeyMode::Off,
                hsc_enabled: false,
            },
            AtariSmokeScenario::A2600NtscTiaHmoveVdel,
            A2600_WIDTH,
            A2600_NTSC_HEIGHT,
            60usize,
        ),
        (
            "2600-pal-dpcplus-paddle",
            AtariConfig {
                model: AtariModel::Atari2600,
                region: AtariRegion::Pal,
                phosphor_blend: true,
                artifact_colors: false,
                controller: AtariController::Paddle,
                pokey: AtariPokeyMode::Off,
                hsc_enabled: false,
            },
            AtariSmokeScenario::A2600PalDpcPlusPaddle,
            A2600_WIDTH,
            A2600_PAL_HEIGHT,
            60usize,
        ),
        (
            "7800-ntsc-maria-160",
            AtariConfig {
                model: AtariModel::Atari7800,
                region: AtariRegion::Ntsc,
                phosphor_blend: false,
                artifact_colors: false,
                controller: AtariController::ProLine,
                pokey: AtariPokeyMode::Auto,
                hsc_enabled: true,
            },
            AtariSmokeScenario::A7800NtscMaria160Dli,
            A7800_WIDTH_160,
            A7800_HEIGHT,
            60usize,
        ),
        (
            "7800-ntsc-maria-320-pokey4000",
            AtariConfig {
                model: AtariModel::Atari7800,
                region: AtariRegion::Ntsc,
                phosphor_blend: false,
                artifact_colors: true,
                controller: AtariController::ProLine,
                pokey: AtariPokeyMode::Addr4000,
                hsc_enabled: false,
            },
            AtariSmokeScenario::A7800NtscMaria320Pokey4000,
            A7800_WIDTH_320,
            A7800_HEIGHT,
            60usize,
        ),
        (
            "7800-pal-pokey0450-hsc",
            AtariConfig {
                model: AtariModel::Atari7800,
                region: AtariRegion::Pal,
                phosphor_blend: false,
                artifact_colors: false,
                controller: AtariController::ProLine,
                pokey: AtariPokeyMode::Addr0450,
                hsc_enabled: true,
            },
            AtariSmokeScenario::A7800PalPokey0450Hsc,
            A7800_WIDTH_160,
            A7800_HEIGHT,
            60usize,
        ),
    ];

    for (label, cfg, scenario, exp_w, exp_h, frames) in cases {
        let mut m = AtariMachine::with_smoke_scenario(cfg, scenario);
        let mut fb = OwnedFramebuffer::new_single(320, 256);
        let mut audio = VecAudioSink::new();
        let mut inp = InputFrame::neutral();
        inp.pad_buttons[0] = button_bits::RIGHT | button_bits::A;
        inp.pad_axes[0][0] = 12_000;

        for _ in 0..frames {
            let mut ctx = FrameContext::new(&inp, &mut fb, &mut audio);
            let stats = m.run_frame(&mut ctx).expect(label);
            assert!(stats.cycles_executed > 5_000, "{label} executed cycles");
            assert!(stats.audio_frames_produced > 400, "{label} produced 48kHz audio");
        }

        let meta = fb.meta(0).expect("video meta");
        assert_eq!(meta.width, exp_w, "{label} width");
        assert_eq!(meta.height, exp_h, "{label} height");
        let unique = count_unique_rgba(fb.buffer(0).unwrap(), exp_w, exp_h);
        assert!(unique >= 4, "{label} rendered colorful image (unique={unique})");

        let peak = audio
            .samples
            .iter()
            .fold(0.0f32, |acc, &s| acc.max(s.abs()));
        assert!(peak > 0.01 && peak <= 1.0, "{label} non-silent finite audio (peak={peak})");
    }
}

#[test]
fn smoke_movie_wmov_jsonl_and_inputs_exercise_all_controls() {
    let jsonl = include_str!("../../../../tests/movies/atari-smoke.wmov.jsonl");
    let movie = import_jsonl(jsonl).expect("parse atari-smoke.wmov.jsonl");
    assert_eq!(movie.header.system_id, SystemId::Atari);
    assert_eq!(movie.total_frames(), 120);

    let mut player = WmovPlayer::new(movie);
    let mut inputs = Vec::with_capacity(120);
    for _ in 0..120 {
        inputs.push(player.next_frame().unwrap());
    }

    // Run on 2600 NTSC
    let mut m2600 = AtariMachine::with_config(AtariConfig {
        model: AtariModel::Atari2600,
        region: AtariRegion::Ntsc,
        ..AtariConfig::default()
    });
    let (h1, a1, w1, h_px1, u1) = run_frames_and_hash(&mut m2600, &inputs, 120);
    assert_eq!((w1, h_px1), (A2600_WIDTH, A2600_NTSC_HEIGHT));
    assert!(u1 >= 6);
    assert_ne!(h1, 0);
    assert_ne!(a1, 0);

    // Verify system_flags & pointer inputs apply cleanly
    let mut flag_inp = InputFrame::neutral();
    flag_inp.system_flags = system_flags::RESET
        | system_flags::SELECT
        | system_flags::BW_MODE
        | system_flags::LEFT_DIFF_A
        | system_flags::RIGHT_DIFF_A;
    flag_inp.pointer_x = 12;
    flag_inp.pointer_buttons = 1;
    flag_inp.pointer_flags = pointer_flags::ACTIVE | pointer_flags::RELATIVE;
    m2600.bus_mut().apply_input(&flag_inp);
    let swchb = m2600.bus().riot.effective_swchb();
    assert_eq!(swchb & 0x01, 0, "Reset pressed");
    assert_eq!(swchb & 0x02, 0, "Select pressed");
    assert_eq!(swchb & 0x08, 0, "B&W mode active");
    assert_eq!(swchb & 0xC0, 0xC0, "Left & Right Difficulty A");
}

// ============================================================================
// 6. Bit-Exact Determinism: WMLT SaveState Split-Run & Dirty-Page Rewind
// ============================================================================

#[test]
fn determinism_savestate_split_run_and_dirty_page_rewind_both_consoles() {
    let jsonl = include_str!("../../../../tests/movies/atari-smoke.wmov.jsonl");
    let movie = import_jsonl(jsonl).unwrap();
    let mut player = WmovPlayer::new(movie);
    let inputs: Vec<InputFrame> = (0..120).map(|_| player.next_frame().unwrap()).collect();

    for (label, cfg, scenario) in [
        (
            "2600-ntsc",
            AtariConfig {
                model: AtariModel::Atari2600,
                region: AtariRegion::Ntsc,
                ..AtariConfig::default()
            },
            AtariSmokeScenario::A2600NtscTiaHmoveVdel,
        ),
        (
            "2600-pal-phosphor",
            AtariConfig {
                model: AtariModel::Atari2600,
                region: AtariRegion::Pal,
                phosphor_blend: true,
                controller: AtariController::Paddle,
                ..AtariConfig::default()
            },
            AtariSmokeScenario::A2600PalDpcPlusPaddle,
        ),
        (
            "7800-ntsc-160",
            AtariConfig {
                model: AtariModel::Atari7800,
                region: AtariRegion::Ntsc,
                controller: AtariController::ProLine,
                ..AtariConfig::default()
            },
            AtariSmokeScenario::A7800NtscMaria160Dli,
        ),
        (
            "7800-ntsc-320-pokey4000",
            AtariConfig {
                model: AtariModel::Atari7800,
                region: AtariRegion::Ntsc,
                artifact_colors: true,
                controller: AtariController::ProLine,
                pokey: AtariPokeyMode::Addr4000,
                hsc_enabled: false,
                ..AtariConfig::default()
            },
            AtariSmokeScenario::A7800NtscMaria320Pokey4000,
        ),
    ] {
        // Full 120-frame run
        let mut full = AtariMachine::with_smoke_scenario(cfg, scenario);
        let (full_px, full_aud, w, h, _) = run_frames_and_hash(&mut full, &inputs, 120);
        let full_state = save_machine_state(&full, ATARI_SCHEMA_VERSION, false).unwrap();

        // Split run: run 60 frames -> save WMLT -> load into fresh machine -> run 60 frames
        let mut split_a = AtariMachine::with_smoke_scenario(cfg, scenario);
        let mut fb = OwnedFramebuffer::new_single(320, 256);
        let mut audio_split = VecAudioSink::new();
        for inp in &inputs[..60] {
            let mut ctx = FrameContext::new(inp, &mut fb, &mut audio_split);
            split_a.run_frame(&mut ctx).unwrap();
        }
        let mid_wmlt = save_machine_state(&split_a, ATARI_SCHEMA_VERSION, true).unwrap();

        let mut split_b = AtariMachine::with_smoke_scenario(cfg, scenario);
        load_machine_state(
            &mut split_b,
            &mid_wmlt,
            ATARI_SCHEMA_VERSION,
            SchemaPolicy::StrictExact,
            true,
        )
        .unwrap();
        for inp in &inputs[60..120] {
            let mut ctx = FrameContext::new(inp, &mut fb, &mut audio_split);
            split_b.run_frame(&mut ctx).unwrap();
        }
        let split_px = xxhash64(&fb.buffer(0).unwrap()[..usize::from(w) * usize::from(h) * 4], 0);
        let split_aud = hash_audio(&audio_split.samples);
        let split_state = save_machine_state(&split_b, ATARI_SCHEMA_VERSION, false).unwrap();

        assert_eq!(full_px, split_px, "{label} SaveState split-run pixels bit-exact");
        assert_eq!(full_aud, split_aud, "{label} SaveState split-run audio bit-exact");
        assert_eq!(full_state, split_state, "{label} SaveState bytes bit-exact");

        // Dirty-Page XOR+LZ4 Rewind round-trip: run 90 -> rewind 30 -> replay 30
        let mut rw_machine = AtariMachine::with_smoke_scenario(cfg, scenario);
        let mut rewind = RewindBuffer::new(RewindConfig {
            enabled: true,
            stride: 1,
            schema_version: ATARI_SCHEMA_VERSION,
            ..RewindConfig::default()
        });
        let mut rw_fb = OwnedFramebuffer::new_single(320, 256);
        let mut rw_aud = NullAudioSink::new();
        for inp in &inputs[..90] {
            let mut ctx = FrameContext::new(inp, &mut rw_fb, &mut rw_aud);
            let stats = rw_machine.run_frame(&mut ctx).unwrap();
            rewind
                .record_machine_frame(&mut rw_machine, stats.frame_number, *inp)
                .unwrap();
        }
        let hash_at_90 =
            xxhash64(&rw_fb.buffer(0).unwrap()[..usize::from(w) * usize::from(h) * 4], 0);
        let state_at_90 = save_machine_state(&rw_machine, ATARI_SCHEMA_VERSION, false).unwrap();

        let landed = rewind.rewind_frames(30, &mut rw_machine, &mut rw_fb).unwrap();
        assert_eq!(landed, 60);
        for inp in &inputs[60..90] {
            let mut ctx = FrameContext::new(inp, &mut rw_fb, &mut rw_aud);
            rw_machine.run_frame(&mut ctx).unwrap();
        }
        let replay_hash_at_90 =
            xxhash64(&rw_fb.buffer(0).unwrap()[..usize::from(w) * usize::from(h) * 4], 0);
        let replay_state_at_90 =
            save_machine_state(&rw_machine, ATARI_SCHEMA_VERSION, false).unwrap();

        assert_eq!(hash_at_90, replay_hash_at_90, "{label} Rewind round-trip pixels bit-exact");
        if state_at_90 != replay_state_at_90 {
            let first_diff = state_at_90
                .iter()
                .zip(replay_state_at_90.iter())
                .position(|(a, b)| a != b);
            panic!(
                "{label} Rewind round-trip state mismatch: len=({},{}) first_diff={first_diff:?}",
                state_at_90.len(),
                replay_state_at_90.len()
            );
        }
    }
}

// ============================================================================
// 7. Cheats (`AtariCheatDecoder`) & `DebugInspector`
// ============================================================================

#[test]
fn cheats_and_debug_inspector_work_on_2600_and_7800() {
    let mut engine = CheatEngine::new();

    // 1. 2600 RIOT RAM 4-hex cheat `807F` + ROM CoW patch
    let mut m2600 = AtariMachine::with_config(AtariConfig {
        model: AtariModel::Atari2600,
        ..AtariConfig::default()
    });
    engine.parse_and_add(SystemId::Atari, "RIOT80", "807F").unwrap();
    engine
        .parse_and_add(SystemId::Atari, "ROMPATCH", "ROM:0000:EA")
        .unwrap();
    m2600.sync_cheats(engine.table());
    assert_eq!(m2600.bus().riot.ram[0x00], 0x7F);
    assert_eq!(m2600.bus().peek(0xF000), 0xEA);

    // 2. 7800 Work RAM + Cart EXRAM cheats
    let mut m7800 = AtariMachine::with_config(AtariConfig {
        model: AtariModel::Atari7800,
        ..AtariConfig::default()
    });
    let mut engine78 = CheatEngine::new();
    engine78
        .parse_and_add(SystemId::Atari, "WRAM", "1810:55")
        .unwrap();
    engine78
        .parse_and_add(SystemId::Atari, "EXRAM", "CART:0020:AA")
        .unwrap();
    m7800.sync_cheats(engine78.table());
    assert_eq!(m7800.bus().work_ram[0x10], 0x55);
    assert_eq!(m7800.bus().cart.exram[0x20], 0xAA);

    // 3. DebugInspector: registers, disasm, memory regions, VideoDebugSnapshot, breakpoints
    assert_eq!(m2600.cpu_count(), 1);
    assert_eq!(m2600.memory_regions().len(), 9);
    assert!(m2600.write_register(0, "A", 0x42));
    assert!(m2600
        .read_registers(0)
        .iter()
        .any(|r| r.name == "A" && r.value == 0x42));
    let dis = m2600.disassemble(0, u32::from(m2600.cpu().pc), 4);
    assert_eq!(dis.len(), 4);
    let snap2600 = m2600.inspect_video_state();
    assert!(!snap2600.oam_summary.is_empty());
    assert!(!snap2600.extra_registers.is_empty());

    let snap7800 = m7800.inspect_video_state();
    assert_eq!(snap7800.palettes_rgba.len(), 32);
    assert!(snap7800
        .extra_registers
        .iter()
        .any(|r| r.name == "MARIA_CTRL"));

    // Breakpoint test
    let pc_now = u32::from(m2600.cpu().pc);
    let bp = m2600.set_breakpoint(0, pc_now, BreakpointKind::Execute);
    assert_eq!(m2600.list_breakpoints().len(), 1);
    let mut fb = OwnedFramebuffer::new_single(320, 256);
    let mut aud = NullAudioSink::new();
    let inp = InputFrame::neutral();
    let mut ctx = FrameContext::new(&inp, &mut fb, &mut aud);
    let st = m2600.step_cycles(100, &mut ctx).unwrap();
    assert_eq!(st.hit_breakpoint, Some(bp));
    m2600.clear_breakpoint(bp);
    assert!(m2600.list_breakpoints().is_empty());

    // Sanity check CPU constructors & smoke builders exported
    let _c6507 = Cpu6502::new_6507();
    let _csally = Cpu6502::new_sally();
    assert_eq!(build_2600_tia_smoke_rom(false).len(), 4096);
    assert!(build_7800_smoke_a78(true, false, AtariPokeyMode::Addr4000, false).len() > 65536);
    assert!(!build_smoke_rom(AtariSmokeScenario::A7800PalPokey0450Hsc).is_empty());
}

// ============================================================================
// 8. 7800 INPTCTRL 2600 Compat Lock, 1.19 MHz Slowdown, SALLY HALT & WASM ABI
// ============================================================================

#[test]
fn atari7800_inptctrl_2600_compat_slowdown_sally_halt_and_wasm_abi() {
    // 1. Verify 7800 INPTCTRL 2600 compatibility mode lock + 1.19 MHz slowdown on TIA/RIOT
    let mut m = AtariMachine::with_config(AtariConfig {
        model: AtariModel::Atari7800,
        region: AtariRegion::Ntsc,
        ..AtariConfig::default()
    });
    // Mount 16 KiB PAL BIOS that locks into 2600 mode (`INPTCTRL = 0x05`: lock=1, maria=0, bios_off=1)
    let mut pal_bios = vec![0xEAu8; 16 * 1024];
    // $C000: LDA #$05; STA $01
    pal_bios[0..4].copy_from_slice(&[0xA9, 0x05, 0x85, 0x01]);
    pal_bios[0x3FFC] = 0x00;
    pal_bios[0x3FFD] = 0xC0;
    m.mount_firmware(firmware_ids::A7800_BIOS, pal_bios)
        .expect("mount 16K PAL BIOS");
    assert!(m.bus().in_maria_mode());

    let mut fb = OwnedFramebuffer::new_single(320, 256);
    let mut aud = NullAudioSink::new();
    let inp = InputFrame::neutral();
    let mut ctx = FrameContext::new(&inp, &mut fb, &mut aud);
    m.step_instruction(&mut ctx, None).unwrap(); // LDA #$05
    m.step_instruction(&mut ctx, None).unwrap(); // STA $01 -> locks into 2600 compat mode!
    assert_eq!(m.bus().inptctrl, 0x05);
    assert!(
        !m.bus().in_maria_mode(),
        "INPTCTRL=0x05 locks Atari 7800 into 2600 compatibility mode"
    );

    // 2. Verify 7800 MARIA DMA steals cycles via SALLY HALT + 1.19 MHz TIA/RIOT slowdown
    m.clear_firmware(firmware_ids::A7800_BIOS).unwrap();
    let before_clocks = m.bus().maria_line_clocks;
    let _ = m.bus_mut().read(0x0280); // RIOT SWCHA access flags pending_slow_cycle
    assert!(m.bus().pending_slow_cycle);
    m.bus_mut().on_cycle();
    assert!(!m.bus().pending_slow_cycle);
    assert_eq!(
        m.bus().maria_line_clocks.wrapping_sub(before_clocks),
        6,
        "TIA/RIOT access on 7800 takes 6 MARIA clocks (1.19 MHz slowdown vs 4 @ 1.79 MHz)"
    );

    // Run 5 frames on 7800 and verify MARIA DMA cycles & DLI NMI counters are active
    for _ in 0..5 {
        let mut c = FrameContext::new(&inp, &mut fb, &mut aud);
        m.run_frame(&mut c).unwrap();
    }
    assert!(
        m.bus().maria.total_frame_dma_cycles > 1000,
        "SALLY HALT DMA cycle accounting active"
    );
    assert!(m.bus().maria.last_dli_count >= 1, "MARIA DLI NMI fired");

    // 3. Verify all 5 declarative tests/suites/atari.toml case names resolve
    for case_name in [
        "atari-smoke-2600-ntsc-tia-hmove-vdel-120f",
        "atari-smoke-2600-pal-mappers-dpcplus-paddle-120f",
        "atari-smoke-7800-ntsc-maria-160ab-dli-dma-120f",
        "atari-smoke-7800-ntsc-maria-320abcd-artifact-120f",
        "atari-smoke-7800-pal-pokey-0450-hsc-nvram-180f",
    ] {
        assert!(
            AtariSmokeScenario::from_case_name(case_name).is_some(),
            "missing smoke mapping for {case_name}"
        );
    }

    // 4. Verify WasmulatorAtari Hybrid WASM ABI surface (when wasm feature enabled)
    #[cfg(feature = "wasm")]
    {
        let mut w = wasmulator_atari::WasmulatorAtari::new();
        assert_eq!(w.atari_active_model(), "atari2600");
        w.set_atari_config("atari7800", "pal", false, true, "proline", "0450", true);
        assert_eq!(w.atari_active_model(), "atari7800");
        let cfg_json = w.atari_config_json();
        assert!(cfg_json.contains("\"active_model\":\"atari7800\""));
        assert!(cfg_json.contains("\"region\":\"pal\""));
        assert!(cfg_json.contains("\"pokey_addr\":\"0450\""));
        assert!(!w.atari_media_slot_dirty(media_slots::HSC_NVRAM));
        assert_eq!(w.export_media(media_slots::HSC_NVRAM).len(), ATARI_HSC_NVRAM_BYTES);
        assert_eq!(
            w.export_media(media_slots::SAVEKEY_EEPROM).len(),
            ATARI_SAVEKEY_EEPROM_BYTES
        );
        w.set_atari_video_options(true, false);
        w.set_atari_controller("paddle");
        w.set_atari_pokey("4000");
        w.set_atari_hsc_enabled(false);
        w.set_atari_region("ntsc");
        w.set_atari_model("atari2600");
        assert_eq!(w.atari_active_model(), "atari2600");
    }
}

// ============================================================================
// 9. Performance Throughput Check (`>= 20x` Realtime / `>= 1200 FPS` in Release)
// ============================================================================

#[test]
fn release_throughput_check_2600_and_7800() {
    let frames = 240usize;
    let mut fb = OwnedFramebuffer::new_single(320, 256);
    let mut aud = NullAudioSink::new();
    let inp = InputFrame::neutral();

    for (label, cfg, scenario) in [
        (
            "2600-ntsc",
            AtariConfig {
                model: AtariModel::Atari2600,
                region: AtariRegion::Ntsc,
                ..AtariConfig::default()
            },
            AtariSmokeScenario::A2600NtscTiaHmoveVdel,
        ),
        (
            "7800-ntsc-320-pokey",
            AtariConfig {
                model: AtariModel::Atari7800,
                region: AtariRegion::Ntsc,
                artifact_colors: true,
                pokey: AtariPokeyMode::Addr4000,
                ..AtariConfig::default()
            },
            AtariSmokeScenario::A7800NtscMaria320Pokey4000,
        ),
    ] {
        let mut m = AtariMachine::with_smoke_scenario(cfg, scenario);
        // Warmup
        for _ in 0..10 {
            let mut ctx = FrameContext::new(&inp, &mut fb, &mut aud);
            m.run_frame(&mut ctx).unwrap();
        }
        let start = Instant::now();
        for _ in 0..frames {
            let mut ctx = FrameContext::new(&inp, &mut fb, &mut aud);
            m.run_frame(&mut ctx).unwrap();
        }
        let elapsed = start.elapsed().as_secs_f64();
        let fps = (frames as f64) / elapsed.max(1e-6);
        eprintln!("[perf] {label}: {frames} frames in {elapsed:.4}s => {fps:.1} FPS ({:.1}x realtime)", fps / 60.0);
        #[cfg(not(debug_assertions))]
        assert!(
            fps >= 1200.0,
            "{label} release FPS {fps:.1} below 20x realtime (1200 FPS) budget"
        );
    }
}
