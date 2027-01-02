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

    // Strobe all 5 objects during HBlank so they all overlap near x=2..10 on the next scanline
    // (real TIA suppresses main copy on the strobe line and renders it cleanly on the next line).
    tia.write(tia_wreg::RESP0, 0);
    tia.write(tia_wreg::RESP1, 0);
    tia.write(tia_wreg::RESM0, 0);
    tia.write(tia_wreg::RESM1, 0);
    tia.write(tia_wreg::RESBL, 0);
    tia.write(tia_wreg::CXCLR, 0);

    // Step 2 complete scanlines (strobe line + rendering line)
    for _ in 0..(76 * 2) {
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

    // Test normal HMOVE at cycle 3 (hc=9 -> sets hmove_blank comb & shifts +8 right for HM=0x80)
    tia.p0.reset_to(123); // screen_x = (163 - 123) = 40
    assert_eq!(tia.p0_screen_x(), 40);
    tia.horiz_clock = 9;
    tia.write(tia_wreg::HMP0, 0x80); // -8 -> +8 right
    tia.write(tia_wreg::HMOVE, 0);
    // Step through HBlank to hc=72 -> comb must be latched!
    for _ in 0..21 {
        tia.step_cpu_cycle();
    }
    assert!(tia.hmove_blank, "normal HMOVE enables 8-clock left comb");
    // Finish scanline (remaining 52 CPU cycles)
    for _ in 0..52 {
        tia.step_cpu_cycle();
    }
    assert_eq!(tia.horiz_clock, 0);
    assert_eq!(tia.p0_screen_x(), 48);

    // Test early HMOVE at cycle 73 (hc=219 -> NO comb, extra +8 left bias for HM=0x00)
    // Start at hc=0 with P0 at screen_x=40 (counter=123), step 73 CPU cycles to hc=219,
    // then strobe HMOVE!
    tia.p0.reset_to(123); // screen_x = 40 at hc=0
    tia.horiz_clock = 0;
    for _ in 0..73 {
        tia.step_cpu_cycle();
    }
    assert_eq!(tia.horiz_clock, 219);
    tia.write(tia_wreg::HMP0, 0x00); // hm=0 -> early HMOVE shifts left by 8
    tia.write(tia_wreg::HMOVE, 0);
    // Step 3 cycles to wrap to hc=0, then 23 cycles into HBlank (hc=69)
    for _ in 0..26 {
        tia.step_cpu_cycle();
    }
    assert!(!tia.hmove_blank, "early HMOVE suppresses left-edge comb");
    // Finish rest of scanline (53 cycles)
    for _ in 0..53 {
        tia.step_cpu_cycle();
    }
    assert_eq!(tia.horiz_clock, 0);
    assert_eq!(tia.p0_screen_x(), 32);

    // Verify RESMP0 locks M0 to P0 on beam pass (NOT immediately on write!)
    tia.write(tia_wreg::NUSIZ0, 0x05); // 2x player
    tia.m0.reset_to(10); // arbitrary distant position
    let before_lock = tia.m0_screen_x();
    tia.write(tia_wreg::RESMP0, 0x02);
    assert_eq!(
        tia.m0_screen_x(),
        before_lock,
        "RESMP0 must not teleport M0 before beam passes P0"
    );
    // Step 2 scanlines so beam passes P0's main copy and locks M0
    for _ in 0..(76 * 2) {
        tia.step_cpu_cycle();
    }
    assert_eq!(tia.m0_screen_x(), (tia.p0_screen_x() + 6) % 160);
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

    // 2. Verify 7800 MARIA DMA steals cycles via SALLY HALT + immediate 1.19 MHz TIA/RIOT slowdown
    m.clear_firmware(firmware_ids::A7800_BIOS).unwrap();
    let before_clocks = m.bus().maria_line_clocks;
    m.bus_mut().on_cycle(); // base 4 MARIA clocks
    let _ = m.bus_mut().read(0x0280); // RIOT SWCHA access immediately adds +2 MARIA clocks on THIS cycle!
    assert_eq!(
        m.bus().maria_line_clocks.wrapping_sub(before_clocks),
        6,
        "TIA/RIOT access on 7800 takes 6 MARIA clocks immediately on that cycle (1.19 MHz vs 4 @ 1.79 MHz)"
    );
    // Next cycle (ROM access) takes only 4 MARIA clocks (no penalty leak!)
    let before_fast = m.bus().maria_line_clocks;
    m.bus_mut().on_cycle();
    let _ = m.bus_mut().read(0xC000);
    assert_eq!(m.bus().maria_line_clocks.wrapping_sub(before_fast), 4);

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

// ============================================================================
// 10. Phase 21 Real-Hardware QA Regression Suite (ATR-01 .. ATR-21 + P21C-04/06)
// ============================================================================

#[test]
fn atr01_wsync_exact_hc9_cycle74_75_pf_delay_and_maria_wsync() {
    // 1. STA WSYNC; STA HMOVE lands at exact hc == 9; cycle-75 WSYNC stalls 0 cycles; cycle-74 stalls 1 cycle.
    let mut m = AtariMachine::with_config(AtariConfig {
        model: AtariModel::Atari2600,
        region: AtariRegion::Ntsc,
        ..AtariConfig::default()
    });
    let mut rom = vec![0xEAu8; 4096];
    // $F000: STA $02 (WSYNC); STA $2A (HMOVE); JMP $F000
    let prog = [0x85, 0x02, 0x85, 0x2A, 0x4C, 0x00, 0xF0];
    rom[..prog.len()].copy_from_slice(&prog);
    rom[0x0FFC] = 0x00;
    rom[0x0FFD] = 0xF0;
    m.mount_media(
        media_slots::CARTRIDGE,
        Box::new(MemoryBlockStorage::new_read_only(rom)),
    )
    .unwrap();

    let mut fb = OwnedFramebuffer::new_single(320, 256);
    let mut aud = NullAudioSink::new();
    let inp = InputFrame::neutral();
    let mut ctx = FrameContext::new(&inp, &mut fb, &mut aud);

    m.step_instruction(&mut ctx, None).unwrap(); // STA WSYNC
    assert!(m.bus().tia.wsync_halt);
    m.step_instruction(&mut ctx, None).unwrap(); // STA HMOVE -> stalls until hc=0, executes 3 cycles -> hc==9!
    assert_eq!(
        m.bus().tia.horiz_clock, 9,
        "STA WSYNC; STA HMOVE must complete at exact hc == 9"
    );

    // Cycle-75 STA WSYNC (write finishes at hc == 0 -> stalls 0 cycles!)
    m.bus_mut().tia.horiz_clock = 228 - 9; // 3 cycles before wrap -> write hits hc==0
    m.bus_mut().tia.wsync_halt = false;
    m.write_register(0, "PC", 0xF000);
    let s_wsync_75 = m.step_instruction(&mut ctx, None).unwrap();
    assert_eq!(s_wsync_75.cycles_executed, 3);
    assert_eq!(m.bus().tia.horiz_clock, 0);
    assert!(!m.bus().tia.wsync_halt, "cycle-75 STA WSYNC must not halt");
    let s_next_75 = m.step_instruction(&mut ctx, None).unwrap();
    assert_eq!(
        s_next_75.cycles_executed, 3,
        "cycle-75 STA WSYNC must stall 0 cycles"
    );
    assert_eq!(m.bus().tia.horiz_clock, 9);

    // Cycle-74 STA WSYNC (write finishes at hc == 225 -> stalls exactly 1 cycle!)
    m.bus_mut().tia.horiz_clock = 225 - 9; // 3 cycles before hc=225 -> write hits hc=225
    m.bus_mut().tia.wsync_halt = false;
    m.write_register(0, "PC", 0xF000);
    let s_wsync_74 = m.step_instruction(&mut ctx, None).unwrap();
    assert_eq!(s_wsync_74.cycles_executed, 3);
    assert_eq!(m.bus().tia.horiz_clock, 225);
    assert!(m.bus().tia.wsync_halt, "cycle-74 STA WSYNC must halt");
    let s_next_74 = m.step_instruction(&mut ctx, None).unwrap();
    assert_eq!(
        s_next_74.cycles_executed, 4,
        "cycle-74 STA WSYNC must stall 1 cycle (+ 3 cycles of STA HMOVE = 4)"
    );
    assert_eq!(m.bus().tia.horiz_clock, 9);

    // 2. Cycle-48 asymmetric reflected PF2 write preserves left x=76..=79 and updates right x=80..=83!
    let mut tia = Tia::new(AtariRegion::Ntsc);
    tia.scanline = 22; // maps to row 0 (top_crop = 22)
    tia.write(tia_wreg::VBLANK, 0x00);
    tia.write(tia_wreg::CTRLPF, 0x01); // reflected playfield
    tia.write(tia_wreg::COLUBK, 0x00);
    tia.write(tia_wreg::COLUPF, 0x46);
    tia.write(tia_wreg::PF2, 0xFF); // left PF2 solid
    // Step 48 CPU cycles (hc: 0 -> 144)
    for _ in 0..48 {
        tia.step_cpu_cycle();
    }
    assert_eq!(tia.horiz_clock, 144);
    // Cycle-48 right PF2 write clears PF2 to 0x00!
    tia.write(tia_wreg::PF2, 0x00);
    // Finish remaining 28 CPU cycles of scanline
    for _ in 0..28 {
        tia.step_cpu_cycle();
    }
    for x in 76..=79 {
        assert_eq!(
            tia.fb_indices[x],
            0x46 >> 1,
            "cycle-48 PF2 write must preserve left PF2 pixel x={x}"
        );
    }
    for x in 80..=83 {
        assert_eq!(
            tia.fb_indices[x], 0x00,
            "cycle-48 PF2 write must update right PF2 pixel x={x}"
        );
    }

    // 3. 7800 MARIA WSYNC clears on the cycle AFTER line wrap when halt_cycles == 0
    let mut m78 = AtariMachine::with_config(AtariConfig {
        model: AtariModel::Atari7800,
        region: AtariRegion::Ntsc,
        ..AtariConfig::default()
    });
    let mut rom78 = vec![0xEAu8; 32 * 1024];
    // $C000: LDA #$60; STA $3C (DMA off -> halt_cycles == 0); STA $24 (WSYNC); NOP; JMP $C000
    let p78 = [0xA9, 0x60, 0x85, 0x3C, 0x85, 0x24, 0xEA, 0x4C, 0x00, 0xC0];
    rom78[0x4000..0x4000 + p78.len()].copy_from_slice(&p78);
    rom78[0x7FFC] = 0x00;
    rom78[0x7FFD] = 0xC0;
    let hdr = A78Header::encode_v3("WSYNC78", 32 * 1024, 0, false, false, false);
    let mut img = hdr.to_vec();
    img.extend_from_slice(&rom78);
    m78.mount_media(
        media_slots::CARTRIDGE,
        Box::new(MemoryBlockStorage::new_read_only(img)),
    )
    .unwrap();
    let mut ctx78 = FrameContext::new(&inp, &mut fb, &mut aud);
    m78.step_instruction(&mut ctx78, None).unwrap(); // LDA #$60
    m78.step_instruction(&mut ctx78, None).unwrap(); // STA $3C (DMA off)
    m78.step_instruction(&mut ctx78, None).unwrap(); // STA $24 (WSYNC)
    assert!(m78.bus().maria.wsync_halt);
    let line_before = m78.bus().maria.scanline;
    let s_nop = m78.step_instruction(&mut ctx78, None).unwrap(); // NOP resumes cycle AFTER wrap!
    assert_eq!(m78.bus().maria.scanline, line_before + 1);
    assert!(!m78.bus().maria.wsync_halt);
    // After resuming on cycle 0 of new line, 2-cycle NOP advances 8 clocks past wrap
    assert!(
        m78.bus().maria_line_clocks >= 8 && s_nop.cycles_executed > 2,
        "MARIA WSYNC must resume on cycle after wrap (clocks={}, cyc={})",
        m78.bus().maria_line_clocks,
        s_nop.cycles_executed
    );
}

#[test]
fn atr02_tia_audio_poly5_div31_div15_5_div93_and_unipolar_pcm() {
    // 1. AUDC=6 & AUDC=A: exact period 31, exactly 2 transitions (13H/18L duty)
    for audc in [0x06u8, 0x0Au8] {
        let mut ch = wasmulator_atari::TiaAudioChannel::new();
        ch.audc = audc;
        ch.audf = 0;
        ch.audv = 12;
        // Align past startup
        for _ in 0..31 {
            ch.tick();
        }
        let mut bits = Vec::with_capacity(31);
        for _ in 0..31 {
            ch.tick();
            bits.push(ch.out_bit);
        }
        let transitions = (0..31).filter(|&i| bits[i] != bits[(i + 1) % 31]).count();
        let highs = bits.iter().filter(|&&b| b).count();
        let lows = 31 - highs;
        assert_eq!(transitions, 2, "AUDC={audc:#X} must have exactly 2 transitions/31 ticks");
        assert!(
            (highs == 13 && lows == 18) || (highs == 18 && lows == 13),
            "AUDC={audc:#X} must have 13/18 duty, got {highs}/{lows}"
        );
    }

    // 2. AUDC=2: clocks poly4 exactly 2 times per 31 ticks (spaced 15/16 clocks apart)
    let mut ch2 = wasmulator_atari::TiaAudioChannel::new();
    ch2.audc = 0x02;
    ch2.audf = 0;
    ch2.audv = 12;
    let mut poly4_clocks = Vec::new();
    for i in 0..62usize {
        let prev_p4 = ch2.poly4;
        ch2.tick();
        if ch2.poly4 != prev_p4 {
            poly4_clocks.push(i);
        }
    }
    assert_eq!(poly4_clocks.len(), 4, "AUDC=2 must clock poly4 twice per 31 ticks");
    let d0 = poly4_clocks[1] - poly4_clocks[0];
    let d1 = poly4_clocks[2] - poly4_clocks[1];
    assert!(
        (d0 == 15 && d1 == 16) || (d0 == 16 && d1 == 15),
        "AUDC=2 poly4 clock spacings must be 15/16, got {d0}/{d1}"
    );

    // 3. AUDC=E (Div-93): clocks div6 on the 2 div-31 pulses (~50% duty: 44/49 or 49/44)
    let mut che = wasmulator_atari::TiaAudioChannel::new();
    che.audc = 0x0E;
    che.audf = 0;
    che.audv = 12;
    for _ in 0..93 {
        che.tick();
    }
    let mut e_highs = 0usize;
    for _ in 0..93 {
        che.tick();
        if che.out_bit {
            e_highs += 1;
        }
    }
    assert!(
        e_highs == 44 || e_highs == 49,
        "AUDC=E div-93 must be ~50% duty (44 or 49 of 93), got {e_highs}"
    );

    // 4. Unipolar DAC: AUDC=0 PCM peak-to-peak matches AUDC=4 pure tone (0..15)
    let mut ch_pcm = wasmulator_atari::TiaAudioChannel::new();
    ch_pcm.audc = 0x00;
    ch_pcm.audv = 0;
    let pcm_min = ch_pcm.sample_level();
    ch_pcm.audv = 15;
    let pcm_max = ch_pcm.sample_level();

    let mut ch_sq = wasmulator_atari::TiaAudioChannel::new();
    ch_sq.audc = 0x04;
    ch_sq.audf = 0;
    ch_sq.audv = 15;
    ch_sq.tick();
    let sq_a = ch_sq.sample_level();
    ch_sq.tick();
    let sq_b = ch_sq.sample_level();
    assert_eq!((pcm_min, pcm_max), (0, 15));
    assert_eq!(sq_a.min(sq_b), 0);
    assert_eq!(sq_a.max(sq_b), 15);
}

#[test]
fn atr03_tia_hmec_cycle3_15_40_73_74_75_and_cosmic_ark_hmclr_starfield() {
    let run_hmove_case = |hmove_cycle: usize, hm_val: u8| -> (u8, bool) {
        let mut tia = Tia::new(AtariRegion::Ntsc);
        tia.scanline = 22;
        tia.write(tia_wreg::VBLANK, 0x00);
        tia.write(tia_wreg::COLUBK, 0x44);
        tia.p0.reset_to(123); // screen_x = 40 at hc = 0
        tia.write(tia_wreg::HMP0, hm_val);

        for _ in 0..hmove_cycle {
            tia.step_cpu_cycle();
        }
        tia.write(tia_wreg::HMOVE, 0);

        // Step through the rest of this line + 1 full scanline so any early-HMOVE completes
        let rem = 76 - hmove_cycle;
        let mut saw_comb_on_line0 = false;
        for c in 0..rem {
            tia.step_cpu_cycle();
            if hmove_cycle + c + 1 == 24 && tia.hmove_blank {
                saw_comb_on_line0 = true;
            }
        }
        let mut saw_comb_on_line1 = false;
        for c in 0..76 {
            tia.step_cpu_cycle();
            if c == 23 && tia.hmove_blank {
                saw_comb_on_line1 = true;
            }
        }
        (tia.p0_screen_x(), saw_comb_on_line0 || saw_comb_on_line1)
    };

    // Cycle 3: comb + full -8..+7
    assert_eq!(run_hmove_case(3, 0x80), (48, true));
    assert_eq!(run_hmove_case(3, 0x00), (40, true));
    assert_eq!(run_hmove_case(3, 0x70), (33, true));

    // Cycle 15: comb + clamped at 6 HMEC pulses (+2 right for HM >= -2, +8 right for HM = -8)
    assert_eq!(run_hmove_case(15, 0x80), (48, true));
    assert_eq!(run_hmove_case(15, 0x00), (42, true));
    assert_eq!(run_hmove_case(15, 0x70), (42, true));

    // Cycle 40 (mid-visible): NO comb, 0 shift for all HM values!
    assert_eq!(run_hmove_case(40, 0x80), (40, false));
    assert_eq!(run_hmove_case(40, 0x00), (40, false));
    assert_eq!(run_hmove_case(40, 0x70), (40, false));

    // Cycle 73 & 74: NO comb, 0..15 left shift!
    for cyc in [73usize, 74usize] {
        assert_eq!(run_hmove_case(cyc, 0x80), (40, false), "cycle {cyc} HM=-8");
        assert_eq!(run_hmove_case(cyc, 0x00), (32, false), "cycle {cyc} HM=0");
        assert_eq!(run_hmove_case(cyc, 0x70), (25, false), "cycle {cyc} HM=+7");
    }

    // Cycle 75: HAS comb, normal -8..+7 shift!
    assert_eq!(run_hmove_case(75, 0x80), (48, true));
    assert_eq!(run_hmove_case(75, 0x00), (40, true));
    assert_eq!(run_hmove_case(75, 0x70), (33, true));

    // Cosmic Ark post-HMOVE HMCLR starfield quirk:
    // HMM1 = 0x70, HMOVE at cycle 3, then HMCLR at cycle 18 (after hm_counter passed 8) ->
    // M1 stays permanently armed and shifts 17 pixels left every subsequent scanline!
    let mut tia = Tia::new(AtariRegion::Ntsc);
    tia.m1.reset_to(102); // screen_x = (162 - 102) = 60
    assert_eq!(tia.m1_screen_x(), 60);
    tia.write(tia_wreg::HMM1, 0x70);
    for _ in 0..3 {
        tia.step_cpu_cycle();
    }
    tia.write(tia_wreg::HMOVE, 0);
    for _ in 0..15 {
        tia.step_cpu_cycle(); // now at cycle 18 (hc = 54)
    }
    tia.write(tia_wreg::HMCLR, 0);
    for _ in 0..(76 - 18) {
        tia.step_cpu_cycle();
    }
    assert_ne!(
        tia.hm_active_mask & 0x08,
        0,
        "post-HMOVE HMCLR must leave M1 HMEC latch stuck active"
    );
    let x_after_line0 = tia.m1_screen_x();
    for _ in 0..76 {
        tia.step_cpu_cycle();
    }
    let x_after_line1 = tia.m1_screen_x();
    assert_eq!(
        x_after_line1,
        (i16::from(x_after_line0) - 17).rem_euclid(160) as u8,
        "Cosmic Ark starfield must shift M1 by 17 pixels left per scanline"
    );
    // Writing HMM1=0x70 (target 15 == hm_counter 15) disarms the starfield!
    tia.write(tia_wreg::HMM1, 0x70);
    for _ in 0..76 {
        tia.step_cpu_cycle();
    }
    assert_eq!(tia.hm_active_mask & 0x08, 0);
}

#[test]
fn atr04_tia_counters_resp_suppression_2x4x_delay_midline_nusiz_resmp_and_vblank_collisions() {
    // 1. Same-line RESP0 suppression of main copy + secondary copy still draws
    let mut tia = Tia::new(AtariRegion::Ntsc);
    tia.scanline = 22; // row 0
    tia.write(tia_wreg::VBLANK, 0x00);
    tia.write(tia_wreg::COLUBK, 0x00);
    tia.write(tia_wreg::COLUP0, 0x86);
    tia.write(tia_wreg::NUSIZ0, 0x01); // 2 copies close (+16)
    tia.write(tia_wreg::GRP0, 0xFF);
    // Step to hc = 99 (x = 31) -> strobe RESP0 in visible screen
    for _ in 0..33 {
        tia.step_cpu_cycle();
    }
    assert_eq!(tia.horiz_clock, 99);
    tia.write(tia_wreg::RESP0, 0);
    // Finish strobe scanline (row 0) + render next scanline (row 1)
    for _ in 0..(76 - 33) {
        tia.step_cpu_cycle();
    }
    for _ in 0..76 {
        tia.step_cpu_cycle();
    }
    let p0_col = 0x86 >> 1;
    // Row 0 (strobe line): main copy at x=36..43 MUST be suppressed!
    for x in 36..44 {
        assert_eq!(
            tia.fb_indices[x], 0,
            "main copy on strobe scanline must be suppressed at x={x}"
        );
    }
    // Row 0 (strobe line): secondary close copy at x=52..59 (31+5+16=52) MUST draw!
    for x in 52..60 {
        assert_eq!(
            tia.fb_indices[x], p0_col,
            "secondary NUSIZ copy must draw on strobe scanline at x={x}"
        );
    }
    // Row 1 (next line): BOTH main copy (36..43) AND secondary copy (52..59) draw!
    for x in 36..44 {
        assert_eq!(tia.fb_indices[160 + x], p0_col, "next line main copy x={x}");
    }
    for x in 52..60 {
        assert_eq!(tia.fb_indices[160 + x], p0_col, "next line copy 1 x={x}");
    }

    // 2. 2x/4x +1 clock startup delay (HBlank RESP0 -> x=3 for 1x, x=4 for 2x/4x)
    for (nusiz, exp_x) in [(0x00u8, 3usize), (0x05u8, 4usize), (0x07u8, 4usize)] {
        let mut t = Tia::new(AtariRegion::Ntsc);
        t.scanline = 22;
        t.write(tia_wreg::VBLANK, 0x00);
        t.write(tia_wreg::COLUBK, 0x00);
        t.write(tia_wreg::COLUP0, 0xC8);
        t.write(tia_wreg::NUSIZ0, nusiz);
        t.write(tia_wreg::GRP0, 0x80); // leftmost pixel only
        t.write(tia_wreg::RESP0, 0); // HBlank strobe
        for _ in 0..(76 * 2) {
            t.step_cpu_cycle();
        }
        let row1 = &t.fb_indices[160..320];
        let first_x = row1.iter().position(|&c| c == (0xC8 >> 1)).unwrap();
        assert_eq!(first_x, exp_x, "NUSIZ={nusiz:#X} first pixel X");
    }

    // 3. Mid-line NUSIZ write does not abruptly clip an active copy
    let mut t_mid = Tia::new(AtariRegion::Ntsc);
    t_mid.scanline = 22;
    t_mid.write(tia_wreg::VBLANK, 0x00);
    t_mid.write(tia_wreg::COLUBK, 0x00);
    t_mid.write(tia_wreg::COLUP0, 0x48);
    t_mid.write(tia_wreg::NUSIZ0, 0x01); // 2 copies close (main at x=3, copy 1 at x=19..26)
    t_mid.write(tia_wreg::GRP0, 0xFF);
    t_mid.write(tia_wreg::RESP0, 0);
    for _ in 0..76 {
        t_mid.step_cpu_cycle(); // strobe line
    }
    // Step to hc = 90 (x = 22, right in the middle of Copy 1 at x=19..26!)
    for _ in 0..30 {
        t_mid.step_cpu_cycle();
    }
    t_mid.write(tia_wreg::NUSIZ0, 0x00); // disable extra copies mid-copy!
    for _ in 0..(76 - 30) {
        t_mid.step_cpu_cycle();
    }
    for x in 19..27 {
        assert_eq!(
            t_mid.fb_indices[160 + x],
            0x48 >> 1,
            "mid-line NUSIZ change must not clip active Copy 1 at x={x}"
        );
    }

    // 4. Collisions STILL latch during VBLANK (only HBlank inhibits collisions!)
    let mut t_vb = Tia::new(AtariRegion::Ntsc);
    t_vb.scanline = 22;
    t_vb.write(tia_wreg::VBLANK, 0x02); // VBLANK ON!
    t_vb.write(tia_wreg::COLUP0, 0x86);
    t_vb.write(tia_wreg::COLUP1, 0xC6);
    t_vb.write(tia_wreg::GRP0, 0xFF);
    t_vb.write(tia_wreg::GRP1, 0xFF);
    t_vb.write(tia_wreg::RESP0, 0);
    t_vb.write(tia_wreg::RESP1, 0);
    t_vb.write(tia_wreg::CXCLR, 0);
    for _ in 0..(76 * 2) {
        t_vb.step_cpu_cycle();
    }
    assert_eq!(
        t_vb.read(tia_rreg::CXPPMM, 0) & 0x80,
        0x80,
        "P0-P1 collision must latch even during VBLANK"
    );
    assert_eq!(t_vb.fb_indices[160 + 3], 0, "VBLANK still blanks visible video");
}

#[test]
fn atr05_fe_mapper_end_to_end_6507_jsr_rts_bankswitch() {
    // End-to-end MOS 6507 execution of JSR $D100 -> RTS across both Activision FE banks!
    let mut rom = vec![0xEAu8; 8192];
    // Bank 0 ($F020 — bit 5 == 1 in reset vector lo so 6507 power-on T4=$01FE -> T5=$FFFC stays in Bank 0):
    // LDX #$FF; TXS; JSR $D100; STA $80; dummy JSR $F000
    let b0 = [
        0xA2, 0xFF, // LDX #$FF
        0x9A, // TXS (SP = $FF -> JSR pushes $F0 to $01FF, ret_lo to $01FE!)
        0x20, 0x00, 0xD1, // JSR $D100 (target hi = $D1, bit 5 == 0 -> switches to Bank 1!)
        0x85, 0x80, // STA $80
        0x20, 0x00, 0xF0, // dummy JSR $F000 signature for FE auto-detect
    ];
    rom[0x20..0x20 + b0.len()].copy_from_slice(&b0);
    rom[0x0FFC] = 0x20;
    rom[0x0FFD] = 0xF0;

    // Bank 1 ($D100 -> offset 4096 + 0x100): LDA #$42; RTS (returns to $F026 in Bank 0!)
    rom[4096 + 0x100] = 0xA9; // LDA #$42
    rom[4096 + 0x101] = 0x42;
    rom[4096 + 0x102] = 0x60; // RTS
    rom[4096 + 0x0FFC] = 0x20;
    rom[4096 + 0x0FFD] = 0xF0;

    assert_eq!(detect_2600_mapper(&rom), Mapper2600::Fe);

    let mut m = AtariMachine::with_config(AtariConfig {
        model: AtariModel::Atari2600,
        ..AtariConfig::default()
    });
    m.mount_media(
        media_slots::CARTRIDGE,
        Box::new(MemoryBlockStorage::new_read_only(rom)),
    )
    .unwrap();

    let mut fb = OwnedFramebuffer::new_single(320, 256);
    let mut aud = NullAudioSink::new();
    let inp = InputFrame::neutral();
    let mut ctx = FrameContext::new(&inp, &mut fb, &mut aud);

    m.step_instruction(&mut ctx, None).unwrap(); // LDX #$FF
    m.step_instruction(&mut ctx, None).unwrap(); // TXS
    m.step_instruction(&mut ctx, None).unwrap(); // JSR $D100 -> switches to Bank 1!
    assert_eq!(m.bus().cart.bank, 1, "JSR $D100 must switch FE to Bank 1");
    m.step_instruction(&mut ctx, None).unwrap(); // LDA #$42 in Bank 1
    assert_eq!(m.cpu().a, 0x42);
    m.step_instruction(&mut ctx, None).unwrap(); // RTS -> switches back to Bank 0!
    assert_eq!(m.bus().cart.bank, 0, "RTS to $F006 must switch FE back to Bank 0");
    m.step_instruction(&mut ctx, None).unwrap(); // STA $80 in Bank 0
    assert_eq!(m.bus().riot.ram[0], 0x42);
}

#[test]
fn atr06_classic_dpc_music_reload_windowed_bounds_func7_and_dfxhi() {
    let mut rom = vec![0x00u8; 10_240];
    rom[8192 + (2047 - 0x0012)] = 0xAA;
    rom[8192 + (2047 - 0x0011)] = 0xBB;
    rom[8192 + (2047 - 0x0010)] = 0xCC;
    rom[8192 + (2047 - 0x000F)] = 0xDD;

    let mut cart = AtariCartridge::empty();
    cart.load(&rom).unwrap();

    // 1. Music fetcher DF5 reloads from tops[5] on underflow -> exact period = tops + 1 (16 ticks)
    cart.write_2600(0x1045, 15); // DF5TOP = 15
    cart.write_2600(0x104D, 7); // DF5BOT = 7
    cart.write_2600(0x1055, 15); // DF5LOW = 15
    cart.write_2600(0x105D, 0x10); // DF5HI = 0 | music_mode
    let mut samples = Vec::new();
    for _ in 0..48 {
        for _ in 0..60 {
            cart.tick_2600_cycle();
        }
        samples.push(cart.read_2600(0x1005) > 0);
    }
    assert_eq!(&samples[0..16], &samples[16..32], "DF5 period must equal tops+1 (16)");
    assert_eq!(&samples[16..32], &samples[32..48], "DF5 must reload cleanly every 16 ticks");
    assert!(samples[0..16].contains(&true) && samples[0..16].contains(&false));

    // 2. tops == bots 1-row windowed read via DF0DATAW ($1010)
    cart.write_2600(0x1040, 0x10); // DF0TOP = 0x10
    cart.write_2600(0x1048, 0x10); // DF0BOT = 0x10
    cart.write_2600(0x1050, 0x10); // DF0LOW = 0x10
    cart.write_2600(0x1058, 0x00); // DF0HI = 0x00 (clears flags[0]!)
    assert_eq!(cart.dpc.flags[0], 0x00);
    assert_eq!(cart.read_2600(0x1010), 0xCC, "tops==bots 1-row sprite must render");
    assert_eq!(cart.read_2600(0x1010), 0x00, "row below bots must be masked out");

    // 3. Multi-row windowed read includes bottom row + func 3 returns data (not flags) + func 7 DF0FLAG decrements
    cart.write_2600(0x1040, 0x12);
    cart.write_2600(0x1048, 0x10);
    cart.write_2600(0x1050, 0x12);
    cart.write_2600(0x1058, 0x00);
    assert_eq!(cart.read_2600(0x1010), 0xAA); // 0x12 (top)
    assert_eq!(cart.read_2600(0x1018), 0xBB, "func 3 ($1018) must return masked data, not 0xFF flag");
    assert_eq!(cart.read_2600(0x1010), 0xCC, "bottom row (0x10) must be included");
    assert_eq!(cart.read_2600(0x1010), 0x00); // 0x0F (outside window)

    // 4. DF0FLAG ($1038, func 7) updates flags AND decrements counter, and DF0HI clears flags!
    cart.write_2600(0x1040, 0x12);
    cart.write_2600(0x1048, 0x11);
    cart.write_2600(0x1050, 0x12);
    cart.write_2600(0x1058, 0x00);
    assert_eq!(cart.read_2600(0x1038), 0xFF); // 0x12 -> flag=0xFF, counter->0x11
    assert_eq!(cart.dpc.counters[0], 0x11);
    cart.write_2600(0x1058, 0x00); // DF0HI must clear flags[0]!
    assert_eq!(cart.dpc.flags[0], 0x00);
}

#[test]
fn atr07_dpcplus_official_map_bank5_fastfetch_and_wrapping_window() {
    let mut rom = vec![0x00u8; 32 * 1024];
    rom[0..4].copy_from_slice(b"DPC+");
    // Display RAM at offset 27K: put 0x5A at 0x0010, 0xA5 at 0x0011, wave data at 0x0020..0x0040
    let disp = 27 * 1024;
    rom[disp + 0x10] = 0x5A;
    rom[disp + 0x11] = 0xA5;
    for i in 0..32 {
        rom[disp + 0x20 + i] = 0x0C; // non-zero wave amplitude
    }
    // Bank 5 ($1FFB, offset 3072 + 5 * 4096): set DF0 pointers FIRST, then enable FASTFETCH
    // (because once FASTFETCH is enabled, `LDA #$xx` with `xx < $28` is authentically intercepted!).
    let b5 = 3072 + 5 * 4096;
    let code = [
        0xA9, 0x10, 0x8D, 0x50, 0x10, // LDA #$10; STA $1050 (DF0LOW = 0x10)
        0xA9, 0x00, 0x8D, 0x58, 0x10, // LDA #$00; STA $1058 (DF0HI = 0x00)
        0xA9, 0x00, 0x8D, 0x70, 0x10, // LDA #$00; STA $1070 (FASTFETCH enable!)
        0xA9, 0x08, // LDA #$08 -> FastFetch intercepts -> reads DF0DATA ($5A)!
        0x85, 0x80, // STA $80
        0xA9, 0x08, // LDA #$08 -> reads next DF0DATA ($A5)!
        0x85, 0x81, // STA $81
        0xA9, 0x42, // LDA #$42 (>= $28 -> literal $42!)
        0x85, 0x82, // STA $82
    ];
    rom[b5 + 0x80..b5 + 0x80 + code.len()].copy_from_slice(&code);
    rom[b5 + 0x0FFC] = 0x80;
    rom[b5 + 0x0FFD] = 0xF0;

    let mut m = AtariMachine::with_config(AtariConfig {
        model: AtariModel::Atari2600,
        ..AtariConfig::default()
    });
    m.mount_media(
        media_slots::CARTRIDGE,
        Box::new(MemoryBlockStorage::new_read_only(rom)),
    )
    .unwrap();

    // 1. Bank 5 reset default!
    assert_eq!(m.bus().cart.bank, 5, "DPC+ must boot in Bank 5 ($1FFB)");

    // 2. RANDOM0NEXT ($1000) / RANDOM0PRIOR ($1001) exact inverse + AMPLITUDE at $1005
    let seed0 = m.bus().cart.dpc.rng32;
    let _ = m.bus_mut().cart.read_2600(0x1000);
    assert_ne!(m.bus().cart.dpc.rng32, seed0);
    let _ = m.bus_mut().cart.read_2600(0x1001);
    assert_eq!(
        m.bus().cart.dpc.rng32, seed0,
        "$1001 RANDOM0PRIOR must invert $1000 RANDOM0NEXT"
    );

    // Configure music via official $1075 (WAVEFORM0) & $1078 (NOTE0) and read $1005 (AMPLITUDE)
    m.bus_mut().cart.write_2600(0x1075, 0x01); // wave offset = 0x0020
    m.bus_mut().cart.write_2600(0x1076, 0x01);
    m.bus_mut().cart.write_2600(0x1077, 0x01);
    m.bus_mut().cart.write_2600(0x1078, 0x10);
    assert_eq!(m.bus_mut().cart.read_2600(0x1005), 0x0C, "DPC+ amplitude at $1005");

    // 3. Wrapped window (top=0xFE > bot=0x01)
    m.bus_mut().cart.write_2600(0x1041, 0xFE); // DF1TOP
    m.bus_mut().cart.write_2600(0x1049, 0x01); // DF1BOT
    m.bus_mut().cart.write_2600(0x1051, 0xFE); // DF1LOW
    m.bus_mut().cart.write_2600(0x1059, 0x00); // DF1HI
    assert_eq!(m.bus_mut().cart.read_2600(0x1021), 0xFF); // 0xFE inside
    m.bus_mut().cart.write_2600(0x1051, 0x00);
    assert_eq!(m.bus_mut().cart.read_2600(0x1021), 0xFF); // 0x00 inside wrap!
    m.bus_mut().cart.write_2600(0x1051, 0x01);
    assert_eq!(m.bus_mut().cart.read_2600(0x1021), 0xFF); // 0x01 inside wrap!
    m.bus_mut().cart.write_2600(0x1051, 0x02);
    assert_eq!(m.bus_mut().cart.read_2600(0x1021), 0x00); // 0x02 outside!

    // 4. End-to-end 6507 FastFetch execution!
    let mut fb = OwnedFramebuffer::new_single(320, 256);
    let mut aud = NullAudioSink::new();
    let inp = InputFrame::neutral();
    let mut ctx = FrameContext::new(&inp, &mut fb, &mut aud);
    for _ in 0..12 {
        m.step_instruction(&mut ctx, None).unwrap();
    }
    assert_eq!(m.bus().riot.ram[0x00], 0x5A, "FastFetch LDA #$08 #1 -> DF0DATA[0x10]");
    assert_eq!(m.bus().riot.ram[0x01], 0xA5, "FastFetch LDA #$08 #2 -> DF0DATA[0x11]");
    assert_eq!(m.bus().riot.ram[0x02], 0x42, "FastFetch LDA #$42 -> literal 0x42");
}

#[test]
fn atr08_maria_dli_zone0_last_zone_no_oob_and_wsync_backgrnd_split() {
    // 1. Standalone MARIA: Zone 0 DLI fires on Zone 0's last line (line 35), last-zone DLI fires on
    //    line 261 with ZERO out-of-bounds DLL reads!
    let mut mem = vec![0u8; 65536];
    // 242-line NTSC DLL at $2000: 15 zones of 16 lines + 1 zone of 2 lines = 242 lines!
    // Mark Zone 0 AND Zone 15 (final zone) with DLI=1.
    for z in 0..16u16 {
        let base = 0x2000 + usize::from(z) * 3;
        let h = if z < 15 { 15u8 } else { 1u8 };
        let dli = if z == 0 || z == 15 { 0x80 } else { 0x00 };
        mem[base] = dli | h;
        mem[base + 1] = 0x21;
        mem[base + 2] = 0x00;
    }
    // Put sentinel poison at DLL[16] ($2030) to verify zero OOB reads!
    mem[0x2030] = 0x8F;
    mem[0x2100] = 0x00;
    mem[0x2101] = 0x00;

    let mut maria = Maria::new(AtariRegion::Ntsc);
    maria.write(maria_reg::DPPH, 0x20);
    maria.write(maria_reg::DPPL, 0x00);
    maria.write(maria_reg::CTRL, 0x40);

    let mut dli_lines = Vec::new();
    let mut oob_read = false;
    for line in 0..262u16 {
        let (_, dli) = maria.process_scanline(|a| {
            if (0x2030..0x2033).contains(&a) {
                oob_read = true;
            }
            mem[usize::from(a)]
        });
        if dli {
            dli_lines.push(line);
        }
    }
    assert!(!oob_read, "MARIA must not read DLL[last+1] past final active scanline");
    assert_eq!(
        dli_lines,
        vec![35, 261],
        "Zone 0 DLI must fire on line 35 (20+15) and final zone DLI on line 261"
    );

    // 2. End-to-end 7800 SALLY DLI handler: `STA WSYNC; STA BACKGRND` splits cleanly on Line 0 of Zone 1!
    let mut rom = vec![0xEAu8; 32 * 1024];
    // Reset at $C000:
    //   Build 242-line DLL at $1900 (Zone 0 = 16 lines with DLI=1, Zones 1..15 = rest)
    //   Set BACKGRND = $12, DPPH/DPPL = $1900, CTRL = $40, loop resetting BACKGRND=$12 in VBlank
    // NMI DLI handler: PHA; LDA #$86; STA $24 (WSYNC); STA $20 (BACKGRND); PLA; RTI
    let mut code = Vec::new();
    code.extend_from_slice(&[0x78, 0xD8, 0xA2, 0xFF, 0x9A]); // SEI; CLD; LDX #$FF; TXS
    // Empty DL terminator at $1A00..$1A01
    code.extend_from_slice(&[0xA9, 0x00, 0x8D, 0x00, 0x1A, 0x8D, 0x01, 0x1A]);
    // Zone 0 at $1900: DLI=1, height=16 ($8F), DL=$1A00
    code.extend_from_slice(&[
        0xA9, 0x8F, 0x8D, 0x00, 0x19, 0xA9, 0x1A, 0x8D, 0x01, 0x19, 0xA9, 0x00, 0x8D, 0x02, 0x19,
    ]);
    // Zones 1..15 (14 zones × 16 + 1 zone × 2 = 226 lines):
    for z in 1..16u16 {
        let base = 0x1900 + z * 3;
        let b0 = if z < 15 { 0x0Fu8 } else { 0x01u8 };
        code.extend_from_slice(&[0xA9, b0, 0x8D, (base & 0xFF) as u8, (base >> 8) as u8]);
        code.extend_from_slice(&[
            0xA9,
            0x1A,
            0x8D,
            ((base + 1) & 0xFF) as u8,
            ((base + 1) >> 8) as u8,
        ]);
        code.extend_from_slice(&[
            0xA9,
            0x00,
            0x8D,
            ((base + 2) & 0xFF) as u8,
            ((base + 2) >> 8) as u8,
        ]);
    }
    code.extend_from_slice(&[0xA9, 0x19, 0x85, 0x2C, 0xA9, 0x00, 0x85, 0x30]); // DPPH=$19, DPPL=$00
    code.extend_from_slice(&[0xA9, 0x12, 0x85, 0x20]); // BACKGRND = $12
    code.extend_from_slice(&[0xA9, 0x40, 0x85, 0x3C]); // CTRL = $40 (DMA on)
    // Main loop: wait VBlank on, restore BACKGRND=$12, wait VBlank off
    let loop_pc = 0xC000u16 + code.len() as u16;
    code.extend_from_slice(&[0x24, 0x28, 0x10, 0xFC]); // BIT $28; BPL -4
    code.extend_from_slice(&[0xA9, 0x12, 0x85, 0x20]); // BACKGRND = $12
    code.extend_from_slice(&[0x24, 0x28, 0x30, 0xFC]); // BIT $28; BMI -4
    code.extend_from_slice(&[0x4C, (loop_pc & 0xFF) as u8, (loop_pc >> 8) as u8]); // JMP loop_pc

    let nmi_pc = 0xC000u16 + code.len() as u16;
    code.extend_from_slice(&[0x48, 0xA9, 0x86, 0x85, 0x24, 0x85, 0x20, 0x68, 0x40]); // PHA; LDA #$86; STA WSYNC; STA BACKGRND; PLA; RTI

    rom[0x4000..0x4000 + code.len()].copy_from_slice(&code);
    rom[0x7FFA..0x7FFC].copy_from_slice(&nmi_pc.to_le_bytes());
    rom[0x7FFC..0x7FFE].copy_from_slice(&0xC000u16.to_le_bytes());
    rom[0x7FFE..0x8000].copy_from_slice(&nmi_pc.to_le_bytes());

    let hdr = A78Header::encode_v3("DLI SPLIT", 32 * 1024, 0, false, false, false);
    let mut img = hdr.to_vec();
    img.extend_from_slice(&rom);

    let mut m = AtariMachine::with_config(AtariConfig {
        model: AtariModel::Atari7800,
        region: AtariRegion::Ntsc,
        ..AtariConfig::default()
    });
    m.mount_media(
        media_slots::CARTRIDGE,
        Box::new(MemoryBlockStorage::new_read_only(img)),
    )
    .unwrap();
    let mut fb = OwnedFramebuffer::new_single(320, 256);
    let mut aud = NullAudioSink::new();
    let inp = InputFrame::neutral();
    for _ in 0..3 {
        let mut ctx = FrameContext::new(&inp, &mut fb, &mut aud);
        m.run_frame(&mut ctx).unwrap();
    }
    // NTSC viewport starts at scanline 21 (active line 1 of Zone 0).
    // Zone 0 occupies scanlines 20..=35 -> fb_y = 0..=14!
    // Zone 1 starts at scanline 36 -> fb_y = 15!
    assert_eq!(
        m.bus().maria.fb_indices[14 * 320],
        0x12,
        "Last line of Zone 0 (fb_y=14, scanline 35) must keep old BACKGRND $12"
    );
    assert_eq!(
        m.bus().maria.fb_indices[15 * 320],
        0x86,
        "Line 0 of Zone 1 (fb_y=15, scanline 36) must immediately show split BACKGRND $86"
    );
}

#[test]
fn atr09_maria_242_ntsc_292_pal_active_lines_and_vblank_dma_off() {
    let mut mem = vec![0u8; 65536];
    // PAL 292-line DLL: 50 blank (3×16 + 2) + 192 playfield (12×16) + 50 blank (3×16 + 2, final DLI=1)
    let pal_heights: &[u8] = &[
        16, 16, 16, 2, // 50 top blank
        16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, // 192 playfield
        16, 16, 16, 2, // 50 bottom blank (last zone DLI=1)
    ];
    assert_eq!(pal_heights.iter().map(|&h| u16::from(h)).sum::<u16>(), 292);
    for (i, &h) in pal_heights.iter().enumerate() {
        let base = 0x2000 + i * 3;
        let is_last = i + 1 == pal_heights.len();
        mem[base] = (if is_last { 0x80 } else { 0x00 }) | (h - 1);
        mem[base + 1] = 0x21;
        mem[base + 2] = if (4..16).contains(&i) { 0x10 } else { 0x00 };
    }
    mem[0x2100] = 0x00;
    mem[0x2101] = 0x00;
    // Playfield DL at $2110: solid 1-byte sprite
    mem[0x2110..0x2114].copy_from_slice(&[0x00, 31, 0xE0, 0]);
    mem[0x2114..0x2116].copy_from_slice(&[0x00, 0x00]);
    for y in 0..16usize {
        mem[0xE000 + y * 256] = 0xFF;
    }

    let mut maria = Maria::new(AtariRegion::Pal);
    maria.write(maria_reg::BACKGRND, 0x00);
    maria.write(maria_reg::P0C3, 0x46);
    maria.write(maria_reg::DPPH, 0x20);
    maria.write(maria_reg::DPPL, 0x00);
    maria.write(maria_reg::CTRL, 0x40);

    let mut active_mstat_low = 0u16;
    let mut final_dli_line = None;
    for line in 0..312u16 {
        let (_, dli) = maria.process_scanline(|a| mem[usize::from(a)]);
        if line >= 20 {
            active_mstat_low += 1;
        }
        if dli {
            final_dli_line = Some(line);
        }
    }
    assert_eq!(active_mstat_low, 292);
    assert_eq!(final_dli_line, Some(311), "292-line PAL DLL final zone DLI must fire on line 311");
    // Playfield starts at active line 50 (scanline 70) -> viewport starts at scanline 46 -> fb_y = 24!
    assert_eq!(maria.fb_indices[23 * 320], 0x00, "PAL top border above playfield");
    assert_eq!(maria.fb_indices[24 * 320], 0x46, "PAL 192-line playfield centered at fb_y=24");
    assert_eq!(maria.fb_indices[215 * 320], 0x46, "PAL 192-line playfield bottom at fb_y=215");
    assert_eq!(maria.fb_indices[216 * 320], 0x00, "PAL bottom border below playfield");

    // Verify disabling DMA during VBlank clears dma_active_zone so mid-frame DMA enable won't use stale DLL
    maria.write(maria_reg::CTRL, 0x60); // DMA off during VBlank
    for _ in 0..25 {
        maria.process_scanline(|a| mem[usize::from(a)]);
    }
    assert!(!maria.dma_active_zone, "VBlank with DMA off must clear dma_active_zone");
    maria.write(maria_reg::CTRL, 0x40); // Enable DMA mid-frame
    let (halt, _) = maria.process_scanline(|a| mem[usize::from(a)]);
    assert_eq!(halt, 0, "mid-frame DMA re-enable must not run stale previous-frame DLL");
}

#[test]
fn atr10_maria_sticky_wm_320b_pal_mask_320d_transparent_and_320_pair_transparency() {
    let mut mem = vec![0u8; 65536];
    // 1. Sticky WM=1 persists across subsequent 4-byte header (draws 160B instead of 160A)
    let mut maria = Maria::new(AtariRegion::Ntsc);
    maria.write(maria_reg::BACKGRND, 0x00);
    maria.write(maria_reg::P0C1, 0x11);
    maria.write(maria_reg::P0C2, 0x22);
    maria.write(maria_reg::P0C3, 0x33);
    maria.write(maria_reg::P3C3, 0x77);
    maria.write(maria_reg::P4C1, 0x44);
    maria.write(maria_reg::P4C2, 0x55);
    maria.write(maria_reg::P4C3, 0x66);
    maria.write(maria_reg::DPPH, 0x20);
    maria.write(maria_reg::DPPL, 0x00);

    // Single zone of 16 lines covering scanlines 20..35 (fb_y 0..14)
    mem[0x2000..0x2003].copy_from_slice(&[0x0F, 0x21, 0x00]);
    // 5-byte header setting WM=1 (0xC0) at x=0, then 4-byte header at x=10 with data 0xCC
    // In 160B: byte 0xCC = 1100_1100 -> px0: lo=3, hi=3 -> pal 3 color 3 (0x77)!
    // In 160A: byte 0xCC = 11_00_11_00 -> px0: pal 0 color 3 (0x33)!
    mem[0x2100..0x2105].copy_from_slice(&[0x00, 0xC0, 0xE0, 31, 0]); // 5-byte WM=1, pal 0, 1 byte
    mem[0x2105..0x2109].copy_from_slice(&[0x00, 31, 0xE0, 10]); // 4-byte header (must inherit WM=1!)
    mem[0x2109..0x210B].copy_from_slice(&[0x00, 0x00]);
    for y in 0..16usize {
        mem[0xE000 + y * 256] = 0xCC;
    }
    maria.write(maria_reg::CTRL, 0x40); // RM=00 (160A/160B)
    for _ in 0..25 {
        maria.process_scanline(|a| mem[usize::from(a)]);
    }
    assert_eq!(
        maria.fb_indices[10 * 2],
        0x77,
        "4-byte header after 5-byte WM=1 must keep WM=1 (160B pal3c3=0x77, not 160A 0x33)"
    );

    // 2. 320B palette mask (palette 3 -> 0, palette 7 -> 4) + (1,0) pair overwrites underlying sprite with BACKGRND!
    maria.reset(AtariRegion::Ntsc);
    maria.write(maria_reg::BACKGRND, 0x02);
    maria.write(maria_reg::P0C1, 0x11);
    maria.write(maria_reg::P0C2, 0x22);
    maria.write(maria_reg::P0C3, 0x33);
    maria.write(maria_reg::P3C2, 0x99); // must NOT be used by 320B pal 3!
    maria.write(maria_reg::P4C2, 0x44);
    maria.write(maria_reg::P7C2, 0xAA); // must NOT be used by 320B pal 7!
    maria.write(maria_reg::DPPH, 0x20);
    maria.write(maria_reg::DPPL, 0x00);
    // Underlying solid sprite at $E000 (0xFF -> all color 3 = 0x33), overlaid by $E001 (0x80 -> pair0=(2,0), pair1=(0,0))!
    // At x=0..3: underlying draws 0x33, 0x33, 0x33, 0x33; overlay with pal=3 (->0) writes pair0=(0x22, BACKGRND=0x02), pair1=transparent (0x33, 0x33)!
    // At x=10..13: overlay with pal=7 (->4) writes pair0=(P4C2=0x44, BACKGRND=0x02)!
    for y in 0..16usize {
        mem[0xE000 + y * 256] = 0xFF;
        mem[0xE000 + y * 256 + 1] = 0x80; // pair0: hi=1,0 lo=0,0 -> (2,0); pair1: (0,0)
    }
    mem[0x2100..0x2105].copy_from_slice(&[0x00, 0xC0, 0xE0, 31, 0]); // WM=1, pal 0, solid base at x=0
    mem[0x2105..0x210A].copy_from_slice(&[0x01, 0xC0, 0xE0, (3 << 5) | 31, 0]); // WM=1, pal 3 (->0), overlay at x=0
    mem[0x210A..0x210F].copy_from_slice(&[0x01, 0xC0, 0xE0, (7 << 5) | 31, 10]); // WM=1, pal 7 (->4) at x=10
    mem[0x210F..0x2111].copy_from_slice(&[0x00, 0x00]);
    maria.write(maria_reg::CTRL, 0x42); // RM=10 (320B with WM=1), KM=0
    for _ in 0..25 {
        maria.process_scanline(|a| mem[usize::from(a)]);
    }
    assert_eq!(maria.fb_indices[0], 0x22, "320B pal 3 maps to pal 0 (P0C2=0x22)");
    assert_eq!(
        maria.fb_indices[1], 0x02,
        "320B (2,0) pair with KM=0 must overwrite underlying dot 1 with BACKGRND"
    );
    assert_eq!(maria.fb_indices[2], 0x33, "320B (0,0) pair stays transparent");
    assert_eq!(maria.fb_indices[3], 0x33, "320B (0,0) pair stays transparent");
    assert_eq!(maria.fb_indices[20], 0x44, "320B pal 7 maps to pal 4 (P4C2=0x44)");

    // 3. 320D with palette=3 and data=0x00 (KM=0) is 100% transparent!
    maria.reset(AtariRegion::Ntsc);
    maria.write(maria_reg::BACKGRND, 0x05);
    maria.write(maria_reg::P0C1, 0x11);
    maria.write(maria_reg::P0C2, 0x22);
    maria.write(maria_reg::P0C3, 0x33);
    maria.write(maria_reg::DPPH, 0x20);
    maria.write(maria_reg::DPPL, 0x00);
    for y in 0..16usize {
        mem[0xE000 + y * 256] = 0xFF; // underlying solid
        mem[0xE000 + y * 256 + 1] = 0x00; // zero byte overlay in 320D with pal=3
    }
    mem[0x2100..0x2105].copy_from_slice(&[0x00, 0x40, 0xE0, 31, 0]); // WM=0 (320D), pal 0, solid 0xFF (color 2=0x22)
    mem[0x2105..0x210A].copy_from_slice(&[0x01, 0x40, 0xE0, (3 << 5) | 31, 0]); // WM=0 (320D), pal 3, byte 0x00!
    mem[0x210A..0x210C].copy_from_slice(&[0x00, 0x00]);
    maria.write(maria_reg::CTRL, 0x42); // RM=10, KM=0
    for _ in 0..25 {
        maria.process_scanline(|a| mem[usize::from(a)]);
    }
    for x in 0..8 {
        assert_eq!(
            maria.fb_indices[x], 0x22,
            "320D byte 0x00 with palette=3 must be transparent (not solid color 1) at x={x}"
        );
    }

    // 4. 320A (1,0) pair with KM=0 overwrites underlying dot 1 with BACKGRND
    maria.reset(AtariRegion::Ntsc);
    maria.write(maria_reg::BACKGRND, 0x07);
    maria.write(maria_reg::P0C2, 0x22);
    maria.write(maria_reg::P1C2, 0x55);
    maria.write(maria_reg::DPPH, 0x20);
    maria.write(maria_reg::DPPL, 0x00);
    for y in 0..16usize {
        mem[0xE000 + y * 256] = 0xFF;
        mem[0xE000 + y * 256 + 1] = 0x80; // pair0 = (1,0), pairs1..3 = (0,0)
    }
    mem[0x2100..0x2105].copy_from_slice(&[0x00, 0x40, 0xE0, 31, 0]); // 320A pal 0 solid 0x22
    mem[0x2105..0x210A].copy_from_slice(&[0x01, 0x40, 0xE0, (1 << 5) | 31, 0]); // 320A pal 1 (1,0)
    mem[0x210A..0x210C].copy_from_slice(&[0x00, 0x00]);
    maria.write(maria_reg::CTRL, 0x43); // RM=11 (320A), KM=0
    for _ in 0..25 {
        maria.process_scanline(|a| mem[usize::from(a)]);
    }
    assert_eq!(maria.fb_indices[0], 0x55);
    assert_eq!(maria.fb_indices[1], 0x07, "320A (1,0) pair must overwrite dot 1 with BACKGRND");
    assert_eq!(maria.fb_indices[2], 0x22, "320A (0,0) pair must stay transparent");
}

#[test]
fn atr11_7800_mappers_activision_a78v4_bankset_144k_mirror_banked32k_absolute() {
    let mut cart = AtariCartridge::empty();

    // 1. Activision 128 KiB fixed 8 KiB bank halves + $FFFC reset vector in Bank 7 + $0000
    let mut rom_act = vec![0u8; 128 * 1024];
    for b in 0..8usize {
        rom_act[b * 16384] = 0x10 + b as u8; // lower 8K of bank b
        rom_act[b * 16384 + 0x2000] = 0x80 + b as u8; // upper 8K of bank b
    }
    rom_act[7 * 16384 + 0x1FFC] = 0x34; // $FFFC lo
    rom_act[7 * 16384 + 0x1FFD] = 0xE2; // $FFFD hi
    let hdr_act = A78Header::encode_v3("ACTIVISION", 128 * 1024, 0x0100, false, false, false);
    let mut img_act = hdr_act.to_vec();
    img_act.extend_from_slice(&rom_act);
    cart.load(&img_act).unwrap();
    assert_eq!(cart.mapper_7800, Mapper7800::Activision);
    assert_eq!(cart.read_7800(0x4000, false), 0x86, "$4000..$5FFF = Bank 6 + $2000");
    assert_eq!(cart.read_7800(0x6000, false), 0x16, "$6000..$7FFF = Bank 6 + $0000");
    assert_eq!(cart.read_7800(0x8000, false), 0x87, "$8000..$9FFF = Bank 7 + $2000");
    assert_eq!(cart.read_7800(0xE000, false), 0x17, "$E000..$FFFF = Bank 7 + $0000");
    assert_eq!(cart.read_7800(0xFFFC, false), 0x34, "Activision reset vector lo");
    assert_eq!(cart.read_7800(0xFFFD, false), 0xE2, "Activision reset vector hi");
    cart.write_7800(0xFF83, 0); // switch bank 3 into $A000..$DFFF
    assert_eq!(cart.read_7800(0xA000, false), 0x13);
    assert_eq!(cart.read_7800(0xC000, false), 0x83);

    // 2. .a78 v4 Mapper 1 (SuperGame) & Mapper 3 (Absolute) are NOT misclassified as Bankset!
    let mut hdr_v4_sg = A78Header::encode_v3("V4 SG", 128 * 1024, 0, false, false, false);
    hdr_v4_sg[0] = 4; // version 4
    hdr_v4_sg[64] = 1; // SuperGame
    hdr_v4_sg[65] = 0; // no bankset, no $4000 option
    hdr_v4_sg[66] = 0;
    hdr_v4_sg[67] = 5; // POKEY @ $4000
    let mut img_v4_sg = hdr_v4_sg.to_vec();
    img_v4_sg.extend_from_slice(&rom_act);
    cart.load(&img_v4_sg).unwrap();
    assert_eq!(cart.detected_pokey, AtariPokeyMode::Addr4000);
    assert!(matches!(
        cart.mapper_7800,
        Mapper7800::SuperGame {
            ram_4000: false,
            bankset: false,
            ..
        }
    ));
    assert_eq!(cart.read_7800(0xC000, false), 0x17, "v4 SuperGame must not halve ROM");

    let mut hdr_v4_abs = A78Header::encode_v3("V4 ABS", 64 * 1024, 0, false, false, false);
    hdr_v4_abs[0] = 4;
    hdr_v4_abs[64] = 3; // Absolute (bit 0 == 1 -> previously misclassified as bankset!)
    hdr_v4_abs[65] = 0;
    let mut rom_abs = vec![0u8; 64 * 1024];
    for b in 0..4usize {
        rom_abs[b * 16384] = 0xA0 + b as u8;
    }
    let mut img_v4_abs = hdr_v4_abs.to_vec();
    img_v4_abs.extend_from_slice(&rom_abs);
    cart.load(&img_v4_abs).unwrap();
    assert_eq!(cart.mapper_7800, Mapper7800::Absolute);
    cart.write_7800(0x8000, 1);
    assert_eq!(cart.read_7800(0x4000, false), 0xA0);
    cart.write_7800(0x8000, 2);
    assert_eq!(cart.read_7800(0x4000, false), 0xA1);
    cart.write_7800(0x8000, 3); // (3-1) & 1 == 0 -> wraps to bank 0, NOT bank 2!
    assert_eq!(cart.read_7800(0x4000, false), 0xA0, "Absolute bank mask must be & 1");

    // 3. ROM-only Bankset decouples bankset from ram_4000 (bank6_4000 visible!)
    let mut rom_bs = vec![0u8; 256 * 1024]; // 128K CPU + 128K MARIA
    rom_bs[6 * 16384] = 0x6C; // CPU bank 6
    rom_bs[128 * 1024 + 6 * 16384] = 0x6D; // MARIA bank 6
    let hdr_bs = A78Header::encode_v3("ROM BANKSET", 256 * 1024, 0x2012, false, false, false);
    let mut img_bs = hdr_bs.to_vec();
    img_bs.extend_from_slice(&rom_bs);
    cart.load(&img_bs).unwrap();
    assert!(matches!(
        cart.mapper_7800,
        Mapper7800::SuperGame {
            ram_4000: false,
            bank6_4000: true,
            bankset: true,
            ..
        }
    ));
    assert_eq!(cart.read_7800(0x4000, false), 0x6C);
    assert_eq!(cart.read_7800(0x4000, true), 0x6D);

    // 4. 144 KiB SuperGame (`rom_4000`): file bank 0 at $4000, switchable banks 0..7 at +16K
    let mut rom_144 = vec![0u8; 144 * 1024];
    for b in 0..9usize {
        rom_144[b * 16384] = 0xB0 + b as u8;
    }
    let hdr_144 = A78Header::encode_v3("SG144", 144 * 1024, 0x000A, false, false, false);
    let mut img_144 = hdr_144.to_vec();
    img_144.extend_from_slice(&rom_144);
    cart.load(&img_144).unwrap();
    assert_eq!(cart.read_7800(0x4000, false), 0xB0, "144K $4000 = file bank 0");
    cart.write_7800(0x8000, 0);
    assert_eq!(cart.read_7800(0x8000, false), 0xB1, "144K bank 0 = file bank 1 (+16K)");
    assert_eq!(cart.read_7800(0xC000, false), 0xB8, "144K $C000 = last bank");

    // 5. 8 KiB mirror_ram (0x0080) mirrors $4000..$5FFF <-> $6000..$7FFF
    let hdr_m2 = A78Header::encode_v3("MIRROR8K", 64 * 1024, 0x0082, false, false, false);
    let mut img_m2 = hdr_m2.to_vec();
    img_m2.extend_from_slice(&rom_abs);
    cart.load(&img_m2).unwrap();
    cart.write_7800(0x4042, 0x5E);
    assert_eq!(cart.read_7800(0x6042, false), 0x5E, "8K mirror_ram mirrors $4042 -> $6042");

    // 6. 32 KiB banked_ram_4000 (0x0020) switches 2 × 16 KiB banks via bit 5 of $8000 write
    let hdr_x2 = A78Header::encode_v3("BANKED32K", 64 * 1024, 0x0022, false, false, false);
    let mut img_x2 = hdr_x2.to_vec();
    img_x2.extend_from_slice(&rom_abs);
    cart.load(&img_x2).unwrap();
    cart.write_7800(0x8000, 0x00); // RAM bank 0
    cart.write_7800(0x4010, 0x11);
    cart.write_7800(0x8000, 0x20); // RAM bank 1
    cart.write_7800(0x4010, 0x22);
    assert_eq!(cart.read_7800(0x4010, false), 0x22);
    cart.write_7800(0x8000, 0x00); // back to RAM bank 0
    assert_eq!(cart.read_7800(0x4010, false), 0x11);
}

#[test]
fn atr12_2600_mapper_detection_mirrored_hotspots_and_all_bank_superchip() {
    // E0 at $FFE0 using BIT ($2C)
    let mut rom_e0 = vec![0xEAu8; 8192];
    rom_e0[0..3].copy_from_slice(&[0x2C, 0xE0, 0xFF]);
    assert_eq!(detect_2600_mapper(&rom_e0), Mapper2600::E0);

    // E7 at $FFE7 using CMP ($CD)
    let mut rom_e7 = vec![0xEAu8; 16384];
    rom_e7[0..3].copy_from_slice(&[0xCD, 0xE7, 0xFF]);
    assert_eq!(detect_2600_mapper(&rom_e7), Mapper2600::E7);

    // F8 at $FFF8 using LDX ($AE) prevents FE false-positive
    let mut rom_f8 = vec![0xEAu8; 8192];
    rom_f8[0..3].copy_from_slice(&[0x20, 0x00, 0xD0]);
    rom_f8[3..6].copy_from_slice(&[0x20, 0x00, 0xF0]);
    rom_f8[6..9].copy_from_slice(&[0xAE, 0xF8, 0xFF]);
    assert_eq!(detect_2600_mapper(&rom_f8), Mapper2600::F8 { superchip: false });

    // Non-Superchip F8 ROM with zeroed bank-0 prefix but non-zero bank-1 prefix
    let mut rom_f8_nosc = vec![0x00u8; 8192];
    rom_f8_nosc[4096] = 0x78; // SEI at bank 1 byte 0!
    rom_f8_nosc[4097] = 0xD8;
    assert_eq!(
        detect_2600_mapper(&rom_f8_nosc),
        Mapper2600::F8 { superchip: false }
    );
}

#[test]
fn atr13_7800_inptctrl_full_range_riot_0380_mirror_and_2600_compat_audio() {
    let mut m = AtariMachine::with_config(AtariConfig {
        model: AtariModel::Atari7800,
        region: AtariRegion::Ntsc,
        ..AtariConfig::default()
    });
    // Mount 4K BIOS so INPTCTRL starts unlocked (0x00)
    let mut bios = vec![0xEAu8; 4096];
    bios[0x0FFC] = 0x00;
    bios[0x0FFD] = 0xF0;
    m.mount_firmware(firmware_ids::A7800_BIOS, bios).unwrap();
    assert_eq!(m.bus().inptctrl, 0x00);

    // Writing $0000 while unlocked updates INPTCTRL (keep unlocked with bit 0 = 0)
    m.bus_mut().write(0x0000, 0x02);
    assert_eq!(m.bus().inptctrl, 0x02);
    // Writing $001F while unlocked locks into 7800 MARIA mode (0x07)
    m.bus_mut().write(0x001F, 0x07);
    assert_eq!(m.bus().inptctrl, 0x07);

    // Verify RIOT $0380..=$03FF mirror works identically to $0280..=$02FF
    m.bus_mut().write(0x0394, 0x20); // TIM1T via $0394 mirror
    assert_eq!(m.bus_mut().read(0x0384), 0x20); // INTIM via $0384 mirror
    assert_eq!(m.bus_mut().peek(0x0384), 0x20);

    // Mount authentic 7800 BIOS trampoline that copies `LDA #$05; STA $00; JMP ($FFFC)` into
    // RIOT RAM ($0480, which remains accessible as RIOT RAM in 2600 mode) and jumps to it!
    let mut bios2 = vec![0xEAu8; 4096];
    let tramp = [0xA9u8, 0x05, 0x85, 0x00, 0x6C, 0xFC, 0xFF];
    let mut boot = Vec::new();
    for (i, &b) in tramp.iter().enumerate() {
        boot.extend_from_slice(&[0xA9, b, 0x8D, (0x80 + i) as u8, 0x04]); // LDA #b; STA $0480+i
    }
    boot.extend_from_slice(&[0x4C, 0x80, 0x04]); // JMP $0480
    bios2[..boot.len()].copy_from_slice(&boot);
    bios2[0x00F0] = 0x40; // RTI for NMI
    bios2[0x0FFA] = 0xF0;
    bios2[0x0FFB] = 0xF0;
    bios2[0x0FFC] = 0x00;
    bios2[0x0FFD] = 0xF0;
    m.mount_media(
        media_slots::CARTRIDGE,
        Box::new(MemoryBlockStorage::new_read_only(build_2600_tia_smoke_rom(false))),
    )
    .unwrap();
    // Force Atari7800 hardware + BYO BIOS that locks into 2600 mode
    m.set_model(AtariModel::Atari7800);
    m.mount_firmware(firmware_ids::A7800_BIOS, bios2.clone()).unwrap();

    // Verify stale DLI NMI latch clears immediately when INPTCTRL locks into 2600-compat mode
    m.bus_mut().dli_nmi_line = true;
    m.bus_mut().pending_dli_after_dma = true;
    m.bus_mut().write(0x0000, 0x05);
    assert!(!m.bus().in_maria_mode());
    assert!(!m.bus().dli_nmi_line, "stale DLI NMI must clear on 2600-compat lock");
    assert!(!m.bus().pending_dli_after_dma);

    // Remount BIOS2 cleanly to execute the full BIOS -> RIOT trampoline -> 2600 smoke ROM path
    m.mount_firmware(firmware_ids::A7800_BIOS, bios2).unwrap();
    let mut fb = OwnedFramebuffer::new_single(320, 256);
    let mut warm_aud = NullAudioSink::new();
    let inp = InputFrame::neutral();
    // 1 warmup frame for BIOS boot + 2600 RAM clear loop
    {
        let mut ctx = FrameContext::new(&inp, &mut fb, &mut warm_aud);
        m.run_frame(&mut ctx).unwrap();
    }
    assert!(!m.bus().in_maria_mode());

    let mut aud = VecAudioSink::new();
    for _ in 0..4 {
        let mut ctx = FrameContext::new(&inp, &mut fb, &mut aud);
        m.run_frame(&mut ctx).unwrap();
    }
    let avg_frames = (aud.samples.len() / 2) / 4;
    assert!(
        (770..=830).contains(&avg_frames),
        "2600-compat mode must produce ~800 stereo frames/frame, got {avg_frames}"
    );
}

#[test]
fn atr14_7800_immediate_slow_cycle_pokey_audio_stability_and_7800_paddles() {
    // 1. Compare heavy RIOT polling loop vs fast ROM loop on 7800: audio frame count & POKEY pitch match!
    let make_loop_a78 = |poll_riot: bool| -> Vec<u8> {
        let mut rom = vec![0xEAu8; 32 * 1024];
        let mut code = Vec::new();
        // Configure POKEY @ $4000 pure tone Ch1
        code.extend_from_slice(&[
            0xA9, 0x03, 0x8D, 0x0F, 0x40, // SKCTL = 3
            0xA9, 0x00, 0x8D, 0x08, 0x40, // AUDCTL = 0
            0xA9, 0x20, 0x8D, 0x00, 0x40, // AUDF1 = 0x20
            0xA9, 0xAF, 0x8D, 0x01, 0x40, // AUDC1 = pure tone vol 15
            0x8D, 0x09, 0x40, // STIMER
        ]);
        let lp = 0xC000u16 + code.len() as u16;
        if poll_riot {
            // Heavy RIOT slow-cycle polling (LDA $0280; LDA $0282; JMP lp)
            code.extend_from_slice(&[0xAD, 0x80, 0x02, 0xAD, 0x82, 0x02]);
        } else {
            // Fast ROM loop (NOP; NOP; NOP; JMP lp)
            code.extend_from_slice(&[0xEA, 0xEA, 0xEA, 0xEA]);
        }
        code.extend_from_slice(&[0x4C, (lp & 0xFF) as u8, (lp >> 8) as u8]);
        rom[0x4000..0x4000 + code.len()].copy_from_slice(&code);
        rom[0x7FFC..0x7FFE].copy_from_slice(&0xC000u16.to_le_bytes());
        let hdr = A78Header::encode_v3("SLOWCHK", 32 * 1024, 0x0001, false, false, false);
        let mut out = hdr.to_vec();
        out.extend_from_slice(&rom);
        out
    };

    let run_loop = |poll_riot: bool| -> (usize, usize) {
        let mut m = AtariMachine::with_config(AtariConfig {
            model: AtariModel::Atari7800,
            region: AtariRegion::Ntsc,
            pokey: AtariPokeyMode::Addr4000,
            ..AtariConfig::default()
        });
        m.mount_media(
            media_slots::CARTRIDGE,
            Box::new(MemoryBlockStorage::new_read_only(make_loop_a78(poll_riot))),
        )
        .unwrap();
        let mut fb = OwnedFramebuffer::new_single(320, 256);
        let mut aud = VecAudioSink::new();
        let inp = InputFrame::neutral();
        for _ in 0..5 {
            let mut ctx = FrameContext::new(&inp, &mut fb, &mut aud);
            m.run_frame(&mut ctx).unwrap();
        }
        let frames = aud.samples.len() / 2;
        // Count positive-going zero crossings on left channel to verify POKEY frequency!
        let mut crossings = 0usize;
        let left: Vec<f32> = aud.samples.iter().step_by(2).copied().collect();
        for w in left.windows(2) {
            if w[0] <= 0.0 && w[1] > 0.0 {
                crossings += 1;
            }
        }
        (frames, crossings)
    };

    let (fast_frames, fast_xings) = run_loop(false);
    let (slow_frames, slow_xings) = run_loop(true);
    assert!(
        (fast_frames as i64 - slow_frames as i64).abs() <= 4,
        "RIOT polling must preserve exact 48 kHz audio frame count (fast={fast_frames}, slow={slow_frames})"
    );
    assert!(
        (fast_xings as i64 - slow_xings as i64).abs() <= 3 && fast_xings > 50,
        "RIOT polling must preserve POKEY pitch (fast_xings={fast_xings}, slow_xings={slow_xings})"
    );

    // 2. 7800 paddles charge INPT0 cleanly when VBLANK bit 7 is clear!
    let mut m_pad = AtariMachine::with_config(AtariConfig {
        model: AtariModel::Atari7800,
        region: AtariRegion::Ntsc,
        controller: AtariController::Paddle,
        ..AtariConfig::default()
    });
    let mut fb = OwnedFramebuffer::new_single(320, 256);
    let mut aud = NullAudioSink::new();
    let mut inp = InputFrame::neutral();
    inp.pad_axes[0][0] = -20_000; // low threshold (~2000 cycles)
    m_pad.bus_mut().apply_input(&inp);
    m_pad.bus_mut().tia.write(tia_wreg::VBLANK, 0x80); // discharge capacitor
    m_pad.bus_mut().tia.write(tia_wreg::VBLANK, 0x00); // begin charging
    assert_eq!(m_pad.bus_mut().read(0x0008) & 0x80, 0x00);
    let mut ctx = FrameContext::new(&inp, &mut fb, &mut aud);
    m_pad.run_frame(&mut ctx).unwrap();
    assert!(m_pad.bus().tia.paddle_charge_cycles > 5_000);
    assert_eq!(
        m_pad.bus_mut().read(0x0008) & 0x80,
        0x80,
        "7800 paddle INPT0 must charge to 0x80"
    );
}

#[test]
fn atr15_pokey_monotonic_pcm_skctl0_16bit_cascade_stimer_and_4000_mirror() {
    let mut pokey = Pokey::new();

    // 1. Strictly monotonic 0..=15 volume-only PCM steps (zero discontinuity at vol=0 -> vol=1!)
    let mut prev = -1.0f32;
    for vol in 0u8..=15 {
        pokey.write(pokey_reg::AUDC1, 0x10 | vol);
        let s = pokey.sample_f32();
        assert!(
            s > prev,
            "POKEY PCM must be strictly monotonic at vol={vol}: {s} <= {prev}"
        );
        prev = s;
    }

    // 2. SKCTL = 0 (init state) halts polys (RANDOM=0xFF) while pure tone & PCM stay active!
    pokey.reset();
    pokey.write(pokey_reg::SKCTL, 0x00);
    pokey.write(pokey_reg::AUDF1, 2);
    pokey.write(pokey_reg::AUDC1, 0xAF); // pure tone vol 15
    pokey.write(pokey_reg::AUDC2, 0x18); // PCM vol 8
    pokey.write(pokey_reg::STIMER, 0);
    assert_eq!(pokey.read(pokey_reg::RANDOM), 0xFF);
    let mut saw_lo = false;
    let mut saw_hi = false;
    for _ in 0..400 {
        pokey.step_cycle();
        let s = pokey.sample_f32();
        if s < 0.20 {
            saw_lo = true; // PCM only (8/60 = 0.133)
        }
        if s > 0.30 {
            saw_hi = true; // PCM + pure tone ((8+15)/60 = 0.383)
        }
    }
    assert_eq!(pokey.read(pokey_reg::RANDOM), 0xFF, "SKCTL=0 holds poly counters");
    assert!(saw_lo && saw_hi, "SKCTL=0 must keep pure tones & PCM running");

    // 3. 16-bit cascaded Ch0->Ch1 exact period + STIMER resets out_bit & hp_latch
    pokey.reset();
    pokey.write(pokey_reg::SKCTL, 0x03);
    pokey.write(pokey_reg::AUDCTL, 0x54); // ch1_fast (1.79MHz) + join12 (16-bit) + HP1 (Ch1<-Ch3)
    pokey.write(pokey_reg::AUDF1, 0x05); // lo = 5
    pokey.write(pokey_reg::AUDF2, 0x01); // hi = 1 -> N = 261 -> fast 16-bit period = 261 + 7 = 268!
    pokey.write(pokey_reg::AUDC1, 0x00); // Ch1 muted
    pokey.write(pokey_reg::AUDC2, 0xAF); // Ch2 pure tone vol 15
    pokey.write(pokey_reg::STIMER, 0);
    let s0 = pokey.sample_f32();
    assert!(s0 > 0.20, "STIMER sets out_bit high");
    for _ in 0..267 {
        pokey.step_cycle();
    }
    assert_eq!(pokey.sample_f32(), s0, "Ch2 must not toggle before 268 cycles");
    pokey.step_cycle(); // 268th cycle!
    assert_eq!(pokey.sample_f32(), 0.0, "16-bit cascade must toggle on exact 268th cycle");

    // 4. POKEY $4000 mirrors across $4000..=$7FFF when cart has no $4000 RAM/ROM
    let mut m = AtariMachine::with_smoke_scenario(
        AtariConfig {
            model: AtariModel::Atari7800,
            region: AtariRegion::Ntsc,
            pokey: AtariPokeyMode::Addr4000,
            ..AtariConfig::default()
        },
        AtariSmokeScenario::A7800NtscMaria320Pokey4000,
    );
    m.bus_mut().write(0x4010, 0x37); // mirrors AUDF1 ($00)
    m.bus_mut().write(0x7FF1, 0xA8); // mirrors AUDC1 ($01)
    assert_eq!(m.bus().pokey.audf[0], 0x37);
    assert_eq!(m.bus().pokey.audc[0], 0xA8);
    let r_mirror = m.bus_mut().read(0x401A); // mirrors RANDOM ($0A)
    assert_eq!(r_mirror, m.bus().pokey.read(pokey_reg::RANDOM));
}

#[test]
fn atr16_7800_proline_per_port_swbcnt_live_toggle_and_inpt4_high() {
    let mut m = AtariMachine::with_config(AtariConfig {
        model: AtariModel::Atari7800,
        region: AtariRegion::Ntsc,
        controller: AtariController::ProLine,
        ..AtariConfig::default()
    });
    let mut inp = InputFrame::neutral();
    inp.pad_buttons[0] = button_bits::B; // P1 Right fire (INPT0 in 2-btn mode)
    inp.pad_buttons[1] = button_bits::A; // P2 Left fire (INPT3 in 2-btn mode)
    m.bus_mut().apply_input(&inp);

    // Initially SWBCNT == 0 -> BOTH ports in 1-button mode!
    assert_eq!(m.bus_mut().read(0x0008) & 0x80, 0x00, "1-btn P1 INPT0 must be 0");
    assert_eq!(m.bus_mut().read(0x000C) & 0x80, 0x00, "1-btn P1 INPT4 pulled LOW on B");
    assert_eq!(m.bus_mut().read(0x000D) & 0x80, 0x00, "1-btn P2 INPT5 pulled LOW on A");

    // Enable 2-button mode ONLY on Port 1 (`SWBCNT = 0x04, SWCHB = 0x00`) mid-frame!
    m.bus_mut().write(0x0283, 0x04);
    m.bus_mut().write(0x0282, 0x00);
    assert_eq!(m.bus_mut().read(0x0008) & 0x80, 0x80, "2-btn P1 INPT0 HIGH on B");
    assert_eq!(m.bus_mut().read(0x0009) & 0x80, 0x00, "2-btn P1 INPT1 LOW (A released)");
    assert_eq!(
        m.bus_mut().read(0x000C) & 0x80,
        0x80,
        "2-btn P1 INPT4 MUST stay HIGH (0x80) when ProLine B is pressed!"
    );
    // Port 2 must remain independent in 1-button mode!
    assert_eq!(m.bus_mut().read(0x000B) & 0x80, 0x00, "Port 2 still 1-btn -> INPT3 LOW");
    assert_eq!(m.bus_mut().read(0x000D) & 0x80, 0x00, "Port 2 still 1-btn -> INPT5 pulled LOW");

    // Dynamically disable Port 1 2-button mode mid-frame via SWCHB = 0x04!
    m.bus_mut().write(0x0282, 0x04);
    assert_eq!(m.bus_mut().read(0x0008) & 0x80, 0x00);
    assert_eq!(m.bus_mut().read(0x000C) & 0x80, 0x00);
}

#[test]
fn atr17_savekey_p2_left_no_clobber_and_savestate_rewind_rollback() {
    // 1. P2 LEFT (SWCHA bit 2 = 0) survives STA SWACNT without being clobbered by SaveKey sda_out!
    let mut m = AtariMachine::with_config(AtariConfig {
        model: AtariModel::Atari2600,
        region: AtariRegion::Ntsc,
        ..AtariConfig::default()
    });
    let mut inp = InputFrame::neutral();
    inp.pad_buttons[1] = button_bits::LEFT; // pulls SWCHA bit 2 low
    m.bus_mut().apply_input(&inp);
    assert_eq!(m.bus_mut().read(0x0280) & 0x04, 0x00);
    m.bus_mut().write(0x0281, 0x00); // STA SWACNT triggers sync_savekey_i2c()
    assert_eq!(
        m.bus_mut().read(0x0280) & 0x04,
        0x00,
        "P2 LEFT must survive STA SWACNT when SaveKey releases SDA"
    );

    // 2. SaveState / Rewind rollback across SaveKey write + flush_persistent_storage()!
    let clean_state = save_machine_state(&m, ATARI_SCHEMA_VERSION, false).unwrap();

    // Perform a SaveKey write and flush (which clears `savekey.dirty = false`!)
    m.bus_mut().savekey.data[0x0042] = 0x5A;
    m.bus_mut().savekey.dirty = true;
    m.flush_persistent_storage().unwrap();
    assert!(!m.bus().savekey.dirty);

    let post_flush_state = save_machine_state(&m, ATARI_SCHEMA_VERSION, false).unwrap();

    // Loading clean_state MUST roll back SaveKey EEPROM to 0xFF!
    load_machine_state(
        &mut m,
        &clean_state,
        ATARI_SCHEMA_VERSION,
        SchemaPolicy::StrictExact,
        false,
    )
    .unwrap();
    assert_eq!(
        m.bus().savekey.data[0x0042], 0xFF,
        "loading clean SaveState must roll back subsequent SaveKey writes"
    );

    // Loading post_flush_state MUST restore 0x5A even though dirty was false at save time!
    load_machine_state(
        &mut m,
        &post_flush_state,
        ATARI_SCHEMA_VERSION,
        SchemaPolicy::StrictExact,
        false,
    )
    .unwrap();
    assert_eq!(
        m.bus().savekey.data[0x0042], 0x5A,
        "SaveState captured after flush_persistent_storage must preserve SaveKey contents"
    );
}

#[test]
fn atr18_hsc_readonly_3000_rom_and_hscstat_entry_vectors() {
    let mut rom = vec![0xEAu8; 32 * 1024];
    // $C000: LDX #$FF; TXS; JSR $3FFA (HSCSTAT); STA $1800; JSR $3FF7; JSR $3FFD; LDA #$77; STA $1801
    let code = [
        0xA2, 0xFF, 0x9A, // LDX #$FF; TXS
        0x20, 0xFA, 0x3F, // JSR $3FFA (HSCSTAT -> A=$FF, N=1)
        0x8D, 0x00, 0x18, // STA $1800
        0x20, 0xF7, 0x3F, // JSR $3FF7 (HSCATRACT -> RTS)
        0x20, 0xFD, 0x3F, // JSR $3FFD (HSCENTER -> RTS)
        0xA9, 0x77, // LDA #$77
        0x8D, 0x01, 0x18, // STA $1801
    ];
    rom[0x4000..0x4000 + code.len()].copy_from_slice(&code);
    rom[0x7FFC..0x7FFE].copy_from_slice(&0xC000u16.to_le_bytes());
    let hdr = A78Header::encode_v3("HSC TEST", 32 * 1024, 0, false, true, false);
    let mut img = hdr.to_vec();
    img.extend_from_slice(&rom);

    let mut m = AtariMachine::with_config(AtariConfig {
        model: AtariModel::Atari7800,
        hsc_enabled: true,
        ..AtariConfig::default()
    });
    m.mount_media(
        media_slots::CARTRIDGE,
        Box::new(MemoryBlockStorage::new_read_only(img)),
    )
    .unwrap();

    // $3000..=$37FF must be strictly read-only ROM (never writable NVRAM)
    let before = m.bus().peek(0x3010);
    m.bus_mut().write(0x3010, 0x99);
    assert_eq!(m.bus().peek(0x3010), before);
    assert!(!m.bus().hsc.dirty, "writing to HSC ROM $3000..$3FFF must not dirty NVRAM");

    // $1000..=$17FF remains writable 2 KiB battery SRAM
    m.bus_mut().write(0x1010, 0xAB);
    assert_eq!(m.bus_mut().read(0x1010), 0xAB);
    assert!(m.bus().hsc.dirty);

    // Execute HSC entry vectors cleanly
    let mut fb = OwnedFramebuffer::new_single(320, 256);
    let mut aud = NullAudioSink::new();
    let inp = InputFrame::neutral();
    let mut ctx = FrameContext::new(&inp, &mut fb, &mut aud);
    for _ in 0..20 {
        m.step_instruction(&mut ctx, None).unwrap();
    }
    assert_eq!(m.bus().work_ram[0x00], 0xFF, "HSCSTAT must return A=$FF (negative)");
    assert_eq!(m.bus().work_ram[0x01], 0x77, "HSCATRACT & HSCENTER must return cleanly");
}

#[test]
fn atr19_riot_porta_wired_and_and_swacnt_pa7_edge() {
    let mut riot = Riot6532::new();

    // 1. Wired-AND pull-down: SWACNT=0xFF, SWCHA_OUT=0xFF, external pin bit 2 low -> reads bit 2 LOW!
    riot.write_reg(0x0281, 0xFF); // SWACNT = all outputs
    riot.write_reg(0x0280, 0xFF); // SWCHA_OUT = all high (passive pull-ups)
    riot.set_swcha_input(0xFB); // external pull-down on bit 2
    assert_eq!(
        riot.read_reg(0x0280),
        0xFB,
        "MOS 6532 Port A must read wired-AND external pull-down even when SWACNT=1, SWCHA_OUT=1"
    );

    // 2. Writing SWACNT ($0281) triggers PA7 edge detection!
    let mut riot2 = Riot6532::new();
    riot2.write_reg(0x0284, 0); // falling edge detect on PA7
    riot2.set_swcha_input(0xFF); // PA7 = 1
    riot2.write_reg(0x0280, 0x00); // SWCHA_OUT = 0 (still input -> PA7 still 1)
    assert_eq!(riot2.peek_reg(0x0285) & 0x40, 0x00);
    riot2.write_reg(0x0281, 0x80); // SWACNT bit 7 = output -> pulls PA7 from 1 -> 0!
    assert_eq!(
        riot2.read_reg(0x0285) & 0x40,
        0x40,
        "SWACNT write changing PA7 must latch PA7 edge flag"
    );
}

#[test]
fn atr20_p21c04_p21c06_debug_cheats_2600_cart_ram_2800_mirror_step_audio_and_a78_artifact() {
    // 1. 2600 Superchip: DebugInspector Region 1 & conditional CART: cheat read/write ram_2600 + width-masked compare
    let mut rom_sc = vec![0x00u8; 8192]; // F8 + Superchip
    rom_sc[0x0FFC] = 0x00;
    rom_sc[0x0FFD] = 0xF0;
    let mut m26 = AtariMachine::with_config(AtariConfig {
        model: AtariModel::Atari2600,
        ..AtariConfig::default()
    });
    m26.mount_media(
        media_slots::CARTRIDGE,
        Box::new(MemoryBlockStorage::new_read_only(rom_sc)),
    )
    .unwrap();
    m26.bus_mut().cart.ram_2600[0x10] = 0x42;

    let mut dbg_buf = [0u8; 1];
    assert_eq!(m26.read_memory(1, 0x10, &mut dbg_buf), 1);
    assert_eq!(dbg_buf[0], 0x42, "DebugInspector Region 1 on 2600 must read ram_2600");

    // Conditional CART: cheat with unmasked high bits in compare value (0xFF42 masked to 0x42 for U8!)
    let mut table = wasmulator_core_api::CheatTable::new();
    table.add(wasmulator_core_api::CheatEntry {
        id: 1,
        name: String::from("SC_CMP"),
        raw_code: String::from("CART:0010:99=42"),
        enabled: true,
        kind: wasmulator_core_api::CheatKind::RamWrite {
            region_id: 1,
            addr: 0x0010,
            value: 0x99,
            width: wasmulator_core_api::CheatWidth::U8,
            compare: Some(0xFF42), // upper byte must be masked to width (0xFF)
        },
    });
    m26.sync_cheats(&table);
    assert_eq!(
        m26.bus().cart.ram_2600[0x10], 0x99,
        "2600 CART: conditional cheat must compare against ram_2600 with width-masked compare"
    );

    // 2. Region 3 (TIA_REGS) & Region 6 (POKEY_REGS) expose write-shadow values
    m26.write_memory(3, u32::from(tia_wreg::COLUBK), &[0x44]);
    assert_eq!(m26.read_memory(3, u32::from(tia_wreg::COLUBK), &mut dbg_buf), 1);
    assert_eq!(dbg_buf[0], 0x44, "TIA_REGS debug read must return COLUBK shadow");

    // 3. 7800 Work RAM mirror $2800..=$2FFF in DebugInspector & cheats + POKEY_REGS debug read
    let mut m78 = AtariMachine::with_config(AtariConfig {
        model: AtariModel::Atari7800,
        pokey: AtariPokeyMode::Addr4000,
        ..AtariConfig::default()
    });
    m78.write_memory(6, u32::from(pokey_reg::AUDF1), &[0x28]);
    assert_eq!(m78.read_memory(6, u32::from(pokey_reg::AUDF1), &mut dbg_buf), 1);
    assert_eq!(dbg_buf[0], 0x28, "POKEY_REGS debug read must return AUDF1 shadow");

    m78.write_memory(0, 0x2810, &[0x6B]);
    assert_eq!(m78.bus().work_ram[0x0810], 0x6B, "Region 0 write to $2810 mirrors work_ram[$0810]");
    assert_eq!(m78.read_memory(0, 0x2810, &mut dbg_buf), 1);
    assert_eq!(dbg_buf[0], 0x6B);

    let mut table78 = wasmulator_core_api::CheatTable::new();
    table78.add(wasmulator_core_api::CheatEntry {
        id: 1,
        name: String::from("MIRROR28"),
        raw_code: String::from("2810:7C=6B"),
        enabled: true,
        kind: wasmulator_core_api::CheatKind::RamWrite {
            region_id: 0,
            addr: 0x2810,
            value: 0x7C,
            width: wasmulator_core_api::CheatWidth::U8,
            compare: Some(0x6B),
        },
    });
    m78.sync_cheats(&table78);
    assert_eq!(m78.bus().work_ram[0x0810], 0x7C, "7800 $2800..$2FFF mirror cheat must apply");

    // 4. step_instruction() flushes audio to AudioSink
    let mut m_step = AtariMachine::with_config(AtariConfig {
        model: AtariModel::Atari2600,
        ..AtariConfig::default()
    });
    let mut fb = OwnedFramebuffer::new_single(320, 256);
    let mut aud = VecAudioSink::new();
    let inp = InputFrame::neutral();
    let mut ctx = FrameContext::new(&inp, &mut fb, &mut aud);
    for _ in 0..500 {
        m_step.step_instruction(&mut ctx, None).unwrap();
    }
    assert!(
        !aud.samples.is_empty(),
        "step_instruction() must flush audio samples to sink"
    );

    // 5. .a78 `artifact_composite` (tv_type bit 1) applied automatically in Auto mode
    let mut hdr_art = A78Header::encode_v3("ARTIFACT", 32 * 1024, 0, false, false, false);
    hdr_art[57] = 0x02; // NTSC + composite artifact colors
    let mut img_art = hdr_art.to_vec();
    img_art.extend_from_slice(&vec![0xEAu8; 32 * 1024]);
    let mut m_auto = AtariMachine::new(); // AtariModel::Auto
    assert!(!m_auto.config().artifact_colors);
    m_auto
        .mount_media(
            media_slots::CARTRIDGE,
            Box::new(MemoryBlockStorage::new_read_only(img_art)),
        )
        .unwrap();
    assert!(
        m_auto.config().artifact_colors,
        ".a78 detected_artifact must be applied in Auto mode"
    );
}

#[test]
fn atr21_tia_vsync_glitch_ignored_and_trailing_rows_cleared() {
    let mut tia = Tia::new(AtariRegion::Ntsc);
    // Advance 240 scanlines (240 - 22 top_crop = 218 visible rows), filling fb_indices with non-zero color
    tia.write(tia_wreg::VBLANK, 0x00);
    tia.write(tia_wreg::COLUBK, 0x46);
    for _ in 0..(76 * 240) {
        tia.step_cpu_cycle();
    }
    assert_eq!(tia.frame_lines, 240);
    assert_ne!(tia.fb_indices[210 * 160], 0);

    // 1-cycle spurious VSYNC glitch (0 scanlines elapsed with VSYNC=1) MUST NOT end frame!
    tia.write(tia_wreg::VSYNC, 0x02);
    tia.step_cpu_cycle();
    tia.write(tia_wreg::VSYNC, 0x00);
    assert!(!tia.frame_complete, "1-cycle VSYNC glitch must not end frame");
    assert!(tia.frame_lines >= 230);

    // Now simulate a valid 3-line VSYNC at a shorter height (e.g. scanline = 220 -> height = 198 < 228)
    tia.presented_height = 228;
    tia.scanline = 220;
    tia.frame_lines = 220;
    tia.write(tia_wreg::VSYNC, 0x02);
    for _ in 0..(76 * 3) {
        tia.step_cpu_cycle();
    }
    tia.write(tia_wreg::VSYNC, 0x00);
    assert!(tia.frame_complete, "valid 3-line VSYNC completes frame");
    assert!(tia.presented_height < 228);
    // Trailing rows beyond new presented_height must be cleared to 0!
    let trailing_idx = usize::from(tia.presented_height) * 160;
    assert_eq!(
        tia.fb_indices[trailing_idx], 0,
        "shrinking dynamic frame height must zero trailing fb_indices rows"
    );
}
