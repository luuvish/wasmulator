// SPDX-License-Identifier: MIT
//! Mega Drive hardware tests:
//! - Motorola 68000 `TAS` write-suppress quirk
//! - Z80 `BUSREQ`/`RESET`, 9-bit serial bank register (`$6000`), and Z80 VBlank IRQ
//! - Auto-region detection & manual override (`Auto` / `NtscU` / `NtscJ` / `Pal`)
//! - `.smd` copier deinterleave
//! - SSF2 bank switching (`$A130F3..=$A130FF`, >4 MiB ROM)
//! - Battery SRAM (odd/even/16-bit + `$A130F1` latch) & Serial I2C EEPROMs (`24C01`..`24C65`)
//! - Clean-room SVP (Samsung SSP1601 DSP) execution + DRAM + 68k cell translation window
//! - 3-button, 6-button, Sega Team Player 4P, and EA 4-Way Play 4P input protocols.

use wasmulator_core_api::{
    button_bits, FrameContext, InputFrame, Machine, NullAudioSink, OwnedFramebuffer,
};
use wasmulator_cpu_m68k::{BusM68k, CpuM68k};
use wasmulator_md::{
    build_synthetic_smoke_rom, deinterleave_smd_if_needed, detect_region_from_header,
    is_smd_format, EepromConfig, EepromKind, EepromWiring, MdBus, MdCartridge, MdEffectiveRegion,
    MdIoController, MdMachine, MdMultitapMode, MdPadMode, MdRegionSetting, MdVideoOptions,
    SramAccessMode, SvpCore,
};

#[test]
fn m68k_tas_memory_write_suppress_quirk_on_mega_drive_bus() {
    // Assemble tiny ROM:
    //   MOVE.B #$05, ($FF0100).L
    //   TAS ($FF0100).L          -> on Mega Drive, must NOT set bit 7 in memory!
    //   MOVEQ #$05, D0
    //   TAS D0                   -> register TAS ALWAYS sets bit 7 (`0x85`)!
    //   STOP #$2700
    let mut rom = vec![0u8; 4096];
    rom[0..4].copy_from_slice(&0x00FF_FE00u32.to_be_bytes());
    rom[4..8].copy_from_slice(&0x0000_0200u32.to_be_bytes());
    let code: &[u16] = &[
        0x13FC, 0x0005, 0x00FF, 0x0100, // MOVE.B #$05, $FF0100.L
        0x4AF9, 0x00FF, 0x0100, // TAS $FF0100.L
        0x7005, // MOVEQ #5, D0
        0x4AC0, // TAS D0
        0x4E72, 0x2700, // STOP #$2700
    ];
    for (i, &w) in code.iter().enumerate() {
        rom[0x200 + i * 2..0x200 + i * 2 + 2].copy_from_slice(&w.to_be_bytes());
    }

    let mut bus = MdBus::new(MdEffectiveRegion::NtscU, MdVideoOptions::default());
    bus.cart = Some(MdCartridge::from_bytes(&rom).unwrap());
    let mut cpu = CpuM68k::new();
    cpu.reset(&mut bus);

    for _ in 0..8 {
        cpu.step(&mut bus);
    }

    assert_eq!(
        bus.wram[0x0100], 0x05,
        "Mega Drive hardware TAS must NOT write bit 7 back to RAM"
    );
    assert_eq!(
        cpu.d[0] & 0xFF,
        0x85,
        "register TAS D0 must still set bit 7"
    );
}

#[test]
fn z80_busreq_reset_9bit_bank_window_and_vblank_irq() {
    // Cartridge with a marker byte `0xA7` at ROM address `0x028010` (bank = 5, offset = 0x0010 -> Z80 `$8010`)
    let mut rom = vec![0u8; 256 * 1024];
    rom[0..4].copy_from_slice(&0x00FF_FE00u32.to_be_bytes());
    rom[4..8].copy_from_slice(&0x0000_0200u32.to_be_bytes());
    // 68k simply stops immediately; test loads Z80 RAM via bus directly
    rom[0x200..0x204].copy_from_slice(&[0x4E, 0x72, 0x27, 0x00]);
    rom[0x02_8010] = 0xA7;

    let mut machine = MdMachine::new();
    machine.load_cartridge_bytes(&rom).unwrap();

    // 68k requests Z80 bus & releases Z80 reset to program Z80 RAM
    machine.bus_mut().write16(0xA1_1100, 0x0100);
    machine.bus_mut().write16(0xA1_1200, 0x0100);
    assert_eq!(
        machine.bus_mut().read16(0xA1_1100) & 0x0100,
        0x0000,
        "BUSREQ granted reads bit 8 == 0"
    );

    // Z80 program at $0000:
    // - Set IM 1, EI, SP=$1FFF
    // - Shift 9-bit bank value `5` (binary 0_0000_0101, LSB first!) into `$6000`
    // - Read byte at `$8010` (68k `$028010` == `0xA7`) and store into Z80 RAM `$1000`
    // - Halt waiting for VBlank IRQ at `$0038`, which increments Z80 RAM `$1001` and RETI!
    let mut zprog = vec![
        0x31, 0xFF, 0x1F, // LD SP, 0x1FFF
        0xED, 0x56, // IM 1
        0xFB, // EI
    ];
    // Shift 9 bits of bank = 5 (bits 0..=8: 1,0,1,0,0,0,0,0,0)
    for bit in 0..9u16 {
        let v = ((5u16 >> bit) & 1) as u8;
        zprog.extend_from_slice(&[0x3E, v, 0x32, 0x00, 0x60]); // LD A, v; LD ($6000), A
    }
    zprog.extend_from_slice(&[
        0x3A, 0x10, 0x80, // LD A, ($8010)
        0x32, 0x00, 0x10, // LD ($1000), A
        0x76, // HALT
        0x18, 0xFD, // JR -3
    ]);
    // Jump from $0000 to main program at $0050 so IM 1 vector $0038 is untouched.
    for (i, &b) in [0xC3u8, 0x50, 0x00].iter().enumerate() {
        machine.bus_mut().write8(0xA0_0000 + i as u32, b);
    }
    for (i, &b) in zprog.iter().enumerate() {
        machine.bus_mut().write8(0xA0_0050 + i as u32, b);
    }
    // IM 1 handler at `$0038`: LD HL, $1001; INC (HL); EI; RET
    let irq_handler = [0x21u8, 0x01, 0x10, 0x34, 0xFB, 0xC9];
    for (i, &b) in irq_handler.iter().enumerate() {
        machine.bus_mut().write8(0xA0_0038 + i as u32, b);
    }

    // Pulse Z80 reset and release BUSREQ so Z80 runs!
    machine.bus_mut().write16(0xA1_1200, 0x0000);
    machine.bus_mut().write16(0xA1_1100, 0x0000);
    machine.bus_mut().write16(0xA1_1200, 0x0100);
    assert_eq!(
        machine.bus_mut().read16(0xA1_1100) & 0x0100,
        0x0100,
        "running Z80 reads BUSREQ bit 8 == 1"
    );

    let mut fb = OwnedFramebuffer::new_single(320, 480);
    let mut audio = NullAudioSink::new();
    let input = InputFrame::neutral();
    for _ in 0..3 {
        let mut ctx = FrameContext::new(&input, &mut fb, &mut audio).with_present_video(false);
        machine.run_frame(&mut ctx).unwrap();
    }

    assert_eq!(machine.bus().z80_bank, 5, "9-bit bank register latched 5");
    assert_eq!(
        machine.bus().z80_ram[0x1000],
        0xA7,
        "Z80 read 68k ROM byte 0xA7 through 32 KiB bank window"
    );
    assert!(
        machine.bus().z80_ram[0x1001] >= 2,
        "Z80 serviced VBlank IM 1 IRQ (count={})",
        machine.bus().z80_ram[0x1001]
    );
}

#[test]
fn region_detection_version_register_and_ntsc_pal_switching() {
    assert_eq!(
        detect_region_from_header(b"U               "),
        MdEffectiveRegion::NtscU
    );
    assert_eq!(
        detect_region_from_header(b"J               "),
        MdEffectiveRegion::NtscJ
    );
    assert_eq!(
        detect_region_from_header(b"E               "),
        MdEffectiveRegion::Pal
    );
    assert_eq!(
        detect_region_from_header(b"1               "),
        MdEffectiveRegion::NtscJ
    );
    assert_eq!(
        detect_region_from_header(b"4               "),
        MdEffectiveRegion::NtscU
    );
    assert_eq!(
        detect_region_from_header(b"8               "),
        MdEffectiveRegion::Pal
    );
    assert_eq!(
        detect_region_from_header(b"F               "),
        MdEffectiveRegion::NtscU
    );

    assert_eq!(MdEffectiveRegion::NtscJ.version_register(), 0x20);
    assert_eq!(MdEffectiveRegion::NtscU.version_register(), 0xA0);
    assert_eq!(MdEffectiveRegion::Pal.version_register(), 0xE0);

    let mut rom = build_synthetic_smoke_rom();
    rom[0x1F0..0x200].copy_from_slice(b"E               "); // PAL-only ROM

    let mut machine = MdMachine::new();
    machine.load_cartridge_bytes(&rom).unwrap();
    assert_eq!(machine.effective_region(), MdEffectiveRegion::Pal);
    assert_eq!(machine.descriptor().native_fps_num, 53_203_424);
    assert_eq!(machine.bus_mut().read8(0xA1_0001), 0xE0);

    // Override to NTSC-J
    assert!(machine.set_region(MdRegionSetting::NtscJ));
    assert_eq!(machine.effective_region(), MdEffectiveRegion::NtscJ);
    assert_eq!(machine.descriptor().native_fps_num, 53_693_175);
    assert_eq!(machine.bus_mut().read8(0xA1_0001), 0x20);
}

#[test]
fn smd_deinterleave_roundtrip_is_byte_exact() {
    let linear = build_synthetic_smoke_rom();
    assert!(!is_smd_format(&linear));

    // Encode linear 64 KiB ROM into 512-byte headered `.smd` (4 × 16 KiB interleaved blocks)
    let mut smd = vec![0u8; 512 + linear.len()];
    smd[0] = (linear.len() / 16_384) as u8;
    smd[1] = 0x03;
    smd[8] = 0xAA;
    smd[9] = 0xBB;
    smd[10] = 0x06;
    for b in 0..(linear.len() / 16_384) {
        let src = &linear[b * 16_384..(b + 1) * 16_384];
        let dst = &mut smd[512 + b * 16_384..512 + (b + 1) * 16_384];
        for i in 0..8192 {
            dst[i] = src[i * 2 + 1]; // odd bytes in first 8 KiB
            dst[8192 + i] = src[i * 2]; // even bytes in second 8 KiB
        }
    }

    assert!(is_smd_format(&smd));
    let decoded = deinterleave_smd_if_needed(&smd);
    assert_eq!(decoded, linear);
}

#[test]
fn ssf2_bank_switching_and_sram_modes() {
    // 6 MiB ROM (`12 × 512 KiB` banks) where each bank `k` starts with marker byte `0xC0 + k`
    let mut rom = vec![0u8; 12 * 512 * 1024];
    rom[0x100..0x110].copy_from_slice(b"SEGA SSF        ");
    for bank in 0..12usize {
        rom[bank * 512 * 1024] = 0xC0 + bank as u8;
    }

    let mut bus = MdBus::new(MdEffectiveRegion::NtscU, MdVideoOptions::default());
    bus.cart = Some(MdCartridge::from_bytes(&rom).unwrap());
    assert!(bus.cart.as_ref().unwrap().ssf2_enabled);
    assert_eq!(bus.read8(0x08_0000), 0xC1); // Slot 1 default bank 1

    // Map bank 11 into Slot 1 (`$A130F3`) and bank 9 into Slot 7 (`$A130FF`)
    bus.write8(0xA1_30F3, 11);
    bus.write8(0xA1_30FF, 9);
    assert_eq!(bus.read8(0x08_0000), 0xC0 + 11);
    assert_eq!(bus.read8(0x38_0000), 0xC0 + 9);

    // Test 16-bit Word SRAM & `$A130F1` enable/write-protect
    let mut sram_rom = vec![0u8; 64 * 1024];
    sram_rom[0x1B0..0x1B4].copy_from_slice(&[b'R', b'A', 0xE0, 0x20]); // 16-bit battery SRAM
    sram_rom[0x1B4..0x1B8].copy_from_slice(&0x0020_0000u32.to_be_bytes());
    sram_rom[0x1B8..0x1BC].copy_from_slice(&0x0020_1FFFu32.to_be_bytes());
    bus.cart = Some(MdCartridge::from_bytes(&sram_rom).unwrap());
    assert_eq!(bus.cart.as_ref().unwrap().sram_mode, SramAccessMode::Word16);

    bus.write8(0xA1_30F1, 0x01); // Enable SRAM writable
    bus.write16(0x20_0010, 0x1234);
    assert_eq!(bus.read16(0x20_0010), 0x1234);
    bus.write8(0xA1_30F1, 0x03); // Enable write-protect
    bus.write16(0x20_0010, 0x9999);
    assert_eq!(
        bus.read16(0x20_0010),
        0x1234,
        "write-protect blocks SRAM writes"
    );
}

/// Bit-bangs an I2C START, bytes, and STOP over a `MdBus` for the given EEPROM wiring.
fn i2c_drive(bus: &mut MdBus, wiring: EepromWiring, scl: bool, sda: bool) {
    match wiring {
        EepromWiring::Sega | EepromWiring::AcclaimB => {
            let v = u8::from(sda) | (u8::from(scl) << 1);
            bus.write8(0x20_0001, v);
        }
        EepromWiring::AcclaimA => {
            bus.write8(0x20_0001, u8::from(sda));
            bus.write8(0x20_0000, u8::from(scl));
        }
        EepromWiring::Ea => {
            let v = (if sda { 0x80 } else { 0 }) | (if scl { 0x40 } else { 0 });
            bus.write8(0x20_0001, v);
        }
        EepromWiring::Codemasters => {
            let v = u8::from(sda) | (u8::from(scl) << 1);
            bus.write8(0x30_0000, v);
        }
    }
}

fn i2c_read_sda(bus: &mut MdBus, wiring: EepromWiring) -> bool {
    match wiring {
        EepromWiring::Sega | EepromWiring::AcclaimA | EepromWiring::AcclaimB => {
            (bus.read8(0x20_0001) & 0x01) != 0
        }
        EepromWiring::Ea => (bus.read8(0x20_0001) & 0x80) != 0,
        EepromWiring::Codemasters => (bus.read8(0x38_0001) & 0x80) != 0,
    }
}

fn i2c_start(bus: &mut MdBus, w: EepromWiring) {
    i2c_drive(bus, w, true, true);
    i2c_drive(bus, w, true, false);
    i2c_drive(bus, w, false, false);
}

fn i2c_stop(bus: &mut MdBus, w: EepromWiring) {
    i2c_drive(bus, w, false, false);
    i2c_drive(bus, w, true, false);
    i2c_drive(bus, w, true, true);
}

fn i2c_write_byte(bus: &mut MdBus, w: EepromWiring, byte: u8) -> bool {
    for bit in (0..8).rev() {
        let sda = ((byte >> bit) & 1) != 0;
        i2c_drive(bus, w, false, sda);
        i2c_drive(bus, w, true, sda);
        i2c_drive(bus, w, false, sda);
    }
    // 9th clock ACK
    i2c_drive(bus, w, false, true);
    i2c_drive(bus, w, true, true);
    let ack_low = !i2c_read_sda(bus, w);
    i2c_drive(bus, w, false, true);
    ack_low
}

fn i2c_read_byte(bus: &mut MdBus, w: EepromWiring, send_ack: bool) -> u8 {
    let mut val = 0u8;
    for _ in 0..8 {
        i2c_drive(bus, w, true, true);
        val = (val << 1) | u8::from(i2c_read_sda(bus, w));
        i2c_drive(bus, w, false, true);
    }
    // 9th clock master ACK (0) or NACK (1)
    let ack_sda = !send_ack;
    i2c_drive(bus, w, false, ack_sda);
    i2c_drive(bus, w, true, ack_sda);
    i2c_drive(bus, w, false, ack_sda);
    val
}

#[test]
fn serial_i2c_eeprom_protocols_across_all_chip_and_pin_variants() {
    let cases = [
        (EepromKind::X24C01, EepromWiring::Sega, 0x15u16, 0xA5u8),
        (EepromKind::X24C01, EepromWiring::Ea, 0x2Au16, 0x5Cu8),
        (EepromKind::X24C02, EepromWiring::AcclaimA, 0x42u16, 0x99u8),
        (
            EepromKind::X24C08,
            EepromWiring::Codemasters,
            0x234u16,
            0x7Eu8,
        ),
        (
            EepromKind::X24C65,
            EepromWiring::AcclaimB,
            0x1234u16,
            0xD3u8,
        ),
    ];

    for (kind, wiring, addr, value) in cases {
        let mut bus = MdBus::new(MdEffectiveRegion::NtscU, MdVideoOptions::default());
        let mut cart = MdCartridge::from_bytes(&vec![0u8; 4096]).unwrap();
        cart.attach_eeprom(EepromConfig { kind, wiring });
        bus.cart = Some(cart);

        // Write `value` to `addr`
        i2c_start(&mut bus, wiring);
        match kind {
            EepromKind::X24C01 => {
                assert!(i2c_write_byte(&mut bus, wiring, (addr as u8) << 1));
                assert!(i2c_write_byte(&mut bus, wiring, value));
            }
            EepromKind::X24C65 => {
                assert!(i2c_write_byte(&mut bus, wiring, 0xA0));
                assert!(i2c_write_byte(&mut bus, wiring, (addr >> 8) as u8));
                assert!(i2c_write_byte(&mut bus, wiring, addr as u8));
                assert!(i2c_write_byte(&mut bus, wiring, value));
            }
            _ => {
                let bank = ((addr >> 8) as u8) << 1;
                assert!(i2c_write_byte(&mut bus, wiring, 0xA0 | bank));
                assert!(i2c_write_byte(&mut bus, wiring, addr as u8));
                assert!(i2c_write_byte(&mut bus, wiring, value));
            }
        }
        i2c_stop(&mut bus, wiring);
        assert!(bus.cart.as_ref().unwrap().is_save_dirty());

        // Read back from `addr`
        let read_back = match kind {
            EepromKind::X24C01 => {
                i2c_start(&mut bus, wiring);
                assert!(i2c_write_byte(&mut bus, wiring, ((addr as u8) << 1) | 1));
                let b = i2c_read_byte(&mut bus, wiring, false);
                i2c_stop(&mut bus, wiring);
                b
            }
            EepromKind::X24C65 => {
                i2c_start(&mut bus, wiring);
                assert!(i2c_write_byte(&mut bus, wiring, 0xA0));
                assert!(i2c_write_byte(&mut bus, wiring, (addr >> 8) as u8));
                assert!(i2c_write_byte(&mut bus, wiring, addr as u8));
                i2c_start(&mut bus, wiring);
                assert!(i2c_write_byte(&mut bus, wiring, 0xA1));
                let b = i2c_read_byte(&mut bus, wiring, false);
                i2c_stop(&mut bus, wiring);
                b
            }
            _ => {
                let bank = ((addr >> 8) as u8) << 1;
                i2c_start(&mut bus, wiring);
                assert!(i2c_write_byte(&mut bus, wiring, 0xA0 | bank));
                assert!(i2c_write_byte(&mut bus, wiring, addr as u8));
                i2c_start(&mut bus, wiring);
                assert!(i2c_write_byte(&mut bus, wiring, 0xA1 | bank));
                let b = i2c_read_byte(&mut bus, wiring, false);
                i2c_stop(&mut bus, wiring);
                b
            }
        };

        assert_eq!(
            read_back, value,
            "EEPROM {kind:?} ({wiring:?}) roundtrip failed"
        );
    }
}

#[test]
fn clean_room_svp_ssp1601_dsp_comm_multiply_and_cell_window() {
    let mut svp = SvpCore::new();
    // Place real Samsung SSP1601 program in IRAM starting at `PC = 0x0000`:
    //   LDI X, 0x0100   (op = 0x0810, imm = 0x0100)
    //   LDI Y, 0x0080   (op = 0x0820, imm = 0x0080)
    //   LD A, P         (op = 0x0037 -> A = ((0x100 * 0x80) << 1) = 0x0001_0000)
    //   ADD A, EXT3     (op = 0x800B -> A_hi += XST; reading EXT3 clears bit 1)
    //   LD EXT3, A      (op = 0x00B3 -> write result to 68k XST, setting status bit 0)
    svp.pc = 0x0000;
    svp.iram[0] = 0x0810; // LDI GR1 (X), imm16
    svp.iram[1] = 0x0100;
    svp.iram[2] = 0x0820; // LDI GR2 (Y), imm16
    svp.iram[3] = 0x0080;
    svp.iram[4] = 0x0037; // LD GR3 (A), GR7 (P)
    svp.iram[5] = 0x800B; // ADD A, EXT3 (XST)
    svp.iram[6] = 0x00B3; // LD EXT3 (XST), GR3 (A)

    // 68k writes command 0x0040 to `$A15000` -> sets status bit 1 (`0x0002`, 68k->SSP pending)
    svp.write_comm16(0xA1_5000, 0x0040);
    assert_eq!(svp.peek_comm16(0xA1_5004) & 0x0002, 0x0002);

    let dummy_rom = [0u8; 4096];
    svp.run_cycles(&dummy_rom, 7);

    // Status bit 0 (SSP->68k ready) must be set; XST == 0x0001 + 0x0040 == 0x0041!
    assert_eq!(svp.peek_comm16(0xA1_5004) & 0x0001, 0x0001);
    assert_eq!(svp.read_comm16(0xA1_5000), 0x0041);
    // Reading XST cleared bit 0
    assert_eq!(svp.read_comm16(0xA1_5004) & 0x0001, 0x0000);

    // Verify linear DRAM -> 8×8 4bpp tile cell translation window #1 (`0x390000`)
    // Row 1 of Cell (0,0) lives at DRAM word 64 (byte offset 128) -> Cell1 word index 2 (byte offset 4)!
    svp.write_dram16(128, 0x5A3C);
    assert_eq!(svp.read_cell1_16(4), 0x5A3C);
}

#[test]
fn input_3button_6button_team_player_and_ea_4way_play() {
    let mut io = MdIoController::new();
    let reg = MdEffectiveRegion::NtscU;

    // 1. 6-Button handshake (`C` = `button_bits::R`, `X/Y/Z/MODE` in phase 6)
    let mut frame = InputFrame::neutral();
    frame.pad_buttons[0] =
        button_bits::UP | button_bits::R | button_bits::X | button_bits::Z | button_bits::MODE;
    frame.pad_buttons[1] = button_bits::DOWN | button_bits::B;
    frame.pad_buttons[2] = button_bits::LEFT | button_bits::A;
    frame.pad_buttons[3] = button_bits::RIGHT | button_bits::START | button_bits::Y;
    io.latch_input(&frame);

    io.pad_mode = MdPadMode::SixButton;
    io.write_reg(0x04, 0x40); // Port 1 CTRL: TH output
    io.write_reg(0x01, 0x40); // Phase 0 (TH=1)
    let p0 = io.read_reg(0x01, reg);
    assert_eq!(p0 & 0x01, 0, "UP pressed (active-low)");
    assert_eq!(p0 & 0x20, 0, "C (`button_bits::R`) pressed (active-low)");

    // Toggle TH 1->0->1->0->1->0 (reaches Phase 5: low 4 bits all 0 = 6-button signature)
    io.write_reg(0x01, 0x00); // Phase 1
    io.write_reg(0x01, 0x40); // Phase 2
    io.write_reg(0x01, 0x00); // Phase 3
    io.write_reg(0x01, 0x40); // Phase 4
    io.write_reg(0x01, 0x00); // Phase 5
    assert_eq!(
        io.read_reg(0x01, reg) & 0x0F,
        0x00,
        "6-btn detect signature"
    );

    io.write_reg(0x01, 0x40); // Phase 6: [C, B, Mode, X, Y, Z]
    let p6 = io.read_reg(0x01, reg);
    assert_eq!(p6 & 0x08, 0, "MODE pressed");
    assert_eq!(p6 & 0x04, 0, "X pressed");
    assert_ne!(p6 & 0x02, 0, "Y released");
    assert_eq!(p6 & 0x01, 0, "Z pressed");

    // 25 scanlines timeout resets 6-button counter back to Phase 0
    for _ in 0..30 {
        io.tick_scanline();
    }
    io.write_reg(0x01, 0x00); // Back to Phase 1 (normal TH=0, NOT phase 7!)
    assert_eq!(io.read_reg(0x01, reg) & 0x03, 0x02, "UP pressed, DOWN high");

    // 2. Sega Team Player 4P nibble stream (`CTRL1 = 0x60`)
    io.reset();
    io.latch_input(&frame);
    io.write_reg(0x04, 0x60); // TH + TR outputs -> auto-enables Team Player!
    io.write_reg(0x01, 0x60); // TH=1, TR=1 -> idle ID 0x73
    assert_eq!(io.read_reg(0x01, reg) & 0x1F, 0x13);

    io.write_reg(0x01, 0x20); // TH=0, TR=1 -> start packet (index 0 -> 0x0F)
    assert_eq!(io.read_reg(0x01, reg) & 0x0F, 0x0F);

    let mut nibbles = Vec::new();
    let mut tr = true;
    for _ in 0..18 {
        tr = !tr;
        io.write_reg(0x01, if tr { 0x20 } else { 0x00 });
        nibbles.push(io.read_reg(0x01, reg) & 0x0F);
    }
    // Nibbles 0..1 = ID (0, 0), 2..5 = pad types (1,1,1,1 for 6-btn),
    // 6..8 = P1 (dpad, sacb, mxyz), 9..11 = P2, 12..14 = P3, 15..17 = P4!
    assert_eq!(&nibbles[0..6], &[0, 0, 1, 1, 1, 1]);
    assert_eq!(nibbles[12] & 0x04, 0, "Team Player P3 LEFT pressed");
    assert_eq!(nibbles[13] & 0x04, 0, "Team Player P3 A pressed");
    assert_eq!(nibbles[15] & 0x08, 0, "Team Player P4 RIGHT pressed");
    assert_eq!(nibbles[16] & 0x08, 0, "Team Player P4 START pressed");
    assert_eq!(nibbles[17] & 0x02, 0, "Team Player P4 Y pressed");

    // 3. EA 4-Way Play (`CTRL2 = 0x7F`, `DATA2 = 0x0C | (player << 4)`)
    io.reset();
    io.multitap_mode = MdMultitapMode::Auto;
    io.latch_input(&frame);
    io.write_reg(0x05, 0x7F); // Port 2 CTRL = 0x7F
    io.write_reg(0x04, 0x40); // Port 1 CTRL = 0x40
    io.write_reg(0x02, 0x7C); // ID probe
    io.write_reg(0x01, 0x00);
    assert_eq!(io.read_reg(0x01, reg) & 0x3F, 0x00, "EA 4-Way ID probe");
    // Select Player 3 (`0x2C`)
    io.write_reg(0x02, 0x2C);
    io.write_reg(0x01, 0x40);
    assert_eq!(io.read_reg(0x01, reg) & 0x04, 0, "EA 4-Way P3 LEFT pressed");
    // Select Player 4 (`0x3C`)
    io.write_reg(0x02, 0x3C);
    io.write_reg(0x01, 0x00);
    assert_eq!(
        io.read_reg(0x01, reg) & 0x20,
        0,
        "EA 4-Way P4 START pressed"
    );
}

#[test]
fn wram_mirroring_z80_word_quirk_and_svp_auto_detect() {
    let mut bus = MdBus::new(MdEffectiveRegion::NtscU, MdVideoOptions::default());

    // 1. 68k WRAM mirrored every 64 KiB across `0xE00000..=0xFFFFFF`
    bus.write16(0xE0_1234, 0xBEEF);
    assert_eq!(bus.read16(0xFF_1234), 0xBEEF);
    assert_eq!(bus.read16(0xE5_1234), 0xBEEF);

    // 2. 68k word write to Z80 RAM writes ONLY high byte; word read duplicates byte
    bus.write16(0xA1_1100, 0x0100);
    bus.write16(0xA1_1200, 0x0100);
    bus.write16(0xA0_0020, 0xABCD);
    assert_eq!(bus.z80_ram[0x0020], 0xAB);
    assert_eq!(bus.z80_ram[0x0021], 0x00);
    assert_eq!(bus.read16(0xA0_0020), 0xABAB);

    // 3. Auto-detect SVP from official Virtua Racing product code (`MK-1229`) & verify 68k bus access
    let mut svp_rom = vec![0u8; 4096];
    svp_rom[0x100..0x110].copy_from_slice(b"SEGA MEGA DRIVE ");
    svp_rom[0x180..0x18E].copy_from_slice(b"GM MK-1229 -00");
    bus.cart = Some(MdCartridge::from_bytes(&svp_rom).unwrap());
    assert!(bus.cart.as_ref().unwrap().svp.is_some());

    bus.write16(0x30_0080, 0x4321); // SVP DRAM offset 128
    assert_eq!(bus.read16(0x30_0080), 0x4321);
    assert_eq!(bus.read16(0x39_0004), 0x4321); // Cell translation window #1
    bus.write16(0xA1_5000, 0x0077);
    assert_eq!(bus.read16(0xA1_5004) & 0x0002, 0x0002);
}

#[test]
fn psg_even_byte_writes_ignored_and_svp_pmc_double_indirect_and_vdp_dma_delay() {
    let mut bus = MdBus::new(MdEffectiveRegion::NtscU, MdVideoOptions::default());

    // 1. Even byte writes to PSG ($C00010/$12/$14/$16) do not strobe /LDS; odd writes ($C00011) do.
    let psg_before = bus.audio.psg.snapshot();
    bus.write8(0xC0_0010, 0x90); // Ch0 volume = 0 (loud) on invalid even lane -> must be ignored!
    assert_eq!(
        bus.audio.psg.snapshot(),
        psg_before,
        "even byte write to $C00010 must not modify SN76489 PSG state"
    );
    bus.write8(0xC0_0011, 0x90); // Odd lane -> valid PSG write!
    assert_ne!(
        bus.audio.psg.snapshot(),
        psg_before,
        "odd byte write to $C00011 must update SN76489 PSG state"
    );

    // 2. Real SSP1601 PMC/PM4 IRAM copy via `((r0))`, `LD d, (A)`, carry `L` branch, and
    //    1-word VDP 68k->VRAM DMA bus-latch delay from SVP DRAM (`0x300000..=0x3BFFFF`).
    let mut rom = vec![0u8; 64 * 1024];
    rom[0x100..0x110].copy_from_slice(b"SEGA MEGA DRIVE ");
    rom[0x180..0x18E].copy_from_slice(b"GM G-7001  -00"); // JP Virtua Racing SVP code
                                                          // Place 2 data words at ROM word 0x0500 (byte 0x0A00) to copy via `((r0))` and read via `(A)`.
    rom[0x0A00..0x0A04].copy_from_slice(&[0xCA, 0xFE, 0xBA, 0xBE]);

    // SSP1601 program at ROM word 0x0400 (byte 0x0800):
    //   0400: LDI r0, 0x00            (0x1800)
    //   0401: LDI (r0), 0x0500        (0x0C00, 0x0500)
    //   0403: LDI EXT6, 0x0FFF        (0x08E0, 0x0FFF) -> PMC addr_lo = 0x0FFF
    //   0405: LDI EXT6, 0x0818        (0x08E0, 0x0818) -> PMC DRAM +1 inc
    //   0407: LD EXT4, -              (0x00C0)         -> program PM4 write
    //   0408: LD EXT4, ((r0))         (0x0AC0)         -> DRAM[0x0FFF] = 0xCAFE, RAM0[0] -> 0x0501
    //   0409: LD A, (r0)              (0x0230)         -> A_hi = 0x0501
    //   040A: LD X, (A)               (0x4A10)         -> X = ROM[0x0501] = 0xBABE
    //   040B: LD EXT4, X              (0x00C1)         -> DRAM[0x1000] = 0xBABE
    //   040C: LDI A, 0x8000           (0x0830, 0x8000)
    //   040E: ADDI A, 0x9000          (0x8800, 0x9000) -> 0x1000 with carry L=1!
    //   0410: BRA l=0, 0x0413         (0x4C40, 0x0413) -> not taken because L=1
    //   0412: ADDI 0x01               (0x9801)         -> A_hi = 0x1001
    //   0413: LD EXT3, A              (0x00B3)         -> XST = 0x1001, bit 0 set
    //   0414: BRA always, 0x0414      (0x4C00, 0x0414)
    let ssp_prog: &[u16] = &[
        0x1800, 0x0C00, 0x0500, 0x08E0, 0x0FFF, 0x08E0, 0x0818, 0x00C0, 0x0AC0, 0x0230, 0x4A10,
        0x00C1, 0x0830, 0x8000, 0x8800, 0x9000, 0x4C40, 0x0413, 0x9801, 0x00B3, 0x4C00, 0x0414,
    ];
    for (i, &w) in ssp_prog.iter().enumerate() {
        rom[0x0800 + i * 2..0x0800 + i * 2 + 2].copy_from_slice(&w.to_be_bytes());
    }

    let mut cart = MdCartridge::from_bytes(&rom).unwrap();
    assert!(cart.svp.is_some(), "G-7001 header must auto-detect SVP");
    {
        let svp = cart.svp.as_mut().unwrap();
        svp.run_cycles(&cart.rom, 64);
        assert_eq!(svp.read_comm16(0xA1_5004) & 0x0001, 0x0001);
        assert_eq!(svp.read_comm16(0xA1_5000), 0x1001);
        assert_eq!(svp.read_dram16(0x1FFE), 0xCAFE);
        assert_eq!(svp.read_dram16(0x2000), 0xBABE);
    }
    bus.cart = Some(cart);

    // VDP 68k->VRAM DMA from SVP DRAM `0x302000` (2 words) experiences 1-word bus-latch delay,
    // reading `0x301FFE` (`0xCAFE`) then `0x302000` (`0xBABE`)!
    bus.write16(0xC0_0004, 0x8114); // DMA enable
    bus.write16(0xC0_0004, 0x8F02); // R15 = 2
    bus.write16(0xC0_0004, 0x9302); // len = 2 words
    bus.write16(0xC0_0004, 0x9400);
    bus.write16(0xC0_0004, 0x9500); // src = 0x302000 -> >>1 = 0x181000
    bus.write16(0xC0_0004, 0x9610);
    bus.write16(0xC0_0004, 0x9718);
    bus.write16(0xC0_0004, 0x4A00); // VRAM dst = 0x0A00
    bus.write16(0xC0_0004, 0x0080); // Trigger DMA
    assert_eq!(
        &bus.vdp.vram[0x0A00..0x0A04],
        &[0xCA, 0xFE, 0xBA, 0xBE],
        "SVP VDP DMA must apply authentic 1-word bus-latch delay from 0x300000..=0x3BFFFF"
    );
}
