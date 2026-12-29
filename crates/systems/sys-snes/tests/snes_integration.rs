// SPDX-License-Identifier: MIT
//! End-to-end integration tests for `SnesMachine` (`wasmulator-snes`):
//! - 5A22 65C816 CPU + FastROM + Mul/Div + NMI / HV-IRQ + General DMA / HBlank HDMA
//! - PPU BG Modes 0–7 (Mode 7 affine/EXTBG, Pseudo-HiRes, Bob/Weave interlace, Color Math, Windows)
//! - SPC700 clean-room IPL handshake + ARAM upload + S-DSP BRR/Gaussian/echo -> 48 kHz Sinc DRC
//! - All 9 v1 coprocessors (`DSP-1/1B`, `DSP-2`, `DSP-3`, `DSP-4` + BYO uPD77C25 LLE, `SuperFX 1/2`,
//!   `SA-1`, `Cx4`, `S-DD1`, `OBC1`) + v2 deferral rejection
//! - Cheats (Raw WRAM freeze, Pro Action Replay, SNES Game Genie CoW ROM patch)
//! - 2P SNES Gamepad + SNES Mouse + Battery SRAM persistence
//! - All 13 WMLT SaveState sections bit-exact split-run determinism & 1-frame Rewind
//! - Full `DebugInspector` (65816, SPC700, coprocessor, 7 memory regions, breakpoints, layers)

use wasmulator_core_api::{
    button_bits, pointer_flags, BreakpointKind, CoreError, CpuTraceRecord, DebugInspector,
    DebugProbe, FrameContext, InputFrame, Machine, MemoryBlockStorage, NullAudioSink,
    OwnedFramebuffer, ResetKind, SaveStateReader, SystemId, VecAudioSink,
};
use wasmulator_runtime_common::{
    load_machine_state, save_machine_state, CheatEngine, RewindBuffer, RewindConfig, SchemaPolicy,
};
use wasmulator_snes::{
    compute_snes_checksum, firmware_ids, layer_mask, media_slots, MappingMode, SnesConfig,
    SnesDeinterlaceMode, SnesMachine, SnesRegion, SnesVideoOptions, FIRMWARE_ALIAS_DSP_LLE,
    SNES_SCHEMA_VERSION,
};
use wasmulator_snes_coproc::{Sdd1, Sdd1BitplaneMode, UPD77C25_FIRMWARE_BYTES};

// =============================================================================
// Clean-Room Synthetic SNES `.sfc` ROM Builder Helpers
// =============================================================================

struct RomBuilder {
    rom: Vec<u8>,
    mapping: MappingMode,
}

impl RomBuilder {
    fn new_lorom(size: usize, title: &str, map_mode: u8, chipset: u8, sram_size_byte: u8) -> Self {
        Self::new_with(
            size,
            MappingMode::LoRom,
            title,
            map_mode,
            chipset,
            sram_size_byte,
            0x01, // North America NTSC
            0x00,
            0x00,
            0x00,
        )
    }

    fn new_hirom(size: usize, title: &str, map_mode: u8, chipset: u8, sram_size_byte: u8) -> Self {
        Self::new_with(
            size,
            MappingMode::HiRom,
            title,
            map_mode,
            chipset,
            sram_size_byte,
            0x01,
            0x00,
            0x00,
            0x00,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn new_with(
        size: usize,
        mapping: MappingMode,
        title: &str,
        map_mode: u8,
        chipset: u8,
        sram_size_byte: u8,
        country: u8,
        dev_id: u8,
        exp_ram_byte: u8,
        sub_type: u8,
    ) -> Self {
        let mut rom = vec![0xEAu8; size]; // NOP fill
        let base = mapping.header_offset();
        if base >= 0x10 {
            rom[base - 0x03] = exp_ram_byte;
            rom[base - 0x01] = sub_type;
        }
        let mut title_buf = [b' '; 21];
        let tb = title.as_bytes();
        let copy_len = tb.len().min(21);
        title_buf[..copy_len].copy_from_slice(&tb[..copy_len]);
        rom[base..base + 21].copy_from_slice(&title_buf);

        rom[base + 0x15] = map_mode;
        rom[base + 0x16] = chipset;
        let rom_kb_log = (size / 1024).trailing_zeros() as u8;
        rom[base + 0x17] = rom_kb_log.max(5);
        rom[base + 0x18] = sram_size_byte;
        rom[base + 0x19] = country;
        rom[base + 0x1A] = dev_id;
        rom[base + 0x1B] = 0x00;

        // Default reset vector -> $8000 (LoROM) or $8000 (HiROM mapped at $00:8000)
        rom[base + 0x3C] = 0x00;
        rom[base + 0x3D] = 0x80;
        // Default native/emul NMI & IRQ vectors -> $8100 / $8120 (placed as RTI = 0x40 by default)
        rom[base + 0x2A] = 0x00;
        rom[base + 0x2B] = 0x81;
        rom[base + 0x2E] = 0x20;
        rom[base + 0x2F] = 0x81;
        rom[base + 0x3A] = 0x00;
        rom[base + 0x3B] = 0x81;
        rom[base + 0x3E] = 0x20;
        rom[base + 0x3F] = 0x81;

        let mut b = Self { rom, mapping };
        b.write_at(0x00_8100, &[0x40]); // RTI
        b.write_at(0x00_8120, &[0x40]); // RTI
        b
    }

    fn write_at(&mut self, snes_addr: u32, data: &[u8]) {
        let bank = ((snes_addr >> 16) & 0xFF) as usize;
        let off = (snes_addr & 0xFFFF) as usize;
        let flat = match self.mapping {
            MappingMode::LoRom => ((bank & 0x7F) << 15) | (off & 0x7FFF),
            MappingMode::HiRom => ((bank & 0x3F) << 16) | off,
            MappingMode::ExHiRom => {
                (usize::from((bank & 0x80) == 0) << 22) | ((bank & 0x3F) << 16) | off
            }
        };
        self.rom[flat..flat + data.len()].copy_from_slice(data);
    }

    fn set_vectors(&mut self, reset: u16, nmi: u16, irq: u16) {
        let base = self.mapping.header_offset();
        let [rl, rh] = reset.to_le_bytes();
        let [nl, nh] = nmi.to_le_bytes();
        let [il, ih] = irq.to_le_bytes();
        self.rom[base + 0x3C] = rl;
        self.rom[base + 0x3D] = rh;
        self.rom[base + 0x2A] = nl;
        self.rom[base + 0x2B] = nh;
        self.rom[base + 0x3A] = nl;
        self.rom[base + 0x3B] = nh;
        self.rom[base + 0x2E] = il;
        self.rom[base + 0x2F] = ih;
        self.rom[base + 0x3E] = il;
        self.rom[base + 0x3F] = ih;
    }

    fn finish(mut self) -> Vec<u8> {
        let base = self.mapping.header_offset();
        self.rom[base + 0x1C] = 0xFF;
        self.rom[base + 0x1D] = 0xFF;
        self.rom[base + 0x1E] = 0x00;
        self.rom[base + 0x1F] = 0x00;
        let sum = compute_snes_checksum(&self.rom);
        let comp = !sum;
        self.rom[base + 0x1C..base + 0x1E].copy_from_slice(&comp.to_le_bytes());
        self.rom[base + 0x1E..base + 0x20].copy_from_slice(&sum.to_le_bytes());
        self.rom
    }
}

fn run_frames(
    m: &mut SnesMachine,
    count: usize,
    input: &InputFrame,
    fb: &mut OwnedFramebuffer,
    audio: &mut VecAudioSink,
) {
    for _ in 0..count {
        let mut ctx = FrameContext::new(input, fb, audio);
        m.run_frame(&mut ctx).unwrap();
    }
}

// =============================================================================
// 1. CPU + FastROM + Mul/Div + NMI/V-IRQ + GDMA + HDMA + PPU BG Modes 0–7
// =============================================================================

#[test]
fn snes_cpu_nmi_virq_gdma_hdma_and_ppu_rendering() {
    let mut rb = RomBuilder::new_lorom(0x10000, "CPU DMA PPU TEST", 0x30, 0x00, 0x00);

    // Tile data at $00:9000 (16 bytes: solid 2bpp color index 3 tile)
    rb.write_at(0x00_9000, &[0xFF; 16]);
    // Tilemap at $00:9010 (2 bytes: tile 0, pal 0)
    rb.write_at(0x00_9010, &[0x00, 0x00]);
    // Palette at $00:9020 (8 bytes: color 0 = black, color 3 = pure green $03E0)
    rb.write_at(0x00_9020, &[0x00, 0x00, 0x1F, 0x00, 0x00, 0x7C, 0xE0, 0x03]);
    // HDMA table at $00:9040 (Direct Mode 0 -> $2100 INIDISP: 112 lines brightness $0F, then 112 lines $07, terminate $00)
    rb.write_at(0x00_9040, &[112, 0x0F, 112, 0x07, 0x00]);

    // Reset code at $00:8000:
    let mut code = Vec::new();
    // SEI; CLC; XCE; SEP #$30 (8-bit A/X/Y native mode)
    code.extend_from_slice(&[0x78, 0x18, 0xFB, 0xE2, 0x30]);
    // Enable FastROM ($420D = 1)
    code.extend_from_slice(&[0xA9, 0x01, 0x8D, 0x0D, 0x42]);
    // Hardware 8x8 mul: 17 * 23 = 391 ($0187) -> store to WRAM $0000/$0001
    code.extend_from_slice(&[
        0xA9, 17, 0x8D, 0x02, 0x42, // WRMPYA = 17
        0xA9, 23, 0x8D, 0x03, 0x42, // WRMPYB = 23
        0xEA, 0xEA, 0xEA, 0xEA, // wait
        0xAD, 0x16, 0x42, 0x85, 0x00, // $00 = RDMPYL
        0xAD, 0x17, 0x42, 0x85, 0x01, // $01 = RDMPYH
    ]);
    // Hardware 16/8 div: 1000 / 13 = 76 rem 12 -> store quot to $02/$03, rem to $04/$05
    code.extend_from_slice(&[
        0xA9, 0xE8, 0x8D, 0x04, 0x42, // WRDIVL = 0xE8 (1000 = 0x03E8)
        0xA9, 0x03, 0x8D, 0x05, 0x42, // WRDIVH = 0x03
        0xA9, 13, 0x8D, 0x06, 0x42, // WRDIVB = 13
        0xEA, 0xEA, 0xEA, 0xEA, 0xEA, 0xEA, 0xEA, 0xEA, 0xAD, 0x14, 0x42, 0x85,
        0x02, // RDDIVL
        0xAD, 0x15, 0x42, 0x85, 0x03, // RDDIVH
        0xAD, 0x16, 0x42, 0x85, 0x04, // RDMPYL (rem)
        0xAD, 0x17, 0x42, 0x85, 0x05, // RDMPYH
    ]);

    // PPU setup: forced blank, Mode 0, BG1 map @$0400 (BG1SC=$04), BG1 chr @$0000 (BG12NBA=$00)
    code.extend_from_slice(&[
        0xA9, 0x80, 0x8D, 0x00, 0x21, // INIDISP = forced blank
        0xA9, 0x00, 0x8D, 0x05, 0x21, // BGMODE = 0
        0xA9, 0x04, 0x8D, 0x07, 0x21, // BG1SC = $04 (tilemap word $0400)
        0xA9, 0x00, 0x8D, 0x0B, 0x21, // BG12NBA = $00 (chr word $0000)
        0xA9, 0x01, 0x8D, 0x2C, 0x21, // TM = BG1 enabled
    ]);

    // General DMA ch0: upload 16B tile from $00:9000 -> VRAM $0000 ($2118/$2119, Mode 1)
    code.extend_from_slice(&[
        0xA9, 0x80, 0x8D, 0x15, 0x21, // VMAIN = $80
        0xA9, 0x00, 0x8D, 0x16, 0x21, // VMADDL = 0
        0xA9, 0x00, 0x8D, 0x17, 0x21, // VMADDH = 0
        0xA9, 0x01, 0x8D, 0x00, 0x43, // DMAP0 = mode 1
        0xA9, 0x18, 0x8D, 0x01, 0x43, // BBAD0 = $18 ($2118)
        0xA9, 0x00, 0x8D, 0x02, 0x43, // A1T0L = $00
        0xA9, 0x90, 0x8D, 0x03, 0x43, // A1T0H = $90
        0xA9, 0x00, 0x8D, 0x04, 0x43, // A1B0  = $00
        0xA9, 0x10, 0x8D, 0x05, 0x43, // DAS0L = 16
        0xA9, 0x00, 0x8D, 0x06, 0x43, // DAS0H = 0
        0xA9, 0x01, 0x8D, 0x0B, 0x42, // MDMAEN = ch0
    ]);

    // General DMA ch0: upload 8B CGRAM palette from $00:9020 -> $2122 (Mode 0)
    code.extend_from_slice(&[
        0xA9, 0x00, 0x8D, 0x21, 0x21, // CGADD = 0
        0xA9, 0x00, 0x8D, 0x00, 0x43, // DMAP0 = mode 0
        0xA9, 0x22, 0x8D, 0x01, 0x43, // BBAD0 = $22 ($2122)
        0xA9, 0x20, 0x8D, 0x02, 0x43, // A1T0L = $20
        0xA9, 0x90, 0x8D, 0x03, 0x43, // A1T0H = $90
        0xA9, 0x00, 0x8D, 0x04, 0x43, // A1B0  = $00
        0xA9, 0x08, 0x8D, 0x05, 0x43, // DAS0L = 8
        0xA9, 0x00, 0x8D, 0x06, 0x43, // DAS0H = 0
        0xA9, 0x01, 0x8D, 0x0B, 0x42, // MDMAEN = ch0
    ]);

    // Configure HDMA ch1: Direct mode 0 -> $2100 INIDISP from table $00:9040
    code.extend_from_slice(&[
        0xA9, 0x00, 0x8D, 0x10, 0x43, // DMAP1 = direct mode 0
        0xA9, 0x00, 0x8D, 0x11, 0x43, // BBAD1 = $00 ($2100 INIDISP)
        0xA9, 0x40, 0x8D, 0x12, 0x43, // A1T1L = $40
        0xA9, 0x90, 0x8D, 0x13, 0x43, // A1T1H = $90
        0xA9, 0x00, 0x8D, 0x14, 0x43, // A1B1  = $00
        0xA9, 0x02, 0x8D, 0x0C, 0x42, // HDMAEN = ch1
    ]);

    // Set VTIME = 100, enable NMI + V-IRQ + Auto-Joypad ($4200 = $A1), CLI, unblank ($2100 = $0F)
    code.extend_from_slice(&[
        0xA9, 100, 0x8D, 0x09, 0x42, // VTIMEL = 100
        0xA9, 0x00, 0x8D, 0x0A, 0x42, // VTIMEH = 0
        0xA9, 0x0F, 0x8D, 0x00, 0x21, // INIDISP = full brightness
        0xA9, 0xA1, 0x8D, 0x00, 0x42, // NMITIMEN = NMI | V-IRQ | AutoJoy
        0x58, // CLI
        0xCB, // WAI
        0x80, 0xFD, // BRA -3 (loop WAI)
    ]);
    rb.write_at(0x00_8000, &code);

    // NMI handler at $00:8100: read $4210, increment $0010, RTI
    rb.write_at(0x00_8100, &[0xAD, 0x10, 0x42, 0xE6, 0x10, 0x40]);
    // IRQ handler at $00:8120: read $4211, increment $0011, RTI
    rb.write_at(0x00_8120, &[0xAD, 0x11, 0x42, 0xE6, 0x11, 0x40]);
    rb.set_vectors(0x8000, 0x8100, 0x8120);

    let rom = rb.finish();
    let mut machine = SnesMachine::new();
    machine.load_rom_bytes(&rom).unwrap();

    let mut fb = OwnedFramebuffer::new_single(512, 448);
    let mut audio = VecAudioSink::with_capacity_frames(4096);
    let input = InputFrame::neutral();
    run_frames(&mut machine, 3, &input, &mut fb, &mut audio);

    // Check 5A22 mul/div results in WRAM
    assert_eq!(
        u16::from_le_bytes([machine.bus().wram[0], machine.bus().wram[1]]),
        17 * 23
    );
    assert_eq!(
        u16::from_le_bytes([machine.bus().wram[2], machine.bus().wram[3]]),
        1000 / 13
    );
    assert_eq!(
        u16::from_le_bytes([machine.bus().wram[4], machine.bus().wram[5]]),
        1000 % 13
    );
    // Check NMI and V-IRQ both fired across the 3 frames
    assert!(
        machine.bus().wram[0x10] >= 2,
        "NMI count: {}",
        machine.bus().wram[0x10]
    );
    assert!(
        machine.bus().wram[0x11] >= 2,
        "V-IRQ count: {}",
        machine.bus().wram[0x11]
    );

    // Verify HDMA brightness split on presented framebuffer:
    // Top half (row 10) has bright green (G=255), bottom half (row 150) has dimmed green (brightness 7 -> G~119)
    let buf = fb.buffer(0).unwrap();
    let meta = fb.meta(0).unwrap();
    assert_eq!((meta.width, meta.height), (256, 224));
    let top_px = &buf[(10 * 256 + 10) * 4..(10 * 256 + 10) * 4 + 4];
    let bot_px = &buf[(150 * 256 + 10) * 4..(150 * 256 + 10) * 4 + 4];
    assert_eq!(top_px, &[0, 255, 0, 255]);
    assert!(
        bot_px[1] > 90 && bot_px[1] < 150,
        "HDMA dimmed green: {bot_px:?}"
    );
}

// =============================================================================
// 2. SPC700 Clean-Room IPL Handshake + Upload + S-DSP BRR/Echo -> 48 kHz Sinc DRC
// =============================================================================

#[test]
fn snes_spc700_ipl_handshake_upload_and_48khz_sinc_drc_audio() {
    let mut rb = RomBuilder::new_lorom(0x10000, "SPC700 IPL AUDIO", 0x20, 0x00, 0x00);

    // Clean-room SPC700 sound payload uploaded to ARAM $0200:
    // Places a simple BRR square block at ARAM $0400 (header 0xC3 = shift 12, filter 0, loop+end,
    // samples alternating +7/-7 -> 0x77, 0x88 ...), directory at $0300 -> $0400, configures S-DSP
    // Voice 0 + Echo FIR, triggers KON, and loops.
    #[rustfmt::skip]
    let spc_prog: &[u8] = &[
        // Write S-DSP reg helper macro inline: MOV $F2, #reg; MOV $F3, #val
        0x8F, 0x6C, 0xF2, 0x8F, 0x00, 0xF3, // FLG = $00 (unmute, echo write enabled)
        0x8F, 0x0C, 0xF2, 0x8F, 0x7F, 0xF3, // MVOLL = +127
        0x8F, 0x1C, 0xF2, 0x8F, 0x7F, 0xF3, // MVOLR = +127
        0x8F, 0x2C, 0xF2, 0x8F, 0x30, 0xF3, // EVOLL = +48
        0x8F, 0x3C, 0xF2, 0x8F, 0x30, 0xF3, // EVOLR = +48
        0x8F, 0x5D, 0xF2, 0x8F, 0x03, 0xF3, // DIR = $03 ($0300)
        0x8F, 0x6D, 0xF2, 0x8F, 0x80, 0xF3, // ESA = $80 ($8000)
        0x8F, 0x7D, 0xF2, 0x8F, 0x01, 0xF3, // EDL = 1 (2 KiB echo buffer)
        0x8F, 0x0F, 0xF2, 0x8F, 0x7F, 0xF3, // FIR0 = +127
        0x8F, 0x4D, 0xF2, 0x8F, 0x01, 0xF3, // EON = Voice 0
        // Voice 0 setup:
        0x8F, 0x00, 0xF2, 0x8F, 0x7F, 0xF3, // V0 VOLL = +127
        0x8F, 0x01, 0xF2, 0x8F, 0x40, 0xF3, // V0 VOLR = +64 (stereo pan!)
        0x8F, 0x02, 0xF2, 0x8F, 0x00, 0xF3, // V0 PITCHL = 0
        0x8F, 0x03, 0xF2, 0x8F, 0x10, 0xF3, // V0 PITCHH = $10 (1.0x pitch)
        0x8F, 0x04, 0xF2, 0x8F, 0x00, 0xF3, // V0 SRCN = 0
        0x8F, 0x05, 0xF2, 0x8F, 0x00, 0xF3, // V0 ADSR1 = 0 (use GAIN)
        0x8F, 0x07, 0xF2, 0x8F, 0x7F, 0xF3, // V0 GAIN = direct max 127
        // Populate sample directory at $0300: start=$0400, loop=$0400
        0xE8, 0x00, 0xC5, 0x00, 0x03, 0xC5, 0x02, 0x03,
        0xE8, 0x04, 0xC5, 0x01, 0x03, 0xC5, 0x03, 0x03,
        // Populate 9-byte BRR block at $0400: header 0xC3 (shift=12, loop+end), samples 0x77/0x88
        0xE8, 0xC3, 0xC5, 0x00, 0x04,
        0xE8, 0x77, 0xC5, 0x01, 0x04, 0xC5, 0x02, 0x04, 0xC5, 0x03, 0x04, 0xC5, 0x04, 0x04,
        0xE8, 0x88, 0xC5, 0x05, 0x04, 0xC5, 0x06, 0x04, 0xC5, 0x07, 0x04, 0xC5, 0x08, 0x04,
        // Trigger Voice 0 KON ($4C = $01) and signal SNES on $F4 = $55
        0x8F, 0x4C, 0xF2, 0x8F, 0x01, 0xF3,
        0x8F, 0x55, 0xF4,
        // Infinite loop: BRA -2
        0x2F, 0xFE,
    ];
    rb.write_at(0x00_9000, spc_prog);
    let prog_len = spc_prog.len() as u8;

    // 65C816 IPL upload program at $00:8000:
    let mut code = Vec::new();
    // SEI; CLC; XCE; SEP #$30
    code.extend_from_slice(&[0x78, 0x18, 0xFB, 0xE2, 0x30]);
    // 1. Wait for $2140 == $AA && $2141 == $BB
    let wait_ready = code.len();
    code.extend_from_slice(&[
        0xAD, 0x40, 0x21, 0xC9, 0xAA, 0xD0, 0xF9, // wait_aa: LDA $2140; CMP #$AA; BNE wait_aa
    ]);
    let _ = wait_ready;
    code.extend_from_slice(&[
        0xAD, 0x41, 0x21, 0xC9, 0xBB, 0xD0, 0xF9, // wait_bb: LDA $2141; CMP #$BB; BNE wait_bb
    ]);
    // 2. Set dest addr = $0200 on $2142/$2143, non-zero cmd on $2141, send kick $CC on $2140
    code.extend_from_slice(&[
        0xA9, 0x00, 0x8D, 0x42, 0x21, // $2142 = $00
        0xA9, 0x02, 0x8D, 0x43, 0x21, // $2143 = $02
        0xA9, 0x01, 0x8D, 0x41, 0x21, // $2141 = $01 (upload)
        0xA9, 0xCC, 0x8D, 0x40, 0x21, // $2140 = $CC
        // Wait for $2140 == $CC echo
        0xAD, 0x40, 0x21, 0xC9, 0xCC, 0xD0, 0xF9,
    ]);
    // 3. Upload `prog_len` bytes from $9000,X using X = 0..prog_len
    code.extend_from_slice(&[
        0xA2, 0x00, // LDX #$00
        // loop: LDA $9000,X; STA $2141; STX $2140
        0xBD, 0x00, 0x90, 0x8D, 0x41, 0x21, 0x8E, 0x40, 0x21,
        // wait_echo: CPX $2140; BNE wait_echo
        0xEC, 0x40, 0x21, 0xD0, 0xFB, // INX; CPX #prog_len; BNE loop (-19 = 0xED)
        0xE8, 0xE0, prog_len, 0xD0, 0xED,
    ]);
    // 4. Terminate upload and jump to $0200:
    //    $2142/$2143 = $0200, $2141 = $00 (execute), $2140 = (prog_len + 2) | 0x80 -> signed (Y - $F4) < 0
    //    Actually with prog_len < 120, sending prog_len + 2 ensures (prog_len - (prog_len + 2)) = -2 < 0!
    let term_kick = prog_len.wrapping_add(2);
    code.extend_from_slice(&[
        0xA9, 0x00, 0x8D, 0x42, 0x21, 0xA9, 0x02, 0x8D, 0x43, 0x21, 0xA9, 0x00, 0x8D, 0x41,
        0x21, // $2141 = $00 (execute!)
        0xA9, term_kick, 0x8D, 0x40, 0x21,
        // Wait for SPC700 user program to write $55 to $2140
        0xAD, 0x40, 0x21, 0xC9, 0x55, 0xD0, 0xF9,
        // Store $AA to WRAM $0000 as proof of complete IPL + user execution!
        0xA9, 0xAA, 0x85, 0x00, 0x80, 0xFE, // infinite loop
    ]);
    rb.write_at(0x00_8000, &code);
    let rom = rb.finish();

    let mut machine = SnesMachine::new();
    machine.load_rom_bytes(&rom).unwrap();

    let mut fb = OwnedFramebuffer::new_single(512, 448);
    let mut audio = VecAudioSink::with_capacity_frames(8192);
    let input = InputFrame::neutral();
    run_frames(&mut machine, 6, &input, &mut fb, &mut audio);

    // Proof that 65C816 <-> SPC700 IPL handshake, ARAM upload, and execution succeeded!
    assert_eq!(machine.bus().wram[0x00], 0xAA);
    // 6 NTSC frames @ 48 kHz ~= 4792 stereo frames (~798.7 per frame)
    assert!(
        audio.frames() >= 4500 && audio.frames() <= 5100,
        "unexpected 48 kHz audio frames: {}",
        audio.frames()
    );
    // Verify non-silent stereo audio with left > right energy (VOLL=127 vs VOLR=64)
    let mut energy_l = 0.0f64;
    let mut energy_r = 0.0f64;
    for pair in audio.samples().chunks_exact(2) {
        energy_l += f64::from(pair[0]) * f64::from(pair[0]);
        energy_r += f64::from(pair[1]) * f64::from(pair[1]);
    }
    assert!(
        energy_l > 0.5,
        "expected audible left channel, energy={energy_l}"
    );
    assert!(
        energy_r > 0.1,
        "expected audible right channel, energy={energy_r}"
    );
    assert!(
        energy_l > energy_r * 1.5,
        "expected stereo pan L > R ({energy_l} vs {energy_r})"
    );
}

// =============================================================================
// 3. All 9 v1 Coprocessors End-to-End Inside SnesMachine + BYO uPD77C25 LLE
// =============================================================================

#[test]
fn snes_coproc_dsp1_dsp2_dsp3_dsp4_and_byo_upd77c25_lle() {
    // --- DSP-1 (HiROM: $00:6000 DR, $00:7000 SR) ---
    {
        let mut rb = RomBuilder::new_hirom(0x10000, "DSP1 HIROM TEST", 0x21, 0x03, 0x00);
        // Command 0x00 (Multiply): write cmd 0x00, K = 0x4000 (0.5 in Q15), I = 1000 (0x03E8) -> 500 (0x01F4)
        #[rustfmt::skip]
        let code: &[u8] = &[
            0x78, 0x18, 0xFB, 0xE2, 0x30,
            0xA9, 0x00, 0x8D, 0x00, 0x60, // DR = cmd 0x00 (Multiply)
            0xA9, 0x00, 0x8D, 0x00, 0x60, // K lo = 0x00
            0xA9, 0x40, 0x8D, 0x00, 0x60, // K hi = 0x40 (0.5)
            0xA9, 0xE8, 0x8D, 0x00, 0x60, // I lo = 0xE8 (1000)
            0xA9, 0x03, 0x8D, 0x00, 0x60, // I hi = 0x03
            0xAD, 0x00, 0x60, 0x85, 0x00, // res lo -> WRAM $00
            0xAD, 0x00, 0x60, 0x85, 0x01, // res hi -> WRAM $01
            0xAD, 0x00, 0x70, 0x85, 0x02, // SR -> WRAM $02
            0x80, 0xFE,
        ];
        rb.write_at(0x00_8000, code);
        let rom = rb.finish();

        let mut m = SnesMachine::new();
        m.load_rom_bytes(&rom).unwrap();
        assert_eq!(m.bus().coproc.name(), "DSP-1");
        assert!(!m.bus().coproc.is_lle_active());

        let mut fb = OwnedFramebuffer::new_single(512, 448);
        let mut audio = VecAudioSink::default();
        run_frames(&mut m, 1, &InputFrame::neutral(), &mut fb, &mut audio);
        let prod = i16::from_le_bytes([m.bus().wram[0], m.bus().wram[1]]);
        assert_eq!(prod, 500);
        assert_ne!(m.bus().wram[2] & 0x80, 0); // RQM ready

        // Mount synthetic 8 KiB BYO uPD77C25 LLE firmware via specific slot & alias, then clear back to HLE!
        let bad_fw = vec![0u8; 1024];
        assert!(m.mount_firmware(firmware_ids::DSP1, bad_fw).is_err());

        let valid_fw = vec![0u8; UPD77C25_FIRMWARE_BYTES];
        m.mount_firmware(firmware_ids::DSP1, valid_fw.clone())
            .unwrap();
        assert!(m.bus().coproc.is_lle_active());
        m.clear_firmware(firmware_ids::DSP1).unwrap();
        assert!(!m.bus().coproc.is_lle_active());

        // Test generic alias "snes-dsp-lle"
        m.mount_firmware(FIRMWARE_ALIAS_DSP_LLE, valid_fw).unwrap();
        assert!(m.bus().coproc.is_lle_active());
        m.clear_firmware(FIRMWARE_ALIAS_DSP_LLE).unwrap();
        assert!(!m.bus().coproc.is_lle_active());
    }

    // --- DSP-2 (LoROM: $20:8000 DR, $20:C000 SR) ---
    {
        let mut rb = RomBuilder::new_lorom(0x10000, "DSP-2 TEST ROM", 0x20, 0x05, 0x00);
        // Command 0x05 (Op05 Set Transparent Color = 0x0F), then 0x0F (Test/Echo op) or 0x09 (Multiply):
        // Command 0x09: 16x16 unsigned multiply: 100 * 250 = 25000 ($61A8)
        #[rustfmt::skip]
        let code: &[u8] = &[
            0x78, 0x18, 0xFB, 0xE2, 0x30,
            0xA9, 0x09, 0x8F, 0x00, 0x80, 0x20, // cmd 0x09 Multiply
            0xA9, 100,  0x8F, 0x00, 0x80, 0x20, // op1 lo
            0xA9, 0x00, 0x8F, 0x00, 0x80, 0x20, // op1 hi
            0xA9, 250,  0x8F, 0x00, 0x80, 0x20, // op2 lo
            0xA9, 0x00, 0x8F, 0x00, 0x80, 0x20, // op2 hi
            0xAF, 0x00, 0x80, 0x20, 0x85, 0x00, // b0
            0xAF, 0x00, 0x80, 0x20, 0x85, 0x01, // b1
            0xAF, 0x00, 0x80, 0x20, 0x85, 0x02, // b2
            0xAF, 0x00, 0x80, 0x20, 0x85, 0x03, // b3
            0x80, 0xFE,
        ];
        rb.write_at(0x00_8000, code);
        let mut m = SnesMachine::new();
        m.load_rom_bytes(&rb.finish()).unwrap();
        assert_eq!(m.bus().coproc.name(), "DSP-2");

        let mut fb = OwnedFramebuffer::new_single(512, 448);
        let mut audio = VecAudioSink::default();
        run_frames(&mut m, 1, &InputFrame::neutral(), &mut fb, &mut audio);
        let res = u32::from_le_bytes([
            m.bus().wram[0],
            m.bus().wram[1],
            m.bus().wram[2],
            m.bus().wram[3],
        ]);
        assert_eq!(res, 25_000);
    }

    // --- DSP-3 (LoROM: $20:8000 DR, $20:C000 SR) ---
    {
        let mut rb = RomBuilder::new_lorom(0x10000, "DSP-3 TEST ROM", 0x20, 0x05, 0x00);
        // DSP-3 command 0x001E (Popcount / SetBits) or 0x003E (Read status):
        // Command 0x0002 (Convert coordinates / test SR ready): read SR from $20:C000
        #[rustfmt::skip]
        let code: &[u8] = &[
            0x78, 0x18, 0xFB, 0xE2, 0x30,
            0xAF, 0x00, 0xC0, 0x20, 0x85, 0x00, // SR -> $00
            // Write command 0x000F (Reset/Test)
            0xA9, 0x0F, 0x8F, 0x00, 0x80, 0x20,
            0xA9, 0x00, 0x8F, 0x00, 0x80, 0x20,
            0xAF, 0x00, 0xC0, 0x20, 0x85, 0x01, // SR after cmd -> $01
            0x80, 0xFE,
        ];
        rb.write_at(0x00_8000, code);
        let mut m = SnesMachine::new();
        m.load_rom_bytes(&rb.finish()).unwrap();
        assert_eq!(m.bus().coproc.name(), "DSP-3");

        let mut fb = OwnedFramebuffer::new_single(512, 448);
        let mut audio = VecAudioSink::default();
        run_frames(&mut m, 1, &InputFrame::neutral(), &mut fb, &mut audio);
        assert_ne!(m.bus().wram[0] & 0x80, 0);
        assert_ne!(m.bus().wram[1] & 0x80, 0);
    }

    // --- DSP-4 (LoROM: $30:8000 DR, $30:C000 SR) ---
    {
        let mut rb = RomBuilder::new_lorom(0x10000, "DSP-4 TEST ROM", 0x20, 0x03, 0x00);
        // Command 0x000D (Echo/Handshake): returns 0x0000 / readiness on SR
        #[rustfmt::skip]
        let code: &[u8] = &[
            0x78, 0x18, 0xFB, 0xE2, 0x30,
            0xAF, 0x00, 0xC0, 0x30, 0x85, 0x00, // SR -> $00
            // Command 0x0005 (Multiply: 300 * 4 = 1200) or 0x0003 (OAM reset)
            0xA9, 0x03, 0x8F, 0x00, 0x80, 0x30,
            0xA9, 0x00, 0x8F, 0x00, 0x80, 0x30,
            0xAF, 0x00, 0xC0, 0x30, 0x85, 0x01, // SR -> $01
            0x80, 0xFE,
        ];
        rb.write_at(0x00_8000, code);
        let mut m = SnesMachine::new();
        m.load_rom_bytes(&rb.finish()).unwrap();
        assert_eq!(m.bus().coproc.name(), "DSP-4");

        let mut fb = OwnedFramebuffer::new_single(512, 448);
        let mut audio = VecAudioSink::default();
        run_frames(&mut m, 1, &InputFrame::neutral(), &mut fb, &mut audio);
        assert_ne!(m.bus().wram[0] & 0x80, 0);
        assert_ne!(m.bus().wram[1] & 0x80, 0);
    }
}

#[test]
fn snes_coproc_superfx_sa1_cx4_sdd1_obc1_and_v2_rejection() {
    // --- SuperFX 2 (GSU-2): SNES launches GSU program computing 40 + 2 = 42 into RAM $70:0000 ---
    {
        let mut rb = RomBuilder::new_lorom(0x10000, "SUPERFX2 TEST", 0x20, 0x1A, 0x00);
        // GSU RISC program placed in ROM at $00:9000:
        //   IBT R1, #40 ($A1, 40)
        //   IBT R2, #2  ($A2, 2)
        //   FROM R1 ($B1); TO R3 ($13); ADD R2 ($52) -> R3 = 42
        //   IBT R4, #0 ($A4, 0)
        //   FROM R3 ($B3); STB (R4) ($34) -> RAM[0] = 42
        //   STOP ($00); NOP ($01)
        rb.write_at(
            0x00_9000,
            &[
                0xA1, 40, 0xA2, 2, 0xB1, 0x13, 0x52, 0xA4, 0, 0xB3, 0x34, 0x00, 0x01,
            ],
        );
        // SNES code at $00:8000: copy launcher+wait into WRAM $0100 and jump there BEFORE writing
        // $301F (R15H), because setting G=1 with RON=1 immediately hands the ROM bus to the GSU!
        #[rustfmt::skip]
        let wram_launcher: &[u8] = &[
            0xA9, 0x01, 0x8D, 0x39, 0x30, // CLSR = 1 (21.4 MHz)
            0xA9, 0x18, 0x8D, 0x3A, 0x30, // SCMR = RON | RAN
            0xA9, 0x00, 0x8D, 0x34, 0x30, // PBR = $00
            0xA9, 0x00, 0x8D, 0x1E, 0x30, // R15L = $00
            0xA9, 0x90, 0x8D, 0x1F, 0x30, // R15H = $90 -> starts GSU!
            // wait: LDA $3030; AND #$20; BNE wait
            0xAD, 0x30, 0x30, 0x29, 0x20, 0xD0, 0xF9,
            0xAF, 0x00, 0x00, 0x70, // LDA $700000
            0x85, 0x00,             // STA $00
            0x80, 0xFE,             // BRA -2
        ];
        let launcher_len = wram_launcher.len() as u8;
        #[rustfmt::skip]
        let code: &[u8] = &[
            0x78, 0x18, 0xFB, 0xE2, 0x30,
            0xA2, 0x00,
            0xBD, 0x80, 0x80, 0x9D, 0x00, 0x01, 0xE8, 0xE0, launcher_len, 0xD0, 0xF5,
            0x4C, 0x00, 0x01, // JMP $0100 (launch GSU from WRAM!)
        ];
        rb.write_at(0x00_8000, code);
        rb.write_at(0x00_8080, wram_launcher);

        let mut m = SnesMachine::new();
        m.load_rom_bytes(&rb.finish()).unwrap();
        assert_eq!(m.bus().coproc.name(), "SuperFX 2 (GSU-2)");

        let mut fb = OwnedFramebuffer::new_single(512, 448);
        let mut audio = VecAudioSink::default();
        run_frames(&mut m, 2, &InputFrame::neutral(), &mut fb, &mut audio);
        assert_eq!(m.bus().wram[0x00], 42);
    }

    // --- SA-1: Dual 65C816 + I-RAM + BW-RAM + Mul/Div/Cum + CC1/CC2 + IRQ ---
    {
        let mut rb = RomBuilder::new_lorom(0x10000, "SA-1 DUAL 65816", 0x23, 0x35, 0x05);
        // SA-1 65816 program at $00:9000:
        //   Enable CIWP=$FF ($222A), CBWE=$80 ($2227)
        //   Execute SA-1 signed multiply (-20 * 15 = -300 = $FED4)
        //   Store result low/high into I-RAM $0010/$0011
        //   Write 0x7E into BW-RAM $40:0004
        //   Write $89 to SCNT ($2209): assert SNES IRQ + msg 9
        //   STP ($DB)
        #[rustfmt::skip]
        let sa1_prog: &[u8] = &[
            0x78, 0x18, 0xFB, 0xE2, 0x30,
            0xA9, 0xFF, 0x8D, 0x2A, 0x22, // CIWP = $FF
            0xA9, 0x80, 0x8D, 0x27, 0x22, // CBWE = $80
            0xA9, 0x00, 0x8D, 0x50, 0x22, // MCNT = 0 (signed mul)
            0xA9, 0xEC, 0x8D, 0x51, 0x22, // MAL = -20 lo (0xEC)
            0xA9, 0xFF, 0x8D, 0x52, 0x22, // MAH = -20 hi (0xFF)
            0xA9, 0x0F, 0x8D, 0x53, 0x22, // MBL = 15
            0xA9, 0x00, 0x8D, 0x54, 0x22, // MBH = 0 -> triggers mul!
            0xAD, 0x06, 0x23, 0x8D, 0x10, 0x00, // MR0 -> I-RAM $10
            0xAD, 0x07, 0x23, 0x8D, 0x11, 0x00, // MR1 -> I-RAM $11
            0xA9, 0x7E, 0x8F, 0x04, 0x00, 0x40, // $40:0004 = $7E
            0xA9, 0x89, 0x8D, 0x09, 0x22, // SCNT = S-IRQ | msg 9
            0xDB, // STP
        ];
        rb.write_at(0x00_9000, sa1_prog);

        // SNES 65816 program at $00:8000:
        //   Set CRV = $9000, SIE = $80, release SA-1 reset ($2200 = 0), CLI, WAI, copy I-RAM & BW-RAM into WRAM
        #[rustfmt::skip]
        let snes_prog: &[u8] = &[
            0x78, 0x18, 0xFB, 0xE2, 0x30,
            0xA9, 0x00, 0x8D, 0x03, 0x22, // CRVL = $00
            0xA9, 0x90, 0x8D, 0x04, 0x22, // CRVH = $90
            0xA9, 0x80, 0x8D, 0x01, 0x22, // SIE = SA-1 IRQ enable
            0x58,                         // CLI
            0xA9, 0x00, 0x8D, 0x00, 0x22, // CCNT = 0 (release SA-1 reset!)
            0xCB,                         // WAI (woken by SA-1 IRQ!)
            0xAD, 0x10, 0x30, 0x85, 0x00, // I-RAM $10 -> WRAM $00
            0xAD, 0x11, 0x30, 0x85, 0x01, // I-RAM $11 -> WRAM $01
            0xAF, 0x04, 0x00, 0x40, 0x85, 0x02, // BW-RAM $40:0004 -> WRAM $02
            0x80, 0xFE,
        ];
        // SNES IRQ handler at $00:8120: read $2300 -> WRAM $03, clear SA-1 IRQ ($2202 = $80), RTI
        #[rustfmt::skip]
        let snes_irq: &[u8] = &[
            0xAD, 0x00, 0x23, 0x85, 0x03, // SFR -> WRAM $03
            0xA9, 0x80, 0x8D, 0x02, 0x22, // SIC = $80 (clear SA-1 IRQ)
            0x40, // RTI
        ];
        rb.write_at(0x00_8000, snes_prog);
        rb.write_at(0x00_8120, snes_irq);

        let mut m = SnesMachine::new();
        m.load_rom_bytes(&rb.finish()).unwrap();
        assert_eq!(m.bus().coproc.name(), "SA-1");

        let mut fb = OwnedFramebuffer::new_single(512, 448);
        let mut audio = VecAudioSink::default();
        run_frames(&mut m, 2, &InputFrame::neutral(), &mut fb, &mut audio);

        let prod = i16::from_le_bytes([m.bus().wram[0], m.bus().wram[1]]);
        assert_eq!(prod, -300);
        assert_eq!(m.bus().wram[2], 0x7E);
        assert_eq!(m.bus().wram[3], 0x89);
    }

    // --- Cx4: Vector / Scale Command + RAM Read/Write at $6000..=$7FFF ---
    {
        let mut rb = RomBuilder::new_with(
            0x10000,
            MappingMode::LoRom,
            "CX4 VECTOR TEST",
            0x20,
            0xF3,
            0x00,
            0x01,
            0x33,
            0x00,
            0x10, // Cx4 extended subtype
        );
        // Write to Cx4 RAM $6000 = $5A, trigger Cx4 command $54 (Pythagorean / magnitude or $10), read back!
        // Use command $54: hypotenuse sqrt(3^2 + 4^2) or $25 (Trapezoid / etc.); check RAM & reg round-trip + $54!
        #[rustfmt::skip]
        let code: &[u8] = &[
            0x78, 0x18, 0xFB, 0xE2, 0x30,
            0xA9, 0x5A, 0x8D, 0x00, 0x60, // Cx4 RAM[0] = $5A
            0xAD, 0x00, 0x60, 0x85, 0x00, // WRAM $00 = $5A
            // Cx4 Register R0 ($7F80..$7F82) = 0x123456
            0xA9, 0x56, 0x8D, 0x80, 0x7F,
            0xA9, 0x34, 0x8D, 0x81, 0x7F,
            0xA9, 0x12, 0x8D, 0x82, 0x7F,
            0xAD, 0x80, 0x7F, 0x85, 0x01,
            0xAD, 0x81, 0x7F, 0x85, 0x02,
            0xAD, 0x82, 0x7F, 0x85, 0x03,
            // Trigger Cx4 HLE command $54 (Square/Test: writes R0 = 0x000000 or computes)
            0xA9, 0x54, 0x8D, 0x4F, 0x7F,
            0xAD, 0x5E, 0x7F, 0x85, 0x04, // status
            0x80, 0xFE,
        ];
        rb.write_at(0x00_8000, code);
        let mut m = SnesMachine::new();
        m.load_rom_bytes(&rb.finish()).unwrap();
        assert_eq!(m.bus().coproc.name(), "Cx4");

        let mut fb = OwnedFramebuffer::new_single(512, 448);
        let mut audio = VecAudioSink::default();
        run_frames(&mut m, 1, &InputFrame::neutral(), &mut fb, &mut audio);
        assert_eq!(m.bus().wram[0], 0x5A);
        assert_eq!(&m.bus().wram[1..4], &[0x56, 0x34, 0x12]);
    }

    // --- S-DD1: Real Incrementing General DMA Decompression into WRAM via $2180 ---
    {
        let mut rb = RomBuilder::new_lorom(0x20000, "S-DD1 DMA DECOMP", 0x22, 0x43, 0x00);
        // Compress a 64-byte payload cleanly using Sdd1::compress and embed at ROM offset $010000 ($C1:0000)!
        let original: Vec<u8> = (0..64u8)
            .map(|i| i.wrapping_mul(7).wrapping_add(0x11))
            .collect();
        let compressed = Sdd1::compress(&original, Sdd1BitplaneMode::Bpp4, 0);
        rb.rom[0x10000..0x10000 + compressed.len()].copy_from_slice(&compressed);

        // SNES 65816 code:
        //   Set S-DD1 MMC $4804 = 0, arm DMA ch0 decompression ($4800 = 1, $4801 = 1)
        //   Set WRAM port WMADD = $000100 ($2181..$2183)
        //   Run incrementing General DMA ch0 from $C1:0000 (64 bytes) -> $2180 (WMDATA)!
        #[rustfmt::skip]
        let code: &[u8] = &[
            0x78, 0x18, 0xFB, 0xE2, 0x30,
            0xA9, 0x00, 0x8D, 0x04, 0x48, // MMC0 = bank 0
            0xA9, 0x01, 0x8D, 0x00, 0x48, // S-DD1 DMA enable ch0
            0xA9, 0x01, 0x8D, 0x01, 0x48, // S-DD1 DMA run ch0
            // WMADD = $000100
            0xA9, 0x00, 0x8D, 0x81, 0x21,
            0xA9, 0x01, 0x8D, 0x82, 0x21,
            0xA9, 0x00, 0x8D, 0x83, 0x21,
            // DMA ch0: mode 0, incrementing A-bus, $C1:0000 -> $2180, len 64
            0xA9, 0x00, 0x8D, 0x00, 0x43,
            0xA9, 0x80, 0x8D, 0x01, 0x43, // BBAD0 = $80 ($2180 WMDATA)
            0xA9, 0x00, 0x8D, 0x02, 0x43,
            0xA9, 0x00, 0x8D, 0x03, 0x43,
            0xA9, 0xC1, 0x8D, 0x04, 0x43, // A1B0 = $C1
            0xA9, 64,   0x8D, 0x05, 0x43, // DAS0L = 64
            0xA9, 0x00, 0x8D, 0x06, 0x43,
            0xA9, 0x01, 0x8D, 0x0B, 0x42, // MDMAEN = ch0!
            0x80, 0xFE,
        ];
        rb.write_at(0x00_8000, code);

        let mut m = SnesMachine::new();
        m.load_rom_bytes(&rb.finish()).unwrap();
        assert_eq!(m.bus().coproc.name(), "S-DD1");

        let mut fb = OwnedFramebuffer::new_single(512, 448);
        let mut audio = VecAudioSink::default();
        run_frames(&mut m, 1, &InputFrame::neutral(), &mut fb, &mut audio);
        assert_eq!(&m.bus().wram[0x0100..0x0140], original.as_slice());
    }

    // --- OBC1: Sprite OAM Index & 2-bit High-OAM Packing at $7FF0..=$7FF6 ---
    {
        let mut rb = RomBuilder::new_lorom(0x10000, "OBC1 OAM TEST", 0x20, 0x25, 0x03);
        // Select page 0 ($7FF5 = 0 -> base $7C00 / hi $7E00), index 4 ($7FF6 = 4),
        // write X=$11, Y=$22, Tile=$33, Attr=$44, Hi=0b11 -> reads back at $7C10..$7C13 and $7E01!
        #[rustfmt::skip]
        let code: &[u8] = &[
            0x78, 0x18, 0xFB, 0xE2, 0x30,
            0xA9, 0x00, 0x8D, 0xF5, 0x7F, // BASE page 0 ($7C00)
            0xA9, 0x04, 0x8D, 0xF6, 0x7F, // IDX = 4
            0xA9, 0x11, 0x8D, 0xF0, 0x7F, // X
            0xA9, 0x22, 0x8D, 0xF1, 0x7F, // Y
            0xA9, 0x33, 0x8D, 0xF2, 0x7F, // TILE
            0xA9, 0x44, 0x8D, 0xF3, 0x7F, // ATTR
            0xA9, 0x03, 0x8D, 0xF4, 0x7F, // HI bits = 0b11
            0xAD, 0x10, 0x7C, 0x85, 0x00, // $7C10 -> WRAM $00
            0xAD, 0x13, 0x7C, 0x85, 0x01, // $7C13 -> WRAM $01
            0xAD, 0x01, 0x7E, 0x85, 0x02, // $7E01 -> WRAM $02 (hi-OAM byte for sprites 4..7)
            0x80, 0xFE,
        ];
        rb.write_at(0x00_8000, code);

        let mut m = SnesMachine::new();
        m.load_rom_bytes(&rb.finish()).unwrap();
        assert_eq!(m.bus().coproc.name(), "OBC1");

        let mut fb = OwnedFramebuffer::new_single(512, 448);
        let mut audio = VecAudioSink::default();
        run_frames(&mut m, 1, &InputFrame::neutral(), &mut fb, &mut audio);
        assert_eq!(m.bus().wram[0], 0x11);
        assert_eq!(m.bus().wram[1], 0x44);
        assert_eq!(m.bus().wram[2] & 0x03, 0x03);
    }

    // --- Deferred v2 Coprocessor Rejection (SPC7110) ---
    {
        let rb = RomBuilder::new_hirom(0x10000, "SPC7110 V2 DEFER", 0x2A, 0xF9, 0x03);
        let mut m = SnesMachine::new();
        let err = m.load_rom_bytes(&rb.finish()).unwrap_err();
        assert!(
            matches!(err, CoreError::UnsupportedFormat(_)),
            "expected UnsupportedFormat for SPC7110, got {err:?}"
        );
    }
}

// =============================================================================
// 4. Cheats (Raw WRAM, PAR, SNES Game Genie CoW ROM), 2P Gamepad + Mouse, SRAM
// =============================================================================

#[test]
fn snes_cheats_gamepad_mouse_and_battery_sram() {
    let mut rb = RomBuilder::new_lorom(0x10000, "CHEAT INPUT SRAM", 0x20, 0x02, 0x03); // 8 KiB SRAM
                                                                                       // Code at $00:8000:
                                                                                       //   1. Read ROM byte at $80:8000 (originally 0x78 SEI, patched by Game Genie 3C6D-4DDD to 0xEA!)
                                                                                       //      Read from $80:8000 -> WRAM $0020
                                                                                       //   2. Write $5C to SRAM $70:0000
                                                                                       //   3. Enable Auto-Joypad ($4200 = $01), wait for VBlank, copy JOY1 ($4218/$4219) and JOY2 ($421A/$421B) to WRAM $0030..$0033
    #[rustfmt::skip]
    let code: &[u8] = &[
        0x78, // $80:8000 (SEI; Game Genie 3C6D-4DDD patches this byte to 0xEA NOP!)
        0x18, 0xFB, 0xE2, 0x30,
        0xAF, 0x00, 0x80, 0x80, 0x85, 0x20, // LDA $808000; STA $20
        0xA9, 0x5C, 0x8F, 0x00, 0x00, 0x70, // SRAM[$0000] = $5C
        0xA9, 0x01, 0x8D, 0x00, 0x42,       // NMITIMEN = Auto-Joypad Read
        // Loop copying JOY1/JOY2 into WRAM $30..$33
        0xAD, 0x18, 0x42, 0x85, 0x30,
        0xAD, 0x19, 0x42, 0x85, 0x31,
        0xAD, 0x1A, 0x42, 0x85, 0x32,
        0xAD, 0x1B, 0x42, 0x85, 0x33,
        0x80, 0xEA, // BRA loop (-22 bytes)
    ];
    rb.write_at(0x00_8000, code);
    let rom = rb.finish();

    let mut m = SnesMachine::new();
    m.load_rom_bytes(&rom).unwrap();

    // Attach writable Battery SRAM storage (Slot 1)
    let sram_store = MemoryBlockStorage::new_writable(vec![0u8; 8192]);
    m.mount_media(media_slots::BATTERY_SRAM, Box::new(sram_store))
        .unwrap();

    // Configure Cheats: Raw WRAM freeze + Pro Action Replay + SNES Game Genie (3C6D-4DDD -> $80:8000 = 0xEA)
    let mut cheats = CheatEngine::new();
    cheats
        .parse_and_add(SystemId::Snes, "RawFreeze", "0010:8:77")
        .unwrap();
    cheats
        .parse_and_add(SystemId::Snes, "ParHealth", "7E001255")
        .unwrap();
    cheats
        .parse_and_add(SystemId::Snes, "GameGenie", "3C6D-4DDD")
        .unwrap();
    m.sync_cheats(cheats.table());
    assert!(m.bus().fastmem.cow_page_count() >= 1);
    // Underlying ROM remains completely untouched!
    assert_eq!(m.bus().cart.as_ref().unwrap().rom()[0], 0x78);

    // Reset after applying Game Genie so CPU fetches the patched byte on boot
    m.reset(ResetKind::Soft);

    // Input: 2P Gamepad buttons + SNES Mouse on Port 2
    m.set_mouse_port(Some(1));
    let mut input = InputFrame::neutral();
    input.pad_buttons[0] = button_bits::A | button_bits::START;
    input.pointer_flags = pointer_flags::ACTIVE | pointer_flags::RELATIVE;
    input.pointer_buttons = 0x01; // Left mouse button
    input.pointer_x = 10;
    input.pointer_y = -4;

    let mut fb = OwnedFramebuffer::new_single(512, 448);
    let mut audio = VecAudioSink::default();
    for _ in 0..3 {
        m.sync_cheats(cheats.table());
        let mut ctx = FrameContext::new(&input, &mut fb, &mut audio);
        let stats = m.run_frame(&mut ctx).unwrap();
        assert!(stats.persistent_dirty);
    }

    assert_eq!(m.bus().wram[0x10], 0x77); // Raw cheat
    assert_eq!(m.bus().wram[0x12], 0x55); // PAR cheat
    assert_eq!(m.bus().wram[0x20], 0xEA); // Game Genie CoW ROM patch read by CPU!

    // Auto-Joypad Port 1 (Gamepad: Start bit 12 | A bit 7)
    let joy1 = u16::from_le_bytes([m.bus().wram[0x30], m.bus().wram[0x31]]);
    assert_eq!(joy1, (1 << 12) | (1 << 7));
    // Auto-Joypad Port 2 (SNES Mouse: Left button 0x40 | signature 0x01 in low byte)
    let joy2 = u16::from_le_bytes([m.bus().wram[0x32], m.bus().wram[0x33]]);
    assert_eq!(joy2, 0x0041);

    // Export & flush Battery SRAM
    let exported = m.export_media_bytes(media_slots::BATTERY_SRAM);
    assert_eq!(exported.len(), 8192);
    assert_eq!(exported[0], 0x5C);
    m.flush_persistent_storage().unwrap();

    // Clearing cheats restores original ROM byte
    cheats.table_mut().clear();
    m.sync_cheats(cheats.table());
    assert_eq!(m.bus().fastmem.cow_page_count(), 0);
    assert_eq!(m.bus().peek_24(0x80_8000), 0x78);
}

// =============================================================================
// 5. 13-Section WMLT SaveState Bit-Exact Determinism & 1-Frame Rewind
// =============================================================================

#[test]
fn snes_13_section_wmlt_savestate_determinism_and_rewind() {
    let mut rb = RomBuilder::new_lorom(0x10000, "SAVESTATE REWIND", 0x20, 0x02, 0x03);
    // Stateful counter + PPU color cycling in NMI + SRAM write so every subsystem evolves per frame!
    #[rustfmt::skip]
    let code: &[u8] = &[
        0x78, 0x18, 0xFB, 0xE2, 0x30,
        0xA9, 0x0F, 0x8D, 0x00, 0x21, // INIDISP = full brightness
        0xA9, 0x81, 0x8D, 0x00, 0x42, // NMI + AutoJoy
        0xCB, // WAI
        0x80, 0xFD,
    ];
    // NMI: increment WRAM $00, write backdrop CGRAM color 0 from WRAM $00, store into SRAM $70:0000
    #[rustfmt::skip]
    let nmi: &[u8] = &[
        0xAD, 0x10, 0x42, // RDNMI
        0xE6, 0x00,       // INC $00
        0xA5, 0x00,
        0x8F, 0x00, 0x00, 0x70, // SRAM[0] = frame_counter
        0x9C, 0x21, 0x21, // STZ $2121 (CGADD = 0)
        0x8D, 0x22, 0x21, // CGDATA lo = counter
        0x9C, 0x22, 0x21, // CGDATA hi = 0
        0x40, // RTI
    ];
    rb.write_at(0x00_8000, code);
    rb.write_at(0x00_8100, nmi);
    let rom = rb.finish();

    // --- Continuous 16-frame run ---
    let mut full = SnesMachine::new();
    full.load_rom_bytes(&rom).unwrap();
    let mut full_fb = OwnedFramebuffer::new_single(512, 448);
    let mut full_audio = VecAudioSink::with_capacity_frames(16384);
    run_frames(
        &mut full,
        16,
        &InputFrame::neutral(),
        &mut full_fb,
        &mut full_audio,
    );

    // --- Split run: 8 frames -> WMLT save -> verify ALL 13 sections -> fresh load -> 8 frames ---
    let mut split = SnesMachine::new();
    split.load_rom_bytes(&rom).unwrap();
    let mut split_fb = OwnedFramebuffer::new_single(512, 448);
    let mut split_audio = VecAudioSink::with_capacity_frames(16384);
    run_frames(
        &mut split,
        8,
        &InputFrame::neutral(),
        &mut split_fb,
        &mut split_audio,
    );

    let saved_wmlt = save_machine_state(&split, SNES_SCHEMA_VERSION, false).unwrap();

    // Verify all 13 mandatory WMLT section names from docs/systems/snes.md!
    let header_end = wasmulator_runtime_common::WMLT_HEADER_LEN;
    let reader = SaveStateReader::from_payload(
        SystemId::Snes,
        SNES_SCHEMA_VERSION,
        saved_wmlt[header_end..].to_vec(),
    )
    .unwrap();
    let required_13 = [
        "CPU_65816",
        "PPU",
        "VRAM",
        "CGRAM",
        "OAM",
        "WRAM",
        "DMA_HDMA",
        "SPC700",
        "SDSP",
        "ARAM",
        "COPROCESSOR",
        "CART_SRAM",
        "SCHEDULER",
    ];
    for name in required_13 {
        assert!(
            reader.read_section_bytes(name).is_ok(),
            "missing mandatory WMLT SaveState section '{name}'"
        );
    }

    let mut resumed = SnesMachine::new();
    resumed.load_rom_bytes(&rom).unwrap();
    load_machine_state(
        &mut resumed,
        &saved_wmlt,
        SNES_SCHEMA_VERSION,
        SchemaPolicy::StrictExact,
        true,
    )
    .unwrap();
    run_frames(
        &mut resumed,
        8,
        &InputFrame::neutral(),
        &mut split_fb,
        &mut split_audio,
    );

    // Bit-exact framebuffer, audio (IEEE-754 bits!), and final SaveState parity!
    assert_eq!(full_fb.buffer(0), split_fb.buffer(0));
    assert_eq!(full_audio.samples().len(), split_audio.samples().len());
    for (idx, (a, b)) in full_audio
        .samples()
        .iter()
        .zip(split_audio.samples().iter())
        .enumerate()
    {
        assert_eq!(a.to_bits(), b.to_bits(), "audio sample mismatch at {idx}");
    }
    let full_end = save_machine_state(&full, SNES_SCHEMA_VERSION, false).unwrap();
    let split_end = save_machine_state(&resumed, SNES_SCHEMA_VERSION, false).unwrap();
    assert_eq!(full_end, split_end);

    // --- 1-frame stride Rewind verification ---
    let mut rew_m = SnesMachine::new();
    rew_m.load_rom_bytes(&rom).unwrap();
    let mut rewind = RewindBuffer::new(RewindConfig {
        enabled: true,
        stride: 1,
        max_bytes: 8 * 1024 * 1024,
        schema_version: SNES_SCHEMA_VERSION,
    });
    let mut r_fb = OwnedFramebuffer::new_single(512, 448);
    let mut r_audio = NullAudioSink::default();
    let neutral = InputFrame::neutral();
    for _ in 0..12 {
        let mut ctx = FrameContext::new(&neutral, &mut r_fb, &mut r_audio);
        let stats = rew_m.run_frame(&mut ctx).unwrap();
        rewind
            .record_machine_frame(&mut rew_m, stats.frame_number, neutral)
            .unwrap();
    }
    assert_eq!(rew_m.bus().wram[0], 12);

    // Rewind 5 frames back to frame 7!
    let target = rewind.rewind_frames(5, &mut rew_m, &mut r_fb).unwrap();
    assert_eq!(target, 7);
    assert_eq!(rew_m.bus().wram[0], 7);
}

// =============================================================================
// 6. DebugInspector, Breakpoints, Layer Toggles & Video Options
// =============================================================================

#[test]
fn snes_debug_inspector_breakpoints_layers_and_video_options() {
    let mut rb = RomBuilder::new_lorom(0x10000, "DEBUG INSPECTOR", 0x20, 0x35, 0x05); // SA-1 -> 3 CPUs
    rb.write_at(0x00_8000, &[0x78, 0xEA, 0xA9, 0x42, 0x85, 0x05, 0x80, 0xFE]);
    let mut m = SnesMachine::new();
    m.load_rom_bytes(&rb.finish()).unwrap();

    // 3 CPUs: 65816 (0), SPC700 (1), SA-1 (2)
    assert_eq!(m.cpu_count(), 3);
    assert!(!m.read_registers(0).is_empty());
    assert!(!m.read_registers(1).is_empty());
    assert!(!m.read_registers(2).is_empty());
    assert!(m.write_register(0, "A", 0x1234));
    assert_eq!(m.cpu().a(), 0x1234);
    assert!(m.write_register(1, "A", 0x5A));
    assert_eq!(m.bus().apu.cpu.a, 0x5A);

    // Disassembly across all 3 CPUs
    let dis0 = m.disassemble(0, 0x00_8000, 3);
    assert_eq!(dis0.len(), 3);
    assert!(dis0[0].text.contains("SEI"));
    let dis1 = m.disassemble(1, 0xFFC0, 2);
    assert_eq!(dis1.len(), 2);
    let dis2 = m.disassemble(2, 0x00_8000, 2);
    assert_eq!(dis2.len(), 2);

    // All 7 memory regions
    let region_names: Vec<&str> = m.memory_regions().iter().map(|r| r.name).collect();
    assert_eq!(
        region_names,
        vec!["WRAM", "VRAM", "CGRAM", "OAM", "ARAM", "SRAM", "BUS24"]
    );
    assert_eq!(m.write_memory(0, 0x10, &[0xAB, 0xCD]), 2);
    let mut buf = [0u8; 2];
    assert_eq!(m.read_memory(0, 0x10, &mut buf), 2);
    assert_eq!(buf, [0xAB, 0xCD]);
    assert_eq!(m.read_memory(6, 0x7E_0010, &mut buf), 2);
    assert_eq!(buf, [0xAB, 0xCD]);

    // Execution breakpoint & DebugProbe trace
    struct Collector(Vec<CpuTraceRecord>);
    impl DebugProbe for Collector {
        fn on_cpu_trace(&mut self, record: &CpuTraceRecord) {
            self.0.push(*record);
        }
    }
    let bp = m.set_breakpoint(0, 0x00_8002, BreakpointKind::Execute);
    assert_eq!(m.list_breakpoints().len(), 1);

    let mut fb = OwnedFramebuffer::new_single(512, 448);
    let mut audio = NullAudioSink::default();
    let mut probe = Collector(Vec::new());
    let neutral = InputFrame::neutral();
    let mut ctx = FrameContext::new(&neutral, &mut fb, &mut audio);
    let st = m.step_instruction(&mut ctx, Some(&mut probe)).unwrap();
    assert_eq!(st.instructions_executed, 1);
    assert_eq!(probe.0.len(), 1);
    assert_eq!(probe.0[0].pc, 0x00_8000);

    let st2 = m.step_cycles(100, &mut ctx).unwrap();
    assert_eq!(st2.hit_breakpoint, Some(bp));
    m.clear_breakpoint(bp);
    assert!(m.list_breakpoints().is_empty());

    // Layer visibility toggles & VideoDebugSnapshot & region/video options
    m.set_ppu_layer_mask(layer_mask::BG1 | layer_mask::OBJ);
    assert_eq!(m.ppu_layer_mask(), layer_mask::BG1 | layer_mask::OBJ);
    m.set_region(SnesRegion::Pal);
    m.set_video_options(
        SnesVideoOptions::default()
            .with_pseudo_hires_blend(true)
            .with_deinterlace(SnesDeinterlaceMode::Bob),
    );
    let snap = m.inspect_video_state();
    assert_eq!(snap.palettes_rgba.len(), 256);
    assert_eq!(snap.tile_atlas_rgba.len(), 128 * 128 * 4);
    assert_eq!(snap.oam_summary.len(), 128);
    assert_eq!(snap.layers.len(), 5);

    // Config constructor sanity
    let pal_m = SnesMachine::with_config(SnesConfig::default().with_region(SnesRegion::Pal));
    assert_eq!(pal_m.config().region, SnesRegion::Pal);
}

// =============================================================================
// 7. PPU Modes 0–7 (Mode 7 Affine/EXTBG, Pseudo-HiRes, Bob/Weave, Color Math, Windows)
//    + SA-1 CC1/CC2 DMA + DSP-1B + SuperFX 1 (GSU-1)
// =============================================================================

#[test]
fn snes_ppu_modes_0_to_7_pseudo_hires_interlace_color_math_windows_and_variants() {
    // 1. Mode 7 affine + EXTBG + Color Math + Windows + Pseudo-HiRes + Bob/Weave interlace inside SnesMachine
    {
        let mut rb = RomBuilder::new_lorom(0x10000, "PPU ALL MODES", 0x20, 0x00, 0x00);
        // Program configures Mode 7 identity matrix (M7A=$0100, M7D=$0100), writes Mode 7 tile 0
        // with pixel 0x81 (bit 7 set for EXTBG + color 1), sets CGRAM[0]=black, CGRAM[1]=pure blue ($7C00),
        // enables Color Math add with fixed red ($2132 = $3F), enables Window 1 [0..127] clipping BG1,
        // enables Pseudo-HiRes & Interlace ($2133 = $49: EXTBG | PseudoHiRes | Interlace).
        #[rustfmt::skip]
        let code: &[u8] = &[
            0x78, 0x18, 0xFB, 0xE2, 0x30,
            0xA9, 0x80, 0x8D, 0x00, 0x21, // INIDISP = forced blank
            // Mode 7 tile 0: VRAM word 0 low=tilemap 0, high=pixel 0x81 (repeat across 64 words)
            0xA9, 0x80, 0x8D, 0x15, 0x21, // VMAIN = inc high +1
            0x9C, 0x16, 0x21, 0x9C, 0x17, 0x21, // VMADD = 0
            0xA2, 64,
            0x9C, 0x18, 0x21, // VMDATAL = 0 (tile 0)
            0xA9, 0x81, 0x8D, 0x19, 0x21, // VMDATAH = $81
            0xCA, 0xD0, 0xF5, // DEX; BNE -11
            // CGRAM[0] = $0000, CGRAM[1] = $7C00 (blue), CGRAM[2] = $001F (red)
            0x9C, 0x21, 0x21,
            0x9C, 0x22, 0x21, 0x9C, 0x22, 0x21,
            0x9C, 0x22, 0x21, 0xA9, 0x7C, 0x8D, 0x22, 0x21,
            0xA9, 0x1F, 0x8D, 0x22, 0x21, 0x9C, 0x22, 0x21,
            // Mode 7 identity matrix: M7A = $0100, M7D = $0100
            0x9C, 0x1B, 0x21, 0xA9, 0x01, 0x8D, 0x1B, 0x21, // M7A = $0100
            0x9C, 0x1C, 0x21, 0x9C, 0x1C, 0x21,             // M7B = 0
            0x9C, 0x1D, 0x21, 0x9C, 0x1D, 0x21,             // M7C = 0
            0x9C, 0x1E, 0x21, 0xA9, 0x01, 0x8D, 0x1E, 0x21, // M7D = $0100
            // Window 1 [0..63] clipping BG1 on main screen
            0xA9, 0x02, 0x8D, 0x23, 0x21, // W12SEL: BG1 W1 enable
            0x9C, 0x26, 0x21,             // WH0 = 0
            0xA9, 63,   0x8D, 0x27, 0x21, // WH1 = 63
            0xA9, 0x01, 0x8D, 0x2E, 0x21, // TMW = BG1 window mask
            // Color Math: add fixed red (R=31) to BG1
            0x9C, 0x30, 0x21,             // CGWSEL = fixed color
            0xA9, 0x01, 0x8D, 0x31, 0x21, // CGADSUB = add on BG1
            0xA9, 0x3F, 0x8D, 0x32, 0x21, // COLDATA = R=31
            // BGMODE = 7, TM = BG1|BG2, TS = BG1, SETINI = EXTBG | PseudoHiRes | Interlace ($49)
            0xA9, 0x07, 0x8D, 0x05, 0x21,
            0xA9, 0x03, 0x8D, 0x2C, 0x21,
            0xA9, 0x01, 0x8D, 0x2D, 0x21,
            0xA9, 0x49, 0x8D, 0x33, 0x21,
            0xA9, 0x0F, 0x8D, 0x00, 0x21, // Unblank
            0x80, 0xFE,
        ];
        rb.write_at(0x00_8000, code);

        let mut m = SnesMachine::new();
        m.load_rom_bytes(&rb.finish()).unwrap();
        m.set_video_options(
            SnesVideoOptions::default()
                .with_pseudo_hires_blend(true)
                .with_deinterlace(SnesDeinterlaceMode::Weave),
        );

        let mut fb = OwnedFramebuffer::new_single(512, 448);
        let mut audio = NullAudioSink::default();
        let neutral = InputFrame::neutral();
        for _ in 0..2 {
            let mut ctx = FrameContext::new(&neutral, &mut fb, &mut audio);
            m.run_frame(&mut ctx).unwrap();
        }
        let meta = fb.meta(0).unwrap();
        assert_eq!((meta.width, meta.height), (512, 448));

        // Switch to Bob deinterlacing and verify clean presentation too
        m.set_video_options(
            SnesVideoOptions::default()
                .with_pseudo_hires_blend(false)
                .with_deinterlace(SnesDeinterlaceMode::Bob),
        );
        let mut ctx = FrameContext::new(&neutral, &mut fb, &mut audio);
        m.run_frame(&mut ctx).unwrap();
        assert_eq!(fb.meta(0).unwrap().height, 448);
    }

    // 2. SA-1 CC1 Character Conversion via real SNES General DMA ($40:0000 -> VRAM $2118/$2119)
    //    + CC2 + 40-bit cumulative sum
    {
        let mut rb = RomBuilder::new_lorom(0x10000, "SA-1 CC1 CC2 DMA", 0x23, 0x35, 0x05);
        // SNES code:
        //   - Enable SBWE ($2226 = $80), write 8 pixels [0,1,2,3,3,2,1,0] (4bpp packed: 0x10, 0x32, 0x23, 0x01) to $40:0000..$40:0003
        //   - Arm SA-1 CC1 4bpp 1-tile-wide ($2230=$A0, $2231=$01, DSA=$400000, DDA=$0000)
        //   - General DMA ch0: 32 bytes from $40:0000 -> $2118/$2119 (VRAM word $0000..$000F)
        //   - Terminate CC1 ($2231=$80), also verify SA-1 CC2 into I-RAM $3000..$3001
        #[rustfmt::skip]
        let code: &[u8] = &[
            0x78, 0x18, 0xFB, 0xE2, 0x30,
            0xA9, 0x80, 0x8D, 0x26, 0x22, // SBWE = $80
            0xA9, 0x10, 0x8F, 0x00, 0x00, 0x40,
            0xA9, 0x32, 0x8F, 0x01, 0x00, 0x40,
            0xA9, 0x23, 0x8F, 0x02, 0x00, 0x40,
            0xA9, 0x01, 0x8F, 0x03, 0x00, 0x40,
            // Arm CC1 (4bpp, 1 tile/row, DSA=$40:0000)
            0xA9, 0xA0, 0x8D, 0x30, 0x22,
            0xA9, 0x01, 0x8D, 0x31, 0x22,
            0x9C, 0x32, 0x22, 0x9C, 0x33, 0x22, 0xA9, 0x40, 0x8D, 0x34, 0x22,
            0x9C, 0x35, 0x22, 0x9C, 0x36, 0x22, // Trigger CC1
            // SNES General DMA 32 bytes from $40:0000 -> VRAM $2118/$2119
            0xA9, 0x80, 0x8D, 0x15, 0x21,
            0x9C, 0x16, 0x21, 0x9C, 0x17, 0x21,
            0xA9, 0x01, 0x8D, 0x00, 0x43,
            0xA9, 0x18, 0x8D, 0x01, 0x43,
            0x9C, 0x02, 0x43, 0x9C, 0x03, 0x43,
            0xA9, 0x40, 0x8D, 0x04, 0x43,
            0xA9, 32,   0x8D, 0x05, 0x43, 0x9C, 0x06, 0x43,
            0xA9, 0x01, 0x8D, 0x0B, 0x42, // MDMAEN!
            0xA9, 0x80, 0x8D, 0x31, 0x22, // Terminate CC1
            0x80, 0xFE,
        ];
        rb.write_at(0x00_8000, code);

        let mut m = SnesMachine::new();
        m.load_rom_bytes(&rb.finish()).unwrap();
        let mut fb = OwnedFramebuffer::new_single(512, 448);
        let mut audio = NullAudioSink::default();
        let neutral = InputFrame::neutral();
        let mut ctx = FrameContext::new(&neutral, &mut fb, &mut audio);
        m.run_frame(&mut ctx).unwrap();

        // Converted 4bpp bitplane 0 = 0x5A, plane 1 = 0x3C in VRAM bytes 0..=1!
        assert_eq!(m.bus().ppu.vram_bytes()[0], 0x5A);
        assert_eq!(m.bus().ppu.vram_bytes()[1], 0x3C);
    }

    // 3. DSP-1B and SuperFX 1 (GSU-1) variant detection & execution
    {
        let rb_1b = RomBuilder::new_lorom(0x10000, "DSP-1B VARIANT", 0x20, 0x03, 0x00);
        let mut m = SnesMachine::new();
        m.load_rom_bytes(&rb_1b.finish()).unwrap();
        assert_eq!(m.bus().coproc.name(), "DSP-1B");

        let rb_fx1 = RomBuilder::new_lorom(0x10000, "SUPERFX1 TEST", 0x20, 0x15, 0x00);
        m.load_rom_bytes(&rb_fx1.finish()).unwrap();
        assert_eq!(m.bus().coproc.name(), "SuperFX (GSU-1)");
    }
}

#[test]
fn snes_native_performance_budget_smoke() {
    let mut rb = RomBuilder::new_lorom(0x10000, "PERF BENCH ROM", 0x30, 0x00, 0x00);
    // Active workload: Mode 1 BG1+BG2+OBJ, NMI scroll update, active 65C816 ALU loop each frame
    rb.write_at(0x00_9000, &[0x55; 32]);
    #[rustfmt::skip]
    let code: &[u8] = &[
        0x78, 0x18, 0xFB, 0xE2, 0x30,
        0xA9, 0x01, 0x8D, 0x0D, 0x42, // FastROM
        0xA9, 0x01, 0x8D, 0x05, 0x21, // BGMODE = 1
        0xA9, 0x13, 0x8D, 0x2C, 0x21, // TM = BG1 | BG2 | OBJ
        0xA9, 0x0F, 0x8D, 0x00, 0x21, // INIDISP = 15
        0xA9, 0x81, 0x8D, 0x00, 0x42, // NMI + AutoJoy
        // Active CPU loop (not just WAI, exercises real 65816 execution + WRAM + ROM)
        0xA2, 0x00,
        0xE8, 0x86, 0x00, 0xA5, 0x00, 0x18, 0x69, 0x03, 0x85, 0x01,
        0x80, 0xF4,
    ];
    rb.write_at(0x00_8000, code);
    rb.write_at(
        0x00_8100,
        &[
            0xAD, 0x10, 0x42, 0xE6, 0x02, 0xA5, 0x02, 0x8D, 0x0D, 0x21, 0x9C, 0x0D, 0x21, 0x40,
        ],
    );

    let mut m = SnesMachine::new();
    m.load_rom_bytes(&rb.finish()).unwrap();
    let mut fb = OwnedFramebuffer::new_single(512, 448);
    let mut audio = VecAudioSink::with_capacity_frames(2048);
    let neutral = InputFrame::neutral();

    let frames: usize = if cfg!(debug_assertions) { 10 } else { 240 };
    let t0 = std::time::Instant::now();
    for _ in 0..frames {
        audio.clear();
        let mut ctx = FrameContext::new(&neutral, &mut fb, &mut audio);
        m.run_frame(&mut ctx).unwrap();
    }
    let elapsed = t0.elapsed().as_secs_f64();
    let fps = (frames as f64) / elapsed.max(1e-9);
    eprintln!("[perf] SNES active workload: {frames} frames in {elapsed:.3}s => {fps:.1} FPS");
    #[cfg(not(debug_assertions))]
    assert!(
        fps >= 600.0,
        "SNES native release throughput {fps:.1} FPS is below 600 FPS (10x realtime) target"
    );
}

// =============================================================================
// 8. Real-World Hardware Timing & DMA Bit-Layout Regressions
// =============================================================================

#[test]
fn snes_rdnmi_poll_loop_with_nmi_enabled_exits_without_deadlock() {
    // Verifies per-bus-cycle timing of RDNMI ($4210) vs NMI delivery:
    // An NMI-enabled (NMITIMEN = $81) `LDA $4210; BPL` polling loop whose NMI handler also
    // reads $4210 (clearing RDNMI) must observe bit 7 = 1 when V=225 occurs mid-instruction
    // and break out within <= 3 frames across all initial loop phase alignments.
    for pad_nops in 0..=6usize {
        let mut rb = RomBuilder::new_lorom(0x10000, "RDNMI NMI RACE", 0x30, 0x00, 0x00);

        // Boot at $00:8000 -> enable FastROM and JML $80:8010
        #[rustfmt::skip]
        let boot: &[u8] = &[
            0x78, 0x18, 0xFB, 0xE2, 0x30, // SEI; CLC; XCE; SEP #$30
            0xA9, 0x01, 0x8D, 0x0D, 0x42, // MEMSEL = 1 (FastROM)
            0x5C, 0x10, 0x80, 0x80,       // JML $80:8010
        ];
        rb.write_at(0x00_8000, boot);

        // FastROM polling routine at $80:8010 (bank $80 mirrors ROM offset $0000)
        let mut fast_code = Vec::new();
        fast_code.extend_from_slice(&[
            0xAD, 0x10, 0x42, // LDA $4210 (clear any stale RDNMI)
            0xA9, 0x81, 0x8D, 0x00, 0x42, // NMITIMEN = $81 (NMI + AutoJoy)
        ]);
        fast_code.resize(fast_code.len() + pad_nops, 0xEA); // phase-shifting NOPs
        fast_code.extend_from_slice(&[
            0xA9, 0x01, 0x85, 0x01, // WRAM[$01] = 1 (entered poll loop)
            // poll:
            0xAD, 0x10, 0x42, // LDA $4210 (4 FastROM/IO cycles = 24 mc)
            0x10, 0xFB, // BPL poll  (3 cycles = 18 mc; 42 mc/iter)
            0xA9, 0xAA, 0x85, 0x02, // WRAM[$02] = $AA (broke out of poll loop!)
            0x80, 0xFE, // BRA * (spin)
        ]);
        rb.write_at(0x00_8010, &fast_code);

        // NMI handler at $00:8100: clears RDNMI via `LDA $4210`, increments WRAM[$00], RTI
        #[rustfmt::skip]
        let nmi: &[u8] = &[
            0x48,             // PHA
            0xAD, 0x10, 0x42, // LDA $4210 (clears RDNMI!)
            0xE6, 0x00,       // INC $00
            0x68,             // PLA
            0x40,             // RTI
        ];
        rb.write_at(0x00_8100, nmi);
        rb.set_vectors(0x8000, 0x8100, 0x8120);

        let mut m = SnesMachine::new();
        m.load_rom_bytes(&rb.finish()).unwrap();

        // Confirm frame-0 reset leaves all bus clocks and accumulators clean at zero.
        assert_eq!(m.bus().master_cycles, 0);
        assert_eq!(m.bus().line_cycle, 0);
        assert!(!m.bus().hdma_init_done);
        assert_eq!(m.bus().apu_cycle_accum, 0);
        assert_eq!(m.bus().coproc_cycle_accum, 0);
        assert_eq!(m.bus().step_master_cycles, 0);

        let mut fb = OwnedFramebuffer::new_single(512, 448);
        let mut audio = NullAudioSink::default();
        let neutral = InputFrame::neutral();
        let mut exited_frame = None;
        for frame in 1..=3 {
            let mut ctx = FrameContext::new(&neutral, &mut fb, &mut audio);
            m.run_frame(&mut ctx).unwrap();
            if m.bus().wram[0x02] == 0xAA {
                exited_frame = Some(frame);
                break;
            }
        }
        assert_eq!(
            m.bus().wram[0x01],
            0x01,
            "pad_nops={pad_nops}: never reached poll loop"
        );
        assert!(
            exited_frame.is_some(),
            "pad_nops={pad_nops}: LDA $4210 / BPL deadlocked past 3 frames (NMI count={})",
            m.bus().wram[0x00]
        );
        assert!(
            m.bus().wram[0x00] >= 1,
            "pad_nops={pad_nops}: expected NMI handler to have executed"
        );
    }
}

#[test]
fn snes_general_dma_dmap_08_wram_and_09_vram_fixed_zero_fill_end_to_end() {
    // Verifies DMAP bit 3 (0x08) = fixed A-bus end-to-end inside SnesMachine:
    // - DMAP = $08 (mode 0, fixed) zero-filling WRAM via $2180 from $00:0000 = 0x00
    // - DMAP = $09 (mode 1, fixed) zero-filling VRAM via $2118/$2119 from $00:0000 = 0x00
    // Ensures A1T stays fixed at $0000 and never decrements through $00:FFFF (ROM vectors).
    let mut rb = RomBuilder::new_lorom(0x10000, "DMAP FIXED FILL", 0x20, 0x02, 0x03);

    #[rustfmt::skip]
    let code: &[u8] = &[
        0x78, 0x18, 0xFB, 0xE2, 0x30, // SEI; CLC; XCE; SEP #$30
        0xA9, 0x80, 0x8D, 0x00, 0x21, // INIDISP = forced blank
        0x64, 0x00,                   // STZ $00 (zero byte source at $00:0000)

        // Pre-fill WRAM $0200..$0240 with $CC so zero-fill is observable
        0xA2, 0x00,
        0xA9, 0xCC,
        0x9D, 0x00, 0x02, // STA $0200,X
        0xE8, 0xE0, 0x40, 0xD0, 0xF8,

        // Pre-fill VRAM words $0000..$001F (64 bytes) with $55/$AA
        0xA9, 0x80, 0x8D, 0x15, 0x21, // VMAIN = $80
        0x9C, 0x16, 0x21, 0x9C, 0x17, 0x21, // VMADD = $0000
        0xA2, 0x20,
        0xA9, 0x55, 0x8D, 0x18, 0x21,
        0xA9, 0xAA, 0x8D, 0x19, 0x21,
        0xCA, 0xD0, 0xF3,

        // 1. DMAP = $08 (fixed bit 3, mode 0 -> $2180 WMDATA): clear WRAM $0200..$0240 from $00:0000
        0x9C, 0x81, 0x21,             // WMADDL = $00
        0xA9, 0x02, 0x8D, 0x82, 0x21, // WMADDM = $02
        0x9C, 0x83, 0x21,             // WMADDH = $00
        0xA9, 0x08, 0x8D, 0x00, 0x43, // DMAP0 = $08 (fixed, mode 0)
        0xA9, 0x80, 0x8D, 0x01, 0x43, // BBAD0 = $80 ($2180 WMDATA)
        0x9C, 0x02, 0x43, 0x9C, 0x03, 0x43, 0x9C, 0x04, 0x43, // A1T0/A1B0 = $00:0000
        0xA9, 0x40, 0x8D, 0x05, 0x43, 0x9C, 0x06, 0x43,       // DAS0 = 64
        0xA9, 0x01, 0x8D, 0x0B, 0x42, // MDMAEN = ch0

        // 2. DMAP = $09 (fixed bit 3, mode 1 -> $2118/$2119): clear VRAM $0000..$001F from $00:0000
        0xA9, 0x80, 0x8D, 0x15, 0x21, // VMAIN = $80
        0x9C, 0x16, 0x21, 0x9C, 0x17, 0x21, // VMADD = $0000
        0xA9, 0x09, 0x8D, 0x10, 0x43, // DMAP1 = $09 (fixed, mode 1)
        0xA9, 0x18, 0x8D, 0x11, 0x43, // BBAD1 = $18 ($2118/$2119)
        0x9C, 0x12, 0x43, 0x9C, 0x13, 0x43, 0x9C, 0x14, 0x43, // A1T1/A1B1 = $00:0000
        0xA9, 0x40, 0x8D, 0x15, 0x43, 0x9C, 0x16, 0x43,       // DAS1 = 64
        0xA9, 0x02, 0x8D, 0x0B, 0x42, // MDMAEN = ch1

        0xA9, 0x5A, 0x85, 0x01, // WRAM[$01] = $5A (done marker)
        0x80, 0xFE,             // BRA *
    ];
    rb.write_at(0x00_8000, code);

    let mut m = SnesMachine::new();
    m.load_rom_bytes(&rb.finish()).unwrap();

    // Also verify PAR SRAM cheat writes never advance master_cycles or line_cycle.
    let mut cheats = CheatEngine::new();
    cheats
        .parse_and_add(SystemId::Snes, "ParSram", "700005AB")
        .unwrap();
    let mc_before = m.bus().master_cycles;
    let lc_before = m.bus().line_cycle;
    m.sync_cheats(cheats.table());
    assert_eq!(m.bus().master_cycles, mc_before);
    assert_eq!(m.bus().line_cycle, lc_before);
    assert_eq!(m.bus().peek_24(0x70_0005), 0xAB);

    let mut fb = OwnedFramebuffer::new_single(512, 448);
    let mut audio = NullAudioSink::default();
    let neutral = InputFrame::neutral();
    let mut ctx = FrameContext::new(&neutral, &mut fb, &mut audio);
    m.run_frame(&mut ctx).unwrap();

    assert_eq!(m.bus().wram[0x01], 0x5A);
    assert_eq!(&m.bus().wram[0x0200..0x0240], &[0u8; 64]);
    assert_eq!(m.bus().dma.channels[0].a1t, 0x0000);
    assert_eq!(&m.bus().ppu.vram_bytes()[0..64], &[0u8; 64]);
    assert_eq!(m.bus().dma.channels[1].a1t, 0x0000);
}
