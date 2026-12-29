// SPDX-License-Identifier: MIT
//! Comprehensive end-to-end integration tests for `wasmulator-msx` executing real Z80 machine code
//! across all 5 MSX profiles, NTSC/PAL timing, VDP Screens 0..=12 + commands + Line IRQ,
//! PSG + SCC/SCC+ + OPLL + Y8950 + OPL4 audio mixing, WD2793 & TC8566 writable `.dsk` persistence,
//! Game Master 2 SRAM, `.cas` cassette fast-load & realtime FSK, Intl/JIS/Korean 2-bulsik keyboard
//! matrix, MSX Mouse 4-nibble strobe protocol, 15-section `WMLT` SaveState split-run & Rewind
//! bit-exact determinism, `CheatEngine`, `DebugInspector`, breakpoints, `CpuTraceRecord`, and
//! `WasmulatorMsx` Hybrid ABI.

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use wasmulator_core_api::{
    button_bits, pointer_flags, BlockStorage, BreakpointKind, CpuTraceRecord, DebugInspector,
    DebugProbe, FrameContext, InputFrame, KeyboardLayout, Machine, MemoryBlockStorage,
    NullAudioSink, OwnedFramebuffer, ResetKind, SaveStateReader, SaveStateWriter, StorageError,
    SystemId, VecAudioSink,
};
use wasmulator_msx::cassette::CAS_HEADER;
use wasmulator_msx::megarom::MapperKind;
use wasmulator_msx::ppi::MsxKey;
use wasmulator_msx::profile::{firmware_ids, media_slots};
use wasmulator_msx::vdp::palette::{decode_yjk_4px_scalar, GRB332_LUT, TMS9918A_PALETTE};
use wasmulator_msx::vdp::ScreenMode;
use wasmulator_msx::{
    MsxConfig, MsxFdcKind, MsxMachine, MsxProfile, MsxRegion, WasmulatorMsx, MSX_SCHEMA_VERSION,
};
use wasmulator_runtime_common::{
    load_machine_state, save_machine_state, sha256, xxhash64, CheatEngine, RewindBuffer,
    RewindConfig, SchemaPolicy,
};

/// Minimal Z80 machine-code assembler helper for clean-room integration test programs.
struct Z80Asm {
    code: Vec<u8>,
}

impl Z80Asm {
    fn new() -> Self {
        Self { code: Vec::new() }
    }

    fn pos(&self) -> u16 {
        self.code.len() as u16
    }

    fn emit(&mut self, bytes: &[u8]) {
        self.code.extend_from_slice(bytes);
    }

    fn pad_to(&mut self, addr: u16, fill: u8) {
        while self.code.len() < usize::from(addr) {
            self.code.push(fill);
        }
    }

    fn di(&mut self) {
        self.emit(&[0xF3]);
    }
    fn ei(&mut self) {
        self.emit(&[0xFB]);
    }
    fn im1(&mut self) {
        self.emit(&[0xED, 0x56]);
    }
    fn halt(&mut self) {
        self.emit(&[0x76]);
    }
    fn ret(&mut self) {
        self.emit(&[0xC9]);
    }
    fn reti(&mut self) {
        self.emit(&[0xED, 0x4D]);
    }
    fn push_af(&mut self) {
        self.emit(&[0xF5]);
    }
    fn pop_af(&mut self) {
        self.emit(&[0xF1]);
    }
    fn push_hl(&mut self) {
        self.emit(&[0xE5]);
    }
    fn pop_hl(&mut self) {
        self.emit(&[0xE1]);
    }

    fn ld_a(&mut self, n: u8) {
        self.emit(&[0x3E, n]);
    }
    fn ld_b(&mut self, n: u8) {
        self.emit(&[0x06, n]);
    }
    fn ld_c(&mut self, n: u8) {
        self.emit(&[0x0E, n]);
    }
    fn ld_sp(&mut self, nn: u16) {
        self.emit(&[0x31, nn as u8, (nn >> 8) as u8]);
    }
    fn ld_hl(&mut self, nn: u16) {
        self.emit(&[0x21, nn as u8, (nn >> 8) as u8]);
    }
    fn ld_bc(&mut self, nn: u16) {
        self.emit(&[0x01, nn as u8, (nn >> 8) as u8]);
    }
    fn ld_de(&mut self, nn: u16) {
        self.emit(&[0x11, nn as u8, (nn >> 8) as u8]);
    }
    fn ld_mem_a(&mut self, nn: u16) {
        self.emit(&[0x32, nn as u8, (nn >> 8) as u8]);
    }
    fn ld_a_mem(&mut self, nn: u16) {
        self.emit(&[0x3A, nn as u8, (nn >> 8) as u8]);
    }
    fn ld_hl_ind_a(&mut self) {
        self.emit(&[0x77]);
    }
    fn inc_hl(&mut self) {
        self.emit(&[0x23]);
    }
    fn inc_a(&mut self) {
        self.emit(&[0x3C]);
    }
    fn out_n_a(&mut self, port: u8) {
        self.emit(&[0xD3, port]);
    }
    fn in_a_n(&mut self, port: u8) {
        self.emit(&[0xDB, port]);
    }
    fn call(&mut self, nn: u16) {
        self.emit(&[0xCD, nn as u8, (nn >> 8) as u8]);
    }
    fn jp(&mut self, nn: u16) {
        self.emit(&[0xC3, nn as u8, (nn >> 8) as u8]);
    }
    fn jp_c(&mut self, nn: u16) {
        self.emit(&[0xDA, nn as u8, (nn >> 8) as u8]);
    }
    fn jr_nz(&mut self, rel: i8) {
        self.emit(&[0x20, rel as u8]);
    }
    fn djnz(&mut self, rel: i8) {
        self.emit(&[0x10, rel as u8]);
    }
    fn and_n(&mut self, n: u8) {
        self.emit(&[0xE6, n]);
    }
    fn or_n(&mut self, n: u8) {
        self.emit(&[0xF6, n]);
    }
    fn cp_n(&mut self, n: u8) {
        self.emit(&[0xFE, n]);
    }
    fn bit_a(&mut self, bit: u8) {
        self.emit(&[0xCB, 0x47 | ((bit & 7) << 3)]);
    }

    /// Emits Z80 code writing `val` to VDP register `R#reg` via port `$99`.
    fn vdp_reg(&mut self, reg: u8, val: u8) {
        self.ld_a(val);
        self.out_n_a(0x99);
        self.ld_a(0x80 | (reg & 0x3F));
        self.out_n_a(0x99);
    }

    /// Emits Z80 code setting 17-bit VDP VRAM write address via `R#14` + port `$99`.
    fn vdp_set_write_addr(&mut self, addr: u32, is_v9938_plus: bool) {
        if is_v9938_plus {
            self.vdp_reg(14, ((addr >> 14) & 0x07) as u8);
        }
        self.ld_a((addr & 0xFF) as u8);
        self.out_n_a(0x99);
        self.ld_a(0x40 | (((addr >> 8) & 0x3F) as u8));
        self.out_n_a(0x99);
    }

    /// Emits Z80 code writing one byte to VRAM port `$98`.
    fn vdp_write_data(&mut self, val: u8) {
        self.ld_a(val);
        self.out_n_a(0x98);
    }

    /// Emits Z80 code writing `val` to PSG register `reg` via `$A0`/`$A1`.
    fn psg_reg(&mut self, reg: u8, val: u8) {
        self.ld_a(reg);
        self.out_n_a(0xA0);
        self.ld_a(val);
        self.out_n_a(0xA1);
    }

    /// Emits Z80 code writing `val` to OPLL register `reg` via `$7C`/`$7D`.
    fn opll_reg(&mut self, reg: u8, val: u8) {
        self.ld_a(reg);
        self.out_n_a(0x7C);
        self.ld_a(val);
        self.out_n_a(0x7D);
    }

    /// Emits Z80 code writing `val` to Y8950 register `reg` via `$C0`/`$C1`.
    fn y8950_reg(&mut self, reg: u8, val: u8) {
        self.ld_a(reg);
        self.out_n_a(0xC0);
        self.ld_a(val);
        self.out_n_a(0xC1);
    }

    /// Emits Z80 code writing `val` to OPL4 FM1/FM2/Wave register.
    fn opl4_fm1(&mut self, reg: u8, val: u8) {
        self.ld_a(reg);
        self.out_n_a(0xC4);
        self.ld_a(val);
        self.out_n_a(0xC5);
    }
    fn opl4_fm2(&mut self, reg: u8, val: u8) {
        self.ld_a(reg);
        self.out_n_a(0xC6);
        self.ld_a(val);
        self.out_n_a(0xC7);
    }
    fn opl4_wave(&mut self, reg: u8, val: u8) {
        self.ld_a(reg);
        self.out_n_a(0x7E);
        self.ld_a(val);
        self.out_n_a(0x7F);
    }

    /// Pads out to a valid 32 KiB MSX Main BIOS ROM image.
    fn into_bios_32k(mut self) -> Vec<u8> {
        self.code.resize(32 * 1024, 0x00);
        self.code
    }
}

type SharedBytes = Arc<Mutex<Vec<u8>>>;
type SharedCount = Arc<Mutex<u32>>;

/// Shared spy `BlockStorage` so tests can inspect persisted disk/SRAM bytes after `flush_persistent_storage`.
struct SharedBlockStorage {
    buf: SharedBytes,
    writable: bool,
    dirty: bool,
    flushes: SharedCount,
}

impl SharedBlockStorage {
    fn new(data: Vec<u8>, writable: bool) -> (Self, SharedBytes, SharedCount) {
        let buf = Arc::new(Mutex::new(data));
        let flushes = Arc::new(Mutex::new(0));
        (
            Self {
                buf: Arc::clone(&buf),
                writable,
                dirty: false,
                flushes: Arc::clone(&flushes),
            },
            buf,
            flushes,
        )
    }
}

impl BlockStorage for SharedBlockStorage {
    fn len(&self) -> u64 {
        self.buf.lock().unwrap().len() as u64
    }

    fn is_writable(&self) -> bool {
        self.writable
    }

    fn read_at(&mut self, offset: u64, out: &mut [u8]) -> Result<usize, StorageError> {
        let guard = self.buf.lock().unwrap();
        let start = offset as usize;
        if start > guard.len() {
            return Err(StorageError::OutOfBounds {
                offset,
                len: out.len(),
                capacity: guard.len() as u64,
            });
        }
        let n = out.len().min(guard.len() - start);
        out[..n].copy_from_slice(&guard[start..start + n]);
        Ok(n)
    }

    fn write_at(&mut self, offset: u64, data: &[u8]) -> Result<usize, StorageError> {
        if !self.writable {
            return Err(StorageError::ReadOnly);
        }
        let mut guard = self.buf.lock().unwrap();
        let start = offset as usize;
        if start + data.len() > guard.len() {
            return Err(StorageError::OutOfBounds {
                offset,
                len: data.len(),
                capacity: guard.len() as u64,
            });
        }
        guard[start..start + data.len()].copy_from_slice(data);
        self.dirty = true;
        Ok(data.len())
    }

    fn flush(&mut self) -> Result<(), StorageError> {
        self.dirty = false;
        *self.flushes.lock().unwrap() += 1;
        Ok(())
    }

    fn is_dirty(&self) -> bool {
        self.dirty
    }
}

fn run_frames(
    m: &mut MsxMachine,
    count: usize,
    input: &InputFrame,
    fb: &mut OwnedFramebuffer,
    audio: &mut VecAudioSink,
) {
    for _ in 0..count {
        let mut ctx = FrameContext::new(input, fb, audio);
        m.run_frame(&mut ctx).expect("run_frame");
    }
}

fn read_fb_pixel(fb: &OwnedFramebuffer, x: u16, y: u16) -> [u8; 4] {
    let meta = fb.meta(0).expect("display 0");
    let buf = fb.buffer(0).expect("buffer 0");
    let off = (usize::from(y) * usize::from(meta.width) + usize::from(x)) * 4;
    [buf[off], buf[off + 1], buf[off + 2], buf[off + 3]]
}

fn make_720k_dsk(fill_sector0_magic: &[u8]) -> Vec<u8> {
    let mut dsk = vec![0u8; 720 * 1024];
    // Standard FAT12 / MSX-DOS 720 KiB BPB in Sector 0
    dsk[0] = 0xEB;
    dsk[1] = 0xFE;
    dsk[2] = 0x90;
    dsk[11..13].copy_from_slice(&512u16.to_le_bytes()); // bytes/sector
    dsk[13] = 2; // sectors/cluster
    dsk[14..16].copy_from_slice(&1u16.to_le_bytes()); // reserved
    dsk[16] = 2; // FATs
    dsk[17..19].copy_from_slice(&112u16.to_le_bytes()); // root entries
    dsk[19..21].copy_from_slice(&1440u16.to_le_bytes()); // total sectors
    dsk[21] = 0xF9; // media descriptor (720K)
    dsk[22..24].copy_from_slice(&3u16.to_le_bytes()); // sectors/FAT
    dsk[24..26].copy_from_slice(&9u16.to_le_bytes()); // sectors/track
    dsk[26..28].copy_from_slice(&2u16.to_le_bytes()); // heads
    dsk[512] = 0xF9; // FAT0 media byte
    let n = fill_sector0_magic.len().min(64);
    dsk[64..64 + n].copy_from_slice(&fill_sector0_magic[..n]);
    dsk
}

/// Builds a tiny clean-room synthetic OPL4 wavebank containing Wave 0 (8-bit PCM square/ramp).
fn make_synthetic_opl4_wavebank() -> Vec<u8> {
    let mut wb = vec![0u8; 4096];
    // Wave 0 header (12 bytes at offset 0x000):
    // byte 0: bits 7..6 = format (0 = 8-bit signed PCM), bits 5..0 = start_addr[21..16] = 0
    // byte 1: start_addr[15..8] = 0x01 (-> 0x0100)
    // byte 2: start_addr[7..0]  = 0x00
    // byte 3..4: loop_start (big-endian) = 0
    // byte 5..6: loop_end (big-endian, two's complement negated sample count) = -(256) = 0xFF00
    wb[0] = 0x00;
    wb[1] = 0x01;
    wb[2] = 0x00;
    wb[3] = 0x00;
    wb[4] = 0x00;
    wb[5] = 0xFF;
    wb[6] = 0x00;
    wb[7] = 0x00; // LFO / VIB
    wb[8] = 0xF0; // AR=15 (instant attack), D1R=0
    wb[9] = 0x00; // DL=0, D2R=0
    wb[10] = 0x0F; // RC=0, RR=15
    wb[11] = 0x00; // AM=0
    for i in 0..256usize {
        wb[0x100 + i] = if (i & 16) == 0 { 96u8 } else { (-96i8) as u8 };
    }
    wb
}

// =================================================================================================
// 1. All 5 Profiles, NTSC/PAL Timing, Firmware Slots, Mapper, Kanji, Korean Hangul, & RTC
// =================================================================================================

#[test]
fn z80_all_5_profiles_ntsc_pal_firmware_kanji_hangul_and_rtc() {
    // Verify all 5 profiles and NTSC/PAL frame cycle timing with real Z80 execution.
    for profile in [
        MsxProfile::Msx1,
        MsxProfile::Msx2,
        MsxProfile::Msx2Plus,
        MsxProfile::KoreanMsx2,
        MsxProfile::KoreanMsx2Plus,
    ] {
        for region in [MsxRegion::Ntsc, MsxRegion::Pal] {
            let mut asm = Z80Asm::new();
            asm.di();
            asm.ld_sp(0xF000);
            // Map Slot 3 (RAM) into Page 3 ($C000..=$FFFF): PPI $A8 = 0xC0
            asm.ld_a(0xC0);
            asm.out_n_a(0xA8);
            // Increment RAM byte at $C000 once per loop
            let loop_addr = asm.pos();
            asm.ld_a_mem(0xC000);
            asm.inc_a();
            asm.ld_mem_a(0xC000);
            asm.jp(loop_addr);

            let cfg = MsxConfig::for_profile(profile).with_region(region);
            let mut m = MsxMachine::with_config(cfg);
            m.mount_firmware(firmware_ids::CBIOS_MAIN, asm.into_bios_32k())
                .unwrap();
            m.reset(ResetKind::Hard);

            let mut fb = OwnedFramebuffer::new_single(512, 424);
            let mut audio = VecAudioSink::with_capacity_frames(2048);
            let inp = InputFrame::neutral();
            let mut ctx = FrameContext::new(&inp, &mut fb, &mut audio);
            let stats = m.run_frame(&mut ctx).unwrap();

            let expected_cycles = u64::from(region.cycles_per_frame());
            assert!(
                stats.cycles_executed >= expected_cycles
                    && stats.cycles_executed < expected_cycles + 64,
                "{profile:?} {region:?}: expected ~{expected_cycles} cycles, got {}",
                stats.cycles_executed
            );
            assert!(stats.instructions_executed > 1000);
            assert_eq!(m.bus().vdp.chip(), profile.vdp_chip());
            assert_eq!(m.bus().slots.ram_len(), profile.default_ram_kib() * 1024);

            // Check 48 kHz audio output frame count (~800 NTSC / ~957 PAL)
            let expected_audio = if region == MsxRegion::Ntsc {
                790..=810
            } else {
                945..=970
            };
            assert!(
                expected_audio.contains(&stats.audio_frames_produced),
                "{profile:?} {region:?}: audio frames = {}",
                stats.audio_frames_produced
            );
        }
    }

    // Korean MSX2+ full firmware & Z80 hardware integration:
    // Main BIOS, Sub BIOS, Kanji ROM ($D8..=$DB), Korean Hangul ROM (Slot 3-3 banked),
    // Memory Mapper ($FC..=$FF), and deterministic RP5C01 RTC ($B4/$B5).
    let mut asm = Z80Asm::new();
    asm.di();
    asm.ld_sp(0xE000);
    // Page 0 = Slot 0-0 (BIOS), Page 1 = Slot 3-3 (Hangul), Page 2 = Slot 3-0 (RAM), Page 3 = Slot 3-0 (RAM)
    // First set Page 3 = Slot 3 (0xC0) so $FFFF sets Slot 3 subslots:
    // Page 0 = sub 1 (Sub BIOS), Page 1 = sub 3 (Hangul), Page 2 = sub 0 (RAM), Page 3 = sub 0 (RAM) => 0b00_00_11_01 = 0x0D
    asm.ld_a(0xC0);
    asm.out_n_a(0xA8);
    asm.ld_a(0x0D);
    asm.ld_mem_a(0xFFFF);
    // Read complement of $FFFF into RAM $C100 (expect !0x0D = 0xF2)
    asm.ld_a_mem(0xFFFF);
    asm.ld_mem_a(0xC100);
    // Now map Page 1 = Slot 3 (Hangul), Page 2 = Slot 3 (RAM), Page 3 = Slot 3 (RAM): $A8 = 0b11_11_11_00 = 0xFC
    asm.ld_a(0xFC);
    asm.out_n_a(0xA8);
    // Switch Hangul ROM bank 0 at $4000..=$7FFF to bank 5 via $6000, read $4000 -> store in $C101 (expect 0xA5)
    asm.ld_a(5);
    asm.ld_mem_a(0x6000);
    asm.ld_a_mem(0x4000);
    asm.ld_mem_a(0xC101);
    // Read JIS Kanji Level 1 glyph (low=2, high=1 -> offset 0x0840) via $D8/$D9 -> store in $C102 (expect 0x5B)
    asm.ld_a(2);
    asm.out_n_a(0xD8);
    asm.ld_a(1);
    asm.out_n_a(0xD9);
    asm.in_a_n(0xD9);
    asm.ld_mem_a(0xC102);
    // Test Memory Mapper: map segment 10 into Page 2 ($FE), write 0x7E at $8000, switch to segment 11, write 0x8F, switch back to 10 & verify!
    asm.ld_a(10);
    asm.out_n_a(0xFE);
    asm.ld_a(0x7E);
    asm.ld_mem_a(0x8000);
    asm.ld_a(11);
    asm.out_n_a(0xFE);
    asm.ld_a(0x8F);
    asm.ld_mem_a(0x8000);
    asm.ld_a(10);
    asm.out_n_a(0xFE);
    asm.ld_a_mem(0x8000);
    asm.ld_mem_a(0xC103);
    // Read RTC seconds (Block 0 reg 0 via $B4/$B5) continuously into $C104
    let rtc_loop = asm.pos();
    asm.ld_a(0x00);
    asm.out_n_a(0xB4);
    asm.in_a_n(0xB5);
    asm.ld_mem_a(0xC104);
    asm.jp(rtc_loop);

    let mut m = MsxMachine::with_config(MsxConfig::for_profile(MsxProfile::KoreanMsx2Plus));
    m.mount_firmware(firmware_ids::MAIN, asm.into_bios_32k())
        .unwrap();
    m.mount_firmware(firmware_ids::SUB, vec![0xEE; 16384])
        .unwrap();
    m.mount_firmware(firmware_ids::CBIOS_LOGO, vec![0x42; 16384])
        .unwrap();
    m.mount_firmware(firmware_ids::FMPAC, vec![0x33; 16384])
        .unwrap();
    m.mount_firmware(firmware_ids::DISK, vec![0x55; 16384])
        .unwrap();
    let mut hangul = vec![0u8; 128 * 1024];
    for b in 0..8usize {
        hangul[b * 16384] = 0xA0 + b as u8;
    }
    m.mount_firmware(firmware_ids::HANGUL, hangul).unwrap();
    let mut kanji = vec![0u8; 256 * 1024];
    kanji[0x0840] = 0x5B;
    m.mount_firmware(firmware_ids::KANJI, kanji).unwrap();
    m.reset(ResetKind::Hard);

    let mut fb = OwnedFramebuffer::new_single(512, 424);
    let mut audio = VecAudioSink::with_capacity_frames(2048);
    let inp = InputFrame::neutral();
    run_frames(&mut m, 1, &inp, &mut fb, &mut audio);

    // Verify all hardware results captured by the Z80 into Page 3 RAM (segment 0 at $C000..=$FFFF)
    let mut probe = [0u8; 5];
    m.read_memory(1, 0xC100, &mut probe);
    assert_eq!(probe[0], !0x0Du8, "$FFFF complement read");
    assert_eq!(probe[1], 0xA5, "Korean Hangul ROM bank 5 read");
    assert_eq!(probe[2], 0x5B, "JIS Kanji ROM $D8/$D9 read");
    assert_eq!(probe[3], 0x7E, "Memory Mapper segment 10 preserved");
    assert_eq!(probe[4], 0, "RTC second starts at 0");

    // Advance 60 NTSC frames (1 exact second) -> Z80 reads RTC second == 1!
    audio.clear();
    run_frames(&mut m, 60, &inp, &mut fb, &mut audio);
    let mut sec = [0u8; 1];
    m.read_memory(1, 0xC104, &mut sec);
    assert_eq!(
        sec[0], 1,
        "RP5C01 RTC ticked +1 second after 60 NTSC frames"
    );
}

// =================================================================================================
// 2. VDP Screens 0, 1, 2, 5, 7, 8, 10/11 (YAE), 12 (YJK) + H-Scroll + VDP Commands + Line IRQ
// =================================================================================================

#[test]
fn z80_vdp_screens_commands_hscroll_and_line_irq() {
    let mut fb = OwnedFramebuffer::new_single(512, 424);
    let mut audio = VecAudioSink::with_capacity_frames(2048);
    let inp = InputFrame::neutral();

    // --- Part A: MSX1 Screen 0 (40-col), Screen 1, Screen 2 driven by Z80 I/O ---
    {
        let mut asm = Z80Asm::new();
        asm.di();
        // Screen 0 (40-col Text 1): R#0=0, R#1=0x50 (BL=1,M1=1), R#2=0 (PNT=$0000), R#4=1 (PGT=$0800), R#7=0xF4
        asm.vdp_reg(0, 0x00);
        asm.vdp_reg(1, 0x50);
        asm.vdp_reg(2, 0x00);
        asm.vdp_reg(4, 0x01);
        asm.vdp_reg(7, 0xF4);
        asm.vdp_set_write_addr(0x0000, false);
        asm.vdp_write_data(65); // 'A'
        asm.vdp_set_write_addr(0x0800 + 65 * 8, false);
        asm.vdp_write_data(0xFC); // top row foreground
        asm.halt();

        let mut m = MsxMachine::with_config(MsxConfig::for_profile(MsxProfile::Msx1));
        m.mount_firmware(firmware_ids::MAIN, asm.into_bios_32k())
            .unwrap();
        m.reset(ResetKind::Hard);
        // Frame 1 executes Z80 VDP setup (past scanline 0); Frame 2 renders the complete frame.
        run_frames(&mut m, 2, &inp, &mut fb, &mut audio);
        assert_eq!(m.bus().vdp.screen_mode(), ScreenMode::Text1);
        assert_eq!(read_fb_pixel(&fb, 0, 0), TMS9918A_PALETTE[4]);
        assert_eq!(read_fb_pixel(&fb, 8, 0), TMS9918A_PALETTE[15]);

        // Screen 1 & Screen 2 via Z80
        let mut asm2 = Z80Asm::new();
        asm2.di();
        asm2.vdp_reg(0, 0x02); // M3=1 -> Screen 2 (Graphics 2)
        asm2.vdp_reg(1, 0x40); // BL=1
        asm2.vdp_reg(2, 0x06); // PNT=$1800
        asm2.vdp_reg(3, 0xFF); // CT=$2000 (3 banks)
        asm2.vdp_reg(4, 0x03); // PGT=$0000 (3 banks)
        asm2.vdp_set_write_addr(0x1800, false);
        asm2.vdp_write_data(1);
        asm2.vdp_set_write_addr(0x0008, false);
        asm2.vdp_write_data(0xFF);
        asm2.vdp_set_write_addr(0x2008, false);
        asm2.vdp_write_data(0x71); // Cyan on Black
        asm2.halt();

        m.mount_firmware(firmware_ids::MAIN, asm2.into_bios_32k())
            .unwrap();
        m.reset(ResetKind::Hard);
        run_frames(&mut m, 2, &inp, &mut fb, &mut audio);
        assert_eq!(m.bus().vdp.screen_mode(), ScreenMode::Graphics2);
        assert_eq!(read_fb_pixel(&fb, 0, 0), TMS9918A_PALETTE[7]);
    }

    // --- Part B: MSX2+ Screen 5 + Custom Palette ($9A) + HMMV/HMMM/LINE + Line IRQ ($0038) ---
    {
        let mut asm = Z80Asm::new();
        asm.di();
        asm.jp(0x0100);
        asm.pad_to(0x0038, 0x00);

        // IM 1 IRQ handler at $0038: read S#1 (line IRQ) and S#0 (VBlank); increment $C000 on FH=1!
        asm.push_af();
        asm.vdp_reg(15, 1);
        asm.in_a_n(0x99);
        asm.bit_a(0); // FH line IRQ bit
        let skip_inc = 7i8; // LD A,($C000) [3] + INC A [1] + LD ($C000),A [3] = 7 bytes
        asm.emit(&[0x28, skip_inc as u8]); // JR Z, +7
        asm.ld_a_mem(0xC000);
        asm.inc_a();
        asm.ld_mem_a(0xC000);
        // Also acknowledge S#0 just in case
        asm.vdp_reg(15, 0);
        asm.in_a_n(0x99);
        asm.pop_af();
        asm.ei();
        asm.reti();

        asm.pad_to(0x0100, 0x00);
        asm.ld_sp(0xE000);
        asm.ld_a(0xC0); // Page 3 = RAM
        asm.out_n_a(0xA8);
        asm.ld_a(0);
        asm.ld_mem_a(0xC000);

        // Set palette entry 5 via port $9A to bright green (R=0, G=7, B=0)
        asm.vdp_reg(16, 5);
        asm.ld_a(0x00);
        asm.out_n_a(0x9A);
        asm.ld_a(0x07);
        asm.out_n_a(0x9A);

        // Screen 5 (G4: M4=1, M3=1) + Line IRQ enabled (IE1=1 -> R#0 = 0x16), R#1=0x40, R#9=0x80 (212 lines), R#19=50
        asm.vdp_reg(0, 0x16);
        asm.vdp_reg(1, 0x40);
        asm.vdp_reg(2, 0x1F); // Page 0
        asm.vdp_reg(9, 0x80);
        asm.vdp_reg(19, 50);

        // VDP Command 1: HMMV fill 8x4 at (0,0) with color 0x55 (4bpp pair of palette 5)
        asm.vdp_reg(36, 0);
        asm.vdp_reg(37, 0);
        asm.vdp_reg(38, 0);
        asm.vdp_reg(39, 0);
        asm.vdp_reg(40, 8);
        asm.vdp_reg(41, 0);
        asm.vdp_reg(42, 4);
        asm.vdp_reg(43, 0);
        asm.vdp_reg(44, 0x55);
        asm.vdp_reg(45, 0x00);
        asm.vdp_reg(46, 0xC0); // HMMV
                               // Poll CE (S#2 bit 0) until command finishes
        asm.vdp_reg(15, 2);
        let wait1 = asm.pos();
        asm.in_a_n(0x99);
        asm.and_n(0x01);
        asm.jr_nz((wait1 as i32 - (asm.pos() as i32 + 2)) as i8);

        // VDP Command 2: HMMM copy 8x4 from (0,0) to (32,0)
        asm.vdp_reg(32, 0);
        asm.vdp_reg(33, 0);
        asm.vdp_reg(34, 0);
        asm.vdp_reg(35, 0);
        asm.vdp_reg(36, 32);
        asm.vdp_reg(37, 0);
        asm.vdp_reg(38, 0);
        asm.vdp_reg(39, 0);
        asm.vdp_reg(40, 8);
        asm.vdp_reg(41, 0);
        asm.vdp_reg(42, 4);
        asm.vdp_reg(43, 0);
        asm.vdp_reg(46, 0xD0); // HMMM
        let wait2 = asm.pos();
        asm.in_a_n(0x99);
        asm.and_n(0x01);
        asm.jr_nz((wait2 as i32 - (asm.pos() as i32 + 2)) as i8);

        // VDP Command 3: LINE from (0,20) len (8,8) color 5
        asm.vdp_reg(36, 0);
        asm.vdp_reg(37, 0);
        asm.vdp_reg(38, 20);
        asm.vdp_reg(39, 0);
        asm.vdp_reg(40, 8);
        asm.vdp_reg(41, 0);
        asm.vdp_reg(42, 8);
        asm.vdp_reg(43, 0);
        asm.vdp_reg(44, 0x05);
        asm.vdp_reg(45, 0x00);
        asm.vdp_reg(46, 0x70); // LINE IMP
        let wait3 = asm.pos();
        asm.in_a_n(0x99);
        asm.and_n(0x01);
        asm.jr_nz((wait3 as i32 - (asm.pos() as i32 + 2)) as i8);

        // Enable IM 1 interrupts and spin so Line IRQ fires once per frame!
        asm.im1();
        asm.ei();
        let spin = asm.pos();
        asm.halt();
        asm.jp(spin);

        let mut m = MsxMachine::with_config(MsxConfig::for_profile(MsxProfile::Msx2Plus));
        m.mount_firmware(firmware_ids::MAIN, asm.into_bios_32k())
            .unwrap();
        m.reset(ResetKind::Hard);
        run_frames(&mut m, 3, &inp, &mut fb, &mut audio);

        assert_eq!(m.bus().vdp.screen_mode(), ScreenMode::Graphics4);
        let green = m.bus().vdp.palette_rgba()[5];
        assert_eq!(green, [0, 255, 0, 255]);
        assert_eq!(read_fb_pixel(&fb, 2, 1), green, "HMMV destination pixel");
        assert_eq!(read_fb_pixel(&fb, 34, 1), green, "HMMM copied pixel");
        assert_eq!(read_fb_pixel(&fb, 8, 28), green, "LINE diagonal end pixel");

        let mut irq_count = [0u8; 1];
        m.read_memory(1, 0xC000, &mut irq_count);
        assert!(
            irq_count[0] >= 2,
            "expected Line IRQ handler to execute across frames, got {}",
            irq_count[0]
        );
    }

    // --- Part C: Screen 7 (512x212), Screen 8 + H-Scroll, Screen 10/11 (YAE), Screen 12 (YJK) ---
    {
        // Screen 7 (512x212 4bpp)
        let mut asm7 = Z80Asm::new();
        asm7.di();
        asm7.vdp_reg(0, 0x0A); // M5=1, M3=1 -> Graphics 6 (Screen 7)
        asm7.vdp_reg(1, 0x40);
        asm7.vdp_reg(9, 0x80);
        asm7.vdp_set_write_addr(0, true);
        asm7.vdp_write_data(0x5A); // px0=5, px1=10
        asm7.halt();

        let mut m = MsxMachine::with_config(MsxConfig::for_profile(MsxProfile::Msx2Plus));
        m.mount_firmware(firmware_ids::MAIN, asm7.into_bios_32k())
            .unwrap();
        m.reset(ResetKind::Hard);
        run_frames(&mut m, 2, &inp, &mut fb, &mut audio);
        assert_eq!(m.bus().vdp.screen_mode(), ScreenMode::Graphics6);
        assert_eq!(fb.meta(0).unwrap().width, 512);
        assert_eq!(read_fb_pixel(&fb, 0, 0), m.bus().vdp.palette_rgba()[5]);
        assert_eq!(read_fb_pixel(&fb, 1, 0), m.bus().vdp.palette_rgba()[10]);

        // Screen 8 (256x212 GRB332) + V9958 2-page H-scroll (R#25 SP2=1, MSK=1, R#26=32 -> Page 1)
        let mut asm8 = Z80Asm::new();
        asm8.di();
        asm8.vdp_reg(0, 0x0E);
        asm8.vdp_reg(1, 0x40);
        asm8.vdp_reg(7, 0x1C); // backdrop pure red
        asm8.vdp_reg(9, 0x80);
        asm8.vdp_reg(25, 0x03); // SP2=1, MSK=1
        asm8.vdp_reg(26, 32); // +256px -> Page 1
        asm8.vdp_reg(27, 0);
        asm8.vdp_set_write_addr(0x10000 + 12, true);
        asm8.vdp_write_data(0xE0); // pure green in Page 1
        asm8.halt();

        m.mount_firmware(firmware_ids::MAIN, asm8.into_bios_32k())
            .unwrap();
        m.reset(ResetKind::Hard);
        run_frames(&mut m, 2, &inp, &mut fb, &mut audio);
        assert_eq!(read_fb_pixel(&fb, 0, 0), GRB332_LUT[0x1C]);
        assert_eq!(read_fb_pixel(&fb, 12, 0), GRB332_LUT[0xE0]);

        // Screen 12 (V9958 YJK) and Screen 10/11 (V9958 YAE)
        let grp = [0xF8u8, 0x80, 0x40, 0x00];
        let mut asm12 = Z80Asm::new();
        asm12.di();
        asm12.vdp_reg(0, 0x0E);
        asm12.vdp_reg(1, 0x40);
        asm12.vdp_reg(9, 0x80);
        asm12.vdp_reg(25, 0x08); // YJK=1, YAE=0 -> Screen 12
        asm12.vdp_set_write_addr(0, true);
        for &b in &grp {
            asm12.vdp_write_data(b);
        }
        asm12.halt();

        m.mount_firmware(firmware_ids::MAIN, asm12.into_bios_32k())
            .unwrap();
        m.reset(ResetKind::Hard);
        run_frames(&mut m, 2, &inp, &mut fb, &mut audio);
        assert_eq!(m.bus().vdp.screen_mode(), ScreenMode::Yjk);
        let expected = decode_yjk_4px_scalar(grp);
        for (x, &rgba) in expected.iter().enumerate() {
            assert_eq!(read_fb_pixel(&fb, x as u16, 0), rgba);
        }

        // Switch to YAE (Screen 10/11) via R#25 = 0x18 -> byte 0 bit 3 = 1 selects palette[15]
        let mut asm11 = Z80Asm::new();
        asm11.di();
        asm11.vdp_reg(0, 0x0E);
        asm11.vdp_reg(1, 0x40);
        asm11.vdp_reg(9, 0x80);
        asm11.vdp_reg(25, 0x18); // YAE=1, YJK=1
        asm11.vdp_set_write_addr(0, true);
        for &b in &grp {
            asm11.vdp_write_data(b);
        }
        asm11.halt();

        m.mount_firmware(firmware_ids::MAIN, asm11.into_bios_32k())
            .unwrap();
        m.reset(ResetKind::Hard);
        run_frames(&mut m, 2, &inp, &mut fb, &mut audio);
        assert_eq!(m.bus().vdp.screen_mode(), ScreenMode::Yae);
        assert_eq!(read_fb_pixel(&fb, 0, 0), m.bus().vdp.palette_rgba()[15]);
        assert_eq!(read_fb_pixel(&fb, 1, 0), expected[1]);
    }
}

// =================================================================================================
// 3. Audio Mixing: PSG, SCC/SCC+, OPLL, Y8950 (FM + ADPCM + Timer IRQ), OPL4 (FM + Wavebank/Graceful)
// =================================================================================================

fn peak_amplitude(samples: &[f32]) -> f32 {
    samples.iter().fold(0.0f32, |acc, &s| acc.max(s.abs()))
}

#[test]
fn z80_audio_psg_scc_opll_y8950_opl4_and_graceful_no_wavebank() {
    let mut fb = OwnedFramebuffer::new_single(512, 424);
    let inp = InputFrame::neutral();

    // 1. PSG via Z80 ($A0/$A1)
    {
        let mut asm = Z80Asm::new();
        asm.di();
        asm.psg_reg(0, 0xFE);
        asm.psg_reg(1, 0x00);
        asm.psg_reg(7, 0x3E); // Ch A tone ON
        asm.psg_reg(8, 0x0F); // max vol
        asm.halt();

        let mut m = MsxMachine::with_config(MsxConfig::for_profile(MsxProfile::Msx1));
        m.mount_firmware(firmware_ids::MAIN, asm.into_bios_32k())
            .unwrap();
        m.reset(ResetKind::Hard);
        let mut audio = VecAudioSink::with_capacity_frames(4096);
        run_frames(&mut m, 2, &inp, &mut fb, &mut audio);
        assert!(
            peak_amplitude(audio.samples()) > 0.05,
            "PSG must emit audible signal"
        );
    }

    // 2. Konami SCC+ via Z80 ($BFFE mode + $B800..=$B8AF)
    {
        let mut asm = Z80Asm::new();
        asm.di();
        // Map Cart A (Slot 1) into Page 2 ($8000..=$BFFF): $A8 = 0b00_01_00_00 = 0x10
        asm.ld_a(0x10);
        asm.out_n_a(0xA8);
        // Enable SCC+ mode via $BFFE = 0x20, bank 3 = 0x80 via $B000 -> exposes $B800..=$B8FF
        asm.ld_a(0x20);
        asm.ld_mem_a(0xBFFE);
        asm.ld_a(0x80);
        asm.ld_mem_a(0xB000);
        // Write square wave (+96 / -96) into SCC+ channel 4 wave ($B880..=$B89F)
        asm.ld_hl(0xB880);
        asm.ld_b(16);
        let lp1 = asm.pos();
        asm.ld_a(96);
        asm.ld_hl_ind_a();
        asm.inc_hl();
        asm.djnz((lp1 as i32 - (asm.pos() as i32 + 2)) as i8);
        asm.ld_b(16);
        let lp2 = asm.pos();
        asm.ld_a((-96i8) as u8);
        asm.ld_hl_ind_a();
        asm.inc_hl();
        asm.djnz((lp2 as i32 - (asm.pos() as i32 + 2)) as i8);
        // Ch 4 freq = 200 ($B8A8/$B8A9), vol = 15 ($B8AE), enable ch 4 ($B8AF = 0x10)
        asm.ld_a(200);
        asm.ld_mem_a(0xB8A8);
        asm.ld_a(0);
        asm.ld_mem_a(0xB8A9);
        asm.ld_a(15);
        asm.ld_mem_a(0xB8AE);
        asm.ld_a(0x10);
        asm.ld_mem_a(0xB8AF);
        asm.halt();

        let mut m = MsxMachine::with_config(MsxConfig::for_profile(MsxProfile::Msx2Plus));
        m.mount_firmware(firmware_ids::MAIN, asm.into_bios_32k())
            .unwrap();
        m.load_rom_bytes(
            media_slots::CART_A,
            vec![0u8; 128 * 1024],
            Some(MapperKind::KonamiSccPlus),
        )
        .unwrap();
        let mut audio = VecAudioSink::with_capacity_frames(4096);
        run_frames(&mut m, 2, &inp, &mut fb, &mut audio);
        assert!(
            peak_amplitude(audio.samples()) > 0.05,
            "SCC+ must emit audible signal"
        );
    }

    // 3. OPLL (YM2413 MSX-MUSIC) via Z80 ($7C/$7D)
    {
        let mut asm = Z80Asm::new();
        asm.di();
        asm.opll_reg(0x30, 0x30); // Piano patch (3), max vol (0)
        asm.opll_reg(0x10, 0xAC); // F-num low
        asm.opll_reg(0x20, 0x19); // Key-on + Block 4
        asm.halt();

        let mut m = MsxMachine::with_config(MsxConfig::for_profile(MsxProfile::Msx2Plus));
        m.mount_firmware(firmware_ids::MAIN, asm.into_bios_32k())
            .unwrap();
        m.reset(ResetKind::Hard);
        let mut audio = VecAudioSink::with_capacity_frames(4096);
        run_frames(&mut m, 2, &inp, &mut fb, &mut audio);
        assert!(
            peak_amplitude(audio.samples()) > 0.02,
            "OPLL must emit audible FM signal"
        );
    }

    // 4. Y8950 (MSX-AUDIO): FM + 4-bit Delta-T ADPCM + Timer 1 IRQ asserting Z80 /INT!
    {
        let mut asm = Z80Asm::new();
        asm.di();
        asm.jp(0x0100);
        asm.pad_to(0x0038, 0x00);
        // IM 1 handler: check Y8950 status ($C0), clear IRQ via reg $04 = 0x80, increment $C000
        asm.push_af();
        asm.in_a_n(0xC0);
        asm.bit_a(6); // Timer 1 overflow flag
        asm.emit(&[0x28, 7]); // JR Z, +7
        asm.ld_a_mem(0xC000);
        asm.inc_a();
        asm.ld_mem_a(0xC000);
        asm.y8950_reg(0x04, 0x80); // IRQ_RST
        asm.pop_af();
        asm.ei();
        asm.reti();

        asm.pad_to(0x0100, 0x00);
        asm.ld_sp(0xE000);
        asm.ld_a(0xC0);
        asm.out_n_a(0xA8);
        asm.ld_a(0);
        asm.ld_mem_a(0xC000);

        // Program Y8950 FM Channel 0 (EGT=1 sustained, fast attack, full carrier output)
        asm.y8950_reg(0x20, 0x21);
        asm.y8950_reg(0x40, 0x10);
        asm.y8950_reg(0x60, 0xF0);
        asm.y8950_reg(0x80, 0x05);
        asm.y8950_reg(0x23, 0x21);
        asm.y8950_reg(0x43, 0x00);
        asm.y8950_reg(0x63, 0xF0);
        asm.y8950_reg(0x83, 0x05);
        asm.y8950_reg(0xA0, 0x98);
        asm.y8950_reg(0xB0, 0x31); // Key-on

        // Program Y8950 ADPCM playback from preloaded RAM (start=0, stop=0x10, deltaN=0x4000, level=0xFF)
        asm.y8950_reg(0x07, 0x01); // Reset
        asm.y8950_reg(0x08, 0x00); // RAM mode
        asm.y8950_reg(0x09, 0x00);
        asm.y8950_reg(0x0A, 0x00);
        asm.y8950_reg(0x0B, 0x10);
        asm.y8950_reg(0x0C, 0x00);
        asm.y8950_reg(0x10, 0x00);
        asm.y8950_reg(0x11, 0x40);
        asm.y8950_reg(0x12, 0xFF);
        asm.y8950_reg(0x07, 0xB0); // START | REPEAT | MEMDATA

        // Arm Y8950 Timer 1 (preset 0xF0 -> fires every ~16 * 80us ≈ 1.3 ms -> ~12 IRQs/frame!)
        asm.y8950_reg(0x02, 0xF0);
        asm.y8950_reg(0x04, 0x80); // clear flags
        asm.y8950_reg(0x04, 0x01); // ST1=1, T1 unmasked
        asm.im1();
        asm.ei();
        let spin = asm.pos();
        asm.halt();
        asm.jp(spin);

        let mut cfg = MsxConfig::for_profile(MsxProfile::Msx2Plus);
        cfg.enable_msx_audio = true;
        cfg.enable_fmpac = false;
        let mut m = MsxMachine::with_config(cfg);
        m.mount_firmware(firmware_ids::MAIN, asm.into_bios_32k())
            .unwrap();
        m.reset(ResetKind::Hard);
        // Preload synthetic alternating Delta-T ADPCM nibbles (+3 / -3) into Y8950 sample RAM
        for b in m.bus_mut().audio.y8950.adpcm_ram_mut()[..1024].iter_mut() {
            *b = 0x3B;
        }
        let mut audio = VecAudioSink::with_capacity_frames(4096);
        run_frames(&mut m, 2, &inp, &mut fb, &mut audio);
        assert!(
            peak_amplitude(audio.samples()) > 0.02,
            "Y8950 FM + ADPCM must emit audio"
        );
        let mut t1_irqs = [0u8; 1];
        m.read_memory(1, 0xC000, &mut t1_irqs);
        assert!(
            t1_irqs[0] >= 5,
            "expected Y8950 Timer 1 IRQs via Z80 /INT, got {}",
            t1_irqs[0]
        );
    }

    // 5. OPL4 (MoonSound): Graceful no-wavebank mode (FM works + PCM silence + notice) AND synthetic wavebank!
    {
        let mut asm = Z80Asm::new();
        asm.di();
        // Enable OPL3 + OPL4 Wave mode ($105 = 0x03)
        asm.opl4_fm2(0x05, 0x03);
        // Key on OPL3 FM channel 0 (EGT=1 sustained, stereo L+R via $C0 = 0x30)
        asm.opl4_fm1(0x20, 0x21);
        asm.opl4_fm1(0x40, 0x10);
        asm.opl4_fm1(0x60, 0xF0);
        asm.opl4_fm1(0x80, 0x05);
        asm.opl4_fm1(0x23, 0x21);
        asm.opl4_fm1(0x43, 0x00);
        asm.opl4_fm1(0x63, 0xF0);
        asm.opl4_fm1(0x83, 0x05);
        asm.opl4_fm1(0xC0, 0x30);
        asm.opl4_fm1(0xA0, 0x98);
        asm.opl4_fm1(0xB0, 0x31);
        // Key on Wave channel 0 -> Wave 0 (ROM wavebank), TL=0, pan=center, Key-On
        asm.opl4_wave(0x08, 0x00); // Wave num low = 0
        asm.opl4_wave(0x20, 0x00); // F-num low
        asm.opl4_wave(0x38, 0x00); // OCT=0, F-num high=0
        asm.opl4_wave(0x50, 0x00); // TL=0 (max vol)
        asm.opl4_wave(0x68, 0x80); // KEY_ON=1, pan=0 (center)
        asm.halt();

        let bios = asm.into_bios_32k();
        let mut cfg = MsxConfig::for_profile(MsxProfile::Msx2Plus);
        cfg.enable_fmpac = false;
        cfg.enable_moonsound = true;
        let mut m = MsxMachine::with_config(cfg);
        m.mount_firmware(firmware_ids::MAIN, bios.clone()).unwrap();
        m.reset(ResetKind::Hard);

        // Case A: No wavebank loaded -> FM still sounds, notice set, zero crash!
        assert!(!m.opl4_wavebank_loaded());
        let mut audio_no_wb = VecAudioSink::with_capacity_frames(4096);
        run_frames(&mut m, 2, &inp, &mut fb, &mut audio_no_wb);
        assert!(
            m.bus().audio.opl4_missing_wavebank_notice(),
            "missing wavebank notice should flag when guest triggers ROM PCM"
        );
        assert!(
            peak_amplitude(audio_no_wb.samples()) > 0.02,
            "OPL4 FM must keep playing normally without wavebank"
        );

        // Case B: Load synthetic clean-room wavebank -> PCM Wave channel 0 plays cleanly!
        let mut asm_pcm_only = Z80Asm::new();
        asm_pcm_only.di();
        asm_pcm_only.opl4_fm2(0x05, 0x03);
        asm_pcm_only.opl4_wave(0xF8, 0x00); // FM mix max
        asm_pcm_only.opl4_wave(0xF9, 0x00); // PCM mix max
        asm_pcm_only.opl4_wave(0x08, 0x00); // Wave 0
        asm_pcm_only.opl4_wave(0x20, 0x00);
        asm_pcm_only.opl4_wave(0x38, 0x00);
        asm_pcm_only.opl4_wave(0x50, 0x00); // TL = 0
        asm_pcm_only.opl4_wave(0x68, 0x80); // Key On
        asm_pcm_only.halt();

        m.mount_firmware(firmware_ids::MAIN, asm_pcm_only.into_bios_32k())
            .unwrap();
        m.mount_firmware(firmware_ids::OPL4_WAVEBANK, make_synthetic_opl4_wavebank())
            .unwrap();
        assert!(m.opl4_wavebank_loaded());
        m.reset(ResetKind::Hard);

        let mut audio_wb = VecAudioSink::with_capacity_frames(4096);
        run_frames(&mut m, 2, &inp, &mut fb, &mut audio_wb);
        assert!(
            peak_amplitude(audio_wb.samples()) > 0.02,
            "OPL4 PCM wavebank playback must emit audible audio"
        );
    }
}

// =================================================================================================
// 4. Writable `.dsk` Persistence (WD2793 & TC8566) + Game Master 2 Battery SRAM Persistence
// =================================================================================================

#[test]
fn z80_writable_dsk_wd2793_tc8566_and_gm2_sram_persistence() {
    let mut fb = OwnedFramebuffer::new_single(512, 424);
    let mut audio = VecAudioSink::with_capacity_frames(2048);
    let inp = InputFrame::neutral();

    // --- Part A: WD2793 ($7FF8..=$7FFF in Disk ROM Slot 3-2) read + write + flush ---
    {
        let mut asm = Z80Asm::new();
        asm.di();
        asm.ld_sp(0xE000);
        // Set Slot 3 subslots: Page 1 = sub 2 (Disk/FDC), Page 3 = sub 0 (RAM) => 0b00_00_10_00 = 0x08
        asm.ld_a(0xC0);
        asm.out_n_a(0xA8);
        asm.ld_a(0x08);
        asm.ld_mem_a(0xFFFF);
        // Map Page 1 = Slot 3 (Disk/FDC), Page 3 = Slot 3 (RAM): $A8 = 0b11_00_11_00 = 0xCC
        asm.ld_a(0xCC);
        asm.out_n_a(0xA8);

        // Select Drive A (0), Motor ON ($7FFD = 0x80), Side 0 ($7FFC = 0x00)
        asm.ld_a(0x80);
        asm.ld_mem_a(0x7FFD);
        asm.ld_a(0x00);
        asm.ld_mem_a(0x7FFC);

        // Read Sector 1, Track 0 -> copy 512 bytes into $C200..$C3FF using authentic fast MSX
        // polling (`LD A,(DE); ADD A,A; JP P,done; JR C,poll`) to stay well within 114 T/byte!
        asm.ld_a(0);
        asm.ld_mem_a(0x7FF9); // Track = 0
        asm.ld_a(1);
        asm.ld_mem_a(0x7FFA); // Sector = 1
        asm.ld_a(0x80); // Read Sector (single)
        asm.ld_mem_a(0x7FF8);

        asm.ld_de(0x7FFF);
        asm.ld_bc(0x7FFB);
        asm.ld_hl(0xC200);
        let rd_poll = asm.pos();
        asm.emit(&[0x1A]); // LD A, (DE)  (bit 7 = !DRQ, bit 6 = !INTRQ)
        asm.emit(&[0x87]); // ADD A, A    (Carry = !DRQ, Sign = !INTRQ -> P means INTRQ active!)
        let rd_done_patch = asm.pos();
        asm.emit(&[0xF2, 0x00, 0x00]); // JP P, rd_done
        asm.emit(&[0x38, (rd_poll as i32 - (asm.pos() as i32 + 2)) as u8]); // JR C, rd_poll
        asm.emit(&[0x0A]); // LD A, (BC)  (WD2793 Data)
        asm.ld_hl_ind_a();
        asm.inc_hl();
        asm.emit(&[0x18, (rd_poll as i32 - (asm.pos() as i32 + 2)) as u8]); // JR rd_poll

        let rd_done = asm.pos();
        asm.code[rd_done_patch as usize + 1] = rd_done as u8;
        asm.code[rd_done_patch as usize + 2] = (rd_done >> 8) as u8;
        // Acknowledge INTRQ via status read
        asm.ld_a_mem(0x7FF8);

        // Write Sector 2, Track 0 with pattern 0x5A across all 512 bytes (fast <77 T-state loop)!
        asm.ld_a(2);
        asm.ld_mem_a(0x7FFA); // Sector = 2
        asm.ld_a(0xA0); // Write Sector (single)
        asm.ld_mem_a(0x7FF8);

        asm.ld_de(0x7FFF);
        asm.ld_hl(0x7FFB);
        asm.ld_c(0x5A);
        let wr_poll = asm.pos();
        asm.emit(&[0x1A]); // LD A, (DE)
        asm.emit(&[0x87]); // ADD A, A
        let wr_done_patch = asm.pos();
        asm.emit(&[0xF2, 0x00, 0x00]); // JP P, wr_done
        asm.emit(&[0x38, (wr_poll as i32 - (asm.pos() as i32 + 2)) as u8]); // JR C, wr_poll
        asm.emit(&[0x71]); // LD (HL), C  (write 0x5A to $7FFB)
        asm.emit(&[0x18, (wr_poll as i32 - (asm.pos() as i32 + 2)) as u8]); // JR wr_poll

        let wr_done = asm.pos();
        asm.code[wr_done_patch as usize + 1] = wr_done as u8;
        asm.code[wr_done_patch as usize + 2] = (wr_done >> 8) as u8;
        asm.ld_a_mem(0x7FF8);
        asm.ld_a(0x99);
        asm.ld_mem_a(0xC000); // completion marker
        asm.halt();

        let cfg = MsxConfig::for_profile(MsxProfile::Msx2Plus).with_fdc_kind(MsxFdcKind::Wd2793);
        let mut m = MsxMachine::with_config(cfg);
        m.mount_firmware(firmware_ids::MAIN, asm.into_bios_32k())
            .unwrap();
        let (store, shared_buf, flushes) =
            SharedBlockStorage::new(make_720k_dsk(b"WD2793OK"), true);
        m.mount_media(media_slots::FLOPPY_A, Box::new(store))
            .unwrap();
        m.reset(ResetKind::Hard);

        let mut last_dirty = false;
        for _ in 0..10 {
            let mut ctx = FrameContext::new(&inp, &mut fb, &mut audio);
            let st = m.run_frame(&mut ctx).unwrap();
            last_dirty = st.persistent_dirty;
            let mut done = [0u8; 1];
            m.read_memory(1, 0xC000, &mut done);
            if done[0] == 0x99 {
                break;
            }
        }

        let mut done = [0u8; 1];
        m.read_memory(1, 0xC000, &mut done);
        assert_eq!(done[0], 0x99, "WD2793 read + write program must complete");
        let mut magic = [0u8; 8];
        m.read_memory(1, 0xC200 + 64, &mut magic);
        assert_eq!(&magic, b"WD2793OK", "WD2793 read sector 1 magic bytes");
        assert!(last_dirty, "written floppy must report persistent_dirty");

        m.flush_persistent_storage().unwrap();
        assert!(*flushes.lock().unwrap() >= 1);
        assert!(
            shared_buf.lock().unwrap()[512..1024]
                .iter()
                .all(|&b| b == 0x5A),
            "WD2793 sector 2 write must persist into backing BlockStorage"
        );
        let exported = m.export_media_bytes(media_slots::FLOPPY_A);
        assert_eq!(exported.len(), 720 * 1024);
        assert!(exported[512..1024].iter().all(|&b| b == 0x5A));
    }

    // --- Part B: TC8566AF ($7FF2..=$7FF5 in Disk ROM Slot 3-2) write + read + flush ---
    {
        let mut asm = Z80Asm::new();
        asm.di();
        asm.ld_sp(0xE000);
        // Map Slot 3 subslot 2 (Disk/FDC) to Page 1, Slot 3 subslot 0 (RAM) to Page 3
        asm.ld_a(0xC0);
        asm.out_n_a(0xA8);
        asm.ld_a(0x08);
        asm.ld_mem_a(0xFFFF);
        asm.ld_a(0xCC);
        asm.out_n_a(0xA8);

        // DOR ($7FF2) = NOT_RESET(0x04) | MOTOR_0(0x10) | drive 0 = 0x14
        asm.ld_a(0x14);
        asm.ld_mem_a(0x7FF2);

        // Helper macro: wait RQM=1 (MSR $7FF4 bit 7) then write Data ($7FF5)
        let emit_tc_cmd = |a: &mut Z80Asm, bytes: &[u8]| {
            for &b in bytes {
                let w = a.pos();
                a.ld_a_mem(0x7FF4);
                a.bit_a(7);
                a.emit(&[0x28, (w as i32 - (a.pos() as i32 + 2)) as u8]); // JR Z, w
                a.ld_a(b);
                a.ld_mem_a(0x7FF5);
            }
        };

        // Write Data (MFM: 0x45) to Drive 0, Track 0, Head 0, Sector 3, N=2 (512B), EOT=3, GPL=0x1B, DTL=0xFF
        emit_tc_cmd(
            &mut asm,
            &[0x45, 0x00, 0x00, 0x00, 0x03, 0x02, 0x03, 0x1B, 0xFF],
        );

        // Execution loop: write 512 bytes of 0xA7 whenever MSR has EXM(0x20) & RQM(0x80)
        asm.ld_bc(512);
        let tc_wr = asm.pos();
        asm.ld_a_mem(0x7FF4);
        asm.and_n(0xA0); // RQM | EXM
        asm.cp_n(0xA0);
        asm.jr_nz((tc_wr as i32 - (asm.pos() as i32 + 2)) as i8);
        asm.ld_a(0xA7);
        asm.ld_mem_a(0x7FF5);
        asm.emit(&[0x0B, 0x78, 0xB1]); // DEC BC; LD A,B; OR C
        asm.jr_nz((tc_wr as i32 - (asm.pos() as i32 + 2)) as i8);

        // Pulse software Terminal Count (CR1 $7FF3 bit 0)
        asm.ld_a(0x01);
        asm.ld_mem_a(0x7FF3);

        // Drain 7 result bytes (wait RQM=1 && DIO=1, then read $7FF5)
        asm.ld_b(7);
        let tc_res = asm.pos();
        let wait_r = asm.pos();
        asm.ld_a_mem(0x7FF4);
        asm.and_n(0xC0); // RQM | DIO
        asm.cp_n(0xC0);
        asm.jr_nz((wait_r as i32 - (asm.pos() as i32 + 2)) as i8);
        asm.ld_a_mem(0x7FF5);
        asm.djnz((tc_res as i32 - (asm.pos() as i32 + 2)) as i8);

        asm.ld_a(0x77);
        asm.ld_mem_a(0xC000);
        asm.halt();

        let cfg = MsxConfig::for_profile(MsxProfile::Msx2Plus).with_fdc_kind(MsxFdcKind::Tc8566);
        let mut m = MsxMachine::with_config(cfg);
        m.mount_firmware(firmware_ids::MAIN, asm.into_bios_32k())
            .unwrap();
        let (store, shared_buf, flushes) =
            SharedBlockStorage::new(make_720k_dsk(b"TC8566OK"), true);
        m.mount_media(media_slots::FLOPPY_A, Box::new(store))
            .unwrap();
        m.reset(ResetKind::Hard);

        for _ in 0..10 {
            let mut ctx = FrameContext::new(&inp, &mut fb, &mut audio);
            m.run_frame(&mut ctx).unwrap();
            let mut done = [0u8; 1];
            m.read_memory(1, 0xC000, &mut done);
            if done[0] == 0x77 {
                break;
            }
        }
        let mut done = [0u8; 1];
        m.read_memory(1, 0xC000, &mut done);
        assert_eq!(done[0], 0x77, "TC8566 write sector must complete");

        m.flush_persistent_storage().unwrap();
        assert!(*flushes.lock().unwrap() >= 1);
        // Sector 3 sits at byte offset 2 * 512 = 1024..1536
        assert!(
            shared_buf.lock().unwrap()[1024..1536]
                .iter()
                .all(|&b| b == 0xA7),
            "TC8566 sector 3 write must persist into backing BlockStorage"
        );
    }

    // --- Part C: Game Master 2 battery-backed 8 KiB SRAM flush persistence ---
    {
        let mut asm = Z80Asm::new();
        asm.di();
        // Map Cart A (Slot 1) to Page 2 ($8000..=$BFFF): $A8 = 0x10
        asm.ld_a(0x10);
        asm.out_n_a(0xA8);
        // Select GM2 SRAM half 0 in bank 3 via $A000 = 0x10, write 0xBE to $B010
        asm.ld_a(0x10);
        asm.ld_mem_a(0xA000);
        asm.ld_a(0xBE);
        asm.ld_mem_a(0xB010);
        asm.halt();

        let mut m = MsxMachine::with_config(MsxConfig::for_profile(MsxProfile::Msx2Plus));
        m.mount_firmware(firmware_ids::MAIN, asm.into_bios_32k())
            .unwrap();
        let (sram_store, sram_buf, sram_flushes) = SharedBlockStorage::new(vec![0u8; 8192], true);
        m.attach_cart_sram_storage(media_slots::CART_A, Box::new(sram_store))
            .unwrap();
        m.load_rom_bytes(
            media_slots::CART_A,
            vec![0u8; 128 * 1024],
            Some(MapperKind::GameMaster2),
        )
        .unwrap();

        let mut ctx = FrameContext::new(&inp, &mut fb, &mut audio);
        let stats = m.run_frame(&mut ctx).unwrap();
        assert!(
            stats.persistent_dirty,
            "GM2 SRAM write sets persistent_dirty"
        );
        m.flush_persistent_storage().unwrap();
        assert_eq!(*sram_flushes.lock().unwrap(), 1);
        assert_eq!(sram_buf.lock().unwrap()[0x0010], 0xBE);
    }
}

// =================================================================================================
// 5. `.cas` Cassette Fast-Load (`TAPION`/`TAPIN`/`TAPIOF`), Realtime FSK Motor, & Rewind/Seek
// =================================================================================================

#[test]
fn z80_cassette_cas_fastload_realtime_fsk_and_controls() {
    let mut cas = Vec::new();
    // Block 0: Binary header ("TEST1 ")
    cas.extend_from_slice(&CAS_HEADER);
    cas.extend_from_slice(&[0xD0; 10]);
    cas.extend_from_slice(b"TEST1 ");
    // Block 1: Payload bytes
    cas.extend_from_slice(&CAS_HEADER);
    cas.extend_from_slice(&[0xDE, 0xAD, 0xBE, 0xEF, 0x12, 0x34, 0x56, 0x78]);

    let mut asm = Z80Asm::new();
    asm.di();
    asm.jp(0x0100);
    // Clean-room BIOS jump stubs at $00E1 (TAPION), $00E4 (TAPIN), $00E7 (TAPIOF)
    asm.pad_to(0x00E1, 0x00);
    asm.ret(); // $00E1
    asm.pad_to(0x00E4, 0x00);
    asm.ret(); // $00E4
    asm.pad_to(0x00E7, 0x00);
    asm.ret(); // $00E7

    asm.pad_to(0x0100, 0x00);
    asm.ld_sp(0xE000);
    asm.ld_a(0xC0); // Page 3 = RAM
    asm.out_n_a(0xA8);
    // Call TAPION (Block 0 header) + skip 16 header bytes, then TAPION (Block 1) + read 8 payload bytes into $C300
    asm.call(0x00E1);
    asm.ld_b(16);
    let skip_lp = asm.pos();
    asm.call(0x00E4);
    asm.djnz((skip_lp as i32 - (asm.pos() as i32 + 2)) as i8);
    asm.call(0x00E1);
    asm.ld_hl(0xC300);
    let rd_lp = asm.pos();
    asm.call(0x00E4);
    let done_patch = asm.pos();
    asm.jp_c(0x0000);
    asm.ld_hl_ind_a();
    asm.inc_hl();
    asm.jp(rd_lp);
    let done_addr = asm.pos();
    asm.code[done_patch as usize + 1] = done_addr as u8;
    asm.code[done_patch as usize + 2] = (done_addr >> 8) as u8;
    asm.call(0x00E7); // TAPIOF
    asm.halt();

    let mut m = MsxMachine::with_config(MsxConfig::for_profile(MsxProfile::Msx2Plus));
    m.mount_firmware(firmware_ids::MAIN, asm.into_bios_32k())
        .unwrap();
    m.mount_media(
        media_slots::CASSETTE,
        Box::new(MemoryBlockStorage::new_read_only(cas)),
    )
    .unwrap();
    m.reset(ResetKind::Hard);

    // Check Web-compatible cassette_status_json() before playback
    let status = m.cassette_status_json();
    assert!(status.contains("\"loaded\":true"));
    assert!(status.contains("\"name\":\"TEST1\""));
    assert!(status.contains("\"blockCount\":2"));

    let mut fb = OwnedFramebuffer::new_single(512, 424);
    let mut audio = VecAudioSink::with_capacity_frames(2048);
    let inp = InputFrame::neutral();
    run_frames(&mut m, 1, &inp, &mut fb, &mut audio);

    let mut payload = [0u8; 8];
    m.read_memory(1, 0xC300, &mut payload);
    assert_eq!(payload, [0xDE, 0xAD, 0xBE, 0xEF, 0x12, 0x34, 0x56, 0x78]);
    assert!(!m.bus().cassette.motor_on(), "TAPIOF turns motor off");

    // Rewind / Fast-Forward / Seek controls
    m.cassette_rewind();
    assert_eq!(m.bus().cassette.current_block_index(), 0);
    m.cassette_fast_forward();
    assert_eq!(m.bus().cassette.current_block_index(), 1);
    assert!(m.cassette_seek(0));
    assert_eq!(m.bus().cassette.current_block_index(), 0);

    // Realtime PPI motor + FSK pulse streaming on PSG R14 bit 7 (CASIN)
    let mut asm_fsk = Z80Asm::new();
    asm_fsk.di();
    asm_fsk.ld_sp(0xE000);
    asm_fsk.ld_a(0xC0);
    asm_fsk.out_n_a(0xA8);
    // Turn cassette motor ON via PPI BSR bit 4 = 0 ($AB = 0x08)
    asm_fsk.ld_a(0x08);
    asm_fsk.out_n_a(0xAB);
    // Configure PSG R7 = 0xBF (Port A input), latch R14
    asm_fsk.psg_reg(7, 0xBF);
    asm_fsk.ld_a(14);
    asm_fsk.out_n_a(0xA0);
    // Count CASIN (bit 7) high/low transitions in $C000
    asm_fsk.ld_b(0); // prev
    asm_fsk.ld_c(0); // transitions
    let poll = asm_fsk.pos();
    asm_fsk.in_a_n(0xA2);
    asm_fsk.and_n(0x80);
    asm_fsk.emit(&[0xB8]); // CP B
    asm_fsk.emit(&[0x28, 5]); // JR Z, +5
    asm_fsk.emit(&[0x47]); // LD B, A
    asm_fsk.emit(&[0x0C]); // INC C
    asm_fsk.emit(&[0x79]); // LD A, C
    asm_fsk.ld_mem_a(0xC000); // 3 bytes (total 1+1+1+3=6 -> adjust JR Z offset!)
                              // Fix exact JR Z offset: 1 (LD B,A) + 1 (INC C) + 1 (LD A,C) + 3 (LD ($C000),A) = 6
    let patch_idx = asm_fsk.code.len() - 7;
    asm_fsk.code[patch_idx] = 6;
    asm_fsk.jp(poll);

    m.set_cassette_fast_load(false);
    m.mount_firmware(firmware_ids::MAIN, asm_fsk.into_bios_32k())
        .unwrap();
    m.reset(ResetKind::Hard);
    run_frames(&mut m, 2, &inp, &mut fb, &mut audio);
    let mut transitions = [0u8; 1];
    m.read_memory(1, 0xC000, &mut transitions);
    assert!(
        transitions[0] > 20,
        "realtime FSK motor streaming must toggle PSG R14 bit 7, got {} transitions",
        transitions[0]
    );
}

// =================================================================================================
// 6. Keyboard Matrix (Intl / JIS / Korean 2-Bulsik), 2P Gamepad, & MSX Mouse Protocol via Z80
// =================================================================================================

#[test]
fn z80_keyboard_matrix_layouts_gamepads_and_msx_mouse_protocol() {
    let mut asm = Z80Asm::new();
    asm.di();
    asm.ld_sp(0xE000);
    asm.ld_a(0xC0); // Page 3 = RAM
    asm.out_n_a(0xA8);
    // PSG R7 = 0xBF (Port A input, Port B output)
    asm.psg_reg(7, 0xBF);

    // Loop: scan keyboard rows 0..10 into $C400..$C40A, read Joystick Port B into $C410,
    // and strobe MSX Mouse on Port A storing raw (X, Y, buttons) into $C420..$C422!
    let main_loop = asm.pos();
    asm.ld_hl(0xC400);
    asm.ld_c(0);
    let kb_lp = asm.pos();
    asm.emit(&[0x79]); // LD A, C
    asm.or_n(0x50); // motor off, caps off, row = C
    asm.out_n_a(0xAA);
    asm.in_a_n(0xA9);
    asm.ld_hl_ind_a();
    asm.inc_hl();
    asm.emit(&[0x0C]); // INC C
    asm.emit(&[0x79]); // LD A, C
    asm.cp_n(11);
    asm.jr_nz((kb_lp as i32 - (asm.pos() as i32 + 2)) as i8);

    // Read Gamepad Port B (R15 bit 6 = 1 -> 0x40) into $C410
    asm.psg_reg(15, 0x40);
    asm.ld_a(14);
    asm.out_n_a(0xA0);
    asm.in_a_n(0xA2);
    asm.ld_mem_a(0xC410);

    // Strobe MSX Mouse on Port A (R15 bit 6 = 0, Pin 8 = bit 4) ONLY when $C430 != 0
    asm.ld_a_mem(0xC430);
    asm.cp_n(1);
    let skip_mouse = asm.pos();
    asm.emit(&[0xC2, 0x00, 0x00]); // JP NZ, main_loop
    asm.ld_a(0);
    asm.ld_mem_a(0xC430); // one-shot trigger

    // Nibble 0: Pin 8 = 1 (X high) + Buttons in bits 4..5
    asm.psg_reg(15, 0x10);
    asm.ld_a(14);
    asm.out_n_a(0xA0);
    asm.in_a_n(0xA2);
    asm.ld_mem_a(0xC422); // raw R14 (holds buttons in bits 4..5)
    asm.and_n(0x0F);
    asm.emit(&[0x07, 0x07, 0x07, 0x07]); // RLCA x4
    asm.emit(&[0x47]); // LD B, A
                       // Nibble 1: Pin 8 = 0 (X low)
    asm.psg_reg(15, 0x00);
    asm.ld_a(14);
    asm.out_n_a(0xA0);
    asm.in_a_n(0xA2);
    asm.and_n(0x0F);
    asm.emit(&[0xB0]); // OR B
    asm.ld_mem_a(0xC420); // raw X (-dx)
                          // Nibble 2: Pin 8 = 1 (Y high)
    asm.psg_reg(15, 0x10);
    asm.ld_a(14);
    asm.out_n_a(0xA0);
    asm.in_a_n(0xA2);
    asm.and_n(0x0F);
    asm.emit(&[0x07, 0x07, 0x07, 0x07]);
    asm.emit(&[0x47]);
    // Nibble 3: Pin 8 = 0 (Y low)
    asm.psg_reg(15, 0x00);
    asm.ld_a(14);
    asm.out_n_a(0xA0);
    asm.in_a_n(0xA2);
    asm.and_n(0x0F);
    asm.emit(&[0xB0]);
    asm.ld_mem_a(0xC421); // raw Y (-dy)

    let after_mouse = asm.pos();
    asm.code[skip_mouse as usize + 1] = after_mouse as u8;
    asm.code[skip_mouse as usize + 2] = (after_mouse >> 8) as u8;
    asm.jp(main_loop);

    let mut m = MsxMachine::with_config(MsxConfig::for_profile(MsxProfile::KoreanMsx2Plus));
    m.mount_firmware(firmware_ids::MAIN, asm.into_bios_32k())
        .unwrap();
    m.reset(ResetKind::Hard);

    let mut fb = OwnedFramebuffer::new_single(512, 424);
    let mut audio = VecAudioSink::with_capacity_frames(2048);

    // 1. Test Korean 2-bulsik keys (한/영 + 한자 + 'Q'/ㅂ) + Gamepad Port B (UP + Trigger A) + Mouse Port A!
    let mut inp = InputFrame::neutral();
    inp.keyboard_layout = KeyboardLayout::Korean2Bulsik as u8;
    let (kr_r, kr_c) = MsxKey::KoreanHangul.matrix_position(KeyboardLayout::Korean2Bulsik);
    let (hj_r, hj_c) = MsxKey::KoreanHanja.matrix_position(KeyboardLayout::Korean2Bulsik);
    let (q_r, q_c) = MsxKey::Q.matrix_position(KeyboardLayout::Korean2Bulsik);
    inp.set_matrix_key(kr_r, kr_c, true);
    inp.set_matrix_key(hj_r, hj_c, true);
    inp.set_matrix_key(q_r, q_c, true);
    inp.pad_buttons[1] = button_bits::UP | button_bits::A;
    inp.pointer_flags = pointer_flags::ACTIVE | pointer_flags::RELATIVE;
    inp.pointer_x = 18; // right +18 -> MSX mouse raw X = -18
    inp.pointer_y = -25; // up -25 -> MSX mouse raw Y = +25
    inp.pointer_buttons = 0x02; // Right button pressed

    // Arm one-shot mouse poll in Z80 Page 3 RAM (segment 0 offset 0x0430 == $C430 once mapped)
    m.write_memory(0, 0x0430, &[1]);
    run_frames(&mut m, 1, &inp, &mut fb, &mut audio);

    let mut kb_rows = [0u8; 11];
    m.read_memory(1, 0xC400, &mut kb_rows);
    assert_eq!(kb_rows[6], !((1u8 << 4) | (1u8 << 2)), "한/영 + 한자 row 6");
    assert_eq!(kb_rows[4], !(1u8 << 6), "Q (ㅂ) row 4");

    let mut pad_b = [0u8; 1];
    m.read_memory(1, 0xC410, &mut pad_b);
    assert_eq!(
        pad_b[0] & 0x3F,
        0x3F & !(1 << 0) & !(1 << 4),
        "Gamepad Port B UP + Trigger A active-low"
    );

    let mut mouse_out = [0u8; 3];
    m.read_memory(1, 0xC420, &mut mouse_out);
    assert_eq!(mouse_out[0] as i8, -18, "MSX Mouse raw X == -dx");
    assert_eq!(mouse_out[1] as i8, 25, "MSX Mouse raw Y == -dy");
    assert_eq!(mouse_out[2] & 0x10, 0x10, "Left button released");
    assert_eq!(mouse_out[2] & 0x20, 0x00, "Right button pressed");

    // 2. Test JIS & International layouts
    let mut inp_jis = InputFrame::neutral();
    inp_jis.keyboard_layout = KeyboardLayout::Jis as u8;
    let (kana_r, kana_c) = MsxKey::JisKana.matrix_position(KeyboardLayout::Jis);
    let (yen_r, yen_c) = MsxKey::YenOrWon.matrix_position(KeyboardLayout::Jis);
    inp_jis.set_matrix_key(kana_r, kana_c, true);
    inp_jis.set_matrix_key(yen_r, yen_c, true);
    run_frames(&mut m, 1, &inp_jis, &mut fb, &mut audio);
    m.read_memory(1, 0xC400, &mut kb_rows);
    assert_eq!(m.bus().ppi.layout(), KeyboardLayout::Jis);
    assert_eq!(kb_rows[6], !(1u8 << 4), "JIS Kana key");
    assert_eq!(kb_rows[1], !(1u8 << 4), "JIS Yen key");

    let mut inp_intl = InputFrame::neutral();
    inp_intl.keyboard_layout = KeyboardLayout::Intl as u8;
    let (sp_r, sp_c) = MsxKey::Space.matrix_position(KeyboardLayout::Intl);
    inp_intl.set_matrix_key(sp_r, sp_c, true);
    run_frames(&mut m, 1, &inp_intl, &mut fb, &mut audio);
    m.read_memory(1, 0xC400, &mut kb_rows);
    assert_eq!(m.bus().ppi.layout(), KeyboardLayout::Intl);
    assert_eq!(kb_rows[8], !(1u8 << 0), "Intl Space key");
}

// =================================================================================================
// 7. 15-Section SaveState (`WMLT`) Split-Run & Rewind Bit-Exact Determinism
// =================================================================================================

fn build_animated_workload_bios() -> Vec<u8> {
    let mut asm = Z80Asm::new();
    asm.di();
    asm.jp(0x0100);
    asm.pad_to(0x0038, 0x00);
    // VBlank IRQ: ack S#0, increment frame counter in $C000, scroll R#23, mutate PSG/OPLL/Y8950/OPL4!
    asm.push_af();
    asm.push_hl();
    asm.vdp_reg(15, 0);
    asm.in_a_n(0x99);
    asm.ld_a_mem(0xC000);
    asm.inc_a();
    asm.ld_mem_a(0xC000);
    // Update VDP VScroll R#23 = counter
    asm.out_n_a(0x99);
    asm.ld_a(0x80 | 23);
    asm.out_n_a(0x99);
    // Update PSG tone period low byte with counter
    asm.ld_a(0);
    asm.out_n_a(0xA0);
    asm.ld_a_mem(0xC000);
    asm.or_n(0x40);
    asm.out_n_a(0xA1);
    asm.pop_hl();
    asm.pop_af();
    asm.ei();
    asm.reti();

    asm.pad_to(0x0100, 0x00);
    asm.ld_sp(0xE000);
    asm.ld_a(0xC0); // Page 3 = RAM
    asm.out_n_a(0xA8);
    asm.ld_a(0);
    asm.ld_mem_a(0xC000);

    // Screen 5 (G4), IE0=1 (VBlank IRQ), 212 lines
    asm.vdp_reg(0, 0x06);
    asm.vdp_reg(1, 0x60);
    asm.vdp_reg(9, 0x80);
    // Fill some striped VRAM pixels via port $98
    asm.vdp_set_write_addr(0, true);
    asm.ld_b(0);
    let fill_lp = asm.pos();
    asm.emit(&[0x78]); // LD A, B
    asm.out_n_a(0x98);
    asm.djnz((fill_lp as i32 - (asm.pos() as i32 + 2)) as i8);

    // Start PSG + OPLL + Y8950 + OPL4 tones
    asm.psg_reg(0, 0x80);
    asm.psg_reg(1, 0x00);
    asm.psg_reg(7, 0x3E);
    asm.psg_reg(8, 0x0C);
    asm.opll_reg(0x30, 0x30);
    asm.opll_reg(0x10, 0xAC);
    asm.opll_reg(0x20, 0x19);
    asm.y8950_reg(0x23, 0x01);
    asm.y8950_reg(0x43, 0x00);
    asm.y8950_reg(0x63, 0xF0);
    asm.y8950_reg(0xA0, 0x98);
    asm.y8950_reg(0xB0, 0x31);
    asm.opl4_fm2(0x05, 0x03);
    asm.opl4_fm1(0x23, 0x01);
    asm.opl4_fm1(0x43, 0x00);
    asm.opl4_fm1(0x63, 0xF0);
    asm.opl4_fm1(0xC0, 0x30);
    asm.opl4_fm1(0xA0, 0x98);
    asm.opl4_fm1(0xB0, 0x31);

    asm.im1();
    asm.ei();
    let spin = asm.pos();
    asm.halt();
    asm.jp(spin);
    asm.into_bios_32k()
}

fn new_full_expansion_machine(bios: &[u8]) -> MsxMachine {
    let mut cfg = MsxConfig::for_profile(MsxProfile::Msx2Plus);
    cfg.enable_fmpac = true;
    cfg.enable_msx_audio = true;
    cfg.enable_moonsound = true;
    let mut m = MsxMachine::with_config(cfg);
    m.mount_firmware(firmware_ids::MAIN, bios.to_vec()).unwrap();
    m.mount_firmware(firmware_ids::OPL4_WAVEBANK, make_synthetic_opl4_wavebank())
        .unwrap();
    m.reset(ResetKind::Hard);
    m
}

fn hash_audio_f32(samples: &[f32]) -> [u8; 32] {
    let mut bytes = Vec::with_capacity(samples.len() * 4);
    for &s in samples {
        bytes.extend_from_slice(&s.to_bits().to_le_bytes());
    }
    sha256(&bytes)
}

#[test]
fn savestate_all_15_sections_split_run_and_rewind_bit_exact_determinism() {
    let bios = build_animated_workload_bios();
    let inputs: Vec<InputFrame> = (0..20)
        .map(|i| {
            let mut f = InputFrame::neutral();
            if i % 3 == 0 {
                f.pad_buttons[0] = button_bits::A;
            }
            f
        })
        .collect();

    // --- 1. Audit all 15 mandatory SaveState sections ---
    let mut m_full = new_full_expansion_machine(&bios);
    let mut writer = SaveStateWriter::new(SystemId::Msx, MSX_SCHEMA_VERSION);
    m_full.save_state(&mut writer).unwrap();
    let reader =
        SaveStateReader::from_payload(SystemId::Msx, MSX_SCHEMA_VERSION, writer.payload().to_vec())
            .unwrap();
    let names: Vec<String> = reader.sections().iter().map(|s| s.tag.clone()).collect();
    assert_eq!(
        names,
        vec![
            "CPU_Z80",
            "VDP",
            "VRAM",
            "SLOTS_MAPPER",
            "RAM",
            "PSG",
            "SCC",
            "OPLL",
            "Y8950",
            "OPL4",
            "PPI",
            "RTC",
            "FDC",
            "CASSETTE",
            "SCHEDULER",
        ]
    );
    assert!(reader.sections().iter().all(|s| s.version == 1));

    // --- 2. Split-run bit-exact determinism: run(20) == load(save(10)) + run(10) ---
    let mut fb_full = OwnedFramebuffer::new_single(512, 424);
    let mut aud_full = VecAudioSink::with_capacity_frames(2048);
    for (idx, inp) in inputs.iter().enumerate() {
        if idx == 10 {
            aud_full.clear();
        }
        let mut ctx = FrameContext::new(inp, &mut fb_full, &mut aud_full);
        m_full.run_frame(&mut ctx).unwrap();
    }
    let state_full = save_machine_state(&m_full, MSX_SCHEMA_VERSION, false).unwrap();
    let fb_full_hash = sha256(fb_full.buffer(0).unwrap());
    let aud_full_hash = hash_audio_f32(aud_full.samples());
    let state_full_hash = sha256(&state_full);

    // Split run: run 10 frames, save compressed WMLT, load into fresh machine, run next 10 frames
    let mut m_half = new_full_expansion_machine(&bios);
    let mut fb_split = OwnedFramebuffer::new_single(512, 424);
    let mut aud_split = VecAudioSink::with_capacity_frames(2048);
    for inp in &inputs[..10] {
        let mut ctx = FrameContext::new(inp, &mut fb_split, &mut aud_split);
        m_half.run_frame(&mut ctx).unwrap();
    }
    let mid_wmlt = save_machine_state(&m_half, MSX_SCHEMA_VERSION, true).unwrap();

    let mut m_restored = new_full_expansion_machine(&bios);
    load_machine_state(
        &mut m_restored,
        &mid_wmlt,
        MSX_SCHEMA_VERSION,
        SchemaPolicy::StrictExact,
        true,
    )
    .unwrap();
    assert!(
        m_restored.opl4_wavebank_loaded(),
        "OPL4 wavebank must remain mounted across load_state"
    );
    aud_split.clear();
    for inp in &inputs[10..] {
        let mut ctx = FrameContext::new(inp, &mut fb_split, &mut aud_split);
        m_restored.run_frame(&mut ctx).unwrap();
    }
    let state_split = save_machine_state(&m_restored, MSX_SCHEMA_VERSION, false).unwrap();

    assert_eq!(
        sha256(fb_split.buffer(0).unwrap()),
        fb_full_hash,
        "Split-run framebuffer must be bit-identical"
    );
    assert_eq!(
        hash_audio_f32(aud_split.samples()),
        aud_full_hash,
        "Split-run 48 kHz audio must be bit-identical"
    );
    assert_eq!(
        sha256(&state_split),
        state_full_hash,
        "Split-run SaveState must be bit-identical"
    );

    // --- 3. Rewind round-trip bit-exact determinism: run(16), rewind(8), replay(8) ---
    let mut m_rw = new_full_expansion_machine(&bios);
    let mut rewind = RewindBuffer::new(RewindConfig {
        enabled: true,
        stride: 1,
        max_bytes: 32 * 1024 * 1024,
        schema_version: MSX_SCHEMA_VERSION,
    });
    let mut fb_rw = OwnedFramebuffer::new_single(512, 424);
    let mut aud_rw = VecAudioSink::with_capacity_frames(2048);

    for (idx, inp) in inputs[..16].iter().enumerate() {
        if idx == 8 {
            aud_rw.clear();
        }
        let mut ctx = FrameContext::new(inp, &mut fb_rw, &mut aud_rw);
        let st = m_rw.run_frame(&mut ctx).unwrap();
        rewind
            .record_machine_frame(&mut m_rw, st.frame_number, *inp)
            .unwrap();
    }
    let ref16_fb = sha256(fb_rw.buffer(0).unwrap());
    let ref16_aud = hash_audio_f32(aud_rw.samples());
    let ref16_state = sha256(&save_machine_state(&m_rw, MSX_SCHEMA_VERSION, false).unwrap());

    let landed = rewind.rewind_frames(8, &mut m_rw, &mut fb_rw).unwrap();
    assert_eq!(landed, 8);
    aud_rw.clear();
    for inp in &inputs[8..16] {
        let mut ctx = FrameContext::new(inp, &mut fb_rw, &mut aud_rw);
        m_rw.run_frame(&mut ctx).unwrap();
    }
    assert_eq!(
        sha256(fb_rw.buffer(0).unwrap()),
        ref16_fb,
        "Rewind replay framebuffer must be bit-identical"
    );
    assert_eq!(
        hash_audio_f32(aud_rw.samples()),
        ref16_aud,
        "Rewind replay 48 kHz audio must be bit-identical"
    );
    assert_eq!(
        sha256(&save_machine_state(&m_rw, MSX_SCHEMA_VERSION, false).unwrap()),
        ref16_state,
        "Rewind replay SaveState must be bit-identical"
    );
}

// =================================================================================================
// 8. CheatEngine, DebugInspector, Breakpoints, CpuTraceRecord, & WasmulatorMsx Hybrid ABI
// =================================================================================================

struct CollectingProbe {
    traces: Vec<CpuTraceRecord>,
}

impl DebugProbe for CollectingProbe {
    fn on_cpu_trace(&mut self, record: &CpuTraceRecord) {
        self.traces.push(*record);
    }
}

#[test]
fn cheat_engine_debug_inspector_breakpoints_trace_and_wasm_export() {
    let mut asm = Z80Asm::new();
    asm.di();
    asm.ld_a(0xC0); // $0001..$0002: Page 3 = RAM (segment 0 at RAM offset $0000)
    asm.out_n_a(0xA8); // $0003..$0004
    let write_pc = asm.pos();
    asm.ld_a(0x42); // $0005..$0006
    asm.ld_mem_a(0xC010); // $0007..$0009 (writes RAM offset 0x0010)
    let read_pc = asm.pos();
    asm.ld_a_mem(0xC010); // $000A..$000C
    asm.ld_mem_a(0xC011); // $000D..$000F
    asm.jp(read_pc);

    let bios = asm.into_bios_32k();
    let mut m = MsxMachine::with_config(MsxConfig::for_profile(MsxProfile::Msx2Plus));
    m.mount_firmware(firmware_ids::MAIN, bios.clone()).unwrap();
    m.reset(ResetKind::Hard);

    // 1. DebugInspector: all Z80 registers, write_register, disassemble, memory regions, VideoDebugSnapshot
    assert_eq!(m.cpu_count(), 1);
    let regs = m.read_registers(0);
    let reg_names: Vec<&str> = regs.iter().map(|r| r.name.as_ref()).collect();
    for expected in [
        "AF", "BC", "DE", "HL", "IX", "IY", "SP", "PC", "AF'", "BC'", "DE'", "HL'", "I", "R", "IM",
        "IFF1", "IFF2", "WZ",
    ] {
        assert!(reg_names.contains(&expected), "missing register {expected}");
    }
    assert!(m.write_register(0, "IX", 0x1234));
    assert_eq!(m.cpu().ix, 0x1234);

    let disasm = m.disassemble(0, 0x0000, 4);
    assert_eq!(disasm.len(), 4);
    assert_eq!(disasm[0].text, "DI");
    assert!(disasm[1].text.contains("LD A, $C0"));

    let region_names: Vec<&str> = m.memory_regions().iter().map(|r| r.name).collect();
    assert_eq!(region_names, vec!["RAM", "SLOTS", "VRAM", "PALETTE", "IO"]);

    // Verify RAM, VRAM, PALETTE, IO read/write
    assert_eq!(m.write_memory(2, 0x0010, &[0xAB, 0xCD]), 2);
    let mut vbuf = [0u8; 2];
    assert_eq!(m.read_memory(2, 0x0010, &mut vbuf), 2);
    assert_eq!(vbuf, [0xAB, 0xCD]);
    assert_eq!(m.write_memory(3, 2, &[0x73, 0x05]), 2); // palette[1] = (R=7, G=5, B=3)
    assert_eq!(m.bus().vdp.palette_rgb333()[1], (7, 5, 3));
    let mut io_snap = [0u8; 256];
    assert_eq!(m.read_memory(4, 0, &mut io_snap), 256);

    let vsnap = m.inspect_video_state();
    assert_eq!(vsnap.palettes_rgba.len(), 16);
    assert_eq!(vsnap.oam_summary.len(), 32);
    assert_eq!(vsnap.layers.len(), 2);

    // 2. Breakpoints (Execute + Write) & step_instruction CpuTraceRecord
    let bp_exec = m.set_breakpoint(0, u32::from(write_pc), BreakpointKind::Execute);
    let bp_write = m.set_breakpoint(0, 0xC010, BreakpointKind::Write);
    assert_eq!(m.list_breakpoints().len(), 2);

    let mut fb = OwnedFramebuffer::new_single(512, 424);
    let mut null_audio = NullAudioSink::new();
    let inp = InputFrame::neutral();
    let mut probe = CollectingProbe { traces: Vec::new() };

    let mut hit_exec = false;
    for _ in 0..8 {
        let mut ctx = FrameContext::new(&inp, &mut fb, &mut null_audio);
        let st = m.step_instruction(&mut ctx, Some(&mut probe)).unwrap();
        if st.hit_breakpoint == Some(bp_exec) {
            hit_exec = true;
            break;
        }
    }
    assert!(hit_exec, "Execute breakpoint must trigger at write_pc");
    assert!(!probe.traces.is_empty());
    assert_eq!(probe.traces[0].pc, 0x0000);
    assert_eq!(probe.traces[0].opcode, 0xF3); // DI

    m.clear_breakpoint(bp_exec);
    let mut ctx = FrameContext::new(&inp, &mut fb, &mut null_audio);
    let st_wr = m.step_cycles(200, &mut ctx).unwrap();
    assert_eq!(
        st_wr.hit_breakpoint,
        Some(bp_write),
        "Write breakpoint at $C010 must trigger"
    );
    m.clear_breakpoint(bp_write);

    // 3. CheatEngine raw RAM freeze (region 0, addr 0x0010 = $C010 in segment 0 -> value 0x99)
    let mut cheats = CheatEngine::new();
    cheats
        .parse_and_add(SystemId::Msx, "InfiniteLives", "0010:8:99")
        .unwrap();
    m.sync_cheats(cheats.table());
    let mut aud = VecAudioSink::with_capacity_frames(2048);
    run_frames(&mut m, 1, &inp, &mut fb, &mut aud);
    let mut copied = [0u8; 1];
    m.read_memory(0, 0x0011, &mut copied);
    assert_eq!(
        copied[0], 0x99,
        "Z80 must observe CheatEngine RAM-patched value 0x99"
    );

    // 4. WasmulatorMsx Hybrid ABI end-to-end verification
    let mut wasm_msx = WasmulatorMsx::new();
    assert!(wasm_msx.descriptor_json().contains("\"MSX\""));
    assert_eq!(wasm_msx.input_buffer_len(), 128);
    assert_eq!(wasm_msx.video_buffer_len(0), 512 * 424 * 4);
    wasm_msx.mount_firmware(firmware_ids::MAIN, &bios).unwrap();
    wasm_msx.set_msx_profile("korean-msx2plus", "pal");
    assert_eq!(
        wasm_msx.bridge().machine().config().profile,
        MsxProfile::KoreanMsx2Plus
    );
    assert_eq!(wasm_msx.bridge().machine().config().region, MsxRegion::Pal);
    assert!(!wasm_msx.opl4_wavebank_loaded());
    wasm_msx
        .mount_firmware(firmware_ids::OPL4_WAVEBANK, &make_synthetic_opl4_wavebank())
        .unwrap();
    assert!(wasm_msx.opl4_wavebank_loaded());
    let audio_frames = wasm_msx.run_frame(0.5, true).unwrap();
    assert!(audio_frames > 900, "PAL frame audio frames");
    let snap = wasm_msx.save_state(true).unwrap();
    wasm_msx.load_state(&snap, true).unwrap();
    assert!(wasm_msx.cassette_status_json().contains("\"loaded\":false"));
}

// =================================================================================================
// 9. Native Throughput Benchmark Check (Target >= 15x realtime native, <= 4.0 ms Web)
// =================================================================================================

#[test]
fn throughput_screen12_yjk_and_expansion_audio_budget_check() {
    let mut asm = Z80Asm::new();
    asm.di();
    asm.vdp_reg(0, 0x0E);
    asm.vdp_reg(1, 0x40);
    asm.vdp_reg(9, 0x80);
    asm.vdp_reg(25, 0x08); // Screen 12 YJK (19,268 colors!)
    asm.psg_reg(0, 0xFE);
    asm.psg_reg(7, 0x3E);
    asm.psg_reg(8, 0x0C);
    asm.opll_reg(0x30, 0x30);
    asm.opll_reg(0x10, 0xAC);
    asm.opll_reg(0x20, 0x19);
    // Tight realistic Z80 loop executing ~4,000 instructions/frame
    let lp = asm.pos();
    asm.inc_a();
    asm.jp(lp);

    let mut cfg = MsxConfig::for_profile(MsxProfile::Msx2Plus);
    cfg.enable_fmpac = true;
    cfg.enable_msx_audio = false;
    cfg.enable_moonsound = false;
    let mut m = MsxMachine::with_config(cfg);
    m.mount_firmware(firmware_ids::MAIN, asm.into_bios_32k())
        .unwrap();
    m.reset(ResetKind::Hard);

    let mut fb = OwnedFramebuffer::new_single(512, 424);
    let mut audio = VecAudioSink::with_capacity_frames(2048);
    let inp = InputFrame::neutral();

    // Warmup
    run_frames(&mut m, 2, &inp, &mut fb, &mut audio);

    let frames = 60usize;
    let t0 = Instant::now();
    for _ in 0..frames {
        audio.clear();
        let mut ctx = FrameContext::new(&inp, &mut fb, &mut audio);
        m.run_frame(&mut ctx).unwrap();
    }
    let elapsed = t0.elapsed();
    let ms_per_frame = (elapsed.as_secs_f64() * 1000.0) / frames as f64;
    let realtime_x = (1000.0 / 60.0) / ms_per_frame;
    println!(
        "[MSX2+ Screen 12 YJK + PSG + OPLL] {ms_per_frame:.3} ms/frame ({realtime_x:.1}x realtime)"
    );

    // In release mode, enforce >= 15x realtime native target (<= 1.11 ms/frame).
    #[cfg(not(debug_assertions))]
    assert!(
        realtime_x >= 15.0,
        "expected >= 15x realtime native in release mode, got {realtime_x:.1}x ({ms_per_frame:.3} ms/frame)"
    );

    // Also measure worst-case full-expansion stress test (Screen 12 YJK + PSG + OPLL + Y8950 + OPL4 FM+PCM)
    let bios_full = build_animated_workload_bios();
    let mut m_all = new_full_expansion_machine(&bios_full);
    run_frames(&mut m_all, 2, &inp, &mut fb, &mut audio);
    let t1 = Instant::now();
    for _ in 0..frames {
        audio.clear();
        let mut ctx = FrameContext::new(&inp, &mut fb, &mut audio);
        m_all.run_frame(&mut ctx).unwrap();
    }
    let elapsed_all = t1.elapsed();
    let ms_all = (elapsed_all.as_secs_f64() * 1000.0) / frames as f64;
    let rx_all = (1000.0 / 60.0) / ms_all;
    println!(
        "[MSX2+ Full Expansion Stress: PSG+OPLL+Y8950+OPL4] {ms_all:.3} ms/frame ({rx_all:.1}x realtime)"
    );
    #[cfg(not(debug_assertions))]
    assert!(
        rx_all >= 15.0,
        "expected >= 15x realtime even with all expansion audio active, got {rx_all:.1}x ({ms_all:.3} ms/frame)"
    );
}

// =================================================================================================
// 10. Real C-BIOS v0.38 + MSX Diagnostics v2 Verification Across All 5 Profiles
// =================================================================================================

/// Locates `local/test-suites/msx` if fetched (supports main repo checkouts, git worktrees, and
/// `WASMULATOR_TEST_SUITES_DIR`).
fn find_msx_test_suites_dir() -> Option<PathBuf> {
    if let Some(dir) = std::env::var_os("WASMULATOR_TEST_SUITES_DIR") {
        let p = PathBuf::from(dir);
        if p.join("cbios").is_dir() {
            return Some(p);
        }
        if p.join("msx/cbios").is_dir() {
            return Some(p.join("msx"));
        }
    }

    let manifest_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
    let repo_root = manifest_dir.parent()?.parent()?.parent()?;
    let direct = repo_root.join("local/test-suites/msx");
    if direct.join("cbios").is_dir() {
        return Some(direct);
    }

    // In a git worktree, `<repo_root>/.git` is a file containing `gitdir: <main>/.git/worktrees/<id>`.
    let dot_git = repo_root.join(".git");
    if dot_git.is_file() {
        if let Ok(content) = std::fs::read_to_string(&dot_git) {
            if let Some(gitdir_str) = content.trim().strip_prefix("gitdir:") {
                let raw = PathBuf::from(gitdir_str.trim());
                let gitdir = if raw.is_absolute() {
                    raw
                } else {
                    repo_root.join(raw)
                };
                for ancestor in gitdir.ancestors() {
                    if ancestor.file_name().and_then(|n| n.to_str()) == Some(".git") {
                        if let Some(main_root) = ancestor.parent() {
                            let candidate = main_root.join("local/test-suites/msx");
                            if candidate.join("cbios").is_dir() {
                                return Some(candidate);
                            }
                        }
                    }
                }
            }
        }
    }
    None
}

fn analyze_framebuffer(fb: &OwnedFramebuffer) -> (u16, u16, usize, usize, u64) {
    let meta = fb.meta(0).expect("display 0 meta");
    let px = fb.presented_pixels(0).expect("display 0 pixels");
    let hash = xxhash64(px, 0);
    let mut colors = BTreeSet::new();
    let border = [px[0], px[1], px[2], px[3]];
    let mut non_border_pixels = 0usize;
    for chunk in px.chunks_exact(4) {
        let c = [chunk[0], chunk[1], chunk[2], chunk[3]];
        colors.insert(c);
        if c != border {
            non_border_pixels += 1;
        }
    }
    (
        meta.width,
        meta.height,
        colors.len(),
        non_border_pixels,
        hash,
    )
}

fn read_text1_screen_text(m: &MsxMachine) -> String {
    let v = &m.bus().vdp;
    let pnt = usize::from(v.register(2) & 0x7F) << 10;
    let mut out = String::new();
    for row in 0..24usize {
        let start = pnt + row * 40;
        if let Some(slice) = v.vram().get(start..start + 40) {
            for &b in slice {
                out.push(if (0x20..=0x7E).contains(&b) {
                    b as char
                } else {
                    ' '
                });
            }
            out.push('\n');
        }
    }
    out
}

#[test]
fn real_cbios_v038_msxdiag_and_logo_boot_all_5_profiles() {
    let Some(msx_dir) = find_msx_test_suites_dir() else {
        println!(
            "Skipping real_cbios_v038_msxdiag_and_logo_boot_all_5_profiles: local/test-suites/msx not fetched"
        );
        return;
    };

    let cbios_dir = msx_dir.join("cbios");
    let msxdiag =
        std::fs::read(msx_dir.join("msx-diagnostics-v2/msxdiag.rom")).expect("read msxdiag.rom");
    let cbios_music = std::fs::read(cbios_dir.join("cbios_music.rom")).expect("read cbios_music");
    let cbios_disk = std::fs::read(cbios_dir.join("cbios_disk.rom")).expect("read cbios_disk");
    let cbios_kanji = std::fs::read(cbios_dir.join("cbios_kanji.rom")).expect("read cbios_kanji");

    struct Case<'a> {
        profile: MsxProfile,
        region: MsxRegion,
        main_rom: &'a str,
        logo_rom: &'a str,
        sub_rom: Option<&'a str>,
        mount_fmpac: bool,
        expected_basic_ver: &'a str,
    }

    let cases = [
        Case {
            profile: MsxProfile::Msx1,
            region: MsxRegion::Ntsc,
            main_rom: "cbios_main_msx1.rom",
            logo_rom: "cbios_logo_msx1.rom",
            sub_rom: None,
            mount_fmpac: false,
            expected_basic_ver: "C-BIOS BASIC version 1.0",
        },
        Case {
            profile: MsxProfile::Msx1,
            region: MsxRegion::Pal,
            main_rom: "cbios_main_msx1_eu.rom",
            logo_rom: "cbios_logo_msx1.rom",
            sub_rom: None,
            mount_fmpac: false,
            expected_basic_ver: "C-BIOS BASIC version 1.0",
        },
        Case {
            profile: MsxProfile::Msx2,
            region: MsxRegion::Ntsc,
            main_rom: "cbios_main_msx2.rom",
            logo_rom: "cbios_logo_msx2.rom",
            sub_rom: Some("cbios_sub_msx2.rom"),
            mount_fmpac: false,
            expected_basic_ver: "C-BIOS BASIC version 2.0",
        },
        Case {
            profile: MsxProfile::Msx2Plus,
            region: MsxRegion::Ntsc,
            main_rom: "cbios_main_msx2+.rom",
            logo_rom: "cbios_logo_msx2+.rom",
            sub_rom: Some("cbios_sub_msx2+.rom"),
            mount_fmpac: true,
            expected_basic_ver: "C-BIOS BASIC version 3.0",
        },
        Case {
            profile: MsxProfile::KoreanMsx2,
            region: MsxRegion::Ntsc,
            main_rom: "cbios_main_msx2.rom",
            logo_rom: "cbios_logo_msx2.rom",
            sub_rom: Some("cbios_sub_msx2.rom"),
            mount_fmpac: false,
            expected_basic_ver: "C-BIOS BASIC version 2.0",
        },
        Case {
            profile: MsxProfile::KoreanMsx2Plus,
            region: MsxRegion::Ntsc,
            main_rom: "cbios_main_msx2+.rom",
            logo_rom: "cbios_logo_msx2+.rom",
            sub_rom: Some("cbios_sub_msx2+.rom"),
            mount_fmpac: true,
            expected_basic_ver: "C-BIOS BASIC version 3.0",
        },
    ];

    let inp = InputFrame::neutral();
    let mut fb = OwnedFramebuffer::new_single(512, 424);
    let mut audio = NullAudioSink::new();

    // 1. C-BIOS v0.38 + msxdiag.rom across all 5 profiles (including MSX1 PAL):
    //    - Frame 120: C-BIOS Logo (7 colors on MSX1, 15 colors on MSX2/MSX2+/Korean)
    //    - Frame 360: MSX Diagnostics v2 10-color Graphics 2 splash screen (all 5 profiles)
    //    - Frame 600: MSX Diagnostics v2.0.3 Text1 interactive menu (all 5 profiles)
    for c in &cases {
        let cfg = MsxConfig::for_profile(c.profile).with_region(c.region);
        let mut m = MsxMachine::with_config(cfg);
        m.mount_firmware(
            firmware_ids::CBIOS_MAIN,
            std::fs::read(cbios_dir.join(c.main_rom)).expect("read cbios main"),
        )
        .unwrap();
        m.mount_firmware(
            firmware_ids::CBIOS_LOGO,
            std::fs::read(cbios_dir.join(c.logo_rom)).expect("read cbios logo"),
        )
        .unwrap();
        if let Some(sub) = c.sub_rom {
            m.mount_firmware(
                firmware_ids::CBIOS_SUB,
                std::fs::read(cbios_dir.join(sub)).expect("read cbios sub"),
            )
            .unwrap();
        }
        if c.mount_fmpac {
            m.mount_firmware(firmware_ids::FMPAC, cbios_music.clone())
                .unwrap();
        }
        assert!(
            !m.bus().slots.is_expanded(0),
            "{:?}: Primary Slot 0 must remain unexpanded",
            c.profile
        );

        m.load_rom_bytes(media_slots::CART_A, msxdiag.clone(), None)
            .unwrap();

        let t0 = Instant::now();
        let mut snap_logo = None;
        let mut snap_180 = None;
        let mut snap_300 = None;
        let mut snap_360 = None;
        for frame in 1..=600usize {
            let mut ctx = FrameContext::new(&inp, &mut fb, &mut audio);
            m.run_frame(&mut ctx).unwrap();
            match frame {
                120 => snap_logo = Some(analyze_framebuffer(&fb)),
                180 => snap_180 = Some(analyze_framebuffer(&fb)),
                300 => snap_300 = Some(analyze_framebuffer(&fb)),
                360 => snap_360 = Some(analyze_framebuffer(&fb)),
                _ => {}
            }
        }
        let elapsed = t0.elapsed();
        let fps = 600.0 / elapsed.as_secs_f64();
        let snap_600 = analyze_framebuffer(&fb);
        let vram_nonzero = m.bus().vdp.vram().iter().filter(|&&b| b != 0).count();
        let menu_text = read_text1_screen_text(&m);

        let (_, _, logo_colors, logo_nbp, logo_hash) = snap_logo.unwrap();
        let (_, _, f180_colors, f180_nbp, f180_hash) = snap_180.unwrap();
        let (_, _, f300_colors, f300_nbp, f300_hash) = snap_300.unwrap();
        let (_, _, f360_colors, f360_nbp, f360_hash) = snap_360.unwrap();
        let (_, _, f600_colors, f600_nbp, f600_hash) = snap_600;

        println!(
            "[C-BIOS + msxdiag] {:15} ({:?}) f120=({logo_colors}c,{logo_nbp}px,{logo_hash:016x}) f180=({f180_colors}c,{f180_nbp}px,{f180_hash:016x}) f300=({f300_colors}c,{f300_nbp}px,{f300_hash:016x}) f360=({f360_colors}c,{f360_nbp}px,{f360_hash:016x}) f600=({f600_colors}c,{f600_nbp}px,{f600_hash:016x}) vram_nz={vram_nonzero} {fps:.0} FPS ({:.1}x)",
            c.profile.slug(),
            c.region,
            fps / 60.0
        );

        // C-BIOS Logo must render multi-color graphics (7 colors on MSX1, 15 on MSX2/2+/Korean).
        let min_logo_colors = if c.profile == MsxProfile::Msx1 { 7 } else { 15 };
        assert!(
            logo_colors >= min_logo_colors && logo_nbp >= 10_000,
            "{:?} ({:?}): expected C-BIOS logo >= {min_logo_colors} colors & >= 10000 non-border px at f=120, got {logo_colors}c / {logo_nbp}px",
            c.profile,
            c.region
        );

        // Frame 180 (used by tests/suites/msx.toml) must be visibly rendered, never solid black/blue!
        assert!(
            f180_colors >= 2 && f180_nbp >= 500,
            "{:?} ({:?}): frame 180 must have visible multi-color output, got {f180_colors}c / {f180_nbp}px",
            c.profile,
            c.region
        );

        // Frame 360: all 5 profiles display MSX Diagnostics v2's 10-color Graphics 2 splash screen.
        assert!(
            f360_colors >= 10 && f360_nbp >= 10_000,
            "{:?} ({:?}) + msxdiag: expected 10-color splash at f=360, got {f360_colors}c / {f360_nbp}px (hash={f360_hash:016x})",
            c.profile,
            c.region
        );
        if c.profile == MsxProfile::Msx1 {
            assert!(
                f300_colors >= 10 && f300_nbp >= 10_000,
                "MSX1 ({:?}) + msxdiag: expected 10-color splash at f=300, got {f300_colors}c / {f300_nbp}px",
                c.region
            );
        }

        // Frame 600: MSX Diagnostics v2.0.3 interactive menu rendered in VRAM & framebuffer.
        assert!(
            f600_colors >= 2 && f600_nbp >= 3_000 && vram_nonzero >= 5_000,
            "{:?} ({:?}) + msxdiag: expected diagnostic menu at f=600, got {f600_colors}c / {f600_nbp}px / vram_nz={vram_nonzero}",
            c.profile,
            c.region
        );
        assert!(
            menu_text.contains("MSX DIAGNOSTICS v2.0.3"),
            "{:?} ({:?}): expected 'MSX DIAGNOSTICS v2.0.3' in Text1 VRAM at f=600",
            c.profile,
            c.region
        );

        // Release-mode throughput check on real C-BIOS v0.38 + msxdiag.rom (>= 15x realtime / >= 900 FPS)
        #[cfg(not(debug_assertions))]
        assert!(
            fps >= 900.0,
            "{:?} ({:?}) real C-BIOS + msxdiag release throughput {fps:.1} FPS < 900 FPS (15x realtime)",
            c.profile,
            c.region
        );
    }

    // 2. BIOS-only C-BIOS Logo boot (no cartridge) across all 5 profiles for 300 frames
    for c in &cases {
        if c.region == MsxRegion::Pal {
            continue;
        }
        let cfg = MsxConfig::for_profile(c.profile).with_region(c.region);
        let mut m = MsxMachine::with_config(cfg);
        m.mount_firmware(
            firmware_ids::CBIOS_MAIN,
            std::fs::read(cbios_dir.join(c.main_rom)).expect("read cbios main"),
        )
        .unwrap();
        m.mount_firmware(
            firmware_ids::CBIOS_LOGO,
            std::fs::read(cbios_dir.join(c.logo_rom)).expect("read cbios logo"),
        )
        .unwrap();
        if let Some(sub) = c.sub_rom {
            m.mount_firmware(
                firmware_ids::CBIOS_SUB,
                std::fs::read(cbios_dir.join(sub)).expect("read cbios sub"),
            )
            .unwrap();
        }
        if c.mount_fmpac {
            m.mount_firmware(firmware_ids::FMPAC, cbios_music.clone())
                .unwrap();
        }
        m.reset(ResetKind::Hard);

        let mut snap_120 = None;
        for frame in 1..=300usize {
            let mut ctx = FrameContext::new(&inp, &mut fb, &mut audio);
            m.run_frame(&mut ctx).unwrap();
            if frame == 120 {
                snap_120 = Some(analyze_framebuffer(&fb));
            }
        }

        let (_, _, logo_colors, logo_nbp, logo_hash) = snap_120.unwrap();
        let (_, _, f300_colors, f300_nbp, f300_hash) = analyze_framebuffer(&fb);
        let vram_nonzero = m.bus().vdp.vram().iter().filter(|&&b| b != 0).count();
        let screen_text = read_text1_screen_text(&m);

        println!(
            "[C-BIOS Logo only] {:15} ({:?}) f120=({logo_colors}c,{logo_nbp}px,{logo_hash:016x}) f300=({f300_colors}c,{f300_nbp}px,{f300_hash:016x}) vram_nz={vram_nonzero}",
            c.profile.slug(),
            c.region
        );

        let min_logo_colors = if c.profile == MsxProfile::Msx1 { 7 } else { 15 };
        assert!(
            logo_colors >= min_logo_colors && logo_nbp >= 10_000,
            "{:?} BIOS-only logo: expected >= {min_logo_colors}c & >= 10000px at f=120, got {logo_colors}c / {logo_nbp}px",
            c.profile
        );
        assert!(
            f300_colors >= 2 && f300_nbp >= 900 && vram_nonzero >= 2_000,
            "{:?} BIOS-only f=300: expected C-BIOS BASIC screen (>= 2c, >= 900px), got {f300_colors}c / {f300_nbp}px / vram_nz={vram_nonzero}",
            c.profile
        );
        assert!(
            screen_text.contains(c.expected_basic_ver),
            "{:?} BIOS-only f=300: expected '{}' in Text1 VRAM",
            c.profile,
            c.expected_basic_ver
        );
    }

    // 3. Full-expansion coexistence: Slot 0 (Main + Logo, unexpanded) + Slot 3 (3-0 Mapper,
    //    3-1 Sub + FM-PAC, 3-2 Disk, 3-3 Korean Hangul) + Kanji ROM + msxdiag.rom in Slot 1!
    {
        let mut m = MsxMachine::with_config(MsxConfig::for_profile(MsxProfile::KoreanMsx2Plus));
        m.mount_firmware(
            firmware_ids::CBIOS_MAIN,
            std::fs::read(cbios_dir.join("cbios_main_msx2+.rom")).expect("read cbios main"),
        )
        .unwrap();
        m.mount_firmware(
            firmware_ids::CBIOS_LOGO,
            std::fs::read(cbios_dir.join("cbios_logo_msx2+.rom")).expect("read cbios logo"),
        )
        .unwrap();
        m.mount_firmware(
            firmware_ids::CBIOS_SUB,
            std::fs::read(cbios_dir.join("cbios_sub_msx2+.rom")).expect("read cbios sub"),
        )
        .unwrap();
        m.mount_firmware(firmware_ids::FMPAC, cbios_music).unwrap();
        m.mount_firmware(firmware_ids::DISK, cbios_disk).unwrap();
        m.mount_firmware(firmware_ids::KANJI, cbios_kanji).unwrap();
        m.mount_firmware(firmware_ids::HANGUL, vec![0xFFu8; 128 * 1024])
            .unwrap();
        assert!(!m.bus().slots.is_expanded(0));
        assert!(m.bus().slots.is_expanded(3));

        m.load_rom_bytes(media_slots::CART_A, msxdiag, None)
            .unwrap();
        for _ in 0..360 {
            let mut ctx = FrameContext::new(&inp, &mut fb, &mut audio);
            m.run_frame(&mut ctx).unwrap();
        }
        let (_, _, colors, nbp, hash) = analyze_framebuffer(&fb);
        println!(
            "[Full-expansion KoreanMsx2Plus + Disk + Music + Kanji + Hangul + msxdiag] f360=({colors}c,{nbp}px,{hash:016x})"
        );
        assert!(
            colors >= 10 && nbp >= 10_000,
            "Full-expansion KoreanMsx2Plus + msxdiag must cleanly boot 10-color splash, got {colors}c / {nbp}px"
        );
    }
}

#[test]
fn disk_bios_auto_detects_fdc_layouts_and_rejects_oversized_kernel_rom() {
    use wasmulator_cpu_z80::BusZ80;
    use wasmulator_fdc_disk::{FdcController, Tc8566BusLayout, Wd2793BusLayout};
    use wasmulator_msx::machine::{detect_disk_rom_fdc, DetectedDiskFdc};

    // Build synthetic 16 KiB clean-room Disk BIOS stubs referencing each standard MSX FDC layout.
    let make_stub = |ops: &[u8]| -> Vec<u8> {
        let mut rom = vec![0x00u8; 16 * 1024];
        rom[0] = b'A';
        rom[1] = b'B';
        rom[0x10..0x10 + ops.len()].copy_from_slice(ops);
        rom
    };

    // 1. Standard WD2793 ($7FF8..=$7FFF): LD A,($7FF8); LD ($7FFD),A; LD A,($7FFF)
    let std_rom = make_stub(&[0x3A, 0xF8, 0x7F, 0x32, 0xFD, 0x7F, 0x3A, 0xFF, 0x7F]);
    assert_eq!(
        detect_disk_rom_fdc(&std_rom),
        Some(DetectedDiskFdc::Wd2793Standard)
    );

    // 2. National WD2793 ($7FB8..=$7FBF): LD A,($7FB8); LD ($7FBC),A
    let nat_rom = make_stub(&[0x3A, 0xB8, 0x7F, 0x32, 0xBC, 0x7F]);
    assert_eq!(
        detect_disk_rom_fdc(&nat_rom),
        Some(DetectedDiskFdc::Wd2793National)
    );

    // 3. Microsol I/O-mapped WD2793 ($D0..=$D4): IN A,($D0); OUT ($D4),A; IN A,($D4)
    let mic_rom = make_stub(&[0xDB, 0xD0, 0xD3, 0xD4, 0xDB, 0xD4]);
    assert_eq!(
        detect_disk_rom_fdc(&mic_rom),
        Some(DetectedDiskFdc::Wd2793MicrosolIo)
    );

    // 4. Toshiba TC8566AF ($7FF2..=$7FF5): LD ($7FF2),A; LD A,($7FF4); LD A,($7FF5)
    let tc_rom = make_stub(&[0x32, 0xF2, 0x7F, 0x3A, 0xF4, 0x7F, 0x3A, 0xF5, 0x7F]);
    assert_eq!(
        detect_disk_rom_fdc(&tc_rom),
        Some(DetectedDiskFdc::Tc8566Msx7FF2)
    );

    let mut m = MsxMachine::with_config(MsxConfig::for_profile(MsxProfile::Msx2Plus));

    // Mount National Disk BIOS -> auto-configures WD2793 National7FB8
    m.mount_firmware(firmware_ids::DISK, nat_rom).unwrap();
    assert!(matches!(
        &m.bus().fdc,
        FdcController::Wd2793(wd) if wd.bus_layout() == Wd2793BusLayout::National7FB8
    ));

    // Mount TC8566 Disk BIOS -> auto-configures TC8566 Msx7FF2
    m.mount_firmware(firmware_ids::DISK, tc_rom).unwrap();
    assert!(matches!(
        &m.bus().fdc,
        FdcController::Tc8566(tc) if tc.bus_layout() == Tc8566BusLayout::Msx7FF2
    ));

    // Mount Microsol Disk BIOS -> auto-configures WD2793 MicrosolIoD0 and routes Z80 I/O $D0..=$D4
    m.mount_firmware(firmware_ids::DISK, mic_rom).unwrap();
    assert!(matches!(
        &m.bus().fdc,
        FdcController::Wd2793(wd) if wd.bus_layout() == Wd2793BusLayout::MicrosolIoD0
    ));
    // Profile switch preserves auto-detected MicrosolIoD0 layout!
    m.set_profile_and_region(MsxProfile::Msx2, MsxRegion::Ntsc);
    assert!(matches!(
        &m.bus().fdc,
        FdcController::Wd2793(wd) if wd.bus_layout() == Wd2793BusLayout::MicrosolIoD0
    ));

    // Mount a synthetic 720 KiB floppy in Drive A and read Sector 1 over Z80 I/O ports $D0..=$D4
    let mut dsk = vec![0u8; 720 * 1024];
    dsk[0] = 0xEB;
    dsk[1] = 0xFE;
    dsk[2] = 0x90;
    dsk[21] = 0xF9;
    dsk[511] = 0xA5;
    m.mount_media(
        media_slots::FLOPPY_A,
        Box::new(MemoryBlockStorage::new_read_only(dsk.clone())),
    )
    .unwrap();
    if let FdcController::Wd2793(wd) = &mut m.bus_mut().fdc {
        wd.set_motor_spinup_cycles(0);
    }
    m.bus_mut().write_io(0x00D4, 0x21); // Drive A + Side 0 + Motor ON
    m.bus_mut().write_io(0x00D2, 1); // Sector 1
    m.bus_mut().write_io(0x00D0, 0x80); // Read Sector
    let mut read_buf = Vec::new();
    for _ in 0..50_000 {
        let p = m.bus_mut().read_io(0x00D4);
        if (p & 0x40) != 0 {
            read_buf.push(m.bus_mut().read_io(0x00D3));
        } else if (p & 0x80) != 0 {
            break;
        } else {
            m.bus_mut().fdc.step_cycles(40);
        }
    }
    assert_eq!(read_buf.as_slice(), &dsk[..512]);

    // Reject oversized 64 KiB MSX-DOS 2 kernel ROM cleanly without disturbing active Disk BIOS
    let err = m
        .mount_firmware(firmware_ids::DISK, vec![0x00u8; 64 * 1024])
        .expect_err("64 KiB ROM in 16 KiB 'disk' slot must return descriptive InvalidMedia error");
    assert!(
        err.to_string().contains("16 KiB"),
        "expected helpful 16 KiB Disk BIOS guidance, got: {err}"
    );
    assert!(
        matches!(
            &m.bus().fdc,
            FdcController::Wd2793(wd) if wd.bus_layout() == Wd2793BusLayout::MicrosolIoD0
        ),
        "failed mount must not disturb previously mounted Disk BIOS"
    );

    // Mount Standard WD2793 Disk BIOS -> auto-switches back to Standard7FF8
    m.mount_firmware(firmware_ids::DISK, std_rom).unwrap();
    assert!(matches!(
        &m.bus().fdc,
        FdcController::Wd2793(wd) if wd.bus_layout() == Wd2793BusLayout::Standard7FF8
    ));
}

#[test]
fn byo_main_bios_suppresses_cbios_logo_and_clear_firmware_unmounts_live_slots() {
    let mut m = MsxMachine::with_config(MsxConfig::for_profile(MsxProfile::Msx2Plus));

    let mut cbios_main = vec![0x11u8; 32 * 1024];
    cbios_main[0] = b'C';
    let mut cbios_logo = vec![0x22u8; 16 * 1024];
    cbios_logo[0] = b'L';
    let mut byo_main = vec![0x33u8; 32 * 1024];
    byo_main[0] = b'B';
    let mut byo_sub = vec![0x44u8; 16 * 1024];
    byo_sub[0] = b'S';
    let mut cbios_sub = vec![0x55u8; 16 * 1024];
    cbios_sub[0] = b's';
    let mut disk_rom = vec![0x66u8; 16 * 1024];
    disk_rom[0] = b'D';

    // 1. Mount C-BIOS Main + Logo -> Slot 0 Page 0 = 'C', Page 2 ($8000) = 'L'
    m.mount_firmware(firmware_ids::CBIOS_MAIN, cbios_main.clone())
        .unwrap();
    m.mount_firmware(firmware_ids::CBIOS_LOGO, cbios_logo.clone())
        .unwrap();
    assert_eq!(m.bus().slots.peek(0x0000), b'C');
    assert_eq!(m.bus().slots.peek(0x8000), b'L');

    // 2. Mount real BYO Main BIOS -> Slot 0 Page 0 = 'B' AND Page 2 ($8000) cleared to 0xFF!
    m.mount_firmware(firmware_ids::MAIN, byo_main).unwrap();
    assert_eq!(m.bus().slots.peek(0x0000), b'B');
    assert_eq!(
        m.bus().slots.peek(0x8000),
        0xFF,
        "C-BIOS Logo must NOT remain mapped in Slot 0 Page 2 when BYO Main BIOS is active"
    );

    // 3. Profile switch (apply_all_firmware) MUST NOT re-mount C-BIOS Logo while BYO Main is active
    m.set_profile_and_region(MsxProfile::Msx2, MsxRegion::Ntsc);
    assert_eq!(m.bus().slots.peek(0x0000), b'B');
    assert_eq!(m.bus().slots.peek(0x8000), 0xFF);

    // 4. Mounting C-BIOS Main/Logo/Sub while BYO Main/Sub are installed must NOT shadow BYO BIOS
    m.mount_firmware(firmware_ids::SUB, byo_sub).unwrap();
    m.mount_firmware(firmware_ids::CBIOS_MAIN, cbios_main)
        .unwrap();
    m.mount_firmware(firmware_ids::CBIOS_LOGO, cbios_logo)
        .unwrap();
    m.mount_firmware(firmware_ids::CBIOS_SUB, cbios_sub)
        .unwrap();
    assert_eq!(m.bus().slots.peek(0x0000), b'B');
    assert_eq!(m.bus().slots.peek(0x8000), 0xFF);

    // Verify Slot 3-1 Page 0 is BYO Sub ('S'), not C-BIOS Sub ('s')
    m.bus_mut().slots.write_primary_slot(0xFF);
    m.bus_mut().slots.write(0xFFFF, 0b00_00_00_01);
    assert_eq!(m.bus().slots.peek(0x0000), b'S');
    m.bus_mut().slots.write_primary_slot(0x00);

    // 5. Clearing BYO Main falls back cleanly to cached C-BIOS Main + C-BIOS Logo
    m.clear_firmware(firmware_ids::MAIN).unwrap();
    assert_eq!(m.bus().slots.peek(0x0000), b'C');
    assert_eq!(m.bus().slots.peek(0x8000), b'L');

    // 6. Clearing C-BIOS Main, C-BIOS Logo, Sub, C-BIOS Sub, and Disk unmounts every live slot
    m.mount_firmware(firmware_ids::DISK, disk_rom).unwrap();
    m.clear_firmware(firmware_ids::CBIOS_MAIN).unwrap();
    m.clear_firmware(firmware_ids::CBIOS_LOGO).unwrap();
    m.clear_firmware(firmware_ids::SUB).unwrap();
    m.clear_firmware(firmware_ids::CBIOS_SUB).unwrap();
    m.clear_firmware(firmware_ids::DISK).unwrap();
    assert_eq!(m.bus().slots.peek(0x0000), 0xFF);
    assert_eq!(m.bus().slots.peek(0x8000), 0xFF);
    m.bus_mut().slots.write_primary_slot(0xFF);
    m.bus_mut().slots.write(0xFFFF, 0b00_00_10_01);
    assert_eq!(m.bus().slots.peek(0x0000), 0xFF); // Slot 3-1 Sub cleared
    assert_eq!(m.bus().slots.peek(0x4000), 0xFF); // Slot 3-2 Disk cleared
}

#[test]
fn fmpac_cartridge_mmio_expansion_audio_auto_y8950_and_cas_boot_glitch() {
    use wasmulator_cpu_z80::BusZ80;
    use wasmulator_msx::cassette::CAS_HEADER;

    let mut fb = OwnedFramebuffer::new_single(512, 424);
    let inp = InputFrame::neutral();

    // 1. AUD-1 + AUD-3: 64 KiB FmPac cartridge in Cart B on MSX2 (no internal OPLL!) enables
    // OPLL via $7FF6 = 0x01, programs OPLL via MMIO $7FF4/$7FF5 AND I/O $7C/$7D, and unlocks
    // 8 KiB SRAM via $5FFE/$5FFF = 0x4D/0x69.
    {
        let mut fmpac_rom = vec![0x00u8; 64 * 1024];
        fmpac_rom[0x0018..0x0020].copy_from_slice(b"PAC2OPLL");

        let mut asm = Z80Asm::new();
        asm.di();
        // Map Page 1 ($4000..=$7FFF) to Slot 2 (Cart B), Page 3 to Slot 3 (RAM): $A8 = 0b11_00_10_00 = 0xC8
        asm.ld_a(0xC8);
        asm.out_n_a(0xA8);
        // Enable OPLL via FM-PAC $7FF6 = 0x01
        asm.ld_a(0x01);
        asm.ld_mem_a(0x7FF6);
        // Program OPLL Channel 0 via FM-PAC MMIO $7FF4/$7FF5 (Piano patch, max vol, F-num, Key-On)
        asm.ld_a(0x30);
        asm.ld_mem_a(0x7FF4);
        asm.ld_a(0x30);
        asm.ld_mem_a(0x7FF5);
        asm.ld_a(0x10);
        asm.ld_mem_a(0x7FF4);
        asm.ld_a(0xAC);
        asm.ld_mem_a(0x7FF5);
        asm.ld_a(0x20);
        asm.ld_mem_a(0x7FF4);
        asm.ld_a(0x19);
        asm.ld_mem_a(0x7FF5);
        // Also program OPLL Channel 1 via I/O $7C/$7D (gated on FmPac $7FF6 bit 0!)
        asm.opll_reg(0x31, 0x30);
        asm.opll_reg(0x11, 0xD0);
        asm.opll_reg(0x21, 0x19);
        // Unlock FM-PAC 8 KiB SRAM ($5FFE=0x4D, $5FFF=0x69), write 0x5A at $4100, read back into $C000
        asm.ld_a(0x4D);
        asm.ld_mem_a(0x5FFE);
        asm.ld_a(0x69);
        asm.ld_mem_a(0x5FFF);
        asm.ld_a(0x5A);
        asm.ld_mem_a(0x4100);
        asm.ld_a_mem(0x4100);
        asm.ld_mem_a(0xC000);
        asm.halt();

        let mut m = MsxMachine::with_config(MsxConfig::for_profile(MsxProfile::Msx2));
        assert!(!m.config().enable_fmpac, "MSX2 has no built-in OPLL");
        m.mount_firmware(firmware_ids::MAIN, asm.into_bios_32k())
            .unwrap();
        m.load_rom_bytes(media_slots::CART_B, fmpac_rom, None)
            .unwrap();
        let mut audio = VecAudioSink::with_capacity_frames(4096);
        run_frames(&mut m, 2, &inp, &mut fb, &mut audio);

        let peak = peak_amplitude(audio.samples());
        assert!(
            peak > 0.05 && peak < 0.95,
            "FM-PAC cartridge OPLL output should be loud and unclipped (got peak={peak})"
        );
        let mut sram_val = [0u8; 1];
        m.read_memory(1, 0xC000, &mut sram_val);
        assert_eq!(sram_val[0], 0x5A, "FM-PAC 8 KiB SRAM read/write");

        // Disabling $7FF6 bit 0 stops $7C/$7D from driving OPLL on MSX2, and hard reset / eject
        // restores audio.opll_enabled() back to false (no OPLL state leak).
        m.bus_mut().write_mem(0x7FF6, 0x00);
        assert!(!m.bus().slots.has_fmpac_cartridge_io_enabled());
        m.bus_mut().audio.set_opll_enabled(false);
        m.bus_mut().write_io(0x007C, 0x30);
        m.bus_mut().write_io(0x007D, 0x30);
        assert!(
            !m.bus().audio.opll_enabled(),
            "$7C/$7D must stay gated off on MSX2 when FM-PAC $7FF6 bit 0 is 0"
        );
        m.bus_mut().write_mem(0x7FF6, 0x01);
        assert!(m.bus().audio.opll_enabled());
        m.eject_media(media_slots::CART_B).unwrap();
        assert!(
            !m.bus().audio.opll_enabled(),
            "ejecting FM-PAC cart / hard reset must clear OPLL enable on MSX2"
        );
    }

    // 1b. SaveState restore before HBlank on an active Line-IRQ scanline preserves exact
    // cycles_to_next_scanline = cycles_until_next_event() (no 56-cycle FH delay).
    {
        let mut m = MsxMachine::with_config(MsxConfig::for_profile(MsxProfile::Msx2Plus));
        m.bus_mut().vdp.write_register(0, 0x16); // IE1 = 1
        m.bus_mut().vdp.write_register(1, 0x40);
        m.bus_mut().vdp.write_register(9, 0x80);
        m.bus_mut().vdp.write_register(19, 0); // matches scanline 0 (R#23 = 0)
        m.bus_mut().vdp.write_register(23, 0);
        let snap = m.bus().save_scheduler_section(0);
        m.bus_mut().restore_scheduler_section(&snap);
        // Advancing 172 cycles must flush VDP right at HBlank and assert FH on scanline 0!
        m.bus_mut().advance_after_instruction(172);
        assert!(
            m.bus().vdp.irq_line(),
            "restored scheduler must wake at VDP_HBLANK_START_CYCLE (172) for active Line IRQ"
        );
    }

    // 2. AUD-2: Runtime set_expansion_audio(msx_audio, moonsound) enables Y8950 & OPL4 FM-only
    // + 512 KiB SRAM without wavebank, and MSX-AUDIO BIOS cartridge auto-enables Y8950!
    {
        let mut m = MsxMachine::with_config(MsxConfig::for_profile(MsxProfile::Msx2Plus));
        assert_eq!(
            m.bus_mut().read_io(0x00C0),
            0xFF,
            "Y8950 disabled by default"
        );
        assert_eq!(
            m.bus_mut().read_io(0x00C4),
            0xFF,
            "OPL4 disabled by default"
        );

        m.set_expansion_audio(true, true);
        assert_ne!(
            m.bus_mut().read_io(0x00C0),
            0xFF,
            "Y8950 responds after set_expansion_audio(true, true)"
        );
        assert_ne!(
            m.bus_mut().read_io(0x00C4),
            0xFF,
            "OPL4 FM responds after set_expansion_audio(true, true) without wavebank"
        );
        assert!(!m.opl4_wavebank_loaded());

        // Verify auto-enabling Y8950 when mounting a synthetic MSX-AUDIO BIOS cartridge
        let mut m2 = MsxMachine::with_config(MsxConfig::for_profile(MsxProfile::Msx2Plus));
        let mut msxaudio_rom = vec![0x00u8; 128 * 1024];
        msxaudio_rom[0x0080..0x0085].copy_from_slice(b"AUDIO");
        m2.load_rom_bytes(media_slots::CART_A, msxaudio_rom, None)
            .unwrap();
        assert!(m2.config().enable_msx_audio);
        assert_ne!(
            m2.bus_mut().read_io(0x00C0),
            0xFF,
            "MSX-AUDIO BIOS cartridge must auto-enable Y8950"
        );
    }

    // 3. CAS-1: Boot-time PPI mode-set `OUT ($AB), $82` (brief motor-ON glitch) followed by
    // `OUT ($AA), $10` (motor OFF) must NOT consume Block 0's CAS_HEADER!
    {
        let mut cas = Vec::new();
        cas.extend_from_slice(&CAS_HEADER);
        cas.extend_from_slice(&[0xD0; 10]);
        cas.extend_from_slice(b"TEST  ");

        let mut asm = Z80Asm::new();
        asm.di();
        asm.ld_a(0x82);
        asm.out_n_a(0xAB); // clears Port C -> motor ON glitch!
                           // Wait ~250 cycles (matching real MSX BIOS boot sequence before setting Port C = 0x10)
        asm.ld_b(20);
        let lp = asm.pos();
        asm.djnz((lp as i32 - (asm.pos() as i32 + 2)) as i8);
        asm.ld_a(0x10);
        asm.out_n_a(0xAA); // motor OFF
        asm.halt();

        let mut m = MsxMachine::with_config(MsxConfig::for_profile(MsxProfile::Msx1));
        m.mount_firmware(firmware_ids::MAIN, asm.into_bios_32k())
            .unwrap();
        m.mount_media(
            media_slots::CASSETTE,
            Box::new(MemoryBlockStorage::new_read_only(cas)),
        )
        .unwrap();
        m.reset(ResetKind::Hard);
        let mut audio = VecAudioSink::with_capacity_frames(4096);
        run_frames(&mut m, 1, &inp, &mut fb, &mut audio);

        assert_eq!(
            m.bus().cassette.position_bytes(),
            0,
            "boot-time PPI motor glitch must leave Block 0 CAS_HEADER intact"
        );
        assert!(m.bus_mut().cassette.bios_read_header());
        assert_eq!(m.bus_mut().cassette.bios_read_byte(), Some(0xD0));
    }
}
