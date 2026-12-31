// SPDX-License-Identifier: MIT
//! Clean-room synthetic Sega 32X (`BuiltInSmoke`) `.32x` cartridge ROM builder.
//!
//! Assembles a 100% original 64 KiB `.32x` cartridge ROM (`build_synthetic_32x_smoke_rom()`)
//! with valid Mega Drive + MARS headers (`"SEGA 32X        "`, `"MARS SMOKE ROM  "`, `"RA"` 8 KiB
//! battery SRAM, `"JUE"` region, valid checksum) and live Quad-CPU machine code:
//! - **Motorola 68000**: verifies `"MARS"` ID at `$A130EC`, enables 32X (`ADEN=1, FM=1, RES=1`),
//!   configures Mega Drive YM7101 VDP (`H40` 320×224, Planes A/B + Sprite 0 driven by Player 1
//!   6-button pad `$A10003`), boots Z80 audio driver, writes battery SRAM signature + counter,
//!   handshakes with Master SH-2 over `COMM0`/`COMM1`/`COMM4` + `INTM`, and streams a 4-word
//!   68k → SH-2 DREQ FIFO DMA burst every VBlank!
//! - **Zilog Z80**: configures YM2612 Ch1 FM + SN76489 PSG Ch0 tones and increments heartbeat at
//!   Z80 RAM `$1000`.
//! - **Master Hitachi SH-2** (copied by clean-room HLE boot from ROM `0x2000` -> SDRAM `0x0600_0000`):
//!   arms SH-2 DMAC Channel 0 (`DREQ0` -> SDRAM `0x0600_2000`), initializes 32X SuperVDP CRAM
//!   (including `Through=1` transparent window entries so MD VDP Plane A/B & Sprite 0 shine
//!   through), runs Hardware Auto-Fill, builds the 256-entry Line Table, cycles through Packed
//!   Pixel (`SFT` smooth shift), Direct Color 15-bit RGB555, and Hardware RLE (`PRI` + Through-bit
//!   mixing), handshakes with Slave SH-2 over `COMM2`/`COMM3`, and VBlank-flips `FBCR.FS`!
//! - **Slave Hitachi SH-2**: configures Dual-Channel 12-bit 32X PWM audio (`PWMCTRL`/`PWMCYCLE`/
//!   `PWMLCH`/`PWMRCH`), feeds clean stereo PWM waveforms every frame, draws an Overwrite Image
//!   (`0x2402_0000`) bar, and increments its heartbeat counter at SDRAM `0x0600_2020`.

/// Well-known guest addresses populated by [`build_synthetic_32x_smoke_rom`] for deterministic tests.
pub mod smoke_addrs {
    /// 68000 Work RAM 16-bit frame counter (`0xFF0000`).
    pub const WRAM_FRAME_COUNTER: u32 = 0x00FF_0000;
    /// 68000 Work RAM MARS `"MA"` ID verification word (`0xFF0002`, written `0x4D41`).
    pub const WRAM_MARS_ID_HI: u32 = 0x00FF_0002;
    /// 68000 Work RAM Sprite 0 raw X coordinate (`0xFF0004`, starts at `128 + 140 = 268`).
    pub const WRAM_SPRITE_X: u32 = 0x00FF_0004;
    /// 68000 Work RAM Sprite 0 raw Y coordinate (`0xFF0006`, starts at `128 + 96 = 224`).
    pub const WRAM_SPRITE_Y: u32 = 0x00FF_0006;
    /// 68000 Work RAM last polled Player 1 pad byte (`TH=1`) (`0xFF0008`).
    pub const WRAM_PAD1_HI: u32 = 0x00FF_0008;
    /// Battery SRAM odd-lane signature byte (`0x200001`, written `0x32`).
    pub const SRAM_MAGIC_ADDR: u32 = 0x0020_0001;
    /// Battery SRAM odd-lane frame counter byte (`0x200003`).
    pub const SRAM_FRAME_ADDR: u32 = 0x0020_0003;
    /// Z80 RAM heartbeat counter (`0x1000`).
    pub const Z80_HEARTBEAT_ADDR: u16 = 0x1000;
    /// SDRAM destination for 4-word 68k → Master SH-2 DREQ FIFO DMA (`0x0600_2000`, offset `0x2000`).
    pub const SDRAM_DREQ_DST: u32 = 0x0600_2000;
    /// SDRAM offset of Master SH-2 frame counter (`0x0600_2010`, offset `0x2010`).
    pub const SDRAM_MASTER_FRAMES: u32 = 0x0600_2010;
    /// SDRAM offset of Master SH-2 VINT counter (`0x0600_2014`, offset `0x2014`).
    pub const SDRAM_MASTER_VINTS: u32 = 0x0600_2014;
    /// SDRAM offset of Master SH-2 CMD IRQ counter (`0x0600_2018`, offset `0x2018`).
    pub const SDRAM_MASTER_CMDS: u32 = 0x0600_2018;
    /// SDRAM offset of Slave SH-2 heartbeat counter (`0x0600_2020`, offset `0x2020`).
    pub const SDRAM_SLAVE_HEARTBEAT: u32 = 0x0600_2020;
    /// SDRAM offset of Slave SH-2 PWM IRQ counter (`0x0600_2024`, offset `0x2024`).
    pub const SDRAM_SLAVE_PWM_IRQS: u32 = 0x0600_2024;
}

/// Minimal Big-Endian Motorola 68000 emitter for clean-room synthetic smoke ROMs.
struct M68kAsm {
    buf: Vec<u8>,
    origin: u32,
}

impl M68kAsm {
    fn new(origin: u32) -> Self {
        Self {
            buf: Vec::with_capacity(2048),
            origin,
        }
    }

    fn pc(&self) -> u32 {
        self.origin + self.buf.len() as u32
    }

    fn w16(&mut self, val: u16) {
        self.buf.extend_from_slice(&val.to_be_bytes());
    }

    fn w32(&mut self, val: u32) {
        self.buf.extend_from_slice(&val.to_be_bytes());
    }

    fn move_b_imm_abs(&mut self, imm: u8, addr: u32) {
        self.w16(0x13FC);
        self.w16(u16::from(imm));
        self.w32(addr);
    }

    fn move_w_imm_abs(&mut self, imm: u16, addr: u32) {
        self.w16(0x33FC);
        self.w16(imm);
        self.w32(addr);
    }

    fn movea_l_imm(&mut self, an: u16, imm: u32) {
        self.w16(0x207C | ((an & 7) << 9));
        self.w32(imm);
    }

    fn move_w_imm_an(&mut self, an: u16, imm: u16) {
        self.w16(0x30BC | ((an & 7) << 9));
        self.w16(imm);
    }

    fn move_l_imm_an(&mut self, an: u16, imm: u32) {
        self.w16(0x20BC | ((an & 7) << 9));
        self.w32(imm);
    }

    fn move_w_abs_to_an(&mut self, src_addr: u32, an: u16) {
        self.w16(0x30B9 | ((an & 7) << 9));
        self.w32(src_addr);
    }

    fn move_w_abs_to_abs(&mut self, src_addr: u32, dst_addr: u32) {
        self.w16(0x33F9);
        self.w32(src_addr);
        self.w32(dst_addr);
    }

    fn move_b_abs_to_d0(&mut self, src_addr: u32) {
        self.w16(0x1039);
        self.w32(src_addr);
    }

    fn move_b_d0_to_abs(&mut self, dst_addr: u32) {
        self.w16(0x13C0);
        self.w32(dst_addr);
    }

    fn move_b_abs_to_abs(&mut self, src_addr: u32, dst_addr: u32) {
        self.w16(0x13F9);
        self.w32(src_addr);
        self.w32(dst_addr);
    }

    fn move_w_imm_dn(&mut self, dn: u16, imm: u16) {
        self.w16(0x303C | ((dn & 7) << 9));
        self.w16(imm);
    }

    fn move_b_a0_post_to_a1_post(&mut self) {
        self.w16(0x12D8);
    }

    fn dbra(&mut self, dn: u16, target_pc: u32) {
        self.w16(0x51C8 | (dn & 7));
        let disp = target_pc.wrapping_sub(self.pc()) as i16;
        self.w16(disp as u16);
    }

    fn btst_imm_d0(&mut self, bit: u8) {
        self.w16(0x0800);
        self.w16(u16::from(bit));
    }

    fn bne_s(&mut self, skip_bytes: i8) {
        self.w16(0x6600 | u16::from(skip_bytes as u8));
    }

    fn bra_s(&mut self, disp: i8) {
        self.w16(0x6000 | u16::from(disp as u8));
    }

    fn addq_w_abs(&mut self, imm: u16, addr: u32) {
        self.w16(0x5079 | ((imm & 7) << 9));
        self.w32(addr);
    }

    fn subq_w_abs(&mut self, imm: u16, addr: u32) {
        self.w16(0x5179 | ((imm & 7) << 9));
        self.w32(addr);
    }

    fn stop(&mut self, sr_imm: u16) {
        self.w16(0x4E72);
        self.w16(sr_imm);
    }

    fn rte(&mut self) {
        self.w16(0x4E73);
    }
}

/// Clean-room Big-Endian Hitachi SH-2 assembler with automatic PC-relative literal pool emission.
pub struct Sh2Asm {
    pub origin: u32,
    pub buf: Vec<u8>,
    literals: Vec<(usize, u32)>,
}

impl Sh2Asm {
    pub fn new(origin: u32) -> Self {
        Self {
            origin,
            buf: Vec::with_capacity(1024),
            literals: Vec::new(),
        }
    }

    #[inline]
    pub fn pc(&self) -> u32 {
        self.origin + self.buf.len() as u32
    }

    #[inline]
    pub fn w16(&mut self, word: u16) {
        self.buf.extend_from_slice(&word.to_be_bytes());
    }

    #[inline]
    pub fn nop(&mut self) {
        self.w16(0x0009);
    }

    #[inline]
    pub fn sleep(&mut self) {
        self.w16(0x001B);
    }

    #[inline]
    pub fn rts(&mut self) {
        self.w16(0x000B);
    }

    #[inline]
    pub fn rte(&mut self) {
        self.w16(0x002B);
    }

    /// `MOV #imm8, Rn`
    #[inline]
    pub fn mov_imm(&mut self, rn: u16, imm: i8) {
        self.w16(0xE000 | ((rn & 15) << 8) | u16::from(imm as u8));
    }

    /// `MOV Rm, Rn`
    #[inline]
    pub fn mov(&mut self, rm: u16, rn: u16) {
        self.w16(0x6003 | ((rn & 15) << 8) | ((rm & 15) << 4));
    }

    /// `MOV.L @(literal), Rn` — patched automatically by [`Self::flush_literals`].
    pub fn mov_l_imm(&mut self, rn: u16, val: u32) {
        let patch_off = self.buf.len();
        self.w16(0xD000 | ((rn & 15) << 8));
        self.literals.push((patch_off, val));
    }

    /// Emits all queued 32-bit literals (4-byte aligned) and patches their `MOV.L @(disp, PC), Rn`
    /// opcodes. Call after an unconditional branch/return or jump over the pool.
    pub fn flush_literals(&mut self) {
        if self.literals.is_empty() {
            return;
        }
        while ((self.origin as usize) + self.buf.len()) & 3 != 0 {
            self.w16(0x0009);
        }
        let entries: Vec<(usize, u32)> = core::mem::take(&mut self.literals);
        // Deduplicate identical literal values to keep code compact and always within disp8 range.
        let mut emitted: Vec<(u32, u32)> = Vec::new();
        for (patch_off, val) in entries {
            let lit_addr = if let Some(&(_, existing)) = emitted.iter().find(|&&(v, _)| v == val) {
                existing
            } else {
                let addr = self.pc();
                self.buf.extend_from_slice(&val.to_be_bytes());
                emitted.push((val, addr));
                addr
            };
            let insn_pc = self.origin + patch_off as u32;
            let base = (insn_pc & !3) + 4;
            let diff = lit_addr
                .checked_sub(base)
                .expect("SH-2 literal pool must follow instruction");
            assert!(
                diff & 3 == 0 && (diff >> 2) <= 255,
                "SH-2 literal out of disp8 range (diff={diff})"
            );
            let disp = (diff >> 2) as u16;
            let orig = u16::from_be_bytes([self.buf[patch_off], self.buf[patch_off + 1]]);
            let patched = (orig & 0xFF00) | disp;
            self.buf[patch_off..patch_off + 2].copy_from_slice(&patched.to_be_bytes());
        }
    }

    #[inline]
    pub fn mov_b_store(&mut self, rm: u16, rn: u16) {
        self.w16(0x2000 | ((rn & 15) << 8) | ((rm & 15) << 4));
    }

    #[inline]
    pub fn mov_w_store(&mut self, rm: u16, rn: u16) {
        self.w16(0x2001 | ((rn & 15) << 8) | ((rm & 15) << 4));
    }

    #[inline]
    pub fn mov_l_store(&mut self, rm: u16, rn: u16) {
        self.w16(0x2002 | ((rn & 15) << 8) | ((rm & 15) << 4));
    }

    #[inline]
    pub fn mov_b_load(&mut self, rm: u16, rn: u16) {
        self.w16(0x6000 | ((rn & 15) << 8) | ((rm & 15) << 4));
    }

    #[inline]
    pub fn mov_w_load(&mut self, rm: u16, rn: u16) {
        self.w16(0x6001 | ((rn & 15) << 8) | ((rm & 15) << 4));
    }

    #[inline]
    pub fn mov_l_load(&mut self, rm: u16, rn: u16) {
        self.w16(0x6002 | ((rn & 15) << 8) | ((rm & 15) << 4));
    }

    /// `MOV.W R0, @(disp*2, Rn)`
    #[inline]
    pub fn mov_w_r0_store_disp(&mut self, disp_words: u16, rn: u16) {
        self.w16(0x8100 | ((rn & 15) << 4) | (disp_words & 0x0F));
    }

    /// `MOV.W @(disp*2, Rm), R0`
    #[inline]
    pub fn mov_w_r0_load_disp(&mut self, disp_words: u16, rm: u16) {
        self.w16(0x8500 | ((rm & 15) << 4) | (disp_words & 0x0F));
    }

    /// `MOV.L Rm, @(disp*4, Rn)`
    #[inline]
    pub fn mov_l_store_disp(&mut self, rm: u16, disp_longs: u16, rn: u16) {
        self.w16(0x1000 | ((rn & 15) << 8) | ((rm & 15) << 4) | (disp_longs & 0x0F));
    }

    /// `MOV.L @(disp*4, Rm), Rn`
    #[inline]
    pub fn mov_l_load_disp(&mut self, disp_longs: u16, rm: u16, rn: u16) {
        self.w16(0x5000 | ((rn & 15) << 8) | ((rm & 15) << 4) | (disp_longs & 0x0F));
    }

    /// `MOV.L Rm, @-Rn` (push)
    #[inline]
    pub fn push(&mut self, rm: u16) {
        self.w16(0x2F06 | ((rm & 15) << 4));
    }

    /// `MOV.L @R15+, Rn` (pop)
    #[inline]
    pub fn pop(&mut self, rn: u16) {
        self.w16(0x60F6 | ((rn & 15) << 8));
    }

    #[inline]
    pub fn add_imm(&mut self, rn: u16, imm: i8) {
        self.w16(0x7000 | ((rn & 15) << 8) | u16::from(imm as u8));
    }

    #[inline]
    pub fn add(&mut self, rm: u16, rn: u16) {
        self.w16(0x300C | ((rn & 15) << 8) | ((rm & 15) << 4));
    }

    #[inline]
    pub fn and_r0_imm(&mut self, imm: u8) {
        self.w16(0xC900 | u16::from(imm));
    }

    #[inline]
    pub fn or_r0_imm(&mut self, imm: u8) {
        self.w16(0xCB00 | u16::from(imm));
    }

    #[inline]
    pub fn xor(&mut self, rm: u16, rn: u16) {
        self.w16(0x200A | ((rn & 15) << 8) | ((rm & 15) << 4));
    }

    #[inline]
    pub fn shll(&mut self, rn: u16) {
        self.w16(0x4000 | ((rn & 15) << 8));
    }

    #[inline]
    pub fn shll2(&mut self, rn: u16) {
        self.w16(0x4008 | ((rn & 15) << 8));
    }

    #[inline]
    pub fn shll8(&mut self, rn: u16) {
        self.w16(0x4018 | ((rn & 15) << 8));
    }

    #[inline]
    pub fn extu_w(&mut self, rm: u16, rn: u16) {
        self.w16(0x600D | ((rn & 15) << 8) | ((rm & 15) << 4));
    }

    #[inline]
    pub fn cmp_eq_r0_imm(&mut self, imm: i8) {
        self.w16(0x8800 | u16::from(imm as u8));
    }

    #[inline]
    pub fn cmp_eq(&mut self, rm: u16, rn: u16) {
        self.w16(0x3000 | ((rn & 15) << 8) | ((rm & 15) << 4));
    }

    /// `CMP/HI Rm, Rn` (`T = 1` if unsigned `Rn > Rm`).
    #[inline]
    pub fn cmp_hi(&mut self, rm: u16, rn: u16) {
        self.w16(0x3006 | ((rn & 15) << 8) | ((rm & 15) << 4));
    }

    /// `CMP/HS Rm, Rn` (`T = 1` if unsigned `Rn >= Rm`).
    #[inline]
    pub fn cmp_hs(&mut self, rm: u16, rn: u16) {
        self.w16(0x3002 | ((rn & 15) << 8) | ((rm & 15) << 4));
    }

    /// `TST #imm8, R0` (`T = 1` if `(R0 & imm) == 0`).
    #[inline]
    pub fn tst_r0_imm(&mut self, imm: u8) {
        self.w16(0xC800 | u16::from(imm));
    }

    /// `DT Rn` (`Rn -= 1; T = (Rn == 0)`).
    #[inline]
    pub fn dt(&mut self, rn: u16) {
        self.w16(0x4010 | ((rn & 15) << 8));
    }

    /// `LDC Rm, SR`
    #[inline]
    pub fn ldc_sr(&mut self, rm: u16) {
        self.w16(0x400E | ((rm & 15) << 8));
    }

    /// `LDC Rm, VBR`
    #[inline]
    pub fn ldc_vbr(&mut self, rm: u16) {
        self.w16(0x402E | ((rm & 15) << 8));
    }

    /// `JMP @Rn` (caller must emit delay-slot instruction immediately after!)
    #[inline]
    pub fn jmp(&mut self, rn: u16) {
        self.w16(0x402B | ((rn & 15) << 8));
    }

    /// `BRA target` (emits delay-slot `NOP` if `emit_nop` is true).
    pub fn bra_to(&mut self, target: u32) {
        let base = self.pc() + 4;
        let diff = (target as i32) - (base as i32);
        assert!(diff & 1 == 0);
        let disp = (diff >> 1) as i16;
        assert!((-2048..=2047).contains(&disp));
        self.w16(0xA000 | ((disp as u16) & 0x0FFF));
    }

    /// `BF target` (no delay slot).
    pub fn bf_to(&mut self, target: u32) {
        let base = self.pc() + 4;
        let diff = (target as i32) - (base as i32);
        assert!(diff & 1 == 0);
        let disp = (diff >> 1) as i16;
        assert!((-128..=127).contains(&disp));
        self.w16(0x8B00 | ((disp as u8) as u16));
    }

    /// `BT target` (no delay slot).
    pub fn bt_to(&mut self, target: u32) {
        let base = self.pc() + 4;
        let diff = (target as i32) - (base as i32);
        assert!(diff & 1 == 0);
        let disp = (diff >> 1) as i16;
        assert!((-128..=127).contains(&disp));
        self.w16(0x8900 | ((disp as u8) as u16));
    }

    /// Emits a placeholder `BT`/`BF` and returns its byte offset for [`Self::patch_cond_branch`].
    pub fn emit_cond_placeholder(&mut self, is_bt: bool) -> usize {
        let off = self.buf.len();
        self.w16(if is_bt { 0x8900 } else { 0x8B00 });
        off
    }

    pub fn patch_cond_branch(&mut self, patch_off: usize) {
        let target = self.pc();
        let base = self.origin + (patch_off as u32) + 4;
        let diff = (target as i32) - (base as i32);
        assert!(diff & 1 == 0);
        let disp = (diff >> 1) as i16;
        assert!((-128..=127).contains(&disp));
        self.buf[patch_off + 1] = disp as u8;
    }

    /// Emits a placeholder `BRA` (caller still emits delay slot) and returns its patch offset.
    pub fn emit_bra_placeholder(&mut self) -> usize {
        let off = self.buf.len();
        self.w16(0xA000);
        off
    }

    pub fn patch_bra(&mut self, patch_off: usize) {
        let target = self.pc();
        let base = self.origin + (patch_off as u32) + 4;
        let diff = (target as i32) - (base as i32);
        assert!(diff & 1 == 0);
        let disp = (diff >> 1) as i16;
        assert!((-2048..=2047).contains(&disp));
        let word = 0xA000 | ((disp as u16) & 0x0FFF);
        self.buf[patch_off..patch_off + 2].copy_from_slice(&word.to_be_bytes());
    }
}

/// Builds the 43-byte Z80 sound driver (configures YM2612 Ch1 FM + SN76489 PSG Ch0 + heartbeat).
fn build_z80_sound_driver() -> Vec<u8> {
    let mut z = Vec::with_capacity(96);
    z.push(0xF3); // DI
    let ym = |z: &mut Vec<u8>, reg: u8, val: u8| {
        z.extend_from_slice(&[0x3E, reg, 0x32, 0x00, 0x40, 0x3E, val, 0x32, 0x01, 0x40]);
    };
    ym(&mut z, 0xB4, 0xC0); // Ch1 L+R stereo
    ym(&mut z, 0xB0, 0x07); // Alg 7
    ym(&mut z, 0x30, 0x01); // Op1 MUL=1
    ym(&mut z, 0x40, 0x10); // Op1 TL=16
    ym(&mut z, 0x50, 0x1F); // Op1 AR=31
    ym(&mut z, 0x60, 0x04); // Op1 DR=4
    ym(&mut z, 0x80, 0x0F); // Op1 SL=0, RR=15
    ym(&mut z, 0xA4, 0x22); // Ch1 block 4, fnum hi
    ym(&mut z, 0xA0, 0x9A); // Ch1 fnum lo (~440 Hz)
    ym(&mut z, 0x28, 0xF0); // Key-on Ch1 all 4 ops
                            // PSG Ch0 square wave (~330 Hz)
    z.extend_from_slice(&[0x3E, 0x8A, 0x32, 0x11, 0x7F]);
    z.extend_from_slice(&[0x3E, 0x14, 0x32, 0x11, 0x7F]);
    z.extend_from_slice(&[0x3E, 0x94, 0x32, 0x11, 0x7F]);
    // Heartbeat loop: LD HL, $1000; INC (HL); JR -3
    z.extend_from_slice(&[0x21, 0x00, 0x10, 0x34, 0x18, 0xFD]);
    z
}

/// Builds the 100% original clean-room 64 KiB Sega 32X smoke & verification `.32x` cartridge ROM.
pub fn build_synthetic_32x_smoke_rom() -> Vec<u8> {
    const ROM_SIZE: usize = 65_536;
    const M68K_MAIN_ORG: u32 = 0x0000_0400;
    const M68K_VINT_ORG: u32 = 0x0000_0A00;
    const Z80_BLOB_ORG: u32 = 0x0000_0E00;
    const SDRAM_IMAGE_ROM_OFF: usize = 0x2000;
    const SDRAM_IMAGE_SIZE: usize = 0x1000;
    const MASTER_ENTRY_PC: u32 = 0x0600_0200;
    const SLAVE_ENTRY_PC: u32 = 0x0600_0A00;

    let mut rom = vec![0u8; ROM_SIZE];

    // ---- 1. 68000 Exception Vector Table (0x0000..0x00FF) ----
    let put32 = |buf: &mut [u8], off: usize, val: u32| {
        buf[off..off + 4].copy_from_slice(&val.to_be_bytes());
    };
    let put16 = |buf: &mut [u8], off: usize, val: u16| {
        buf[off..off + 2].copy_from_slice(&val.to_be_bytes());
    };
    put32(&mut rom, 0x00, 0x00FF_FE00); // Initial SSP
    put32(&mut rom, 0x04, M68K_MAIN_ORG); // Reset PC
    for vec_idx in 2..64usize {
        put32(&mut rom, vec_idx * 4, M68K_VINT_ORG);
    }
    put32(&mut rom, 0x70, M68K_VINT_ORG); // Level 4 HINT (safe RTE stub)
    put32(&mut rom, 0x78, M68K_VINT_ORG); // Level 6 VINT

    // ---- 2. Standard Mega Drive / 32X Header (0x0100..0x01FF) ----
    rom[0x100..0x110].copy_from_slice(b"SEGA 32X        ");
    rom[0x110..0x120].copy_from_slice(b"(C)WASM 2026.DEC");
    rom[0x120..0x150].copy_from_slice(b"WASMULATOR CLEAN-ROOM 32X SMOKE ROM             ");
    rom[0x150..0x180].copy_from_slice(b"WASMULATOR CLEAN-ROOM 32X SMOKE ROM             ");
    rom[0x180..0x18E].copy_from_slice(b"GM 32X-0001-00");
    put32(&mut rom, 0x1A0, 0x0000_0000);
    put32(&mut rom, 0x1A4, (ROM_SIZE - 1) as u32);
    put32(&mut rom, 0x1A8, 0x00FF_0000);
    put32(&mut rom, 0x1AC, 0x00FF_FFFF);
    // Battery SRAM header ("RA", odd-byte 8 KiB at 0x200000..=0x203FFF)
    rom[0x1B0] = b'R';
    rom[0x1B1] = b'A';
    rom[0x1B2] = 0xF8;
    rom[0x1B3] = 0x20;
    put32(&mut rom, 0x1B4, 0x0020_0000);
    put32(&mut rom, 0x1B8, 0x0020_3FFF);
    rom[0x1F0..0x1F3].copy_from_slice(b"JUE");

    // ---- 3. Sega 32X MARS Header (0x03C0..0x03EF) ----
    rom[0x3C0..0x3D0].copy_from_slice(b"MARS SMOKE ROM  ");
    put32(&mut rom, 0x3D0, 0x0000_0001); // Version
    put32(&mut rom, 0x3D4, SDRAM_IMAGE_ROM_OFF as u32); // SDRAM source offset in ROM
    put32(&mut rom, 0x3D8, 0x0600_0000); // SDRAM destination
    put32(&mut rom, 0x3DC, SDRAM_IMAGE_SIZE as u32); // Copy size (4 KiB)
    put32(&mut rom, 0x3E0, MASTER_ENTRY_PC); // Master SH-2 start PC
    put32(&mut rom, 0x3E4, SLAVE_ENTRY_PC); // Slave SH-2 start PC
    put32(&mut rom, 0x3E8, 0x0600_0000); // Master SH-2 VBR
    put32(&mut rom, 0x3EC, 0x0600_0000); // Slave SH-2 VBR

    // ---- 4. Z80 Sound Driver Blob ----
    let z80_code = build_z80_sound_driver();
    rom[Z80_BLOB_ORG as usize..Z80_BLOB_ORG as usize + z80_code.len()].copy_from_slice(&z80_code);

    // ---- 5. Motorola 68000 Main Program (0x0400) ----
    let mut main = M68kAsm::new(M68K_MAIN_ORG);
    // Verify "MARS" ID string at $A130EC -> store high word ("MA" = 0x4D41) in WRAM $FF0002
    main.move_w_abs_to_abs(0x00A1_30EC, smoke_addrs::WRAM_MARS_ID_HI);
    // Enable 32X adapter (`ADEN=1`), keep SH-2s running (`RES=1`), hand SuperVDP to SH-2 (`FM=1`)
    main.move_w_imm_abs(0x8003, 0x00A1_5100);
    // Initialize WRAM counters & Sprite 0 position
    main.move_w_imm_abs(0, smoke_addrs::WRAM_FRAME_COUNTER);
    main.move_w_imm_abs(128 + 140, smoke_addrs::WRAM_SPRITE_X);
    main.move_w_imm_abs(128 + 96, smoke_addrs::WRAM_SPRITE_Y);
    // Enable battery SRAM ($A130F1 = 1) and persist signature 0x32 at $200001
    main.move_b_imm_abs(0x01, 0x00A1_30F1);
    main.move_b_imm_abs(0x32, smoke_addrs::SRAM_MAGIC_ADDR);
    // Configure Player 1 I/O port ($A10009 = 0x40, $A10003 = 0x40)
    main.move_b_imm_abs(0x40, 0x00A1_0009);
    main.move_b_imm_abs(0x40, 0x00A1_0003);

    // Configure Mega Drive YM7101 VDP (H40 320x224, VINT enabled, Plane A $C000, Plane B $E000, SAT $A800)
    main.movea_l_imm(0, 0x00C0_0004); // A0 = VDP CTRL
    main.movea_l_imm(1, 0x00C0_0000); // A1 = VDP DATA
    for &reg_word in &[
        0x8004u16, // R0: mode 5
        0x8164,    // R1: display ON, VINT ON, V28
        0x8230,    // R2: Plane A @ $C000
        0x8407,    // R4: Plane B @ $E000
        0x8554,    // R5: SAT @ $A800
        0x8700,    // R7: backdrop = CRAM[0]
        0x8B00,    // R11: full scroll
        0x8C81,    // R12: H40 (320px)
        0x8D2C,    // R13: HScroll @ $B000
        0x8F02,    // R15: auto-inc 2
        0x9001,    // R16: 64x32 planes
    ] {
        main.move_w_imm_an(0, reg_word);
    }

    // MD CRAM palette: [0]=deep navy backdrop, [1]=cyan, [2]=gold, [3]=coral sprite
    main.move_l_imm_an(0, 0xC000_0000);
    main.move_w_imm_an(1, 0x0410); // CRAM[0] dark navy
    main.move_w_imm_an(1, 0x0EE2); // CRAM[1] cyan
    main.move_w_imm_an(1, 0x00CE); // CRAM[2] gold
    main.move_w_imm_an(1, 0x024E); // CRAM[3] coral red

    // MD VRAM Tile 1 @ $0020 (solid cyan 8x8 tile for Plane A checker)
    main.move_l_imm_an(0, 0x4020_0000);
    for _ in 0..8 {
        main.move_l_imm_an(1, 0x1111_2222);
    }
    // MD VRAM Tile 2 @ $0040 (solid coral sprite 8x8)
    main.move_l_imm_an(0, 0x4040_0000);
    for _ in 0..8 {
        main.move_l_imm_an(1, 0x3333_3333);
    }

    // Populate top half of MD Plane A ($C000) with striped Tile 1 cells so MD opaque pixels
    // contrast visibly against MD backdrop for 32X PRI/Through-bit compositing!
    main.move_l_imm_an(0, 0x4000_0003); // VRAM write $C000
    main.move_w_imm_dn(2, 511); // 512 cells (8 tile rows = 64px)
    let fill_plane_loop = main.pc();
    main.move_w_imm_an(1, 0x0001);
    main.move_w_imm_an(1, 0x0000);
    main.dbra(2, fill_plane_loop);

    // Boot Z80 Sound Sub-CPU & copy Z80 driver
    main.move_w_imm_abs(0x0100, 0x00A1_1100); // BUSREQ = 1
    main.move_w_imm_abs(0x0100, 0x00A1_1200); // RESET = 1 (deasserted)
    main.movea_l_imm(0, Z80_BLOB_ORG);
    main.movea_l_imm(1, 0x00A0_0000);
    main.move_w_imm_dn(0, (z80_code.len() - 1) as u16);
    let zcopy_loop = main.pc();
    main.move_b_a0_post_to_a1_post();
    main.dbra(0, zcopy_loop);
    main.move_w_imm_abs(0x0000, 0x00A1_1200); // Pulse Z80 RESET
    main.move_w_imm_abs(0x0100, 0x00A1_1200);
    main.move_w_imm_abs(0x0000, 0x00A1_1100); // Release BUSREQ -> Z80 runs!

    // Enable 68k interrupts & sleep in STOP loop waking every VBlank
    let idle_loop = main.pc();
    main.stop(0x2000);
    let back = (idle_loop as i32) - ((main.pc() as i32) + 2);
    main.bra_s(back as i8);

    rom[M68K_MAIN_ORG as usize..M68K_MAIN_ORG as usize + main.buf.len()].copy_from_slice(&main.buf);

    // ---- 6. Motorola 68000 VINT Handler (0x0A00) ----
    let mut vint = M68kAsm::new(M68K_VINT_ORG);
    // Increment frame counter ($FF0000) & mirror low byte into battery SRAM ($200003)
    vint.addq_w_abs(1, smoke_addrs::WRAM_FRAME_COUNTER);
    vint.move_b_abs_to_abs(
        smoke_addrs::WRAM_FRAME_COUNTER + 1,
        smoke_addrs::SRAM_FRAME_ADDR,
    );
    // Poll Player 1 pad ($A10003, active low: bit 0=Up, 1=Down, 2=Left, 3=Right)
    vint.move_b_imm_abs(0x40, 0x00A1_0003);
    vint.move_b_abs_to_d0(0x00A1_0003);
    vint.move_b_d0_to_abs(smoke_addrs::WRAM_PAD1_HI);
    vint.btst_imm_d0(0);
    vint.bne_s(6);
    vint.subq_w_abs(2, smoke_addrs::WRAM_SPRITE_Y);
    vint.btst_imm_d0(1);
    vint.bne_s(6);
    vint.addq_w_abs(2, smoke_addrs::WRAM_SPRITE_Y);
    vint.btst_imm_d0(2);
    vint.bne_s(6);
    vint.subq_w_abs(2, smoke_addrs::WRAM_SPRITE_X);
    vint.btst_imm_d0(3);
    vint.bne_s(6);
    vint.addq_w_abs(2, smoke_addrs::WRAM_SPRITE_X);

    // Update MD Sprite 0 in SAT ($A800)
    vint.movea_l_imm(0, 0x00C0_0004);
    vint.movea_l_imm(1, 0x00C0_0000);
    vint.move_l_imm_an(0, 0x6800_0002); // VRAM write $A800
    vint.move_w_abs_to_an(smoke_addrs::WRAM_SPRITE_Y, 1);
    vint.move_w_imm_an(1, 0x0500); // 2x2 sprite, link 0
    vint.move_w_imm_an(1, 0x8002); // High prio, tile 2
    vint.move_w_abs_to_an(smoke_addrs::WRAM_SPRITE_X, 1);

    // Write frame counter to COMM0 ($A15120) & pad byte to COMM4 ($A15128), assert INTM ($A15102 = 1)
    vint.move_w_abs_to_abs(smoke_addrs::WRAM_FRAME_COUNTER, 0x00A1_5120);
    vint.move_w_abs_to_abs(smoke_addrs::WRAM_PAD1_HI, 0x00A1_5128);
    vint.move_w_imm_abs(0x0001, 0x00A1_5102);

    // Pump 4-word 68k -> SH-2 DREQ FIFO DMA burst (`68S=1 | DMA=1` = 0x0006, len = 4 words)
    vint.move_w_imm_abs(0x0000, 0x00A1_5106); // Flush FIFO
    vint.move_w_imm_abs(0x0004, 0x00A1_5110); // DREQLEN = 4 words
    vint.move_w_imm_abs(0x0006, 0x00A1_5106); // 68S=1, DMA=1
    vint.move_w_abs_to_abs(smoke_addrs::WRAM_FRAME_COUNTER, 0x00A1_5112); // Word 0: frame
    vint.move_w_imm_abs(0x3258, 0x00A1_5112); // Word 1: "2X" sentinel
    vint.move_w_imm_abs(0xA55A, 0x00A1_5112); // Word 2: check pattern
    vint.move_w_imm_abs(0x1337, 0x00A1_5112); // Word 3: check pattern
    vint.rte();

    rom[M68K_VINT_ORG as usize..M68K_VINT_ORG as usize + vint.buf.len()].copy_from_slice(&vint.buf);

    // ---- 7. SDRAM Image (copied from ROM 0x2000 -> SDRAM 0x0600_0000) ----
    let mut sdram_img = vec![0u8; SDRAM_IMAGE_SIZE];

    // --- 7a. Master SH-2 VINT & CMD ISR Handlers + Main Loop (0x0600_0200) ---
    let mut m = Sh2Asm::new(MASTER_ENTRY_PC);

    // Jump past inline ISRs to master_start
    let jump_main = m.emit_bra_placeholder();
    m.nop();

    // Master VINT ISR (`vec 70`, VBR + 0x118): clear VINT (`0x2000_4016`), increment SDRAM_MASTER_VINTS
    let master_vint_isr = m.pc();
    m.push(0);
    m.push(1);
    m.mov_l_imm(0, 0x2000_4016);
    m.mov_w_store(0, 0); // Clear Master VINT
    m.mov_l_imm(0, 0x2600_2014); // Cache-through SDRAM_MASTER_VINTS
    m.mov_l_load(0, 1);
    m.add_imm(1, 1);
    m.mov_l_store(1, 0);
    m.pop(1);
    m.pop(0);
    m.rte();
    m.nop();

    // Master CMD ISR (`vec 68`, VBR + 0x110): clear CMD (`0x2000_401A`), increment SDRAM_MASTER_CMDS
    let master_cmd_isr = m.pc();
    m.push(0);
    m.push(1);
    m.mov_l_imm(0, 0x2000_401A);
    m.mov_w_store(0, 0); // Clear Master CMD + INTM
    m.mov_l_imm(0, 0x2600_2018); // Cache-through SDRAM_MASTER_CMDS
    m.mov_l_load(0, 1);
    m.add_imm(1, 1);
    m.mov_l_store(1, 0);
    m.pop(1);
    m.pop(0);
    m.rte();
    m.nop();

    // Master PWM ISR (shared vector table slot 67 -> dispatch Slave PWM ISR below!)
    m.flush_literals();
    m.patch_bra(jump_main);

    // master_start:
    // 1. Set VBR = 0x0600_0000 and enable Master VINT + CMD IRQs (`0x2000_4000 = 0x800A`: FM=1, V=1, C=1)
    m.mov_l_imm(0, 0x0600_0000);
    m.ldc_vbr(0);
    m.mov_l_imm(8, 0x2000_4000); // R8 = MARS SYS regs base
    m.mov_l_imm(9, 0x2000_4100); // R9 = 32X VDP regs base
    m.mov_l_imm(10, 0x2400_0000); // R10 = 32X DRAM base
    m.mov_l_imm(0, 0x800A); // FM=1, VINT=1, CMD=1
    m.mov_w_store(0, 8);
    // Unmask SH-2 SR.IMASK = 0
    m.mov_imm(0, 0);
    m.ldc_sr(0);

    // 2. Initialize 32X SuperVDP CRAM (`0x2000_4200`):
    //    CRAM[0] = 0x8000 (Through=1 transparent -> reveals MD VDP Plane A/B & Sprite 0!)
    //    CRAM[1..63] = rich RGB555 color gradient (Through=0 opaque 32X pixels)
    //    CRAM[64] = 0x801F (Through=1 red — forces 32X in front when PRI=0, transparent when PRI=1)
    m.mov_l_imm(1, 0x2000_4200); // R1 = CRAM ptr
    m.mov_l_imm(0, 0x8000); // CRAM[0] = Through=1
    m.mov_w_store(0, 1);
    m.add_imm(1, 2);
    m.mov_imm(2, 63); // 63 entries
    m.mov_imm(3, 1); // color counter
    let cram_loop = m.pc();
    // word = (r3 & 31) | ((r3 & 15) << 6) | ((31 - (r3 & 31)) << 10) -> nice vivid ramp
    m.mov(3, 0);
    m.and_r0_imm(0x1F);
    m.mov(0, 4); // R4 = R5
    m.mov(3, 0);
    m.shll2(0);
    m.shll2(0);
    m.shll(0); // R0 = (r3 << 5)
    m.add(0, 4);
    m.mov_w_store(4, 1);
    m.add_imm(1, 2);
    m.add_imm(3, 1);
    m.dt(2);
    m.bf_to(cram_loop);
    // CRAM[64] = 0x801F (Through=1 bright red)
    m.mov_l_imm(0, 0x801F);
    m.mov_w_store(0, 1);

    // Master Frame Loop:
    // R11 = local frame counter (0, 1, 2, ...), R12 = last seen VINT count
    m.mov_imm(11, 0);
    m.mov_imm(12, 0);
    let jump_frame_loop = m.emit_bra_placeholder();
    m.nop();
    m.flush_literals();
    m.patch_bra(jump_frame_loop);

    let master_frame_loop = m.pc();
    // (a) Arm SH-2 DMAC Channel 0 for 4-word external DREQ0 transfer from 0x2000_4012 -> 0x2600_2000
    m.mov_l_imm(1, 0xFFFF_FF80); // DMAC Ch0 base
    m.mov_l_imm(0, 0x2000_4012); // SAR0 = FIFO
    m.mov_l_store_disp(0, 0, 1);
    m.mov_l_imm(0, 0x2600_2000); // DAR0 = SDRAM_DREQ_DST (cache-through)
    m.mov_l_store_disp(0, 1, 1);
    m.mov_imm(0, 4); // TCR0 = 4 words
    m.mov_l_store_disp(0, 2, 1);
    // CHCR0 = DM=01 (dst inc: bit 14 = 0x4000), SM=00 (src fixed), TS=01 (16-bit: bit 10 = 0x0400),
    //         AR=0 (external DREQ0), DE=1 (bit 0) -> 0x4401
    m.mov_l_imm(0, 0x4401);
    m.mov_l_store_disp(0, 3, 1);
    m.mov_l_imm(1, 0xFFFF_FFB0); // DMAOR
    m.mov_imm(0, 1); // DME = 1
    m.mov_l_store(0, 1);

    // (b) Hardware Auto-Fill a strip in back DRAM at word 0x0100 (length = 64 words = 128 bytes)
    m.mov_imm(0, 63); // AFLR = 63 -> 64 words
    m.mov_w_r0_store_disp(2, 9); // +0x04 AFLR
    m.mov_l_imm(0, 0x0100); // AFSAR = word 0x0100 (byte 0x0200)
    m.mov_w_r0_store_disp(3, 9); // +0x06 AFSAR
    m.mov_l_imm(0, 0x0505); // AFDR = color index 5
    m.mov_w_r0_store_disp(4, 9); // +0x08 AFDR -> triggers Hardware Auto-Fill!

    // (c) Choose 32X SuperVDP mode based on frame index (R11):
    //     frames 0..59:   Packed Pixel (BMR = 0x0081: PRI=1, Packed) + SFT = (frame & 1)
    //     frames 60..119: Direct Color (BMR = 0x0082: PRI=1, Direct 15bpp)
    //     frames 120+:    Run-Length   (BMR = 0x0003: PRI=0, RLE — mixes behind MD opaque Plane A!)
    m.mov_imm(2, 60);
    m.cmp_hs(2, 11); // T=1 if R11 >= 60
    let not_packed = m.emit_cond_placeholder(true);

    // --- Mode 1: Packed Pixel (`0..59`) ---
    // Line table: all 224 lines point to word 0x0100 (byte 0x0200), shifted by (y & 7)
    m.mov(10, 1); // R1 = DRAM 0x0000 (Line Table)
    m.mov_l_imm(2, 224);
    m.mov_l_imm(3, 0x0100);
    let lt_packed = m.pc();
    m.mov_w_store(3, 1);
    m.add_imm(1, 2);
    m.dt(2);
    m.bf_to(lt_packed);
    // Fill 320-byte scanline template @ byte 0x0200:
    //   x = 0..159: Through=1 index 0 (lets MD VDP Plane A & Sprite 0 shine through!)
    //   x = 160..319: animated packed CRAM indices (1..63)
    m.mov_l_imm(1, 0x2400_0200);
    m.mov_l_imm(2, 160);
    m.mov_imm(0, 0);
    let px_bg = m.pc();
    m.mov_b_store(0, 1);
    m.add_imm(1, 1);
    m.dt(2);
    m.bf_to(px_bg);
    m.mov_l_imm(2, 160);
    m.mov(11, 3);
    let px_fg = m.pc();
    m.mov(3, 0);
    m.and_r0_imm(0x3F);
    m.or_r0_imm(0x01); // non-zero CRAM color 1..63
    m.mov_b_store(0, 1);
    m.add_imm(1, 1);
    m.add_imm(3, 1);
    m.dt(2);
    m.bf_to(px_fg);
    // Set BMR = 0x0081 (PRI=1, Packed Pixel) and SFT = frame & 1
    m.mov_l_imm(0, 0x0081);
    m.mov_w_r0_store_disp(0, 9);
    m.mov(11, 0);
    m.and_r0_imm(1);
    m.mov_w_r0_store_disp(1, 9); // SSCR = SFT
    let done_mode1 = m.emit_bra_placeholder();
    m.nop();
    m.flush_literals();

    m.patch_cond_branch(not_packed);
    m.mov_imm(2, 120);
    m.cmp_hs(2, 11); // T=1 if R11 >= 120
    let not_direct = m.emit_cond_placeholder(true);

    // --- Mode 2: Direct Color 15-bit RGB555 (`60..119`) ---
    m.mov(10, 1);
    m.mov_l_imm(2, 224);
    m.mov_l_imm(3, 0x0200); // word 0x0200 = byte 0x0400
    let lt_direct = m.pc();
    m.mov_w_store(3, 1);
    m.add_imm(1, 2);
    m.dt(2);
    m.bf_to(lt_direct);
    // Fill 320 16-bit Direct Color pixels @ byte 0x0400:
    //   x = 0..79: 0x8000 (Through=1 -> MD VDP shows through)
    //   x = 80..319: vivid RGB555 gradient
    m.mov_l_imm(1, 0x2400_0400);
    m.mov_l_imm(2, 80);
    m.mov_l_imm(0, 0x8000);
    let dc_bg = m.pc();
    m.mov_w_store(0, 1);
    m.add_imm(1, 2);
    m.dt(2);
    m.bf_to(dc_bg);
    m.mov_l_imm(2, 240);
    m.mov(11, 3);
    let dc_fg = m.pc();
    m.mov(3, 0);
    m.and_r0_imm(0x1F);
    m.mov(0, 4);
    m.shll8(4);
    m.shll2(4); // Blue = R4 << 10
    m.add(0, 4); // + Red = R0
    m.mov_w_store(4, 1);
    m.add_imm(1, 2);
    m.add_imm(3, 1);
    m.dt(2);
    m.bf_to(dc_fg);
    m.mov_l_imm(0, 0x0082); // PRI=1, Direct Color
    m.mov_w_r0_store_disp(0, 9);
    let done_mode2 = m.emit_bra_placeholder();
    m.nop();
    m.flush_literals();

    // --- Mode 3: Hardware RLE (`120+`, PRI=0 mixing with MD VDP + Through-bit index 64) ---
    m.patch_cond_branch(not_direct);
    m.mov(10, 1);
    m.mov_l_imm(2, 224);
    m.mov_l_imm(3, 0x0300); // word 0x0300 = byte 0x0600
    let lt_rle = m.pc();
    m.mov_w_store(3, 1);
    m.add_imm(1, 2);
    m.dt(2);
    m.bf_to(lt_rle);
    // RLE stream @ byte 0x0600: 3 runs covering 320 pixels:
    //   Run 0: 120px (0x77) of CRAM[12] (Through=0 -> behind MD opaque Plane A, over MD backdrop!)
    //   Run 1: 80px  (0x4F) of CRAM[64] (Through=1 -> in FRONT of MD Plane A!)
    //   Run 2: 120px (0x77) of CRAM[24] (Through=0)
    m.mov_l_imm(1, 0x2400_0600);
    m.mov_l_imm(0, 0x770C);
    m.mov_w_store(0, 1);
    m.add_imm(1, 2);
    m.mov_l_imm(0, 0x4F40);
    m.mov_w_store(0, 1);
    m.add_imm(1, 2);
    m.mov_l_imm(0, 0x7718);
    m.mov_w_store(0, 1);
    m.mov_l_imm(0, 0x0003); // PRI=0, RLE mode!
    m.mov_w_r0_store_disp(0, 9);
    let done_mode3 = m.emit_bra_placeholder();
    m.nop();
    m.flush_literals();

    // --- Common frame completion: COMM2 handshake with Slave, FS swap, increment SDRAM_MASTER_FRAMES ---
    m.patch_bra(done_mode1);
    m.patch_bra(done_mode2);
    m.patch_bra(done_mode3);

    // Signal Slave SH-2 via COMM2 (`0x2000_4024`) = R11 + 1
    m.add_imm(11, 1);
    m.mov_l_imm(1, 0x2000_4024);
    m.mov_w_store(11, 1);
    // Also mirror Master frame counter into COMM1 (`0x2000_4022`) for 68k visibility
    m.mov_l_imm(1, 0x2000_4022);
    m.mov_w_store(11, 1);
    // Store SDRAM_MASTER_FRAMES (`0x2600_2010`)
    m.mov_l_imm(1, 0x2600_2010);
    m.mov_l_store(11, 1);

    // Flip FBCR.FS (`0x2000_410A`) = R11 & 1 (VBlank-synced double buffer flip!)
    m.mov(11, 0);
    m.and_r0_imm(1);
    m.mov_w_r0_store_disp(5, 9); // +0x0A FBCR

    // Wait for next VINT (poll SDRAM_MASTER_VINTS != R12; SLEEP between checks for high speed!)
    m.mov_l_imm(1, 0x2600_2014);
    let wait_vint = m.pc();
    m.mov_l_load(1, 0);
    m.cmp_eq(12, 0);
    let vint_arrived = m.emit_cond_placeholder(false); // BF -> arrived
    m.sleep();
    m.bra_to(wait_vint);
    m.nop();
    m.patch_cond_branch(vint_arrived);
    m.mov(0, 12);
    m.bra_to(master_frame_loop);
    m.nop();
    m.flush_literals();

    let m_off = (MASTER_ENTRY_PC - 0x0600_0000) as usize;
    sdram_img[m_off..m_off + m.buf.len()].copy_from_slice(&m.buf);

    // --- 7b. Slave SH-2 PWM ISR + Main Loop (0x0600_0A00) ---
    let mut s = Sh2Asm::new(SLAVE_ENTRY_PC);
    let jump_slave = s.emit_bra_placeholder();
    s.nop();

    // Slave PWM ISR (`vec 67`, VBR + 0x10C): clear PWM IRQ (`0x2000_401C`), feed stereo triangle
    // samples into PWMLCH (`0x2000_4034`) & PWMRCH (`0x2000_4036`), increment SDRAM_SLAVE_PWM_IRQS!
    let slave_pwm_isr = s.pc();
    s.push(0);
    s.push(1);
    s.push(2);
    s.mov_l_imm(0, 0x2000_401C);
    s.mov_w_store(0, 0); // Clear Slave PWM IRQ
    s.mov_l_imm(1, 0x2600_2024); // SDRAM_SLAVE_PWM_IRQS
    s.mov_l_load(1, 2);
    s.add_imm(2, 1);
    s.mov_l_store(2, 1);
    // Generate crisp alternating stereo 12-bit PWM pulse widths (`0x0320` vs `0x00E0` around center `0x0200`)
    s.mov(2, 0);
    s.tst_r0_imm(0x04); // Toggle every 4 PWM IRQs -> audible tone!
    let low_half = s.emit_cond_placeholder(true);
    s.mov_l_imm(0, 0x0320); // High pulse Left
    s.mov_l_imm(1, 0x02C0); // High pulse Right
    let write_pwm = s.emit_bra_placeholder();
    s.nop();
    s.patch_cond_branch(low_half);
    s.mov_l_imm(0, 0x00E0); // Low pulse Left
    s.mov_l_imm(1, 0x0140); // Low pulse Right
    s.patch_bra(write_pwm);
    s.mov_l_imm(2, 0x2000_4034); // PWMLCH
    s.mov_w_store(0, 2);
    s.add_imm(2, 2); // PWMRCH (0x2000_4036)
    s.mov_w_store(1, 2);
    s.pop(2);
    s.pop(1);
    s.pop(0);
    s.rte();
    s.nop();
    s.flush_literals();
    s.patch_bra(jump_slave);

    // slave_start:
    // 1. Set VBR = 0x0600_0000, enable Slave PWM IRQ (`0x2000_4000 = 0x8001`: FM=1, P=1)
    s.mov_l_imm(0, 0x0600_0000);
    s.ldc_vbr(0);
    s.mov_l_imm(8, 0x2000_4000);
    s.mov_l_imm(0, 0x8001); // FM=1, PWM IRQ enable
    s.mov_w_store(0, 8);
    // 2. Configure Dual-Channel 32X PWM: PWMCYCLE = 1047 (~22 kHz), PWMCTRL = 0x0405 (TM=4, RMD=1, LMD=1)
    s.mov_l_imm(1, 0x2000_4030);
    s.mov_l_imm(0, 0x0417); // PWMCYCLE = 1047
    s.mov_w_r0_store_disp(1, 1); // +0x32 PWMCYCLE
    s.mov_l_imm(0, 0x0405); // TM=4, RMD=01 (R), LMD=01 (L)
    s.mov_w_r0_store_disp(0, 1); // +0x30 PWMCTRL
                                 // Prime both FIFOs with initial centered pulse
    s.mov_l_imm(0, 0x0200);
    s.mov_w_r0_store_disp(4, 1); // +0x38 PWMMONO
                                 // Unmask SR.IMASK = 0
    s.mov_imm(0, 0);
    s.ldc_sr(0);

    // 3. Slave Frame Sync Loop: wait for COMM2 (`0x2000_4024`) to change, echo into COMM3
    //    (`0x2000_4026`), write Overwrite Image marker (`0x2402_0280`), increment SDRAM_SLAVE_HEARTBEAT!
    s.mov_imm(10, 0); // last seen COMM2
    let slave_loop = s.pc();
    s.mov_l_imm(1, 0x2000_4024); // COMM2
    s.mov_w_load(1, 0);
    s.extu_w(0, 0);
    s.cmp_eq(10, 0);
    let same_comm2 = s.emit_cond_placeholder(true);
    s.mov(0, 10);
    // Echo COMM2 -> COMM3 (`0x2000_4026`)
    s.mov_l_imm(1, 0x2000_4026);
    s.mov_w_store(10, 1);
    // Write a 2-byte Overwrite Image stamp (`0x001F`: zero byte ignored, 0x1F written!) at 0x2402_0280
    s.mov_l_imm(1, 0x2402_0280);
    s.mov_l_imm(0, 0x001F);
    s.mov_w_store(0, 1);
    // Increment SDRAM_SLAVE_HEARTBEAT (`0x2600_2020`)
    s.mov_l_imm(1, 0x2600_2020);
    s.mov_l_load(1, 0);
    s.add_imm(0, 1);
    s.mov_l_store(0, 1);
    s.patch_cond_branch(same_comm2);
    s.sleep();
    s.bra_to(slave_loop);
    s.nop();
    s.flush_literals();

    let s_off = (SLAVE_ENTRY_PC - 0x0600_0000) as usize;
    sdram_img[s_off..s_off + s.buf.len()].copy_from_slice(&s.buf);

    // --- 7c. Install Shared SH-2 Vector Table at SDRAM 0x0600_0000 ---
    put32(&mut sdram_img, 67 * 4, slave_pwm_isr); // Vec 67 (0x10C): PWM IRQ (Slave)
    put32(&mut sdram_img, 68 * 4, master_cmd_isr); // Vec 68 (0x110): CMD IRQ (Master)
    put32(&mut sdram_img, 70 * 4, master_vint_isr); // Vec 70 (0x118): VINT IRQ (Master)

    rom[SDRAM_IMAGE_ROM_OFF..SDRAM_IMAGE_ROM_OFF + SDRAM_IMAGE_SIZE].copy_from_slice(&sdram_img);

    // ---- 8. Compute Standard Mega Drive 16-bit ROM Checksum at 0x018E ----
    let mut sum = 0u16;
    let mut i = 0x200usize;
    while i + 1 < rom.len() {
        let w = u16::from_be_bytes([rom[i], rom[i + 1]]);
        sum = sum.wrapping_add(w);
        i += 2;
    }
    put16(&mut rom, 0x18E, sum);

    rom
}
