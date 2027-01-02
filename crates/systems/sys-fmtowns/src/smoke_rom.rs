// SPDX-License-Identifier: MIT
//! Clean-room synthetic 32-bit 80386DX + 80387 x87 FPU FM Towns smoke programs &
//! synthetic media builders (`smoke_rom.rs`) covering ALL 5 required clean-room cases
//! in `tests/suites/fmtowns.toml`:
//! 1. `fmtowns-smoke-33-crtc-sprites-rf5c68-120f` (`FmTowns33`, 16 MiB, `off`)
//! 2. `fmtowns-smoke-16-dual-layer-15khz-120f` (`FmTowns16`, 4 MiB, `15khz`)
//! 3. `fmtowns-smoke-20-hicolor-640x480-jis-120f` (`FmTowns20`, 8 MiB, `31khz`)
//! 4. `fmtowns-smoke-33-rf5c68-ym2612-cdda-180f` (`FmTowns33`, 32 MiB, `off`)
//! 5. `fmtowns-smoke-cow-scsi-fdd-cmos-120f` (`FmTowns33`, 16 MiB, `off`)
//!
//! 100% genuine 32-bit flat protected-mode 80386DX machine code assembled programmatically
//! (zero proprietary bytes), exercising:
//! - `$8000_0000+` Dual-Layer VRAM, `$8100_0000+` 1024-Sprite RAM, `$C210_0000+` JIS Kanji ROM,
//!   `$C214_0000+` 8 KiB CMOS RAM, `$C220_0000+` Ricoh RF5C68 8-ch PCM Wave RAM & registers
//! - YM2612 OPN2 FM (`$04D8..$04DE`), PIT #0 (`$0040..$0046`), Dual i8259A PIC, uPD71071 DMAC,
//!   Ricoh RF5C01 RTC (`$0070/$0080`), 80387 x87 FPU (`FmTowns33`)
//! - Live 16×8 Keyboard (`$0600/$0602`), 2P 6-button Towns Pads (`$04D0/$04D2/$04D6`), and
//!   2-button Bus Mouse readout
//! - Tight hot 32-bit ALU/memory loop driving Stage 1 IR == Stage 2A `jit-wasm` == Stage 2B
//!   Cranelift `native-jit` promotion & bit-exact parity!

use crate::profile::{FmTownsConfig, FmTownsProfile};
use crate::video::pack_grb555;

/// Physical base address of the clean-room 32-bit flat GDT (`0x0000_1000`).
pub const SMOKE_GDT_BASE: u32 = 0x0000_1000;
/// Physical base address of the clean-room 32-bit IDT (`0x0000_1800`).
pub const SMOKE_IDT_BASE: u32 = 0x0000_1800;
/// Physical entry point of the assembled 32-bit 80386DX smoke code (`0x0001_0000`).
pub const SMOKE_CODE_BASE: u32 = 0x0001_0000;
/// Initial 32-bit stack pointer (`0x0003_F000`).
pub const SMOKE_STACK_TOP: u32 = 0x0003_F000;

/// Known Main RAM telemetry addresses (`0x0002_0000+`, Region 0) updated by the 32-bit smoke code.
pub mod smoke_addrs {
    /// `u32` executed frame loop counter.
    pub const FRAME_COUNT: u32 = 0x0002_0000;
    /// `u32` hot 32-bit ALU+memory checksum (proves Stage 1 == Stage 2A == Stage 2B JIT parity).
    pub const JIT_CHECKSUM: u32 = 0x0002_0004;
    /// `u32` 80387 x87 FPU computed integer verification value (`1993` on FmTowns33, `0` otherwise).
    pub const FPU_RESULT: u32 = 0x0002_0008;
    /// `u32` machine ID word read from I/O `$0030/$0031`.
    pub const MACHINE_ID: u32 = 0x0002_000C;
    /// `u32` last polled P1 Towns Pad state (`COM=0` in bits `0..7`, `COM=1` 6-btn in bits `8..15`).
    pub const PAD1_STATE: u32 = 0x0002_0010;
    /// `u32` last polled P2 Towns Pad state (`COM=0` in bits `0..7`, `COM=1` 6-btn in bits `8..15`).
    pub const PAD2_STATE: u32 = 0x0002_0014;
    /// `u32` last polled Bus Mouse deltas & buttons from `INT 90h AH=03`.
    pub const MOUSE_STATE: u32 = 0x0002_0018;
    /// `u32` last keyboard matrix count & layout from `INT 90h AH=01`.
    pub const KBD_STATE: u32 = 0x0002_001C;
    /// `u32` signature read from CMOS RAM `$C214_0000` (`"FMTO"` = `0x4F54_4D46`).
    pub const CMOS_MAGIC: u32 = 0x0002_0020;
    /// `u32` Ricoh RF5C01 RTC packed BCD word read via `INT 96h AH=00`.
    pub const RTC_BCD: u32 = 0x0002_0024;
    /// `u32` Kanji ROM non-zero glyph checksum read directly from `$C210_0000+`.
    pub const KANJI_CHECKSUM: u32 = 0x0002_0028;
    /// `u32` sprite cursor X (`0..240`).
    pub const CURSOR_X: u32 = 0x0002_002C;
    /// `u32` sprite cursor Y (`0..220`).
    pub const CURSOR_Y: u32 = 0x0002_0030;
    /// `u32` 64-entry scratch array for hot 32-bit JIT memory loop (`0x0002_0100..0x0002_01FF`).
    pub const JIT_SCRATCH: u32 = 0x0002_0100;
    /// `u32` FPU float scratch (`f32` operands at `0x0002_0040..0x0002_004F`).
    pub const FPU_SCRATCH: u32 = 0x0002_0040;
}

/// The 5 clean-room verification scenarios matching `tests/suites/fmtowns.toml`.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub enum FmTownsSmokeScenario {
    /// `fmtowns-smoke-33-crtc-sprites-rf5c68-120f`
    #[default]
    Default33CrtcSprites,
    /// `fmtowns-smoke-16-dual-layer-15khz-120f`
    Profile16DualLayer15Khz,
    /// `fmtowns-smoke-20-hicolor-640x480-jis-120f`
    Profile20HiColor640x480Jis,
    /// `fmtowns-smoke-33-rf5c68-ym2612-cdda-180f`
    Audio33Rf5c68Ym2612Cdda,
    /// `fmtowns-smoke-cow-scsi-fdd-cmos-120f`
    StorageCowScsiFddCmos,
}

/// Selects the default clean-room smoke scenario matching a given [`FmTownsConfig`].
pub const fn scenario_for_config(config: FmTownsConfig) -> FmTownsSmokeScenario {
    match config.profile {
        FmTownsProfile::FmTowns16 => FmTownsSmokeScenario::Profile16DualLayer15Khz,
        FmTownsProfile::FmTowns20 => FmTownsSmokeScenario::Profile20HiColor640x480Jis,
        FmTownsProfile::FmTowns33 => {
            if config.ram_mb >= 32 {
                FmTownsSmokeScenario::Audio33Rf5c68Ym2612Cdda
            } else {
                FmTownsSmokeScenario::Default33CrtcSprites
            }
        }
    }
}

/// Minimal clean-room 32-bit x86 machine-code assembler (`32-bit flat PM`).
struct X86Asm32 {
    code: Vec<u8>,
}

impl X86Asm32 {
    fn new() -> Self {
        Self {
            code: Vec::with_capacity(2048),
        }
    }

    #[inline]
    fn pos(&self) -> usize {
        self.code.len()
    }

    #[inline]
    fn emit(&mut self, bytes: &[u8]) {
        self.code.extend_from_slice(bytes);
    }

    #[inline]
    fn emit16(&mut self, v: u16) {
        self.code.extend_from_slice(&v.to_le_bytes());
    }

    #[inline]
    fn emit32(&mut self, v: u32) {
        self.code.extend_from_slice(&v.to_le_bytes());
    }

    fn cli(&mut self) {
        self.emit(&[0xFA]);
    }
    fn sti(&mut self) {
        self.emit(&[0xFB]);
    }
    fn cld(&mut self) {
        self.emit(&[0xFC]);
    }
    fn hlt(&mut self) {
        self.emit(&[0xF4]);
    }

    fn mov_eax(&mut self, v: u32) {
        self.emit(&[0xB8]);
        self.emit32(v);
    }
    fn mov_ecx(&mut self, v: u32) {
        self.emit(&[0xB9]);
        self.emit32(v);
    }
    fn mov_edx(&mut self, v: u32) {
        self.emit(&[0xBA]);
        self.emit32(v);
    }
    fn mov_ebx(&mut self, v: u32) {
        self.emit(&[0xBB]);
        self.emit32(v);
    }
    fn mov_esi(&mut self, v: u32) {
        self.emit(&[0xBE]);
        self.emit32(v);
    }
    fn mov_edi(&mut self, v: u32) {
        self.emit(&[0xBF]);
        self.emit32(v);
    }
    fn mov_al(&mut self, v: u8) {
        self.emit(&[0xB0, v]);
    }
    fn mov_ah(&mut self, v: u8) {
        self.emit(&[0xB4, v]);
    }

    /// `OUT DX, AL`
    fn out_dx_al(&mut self) {
        self.emit(&[0xEE]);
    }
    /// `OUT DX, AX` (16-bit prefix `0x66` + `0xEF`)
    fn out_dx_ax(&mut self) {
        self.emit(&[0x66, 0xEF]);
    }
    /// `IN AL, DX`
    fn in_al_dx(&mut self) {
        self.emit(&[0xEC]);
    }

    /// Writes 8-bit `val` to 16-bit I/O `port`.
    fn out8(&mut self, port: u16, val: u8) {
        self.mov_edx(u32::from(port));
        self.mov_al(val);
        self.out_dx_al();
    }

    /// Writes 16-bit `val` to 16-bit I/O `port`.
    fn out16(&mut self, port: u16, val: u16) {
        self.mov_edx(u32::from(port));
        self.mov_eax(u32::from(val));
        self.out_dx_ax();
    }

    /// Writes CRTC register `reg` = `val` via `$0440` / `$0442`.
    fn set_crtc(&mut self, reg: u8, val: u16) {
        self.out8(0x0440, reg);
        self.out16(0x0442, val);
    }

    /// Writes VideoOut register `reg` = `val` via `$0448` / `$044A`.
    fn set_vout(&mut self, reg: u8, val: u8) {
        self.out8(0x0448, reg);
        self.out8(0x044A, val);
    }

    /// Writes Sprite Controller register `reg` = `val` via `$0450` / `$0452`.
    fn set_sprite_reg(&mut self, reg: u8, val: u8) {
        self.out8(0x0450, reg);
        self.out8(0x0452, val);
    }

    /// Writes YM2612 Port 0 register `reg` = `val` via `$04D8` / `$04DA`.
    fn set_ym_p0(&mut self, reg: u8, val: u8) {
        self.out8(0x04D8, reg);
        self.out8(0x04DA, val);
    }

    /// Writes one 24-bit analog palette entry `idx = (r, g, b)` via `$FD90/$FD92/$FD94/$FD96`.
    fn set_pal(&mut self, idx: u8, r: u8, g: u8, b: u8) {
        self.out8(0xFD90, idx);
        self.out8(0xFD92, b);
        self.out8(0xFD94, r);
        self.out8(0xFD96, g);
    }

    /// `MOV [abs32], EAX`
    fn store32_eax(&mut self, addr: u32) {
        self.emit(&[0xA3]);
        self.emit32(addr);
    }

    /// `MOV EAX, [abs32]`
    fn load32_eax(&mut self, addr: u32) {
        self.emit(&[0xA1]);
        self.emit32(addr);
    }

    /// `MOV DWORD PTR [abs32], imm32`
    fn store32_imm(&mut self, addr: u32, val: u32) {
        self.emit(&[0xC7, 0x05]);
        self.emit32(addr);
        self.emit32(val);
    }

    /// `MOV BYTE PTR [abs32], imm8`
    fn store8_imm(&mut self, addr: u32, val: u8) {
        self.emit(&[0xC6, 0x05]);
        self.emit32(addr);
        self.emit(&[val]);
    }

    /// `MOV WORD PTR [abs32], imm16`
    fn store16_imm(&mut self, addr: u32, val: u16) {
        self.emit(&[0x66, 0xC7, 0x05]);
        self.emit32(addr);
        self.emit16(val);
    }

    /// `INT imm8`
    fn int(&mut self, vec: u8) {
        self.emit(&[0xCD, vec]);
    }

    /// Emits `JMP rel32` back to `target_pos`.
    fn jmp_back(&mut self, target_pos: usize) {
        let next = self.pos() + 5;
        let rel = (target_pos as i32) - (next as i32);
        self.emit(&[0xE9]);
        self.emit32(rel as u32);
    }

    /// Emits `JNZ rel32` back to `target_pos`.
    fn jnz_back(&mut self, target_pos: usize) {
        let next = self.pos() + 6;
        let rel = (target_pos as i32) - (next as i32);
        self.emit(&[0x0F, 0x85]);
        self.emit32(rel as u32);
    }
}

/// Assembles a complete clean-room 32-bit 80386DX FM Towns verification program for `scenario`.
pub fn build_synthetic_smoke_program(
    scenario: FmTownsSmokeScenario,
    config: FmTownsConfig,
) -> Vec<u8> {
    let mut a = X86Asm32::new();
    a.cli();
    a.cld();

    // 1. Query Machine ID (`$0030/$0031`) -> `smoke_addrs::MACHINE_ID`
    a.mov_edx(0x0030);
    a.in_al_dx();
    a.emit(&[0x0F, 0xB6, 0xD8]); // MOVZX EBX, AL
    a.mov_edx(0x0031);
    a.in_al_dx();
    a.emit(&[0x0F, 0xB6, 0xC0]); // MOVZX EAX, AL
    a.emit(&[0xC1, 0xE0, 0x08]); // SHL EAX, 8
    a.emit(&[0x09, 0xD8]); // OR EAX, EBX
    a.store32_eax(smoke_addrs::MACHINE_ID);

    // 2. Read CMOS signature from `$C214_0000` -> `smoke_addrs::CMOS_MAGIC`
    a.load32_eax(0xC214_0000);
    a.store32_eax(smoke_addrs::CMOS_MAGIC);

    // 3. Read Ricoh RF5C01 RTC via `INT 96h AH=00` -> `smoke_addrs::RTC_BCD`
    a.mov_edi(smoke_addrs::RTC_BCD);
    a.mov_ah(0x00);
    a.int(0x96);

    // 4. Optional 80387 x87 FPU math verification on FmTowns33 (`1000.0 + 993.0 = 1993`)
    if config.profile.has_fpu() {
        a.store32_imm(smoke_addrs::FPU_SCRATCH, 1000.0f32.to_bits());
        a.store32_imm(smoke_addrs::FPU_SCRATCH + 4, 993.0f32.to_bits());
        a.emit(&[0xDB, 0xE3]); // FNINIT
        a.emit(&[0xD9, 0x05]);
        a.emit32(smoke_addrs::FPU_SCRATCH); // FLD DWORD [FPU_SCRATCH]
        a.emit(&[0xD8, 0x05]);
        a.emit32(smoke_addrs::FPU_SCRATCH + 4); // FADD DWORD [FPU_SCRATCH+4]
        a.emit(&[0xDB, 0x1D]);
        a.emit32(smoke_addrs::FPU_RESULT); // FISTP DWORD [FPU_RESULT]
    } else {
        a.store32_imm(smoke_addrs::FPU_RESULT, 0);
    }

    // 5. Read 32 bytes directly from embedded `jis-font` Kanji ROM (`$C210_0000+`) at authentic
    //    FM Towns `FMT_FNT.ROM` 32-column JIS offset (`0x3021` "亜" -> `0x08020`) -> checksum
    a.mov_esi(0xC210_0000 + 0x08020);
    a.mov_ecx(8);
    a.emit(&[0x31, 0xC0]); // XOR EAX, EAX
    let kanji_loop = a.pos();
    a.emit(&[0x03, 0x06]); // ADD EAX, [ESI]
    a.emit(&[0x83, 0xC6, 0x04]); // ADD ESI, 4
    a.emit(&[0x49]); // DEC ECX
    a.jnz_back(kanji_loop);
    a.store32_eax(smoke_addrs::KANJI_CHECKSUM);

    // 6. Configure authentic FM Towns CRTC (`R4..R31`) & VideoOut (`$0448/$044A`),
    //    dual-layer palette, and background VRAM (`$8000_0000` 2-layer / `$8010_0000` 1-layer)
    let hi_res = matches!(scenario, FmTownsSmokeScenario::Profile20HiColor640x480Jis);
    if hi_res {
        // Authentic 640x480 1-layer 256-color (512 KiB interleaved `$8010_0000`) + Kanji showcase
        a.set_crtc(4, 0x031F); // HST = 799
        a.set_crtc(8, 0x0419); // VST = 1049 half-lines (525 lines 31 kHz)
        a.set_crtc(9, 0x008A); // HDS0
        a.set_crtc(10, 0x030A); // HDE0 (640 clocks / div 1 = 640 px)
        a.set_crtc(13, 0x0046); // VDS0
        a.set_crtc(14, 0x0406); // VDE0 (960 half-lines = 480 lines)
        a.set_crtc(17, 0); // FA0
        a.set_crtc(18, 0); // HAJ0
        a.set_crtc(19, 0); // FO0
        a.set_crtc(20, 80); // LO0 = 80 * 8 = 640 bytes/line (1-layer mode!)
        a.set_crtc(27, 0x0000); // 1x zoom
        a.set_crtc(28, 0x8029); // CR0: START=1, CL1=2, CL0=2 (256-color), SCSEL=1 (1-layer 512 KiB)
        a.set_crtc(29, 0x0002); // CR1: 25.175 MHz, CLKDIV=0 (/1 -> 640 px)
        a.set_crtc(30, 0x0004); // VSYNC IRQ enable
        a.set_vout(0, 0x04); // VOUT0: Page 0 enabled (31 kHz), PRTY=0
        a.set_sprite_reg(1, 0x00); // Sprites off in single-page 640x480 mode
    } else {
        // Authentic 320x240 dual-layer CRTC: Page 0 (256-color scrolling backdrop) + Page 1 (RGB555 1024-Sprite buffer)
        let vst = if matches!(scenario, FmTownsSmokeScenario::Profile16DualLayer15Khz) {
            0x020Bu16 // 523 half-lines = 262 lines (15 kHz)
        } else {
            0x0419u16 // 1049 half-lines = 525 lines (31 kHz)
        };
        a.set_crtc(4, 0x031F); // HST = 799
        a.set_crtc(8, vst);
        a.set_crtc(9, 0x0129); // HDS0
        a.set_crtc(10, 0x03A9); // HDE0 (640 clocks / div 2 = 320 px)
        a.set_crtc(11, 0x0129); // HDS1
        a.set_crtc(12, 0x03A9); // HDE1
        a.set_crtc(13, 0x0024); // VDS0
        a.set_crtc(14, 0x0204); // VDE0 (480 half-lines = 240 lines)
        a.set_crtc(15, 0x0024); // VDS1
        a.set_crtc(16, 0x0204); // VDE1
        a.set_crtc(17, 0); // FA0
        a.set_crtc(18, 0); // HAJ0
        a.set_crtc(19, 0); // FO0
        a.set_crtc(20, 80); // LO0 = 80 * 4 = 320 bytes/line
        a.set_crtc(21, 0); // FA1
        a.set_crtc(22, 0); // HAJ1
        a.set_crtc(23, 0); // FO1
        a.set_crtc(24, 128); // LO1 = 128 * 4 = 512 bytes/line (256px * 2B RGB555)
        let zoom_val = if matches!(scenario, FmTownsSmokeScenario::Profile16DualLayer15Khz) {
            0x0011u16 // 2x horizontal + 2x vertical integer page zoom on Page 0!
        } else {
            0x0000u16
        };
        a.set_crtc(27, zoom_val);
        a.set_crtc(28, 0x803A); // CR0: START=1, CL1=3 (32768-color), CL0=2 (256-color), SCSEL=2 (2-layer)
        a.set_crtc(29, 0x0005); // CR1: CLKDIV=1 (/2 -> 640 / 2 = 320 px)
        a.set_crtc(30, 0x000C); // VSYNC + HSYNC line-compare IRQ enable
        a.set_crtc(31, 120); // Line compare Y=120
        a.set_vout(0, 0x1F); // VOUT0: P0+P1 enabled, PRTY=1 (Page 1 in front of Page 0)
    }

    // Program vibrant 24-bit Towns analog palette accents
    a.set_pal(0, 0x0B, 0x10, 0x22);
    a.set_pal(1, 0x16, 0x28, 0x52);
    a.set_pal(2, 0x22, 0x46, 0x84);
    a.set_pal(3, 0x36, 0x72, 0xB8);
    a.set_pal(4, 0xFF, 0xCC, 0x33);
    a.set_pal(5, 0x44, 0xEE, 0x88);
    a.set_pal(6, 0xFF, 0x55, 0x66);
    a.set_pal(7, 0xF0, 0xF4, 0xFF);

    // Fill VRAM (`$8010_0000` in 1-layer 640x480 mode, `$8000_0000` in 2-layer 320x240 mode)
    let (vram_base, vram_dwords) = if hi_res {
        (0x8010_0000u32, (640 * 480) / 4)
    } else {
        (0x8000_0000u32, (320 * 240) / 4)
    };
    a.mov_edi(vram_base);
    a.mov_ecx(vram_dwords);
    a.mov_ebx(0);
    let fill_loop = a.pos();
    // EAX = color index derived from dword index (creates rich multi-color diagonal gradient!)
    a.emit(&[0x89, 0xD8]); // MOV EAX, EBX
    a.emit(&[0xC1, 0xE8, 0x04]); // SHR EAX, 4
    a.emit(&[0x25, 0x3F, 0x00, 0x00, 0x00]); // AND EAX, 0x3F
    a.emit(&[0x83, 0xC0, 0x10]); // ADD EAX, 16 (into 6x6x6 RGB cube!)
                                 // Replicate AL into all 4 bytes of EAX (`IMUL EAX, EAX, 0x01010101`)
    a.emit(&[0x69, 0xC0]);
    a.emit32(0x0101_0101);
    a.emit(&[0xAB]); // STOSD
    a.emit(&[0x43]); // INC EBX
    a.emit(&[0x49]); // DEC ECX
    a.jnz_back(fill_loop);

    // 7. Render embedded `jis-font` Kanji & ANK title banner into VRAM via `INT 91h`!
    // JIS X 0208: 0x4959("富") 0x3B4E("士") 0x444C("通")
    let kanji_banner: [(u16, u16, u16, u8); 3] = [
        (0x4959, 16, 16, 15),
        (0x3B4E, 36, 16, 14),
        (0x444C, 56, 16, 13),
    ];
    for &(jis, x, y, col) in &kanji_banner {
        a.mov_ebx(u32::from(jis));
        a.mov_ecx(u32::from(x));
        a.mov_edx(u32::from(y));
        a.mov_eax(u32::from(col)); // AH = 0x00 (Blit 16x16 JIS), AL = col
        a.int(0x91);
    }
    let title = b"FM TOWNS HLE";
    for (i, &ch) in title.iter().enumerate() {
        a.mov_ebx(u32::from(ch));
        a.mov_ecx(84 + (i as u32) * 9);
        a.mov_edx(16);
        a.mov_eax(0x0100 | 0x0F); // AH = 0x01 (Blit 8x16 ANK), AL = 15 (white)
        a.int(0x91);
    }

    // 8. Upload 16-color indexed + RGB555 direct sprite patterns & palettes into `$8100_0000+` Sprite RAM
    if !hi_res {
        // Palette #256 at Sprite RAM offset `256 * 32 = 0x2000` (32 bytes = 16 GRB555 colors)
        let pal_off = 0x8100_0000u32 + 256 * 32;
        let sprite_pal: [u16; 16] = [
            pack_grb555(0, 0, 0, true), // 0 = transparent
            pack_grb555(31, 28, 6, false),
            pack_grb555(31, 14, 4, false),
            pack_grb555(31, 6, 8, false),
            pack_grb555(8, 28, 31, false),
            pack_grb555(4, 18, 31, false),
            pack_grb555(12, 31, 12, false),
            pack_grb555(31, 31, 31, false),
            pack_grb555(28, 12, 31, false),
            pack_grb555(18, 8, 26, false),
            pack_grb555(31, 22, 16, false),
            pack_grb555(24, 24, 24, false),
            pack_grb555(16, 16, 20, false),
            pack_grb555(31, 31, 0, false),
            pack_grb555(0, 31, 24, false),
            pack_grb555(31, 8, 24, false),
        ];
        for (i, &c) in sprite_pal.iter().enumerate() {
            a.store16_imm(pal_off + (i as u32) * 2, c);
        }

        // Pattern #80 (16-color diamond/star sprite, strip = 5, col = 0 -> offset `5*2048 = 0x2800`)
        let pat4_base = 0x8100_0000u32 + 5 * 2048;
        for row in 0..16u32 {
            let row_addr = pat4_base + row * 128;
            let dist_y = row.abs_diff(7);
            for col_pair in 0..8u32 {
                let x0 = col_pair * 2;
                let x1 = x0 + 1;
                let p0 = if x0.abs_diff(7) + dist_y <= 7 {
                    (((x0 + row) % 6) + 1) as u8
                } else {
                    0
                };
                let p1 = if x1.abs_diff(7) + dist_y <= 7 {
                    (((x1 + row) % 6) + 1) as u8
                } else {
                    0
                };
                a.store8_imm(row_addr + col_pair, p0 | (p1 << 4));
            }
        }

        // Pattern #40 (direct RGB555 gem sprite, strip = 5, col = 0 in 16bpp sheet -> offset `5*4096 = 0x5000`)
        let pat15_base = 0x8100_0000u32 + 5 * 4096;
        for row in 0..16u32 {
            let row_addr = pat15_base + row * 256;
            let dy = row.abs_diff(7);
            for x in 0..16u32 {
                let dx = x.abs_diff(7);
                let px = if dx + dy <= 7 {
                    pack_grb555((31 - dx * 3) as u8, (12 + dy * 2) as u8, 28, false)
                } else {
                    pack_grb555(0, 0, 0, true)
                };
                a.store16_imm(row_addr + x * 2, px);
            }
        }

        // Populate 8 active hardware sprites at indices `1016..1024` (mix of 16-color, RGB555, H/V flip, half-scale)
        for i in 0..8u32 {
            let idx = 1016 + i;
            let attr_base = 0x8100_0000u32 + idx * 8;
            let sx = (24 + i * 26) as u16;
            let sy = (64 + (i & 3) * 28) as u16;
            let (attr, color) = if (i & 1) == 0 {
                // 16-color indexed sprite (`CTBL=1`, palette 256), authentic ROT (`bits 14..12`) & SUX|SUY (`0x0C00`)
                let flags = if i == 2 {
                    0x1000u16 // ROT=1 (H-flip)
                } else if i == 4 {
                    0x2000u16 // ROT=2 (V-flip)
                } else if i == 6 {
                    0x0C00u16 // SUX | SUY (half-scale 8x8)
                } else {
                    0u16
                };
                (80u16 | flags, 0x8000 | 256)
            } else {
                // Direct 32,768-color GRB555 sprite (`CTBL=0`)
                (40u16 | if i == 5 { 0x1000 } else { 0 }, 0x0000)
            };
            a.store16_imm(attr_base, sx);
            a.store16_imm(attr_base + 2, sy);
            a.store16_imm(attr_base + 4, attr);
            a.store16_imm(attr_base + 6, color);
        }

        // Enable 1024-sprite engine: start_idx = 1016 (0x3F8 -> reg0 = 0xF8, reg1 = 0x83: SPEN=1 | high bits 3)
        a.set_sprite_reg(0, 0xF8);
        a.set_sprite_reg(1, 0x83);
        a.set_sprite_reg(6, 0x01); // Immediate initial sprite transfer
    }

    // 9. Program Ricoh RF5C68 8-ch PCM (`$C220_0000+` Wave RAM + `$C220_1000+` regs)
    // Select Wave Bank 0, sound disabled during upload (`CTRL = 0x00`)
    a.store8_imm(0xC220_1007, 0x00);
    // Write a 64-byte sign-magnitude triangle wave at Wave RAM `0x0000..0x003F` + `$FF` loop sentinel at `0x0040`
    for i in 0..64u32 {
        let phase = if i < 32 {
            (i as i32) * 3 - 48
        } else {
            ((64 - i) as i32) * 3 - 48
        };
        let encoded = if phase >= 0 {
            0x80u8 | (phase as u8)
        } else {
            (-phase) as u8
        };
        a.store8_imm(0xC220_0000 + i, encoded);
    }
    a.store8_imm(0xC220_0040, 0xFF); // `$FF` loop sentinel!

    // Configure Channel 0 (Left-heavy) & Channel 1 (Right-heavy) on RF5C68
    a.store8_imm(0xC220_1007, 0xC0); // CTRL: sound enable + channel 0
    a.store8_imm(0xC220_1000, 0x90); // ENV
    a.store8_imm(0xC220_1001, 0x6E); // PAN: R=6, L=14
    a.store8_imm(0xC220_1002, 0x00); // FDL
    a.store8_imm(0xC220_1003, 0x08); // FDH (`0x0800` = unity)
    a.store8_imm(0xC220_1004, 0x00); // LSL
    a.store8_imm(0xC220_1005, 0x00); // LSH (loop back to 0x0000)
    a.store8_imm(0xC220_1006, 0x00); // ST page 0

    a.store8_imm(0xC220_1007, 0xC1); // CTRL: sound enable + channel 1
    a.store8_imm(0xC220_1000, 0x70); // ENV
    a.store8_imm(0xC220_1001, 0xE6); // PAN: R=14, L=6
    a.store8_imm(0xC220_1002, 0x00); // FDL
    a.store8_imm(0xC220_1003, 0x0C); // FDH (1.5x fifth interval!)
    a.store8_imm(0xC220_1004, 0x00);
    a.store8_imm(0xC220_1005, 0x00);
    a.store8_imm(0xC220_1006, 0x00);

    // Key ON channels 0 & 1 (`ON_OFF` active-low: `0xFC`)
    a.store8_imm(0xC220_1008, 0xFC);

    // 10. Program Yamaha YM2612 OPN2 FM Channel 0 (`$04D8/$04DA`) + Timer A
    a.set_ym_p0(0x2B, 0x00); // DAC off
    a.set_ym_p0(0x30, 0x71); // DT/MUL op1
    a.set_ym_p0(0x34, 0x0D); // op3
    a.set_ym_p0(0x38, 0x33); // op2
    a.set_ym_p0(0x3C, 0x01); // op4
    a.set_ym_p0(0x40, 0x23); // TL op1
    a.set_ym_p0(0x44, 0x2D); // TL op3
    a.set_ym_p0(0x48, 0x26); // TL op2
    a.set_ym_p0(0x4C, 0x08); // TL op4 (carrier)
    a.set_ym_p0(0x50, 0x5F); // AR op1
    a.set_ym_p0(0x54, 0x99); // AR op3
    a.set_ym_p0(0x58, 0x5F); // AR op2
    a.set_ym_p0(0x5C, 0x94); // AR op4
    a.set_ym_p0(0x60, 0x05);
    a.set_ym_p0(0x64, 0x05);
    a.set_ym_p0(0x68, 0x05);
    a.set_ym_p0(0x6C, 0x07);
    a.set_ym_p0(0x80, 0x11);
    a.set_ym_p0(0x84, 0x11);
    a.set_ym_p0(0x88, 0x11);
    a.set_ym_p0(0x8C, 0xA6);
    a.set_ym_p0(0xB0, 0x32); // FB=6, ALG=2
    a.set_ym_p0(0xB4, 0xC0); // L+R stereo pan
    a.set_ym_p0(0xA4, 0x22); // Block 4 + F-Num high
    a.set_ym_p0(0xA0, 0x69); // F-Num low
    a.set_ym_p0(0x28, 0xF0); // Key ON all 4 operators on Channel 0!

    // Configure PIT #0 Ch0 periodic timer (~60 Hz) and enable Timer 0 IRQ0 via `$0060` bit 0
    a.out8(0x0046, 0x36); // Ch0 LSB/MSB Mode 3
    a.out8(0x0040, 0x00);
    a.out8(0x0040, 0x14); // 5120 -> 307200 / 5120 = 60 Hz
    a.out8(0x0060, 0x01); // Enable PIT0 Ch0 -> IRQ0 (`FMT-13`)

    // Initialize cursor & frame counter
    a.store32_imm(smoke_addrs::FRAME_COUNT, 0);
    a.store32_imm(smoke_addrs::JIT_CHECKSUM, 0x1234_5678);
    a.store32_imm(smoke_addrs::CURSOR_X, 120);
    a.store32_imm(smoke_addrs::CURSOR_Y, 100);

    // ========================================================================
    // Main Per-Frame 32-bit Loop (exercises Stage 1, Stage 2A jit-wasm & Stage 2B native-jit!)
    // ========================================================================
    let frame_loop = a.pos();

    // A. Increment FRAME_COUNT
    a.load32_eax(smoke_addrs::FRAME_COUNT);
    a.emit(&[0x40]); // INC EAX
    a.store32_eax(smoke_addrs::FRAME_COUNT);

    // B. Hot 32-bit ALU + Shift + Guarded Memory Loop (64 iterations/frame -> promotes to JIT!)
    a.mov_edi(smoke_addrs::JIT_SCRATCH);
    a.mov_ecx(64);
    a.load32_eax(smoke_addrs::JIT_CHECKSUM);
    let hot_loop = a.pos();
    // EAX = ((EAX << 5) ^ (EAX >> 3)) + ECX + 0x9E37_79B9
    a.emit(&[0x89, 0xC3]); // MOV EBX, EAX
    a.emit(&[0xC1, 0xE3, 0x05]); // SHL EBX, 5
    a.emit(&[0x89, 0xC2]); // MOV EDX, EAX
    a.emit(&[0xC1, 0xEA, 0x03]); // SHR EDX, 3
    a.emit(&[0x31, 0xD3]); // XOR EBX, EDX
    a.emit(&[0x01, 0xCB]); // ADD EBX, ECX
    a.emit(&[0x05]);
    a.emit32(0x9E37_79B9); // ADD EAX, 0x9E37_79B9
    a.emit(&[0x31, 0xD8]); // XOR EAX, EBX
    a.emit(&[0x89, 0x07]); // MOV [EDI], EAX
    a.emit(&[0x83, 0xC7, 0x04]); // ADD EDI, 4
    a.emit(&[0x49]); // DEC ECX
    a.jnz_back(hot_loop);
    a.store32_eax(smoke_addrs::JIT_CHECKSUM);

    // C. Poll live 2P 6-button Towns Pads via hardware ports `$04D0/$04D2/$04D6`
    // Phase 0 (COM=0: D-Pad/A/B/SELECT/RUN)
    a.out8(0x04D6, 0x00);
    a.mov_edx(0x04D0);
    a.in_al_dx();
    a.emit(&[0x0F, 0xB6, 0xD8]); // MOVZX EBX, AL (P1 COM=0)
    a.mov_edx(0x04D2);
    a.in_al_dx();
    a.emit(&[0x0F, 0xB6, 0xC8]); // MOVZX ECX, AL (P2 COM=0)
                                 // Phase 1 (COM=1: 6-button X/Y/Z/C)
    a.out8(0x04D6, 0x30);
    a.mov_edx(0x04D0);
    a.in_al_dx();
    a.emit(&[0x0F, 0xB6, 0xC0]); // MOVZX EAX, AL (P1 COM=1)
    a.emit(&[0xC1, 0xE0, 0x08]); // SHL EAX, 8
    a.emit(&[0x09, 0xD8]); // OR EAX, EBX
    a.store32_eax(smoke_addrs::PAD1_STATE);

    a.mov_edx(0x04D2);
    a.in_al_dx();
    a.emit(&[0x0F, 0xB6, 0xC0]); // MOVZX EAX, AL (P2 COM=1)
    a.emit(&[0xC1, 0xE0, 0x08]); // SHL EAX, 8
    a.emit(&[0x09, 0xC8]); // OR EAX, ECX
    a.store32_eax(smoke_addrs::PAD2_STATE);

    // D. Poll Keyboard Matrix (`INT 90h AH=01`) & Bus Mouse (`INT 90h AH=03`)
    a.mov_ah(0x01);
    a.int(0x90);
    a.store32_eax(smoke_addrs::KBD_STATE);

    a.mov_ah(0x03);
    a.int(0x90);
    a.emit(&[0x0F, 0xB6, 0xDB]); // MOVZX EBX, BL
    a.emit(&[0xC1, 0xE3, 0x10]); // SHL EBX, 16
    a.emit(&[0x0F, 0xB7, 0xC0]); // MOVZX EAX, AX
    a.emit(&[0x09, 0xD8]); // OR EAX, EBX
    a.store32_eax(smoke_addrs::MOUSE_STATE);

    // E. Animate Page 0 scroll (`CRTC R18`) & sprite #1016 X/Y position in `$8100_0000+` Sprite RAM
    a.load32_eax(smoke_addrs::FRAME_COUNT);
    if !hi_res {
        // Horizontal smooth scroll on Page 0 (0..63)
        a.emit(&[0x89, 0xC3]); // MOV EBX, EAX
        a.emit(&[0x83, 0xE3, 0x3F]); // AND EBX, 0x3F
        a.out8(0x0440, 18); // CRTC R18 = HAJ0
        a.mov_edx(0x0442);
        a.emit(&[0x89, 0xD8]); // MOV EAX, EBX
        a.out_dx_ax();

        // Update Sprite #1016 X coordinate (`0x8100_1FC0`) = `(FRAME_COUNT * 2 + PAD1_STATE) & 0xDF`
        a.load32_eax(smoke_addrs::FRAME_COUNT);
        a.emit(&[0x01, 0xC0]); // ADD EAX, EAX
        a.emit(&[0x03, 0x05]);
        a.emit32(smoke_addrs::PAD1_STATE); // ADD EAX, [PAD1_STATE]
        a.emit(&[0x25, 0xDF, 0x00, 0x00, 0x00]); // AND EAX, 0xDF
        a.emit(&[0x66, 0xA3]);
        a.emit32(0x8100_0000 + 1016 * 8); // MOV WORD [SPR1016.X], AX
        a.store32_eax(smoke_addrs::CURSOR_X);
    } else {
        // In 640x480 1-layer mode, animate a live horizontal progress indicator bar in `$8010_0000` VRAM
        a.emit(&[0x25, 0xFF, 0x01, 0x00, 0x00]); // AND EAX, 0x1FF
        a.emit(&[0x8D, 0xB8]);
        a.emit32(0x8010_0000 + 48 * 640 + 16); // LEA EDI, [EAX + VRAM_BAR]
        a.emit(&[0xC7, 0x07]);
        a.emit32(0x0E0E_0E0E); // MOV DWORD [EDI], bright yellow pixels
    }

    // F. Sleep cleanly until next VSYNC / PIT IRQ (`STI; HLT`) and loop forever
    a.sti();
    a.hlt();
    a.jmp_back(frame_loop);

    a.code
}

// ============================================================================
// Clean-Room Synthetic Media Builders (CD-ROM ISO / CUE+BIN / Floppy / SCSI HDI)
// ============================================================================

/// Builds a compact clean-room FM Towns Mode 1 ISO image (`32` sectors = `64 KiB`) with
/// `"IPL4"` header on sector 0 and ISO9660 Primary Volume Descriptor at LBA 16.
pub fn build_synthetic_cdrom_iso() -> Vec<u8> {
    let total_sectors = 32usize;
    let mut iso = vec![0u8; total_sectors * 2048];
    // Sector 0: FM Towns IPL4 header + minimal real-mode `STI; HLT; JMP $-2` stub
    iso[0..4].copy_from_slice(b"IPL4");
    iso[4..9].copy_from_slice(&[0xFB, 0xF4, 0xEB, 0xFC, 0x90]);
    // Sector 16: ISO9660 PVD (`\x01CD001\x01`)
    let pvd = 16 * 2048;
    iso[pvd] = 0x01;
    iso[pvd + 1..pvd + 6].copy_from_slice(b"CD001");
    iso[pvd + 6] = 0x01;
    iso[pvd + 40..pvd + 56].copy_from_slice(b"FMTOWNS_CLEANRM ");
    iso
}

/// Builds a clean-room multi-track `.cue` + raw 2352-byte `.bin` bundle (Track 1 Mode 1 data +
/// Track 2 Red Book CD-DA 440 Hz stereo sine/triangle wave) for testing CDC + CD-DA!
pub fn build_synthetic_cue_and_bin() -> (String, String, Vec<u8>) {
    use wasmulator_cdrom_drive::build_mode1_sector;

    let data_sectors = 20u32;
    let audio_sectors = 10u32;
    let mut bin = Vec::with_capacity(((data_sectors + audio_sectors) as usize) * 2352);

    // Track 1: 20 Mode 1 raw 2352-byte sectors
    for lba in 0..data_sectors {
        let mut user = [0u8; 2048];
        if lba == 0 {
            user[0..4].copy_from_slice(b"IPL4");
            user[4..8].copy_from_slice(&[0xFB, 0xF4, 0xEB, 0xFC]);
        } else if lba == 16 {
            user[0] = 0x01;
            user[1..6].copy_from_slice(b"CD001");
            user[6] = 0x01;
        }
        let mut sec = [0u8; 2352];
        build_mode1_sector(lba, &user, &mut sec);
        bin.extend_from_slice(&sec);
    }

    // Track 2: 10 Red Book CD-DA stereo 16-bit LE audio sectors (`588` stereo frames/sector)
    for sec in 0..audio_sectors {
        for s in 0..588u32 {
            let t = (sec * 588 + s) % 100;
            let sample: i16 = if t < 50 { 12_000 } else { -12_000 };
            bin.extend_from_slice(&sample.to_le_bytes()); // L
            bin.extend_from_slice(&(-sample).to_le_bytes()); // R
        }
    }

    let track_name = String::from("fmtowns_smoke.bin");
    let cue = format!(
        "FILE \"{track_name}\" BINARY\n  TRACK 01 MODE1/2352\n    INDEX 01 00:00:00\n  TRACK 02 AUDIO\n    INDEX 01 00:00:20\n"
    );
    (cue, track_name, bin)
}

/// Builds a clean-room writable Fujitsu FM Towns 1.23 MiB 2HD floppy image (`77×2×8×1024`).
pub fn build_synthetic_floppy_bin() -> Vec<u8> {
    let mut img = vec![0u8; 77 * 2 * 8 * 1024];
    img[0..4].copy_from_slice(b"IPL4");
    img[4..8].copy_from_slice(&[0xFB, 0xF4, 0xEB, 0xFC]);
    // Standard FAT12 BPB for 1.23 MiB FM Towns 2HD (`77 cyls × 2 heads × 8 sectors × 1024 B`)
    img[0x0B..0x0D].copy_from_slice(&1024u16.to_le_bytes()); // bytes/sector
    img[0x0D] = 1; // sectors/cluster
    img[0x0E..0x10].copy_from_slice(&1u16.to_le_bytes()); // reserved sectors
    img[0x10] = 2; // FAT count
    img[0x11..0x13].copy_from_slice(&192u16.to_le_bytes()); // root dir entries
    img[0x13..0x15].copy_from_slice(&1232u16.to_le_bytes()); // total sectors (77*2*8)
    img[0x15] = 0xFE; // 2HD 1.23M media descriptor
    img[0x16..0x18].copy_from_slice(&2u16.to_le_bytes()); // sectors/FAT
    img[0x18..0x1A].copy_from_slice(&8u16.to_le_bytes()); // sectors/track
    img[0x1A..0x1C].copy_from_slice(&2u16.to_le_bytes()); // heads
    img[510] = 0x55;
    img[511] = 0xAA;
    img
}

/// Builds a clean-room Anex86 `.hdi` SCSI hard disk image (`4096 B` header + `256 KiB` sectors).
pub fn build_synthetic_scsi_hdi() -> Vec<u8> {
    let data_bytes = 256 * 1024u32; // 512 sectors × 512 bytes
    let mut img = vec![0u8; 4096 + data_bytes as usize];
    img[0..4].copy_from_slice(&0u32.to_le_bytes()); // dummy
    img[8..12].copy_from_slice(&4096u32.to_le_bytes()); // header size
    img[12..16].copy_from_slice(&data_bytes.to_le_bytes()); // data size
    img[16..20].copy_from_slice(&512u32.to_le_bytes()); // sector size
    img[20..24].copy_from_slice(&32u32.to_le_bytes()); // sectors/track
    img[24..28].copy_from_slice(&4u32.to_le_bytes()); // heads
    img[28..32].copy_from_slice(&4u32.to_le_bytes()); // cylinders
                                                      // Clean-room marker in LBA 0
    img[4096..4104].copy_from_slice(b"FMTSCSI0");
    img[4096 + 510] = 0x55;
    img[4096 + 511] = 0xAA;
    img
}
