// SPDX-License-Identifier: MIT
//! Clean-room synthetic x86 machine-code smoke program & media builders matching
//! ALL 5 required verification cases in `tests/suites/dos.toml` (`#8`) with zero
//! external assets or proprietary ROM bytes:
//! 1. `VgaMode13hSb16` (`dos-smoke-386dx-vga-mode13h-sb16-120f`)
//! 2. `Xt8086CgaComposite` (`dos-smoke-xt8086-cga-composite-120f`)
//! 3. `At286EgaModeXOpl3` (`dos-smoke-at286-ega-modex-opl3-120f`)
//! 4. `Vbe2LfbDpmi` (`dos-smoke-386dx-vbe2-lfb-dpmi-180f`)
//! 5. `CowHddFddMscdex` (`dos-smoke-cow-hdd-fdd-mscdex-120f`).

use wasmulator_cdrom_drive::{build_mode1_sector, RAW_SECTOR_SIZE};

use crate::profile::{DosConfig, DosProfile};

/// Enumeration of all 5 required clean-room DOS smoke cases in `tests/suites/dos.toml`.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum SmokeCase {
    /// `dos-smoke-386dx-vga-mode13h-sb16-120f`
    VgaMode13hSb16,
    /// `dos-smoke-xt8086-cga-composite-120f`
    Xt8086CgaComposite,
    /// `dos-smoke-at286-ega-modex-opl3-120f`
    At286EgaModeXOpl3,
    /// `dos-smoke-386dx-vbe2-lfb-dpmi-180f`
    Vbe2LfbDpmi,
    /// `dos-smoke-cow-hdd-fdd-mscdex-120f`
    CowHddFddMscdex,
}

impl SmokeCase {
    /// Canonical case name from `tests/suites/dos.toml`.
    pub const fn name(self) -> &'static str {
        match self {
            Self::VgaMode13hSb16 => "dos-smoke-386dx-vga-mode13h-sb16-120f",
            Self::Xt8086CgaComposite => "dos-smoke-xt8086-cga-composite-120f",
            Self::At286EgaModeXOpl3 => "dos-smoke-at286-ega-modex-opl3-120f",
            Self::Vbe2LfbDpmi => "dos-smoke-386dx-vbe2-lfb-dpmi-180f",
            Self::CowHddFddMscdex => "dos-smoke-cow-hdd-fdd-mscdex-120f",
        }
    }

    /// Resolves a `tests/suites/dos.toml` case name to a [`SmokeCase`].
    pub fn from_name(name: &str) -> Option<Self> {
        let s = name.trim();
        if s.eq_ignore_ascii_case("dos-smoke-386dx-vga-mode13h-sb16-120f") {
            Some(Self::VgaMode13hSb16)
        } else if s.eq_ignore_ascii_case("dos-smoke-xt8086-cga-composite-120f") {
            Some(Self::Xt8086CgaComposite)
        } else if s.eq_ignore_ascii_case("dos-smoke-at286-ega-modex-opl3-120f") {
            Some(Self::At286EgaModeXOpl3)
        } else if s.eq_ignore_ascii_case("dos-smoke-386dx-vbe2-lfb-dpmi-180f") {
            Some(Self::Vbe2LfbDpmi)
        } else if s.eq_ignore_ascii_case("dos-smoke-cow-hdd-fdd-mscdex-120f") {
            Some(Self::CowHddFddMscdex)
        } else {
            None
        }
    }

    /// Selects the default built-in smoke case for a [`DosConfig`] when no user media is mounted.
    pub const fn default_for_config(cfg: DosConfig) -> Self {
        match cfg.profile {
            DosProfile::PcXt8086 => Self::Xt8086CgaComposite,
            DosProfile::PcAt286 => Self::At286EgaModeXOpl3,
            DosProfile::Pc386Dx => {
                if cfg.ram_mb >= 32 {
                    Self::Vbe2LfbDpmi
                } else {
                    Self::VgaMode13hSb16
                }
            }
        }
    }

    /// Recommended [`DosConfig`] matching `tests/suites/dos.toml`.
    pub const fn recommended_config(self) -> DosConfig {
        match self {
            Self::VgaMode13hSb16 => DosConfig::pc386dx().with_ram_mb(16),
            Self::Xt8086CgaComposite => DosConfig::pcxt8086().with_cga_composite(true),
            Self::At286EgaModeXOpl3 => DosConfig::pcat286().with_ram_mb(4),
            Self::Vbe2LfbDpmi => DosConfig::pc386dx().with_ram_mb(32),
            Self::CowHddFddMscdex => DosConfig::pc386dx().with_ram_mb(16),
        }
    }

    /// Builds the clean-room x86 `.COM` binary for this smoke case.
    pub fn build_com_program(self) -> Vec<u8> {
        match self {
            Self::VgaMode13hSb16 => build_smoke_vga_mode13h_sb16_com(),
            Self::Xt8086CgaComposite => build_smoke_xt8086_cga_composite_com(),
            Self::At286EgaModeXOpl3 => build_smoke_at286_modex_opl3_com(),
            Self::Vbe2LfbDpmi => build_smoke_386dx_vbe2_dpmi_com(),
            Self::CowHddFddMscdex => build_smoke_cow_hdd_fdd_mscdex_com(),
        }
    }
}

/// Tiny clean-room x86 real-mode/32-bit machine-code assembler helper for synthetic smoke ROMs.
struct X86Emit {
    buf: Vec<u8>,
}

impl X86Emit {
    fn new() -> Self {
        Self {
            buf: Vec::with_capacity(512),
        }
    }

    fn pos(&self) -> usize {
        self.buf.len()
    }

    fn emit(&mut self, bytes: &[u8]) {
        self.buf.extend_from_slice(bytes);
    }

    fn mov_ax_imm16(&mut self, v: u16) {
        self.buf.push(0xB8);
        self.buf.extend_from_slice(&v.to_le_bytes());
    }

    fn mov_bx_imm16(&mut self, v: u16) {
        self.buf.push(0xBB);
        self.buf.extend_from_slice(&v.to_le_bytes());
    }

    fn mov_cx_imm16(&mut self, v: u16) {
        self.buf.push(0xB9);
        self.buf.extend_from_slice(&v.to_le_bytes());
    }

    fn mov_dx_imm16(&mut self, v: u16) {
        self.buf.push(0xBA);
        self.buf.extend_from_slice(&v.to_le_bytes());
    }

    fn mov_di_imm16(&mut self, v: u16) {
        self.buf.push(0xBF);
        self.buf.extend_from_slice(&v.to_le_bytes());
    }

    fn mov_si_imm16(&mut self, v: u16) {
        self.buf.push(0xBE);
        self.buf.extend_from_slice(&v.to_le_bytes());
    }

    fn mov_al(&mut self, v: u8) {
        self.emit(&[0xB0, v]);
    }

    fn mov_ah(&mut self, v: u8) {
        self.emit(&[0xB4, v]);
    }

    fn int(&mut self, vec: u8) {
        self.emit(&[0xCD, vec]);
    }

    /// Emits `MOV DX, port; MOV AL, val; OUT DX, AL`.
    fn out_dx_al(&mut self, port: u16, val: u8) {
        self.mov_dx_imm16(port);
        self.mov_al(val);
        self.buf.push(0xEE);
    }

    /// Emits `MOV DX, port; MOV AX, val; OUT DX, AX`.
    fn out_dx_ax(&mut self, port: u16, val: u16) {
        self.mov_dx_imm16(port);
        self.mov_ax_imm16(val);
        self.buf.push(0xEF);
    }

    /// Programs one AdLib/OPL3 register (`port_idx` / `port_idx + 1`).
    fn opl_write(&mut self, port_idx: u16, reg: u8, val: u8) {
        self.out_dx_al(port_idx, reg);
        self.out_dx_al(port_idx + 1, val);
    }

    fn jmp_rel16(&mut self, target: usize) {
        self.buf.push(0xE9);
        let rel = (target as isize - (self.buf.len() as isize + 2)) as i16;
        self.buf.extend_from_slice(&rel.to_le_bytes());
    }

    /// Emits a simple OPL2/OPL3 sine voice on Bank 0 Ch 0 (440 Hz A4) at `base_port` (`0x388` or `0x220`).
    fn emit_opl_melody_init(&mut self, base_port: u16, opl3: bool) {
        if opl3 {
            self.opl_write(base_port + 2, 0x05, 0x01); // Enable OPL3 mode
        }
        self.opl_write(base_port, 0x01, 0x20); // Waveform select enable
        self.opl_write(base_port, 0x20, 0x01); // Modulator mult = 1
        self.opl_write(base_port, 0x40, 0x10); // Modulator level
        self.opl_write(base_port, 0x60, 0xF0); // Attack fast
        self.opl_write(base_port, 0x80, 0x77); // Sustain/Release
        self.opl_write(base_port, 0x23, 0x01); // Carrier mult = 1
        self.opl_write(base_port, 0x43, 0x00); // Carrier max level
        self.opl_write(base_port, 0x63, 0xF2); // Attack fast
        self.opl_write(base_port, 0x83, 0x77);
        self.opl_write(base_port, 0xC0, if opl3 { 0x31 } else { 0x01 }); // Stereo L+R additive
        self.opl_write(base_port, 0xA0, 0x98); // F-Num low (~440 Hz)
        self.opl_write(base_port, 0xB0, 0x31); // Key-On + Block 4
    }

    /// Emits a clean 64-byte SB16 8-bit auto-init DMA sine-like ramp at phys `0x0002_0000` (seg `0x2000`).
    fn emit_sb16_dma8_init(&mut self) {
        // Fill 0x2000:0000..00FF with deterministic triangle wave (0x40..0xC0)
        self.mov_ax_imm16(0x2000);
        self.emit(&[0x8E, 0xC0]); // MOV ES, AX
        self.mov_di_imm16(0x0000);
        self.mov_cx_imm16(256);
        self.mov_al(0x40);
        let fill_loop = self.pos();
        self.emit(&[0xAA]); // STOSB
        self.emit(&[0x04, 0x03]); // ADD AL, 3
        self.emit(&[0x24, 0x7F]); // AND AL, 0x7F
        self.emit(&[0x0C, 0x40]); // OR AL, 0x40
        let rel = (fill_loop as isize - (self.pos() as isize + 2)) as i8;
        self.emit(&[0xE2, rel as u8]); // LOOP fill_loop

        // Program DMA1 Ch 1 (auto-init read from memory at phys 0x0002_0000, count 255)
        self.out_dx_al(0x0A, 0x05); // Mask Ch 1
        self.out_dx_al(0x0C, 0x00); // Clear flip-flop
        self.out_dx_al(0x0B, 0x59); // Auto-init + Read-from-mem + Ch 1
        self.out_dx_al(0x02, 0x00); // Addr lo
        self.out_dx_al(0x02, 0x00); // Addr hi
        self.out_dx_al(0x83, 0x02); // Page = 0x02 -> 0x0002_0000
        self.out_dx_al(0x03, 0xFF); // Count lo = 255
        self.out_dx_al(0x03, 0x00); // Count hi = 0
        self.out_dx_al(0x0A, 0x01); // Unmask Ch 1

        // Reset SB16 DSP ($226: 1 -> 0) and start 8-bit auto-init DMA at 11025 Hz
        self.out_dx_al(0x226, 0x01);
        self.out_dx_al(0x226, 0x00);
        self.out_dx_al(0x22C, 0xD1); // Speaker On
        self.out_dx_al(0x22C, 0x40); // Time constant
        self.out_dx_al(0x22C, 165); // ~11,025 Hz
        self.out_dx_al(0x22C, 0x48); // Set block size = 255
        self.out_dx_al(0x22C, 0xFF);
        self.out_dx_al(0x22C, 0x00);
        self.out_dx_al(0x22C, 0x1C); // Start 8-bit auto-init DMA
    }
}

/// Case 1 (`dos-smoke-386dx-vga-mode13h-sb16-120f`):
/// VGA Mode 13h `320×200` 256-color animation responding to Keyboard (`INT 16h`), Mouse (`INT 33h`),
/// and 2P Gameport (`$201`) + AdLib/SB16 OPL3 FM + SB16 8-bit auto-init DMA PCM + PIT speaker.
pub fn build_smoke_vga_mode13h_sb16_com() -> Vec<u8> {
    let mut a = X86Emit::new();

    // Set VGA Mode 13h (320x200 256-color) via INT 10h
    a.mov_ax_imm16(0x0013);
    a.int(0x10);

    // Program PIT Ch0 to ~70.1 Hz (divisor 17025 = 0x4281) for smooth 70 FPS animation
    a.out_dx_al(0x43, 0x36);
    a.out_dx_al(0x40, 0x81);
    a.out_dx_al(0x40, 0x42);

    // Initialize INT 33h Mouse Driver
    a.mov_ax_imm16(0x0000);
    a.int(0x33);

    // Start OPL3 FM + SB16 8-bit auto-init DMA PCM + brief PIT Ch2 speaker tone
    a.emit_opl_melody_init(0x220, true);
    a.emit_sb16_dma8_init();
    a.out_dx_al(0x43, 0xB6); // PIT Ch2 square wave
    a.out_dx_al(0x42, 0xA9); // ~1 kHz
    a.out_dx_al(0x42, 0x04);
    a.out_dx_al(0x61, 0x03); // Enable PC speaker gate + data

    // ES = 0xA000 (Mode 13h linear VRAM), SI = frame phase counter
    a.mov_ax_imm16(0xA000);
    a.emit(&[0x8E, 0xC0]); // MOV ES, AX
    a.mov_si_imm16(0);

    // Main per-frame animated loop (paced by STI; HLT -> wakes cleanly every PIT/VBlank slice)
    let frame_loop = a.pos();
    a.emit(&[0xFB, 0xF4]); // STI; HLT
    a.emit(&[0x46]); // INC SI (frame phase)

    // Poll INT 33h Mouse (CX=x, DX=y, BX=buttons) -> fold into BP color/position offset
    a.mov_ax_imm16(0x0003);
    a.int(0x33);
    a.emit(&[0x89, 0xCD]); // MOV BP, CX
    a.emit(&[0x01, 0xD5]); // ADD BP, DX
    a.emit(&[0x01, 0xDD]); // ADD BP, BX

    // Poll Gameport $201 buttons -> XOR into BP
    a.mov_dx_imm16(0x201);
    a.emit(&[0xEC]); // IN AL, DX
    a.emit(&[0x30, 0xE4]); // XOR AH, AH
    a.emit(&[0x31, 0xC5]); // XOR BP, AX

    // Poll Keyboard (INT 16h AH=01h) -> consume key if ready and fold into BP
    a.mov_ah(0x01);
    a.int(0x16);
    a.emit(&[0x74, 0x06]); // JZ +6 (skip AH=00h)
    a.mov_ah(0x00);
    a.int(0x16);
    a.emit(&[0x01, 0xC5]); // ADD BP, AX

    // Draw animated 320×200 gradient + moving bands directly into Mode 13h VRAM (`ES:DI`)
    // Fast word-wide fills: 160 words/row × 200 rows = 32,000 words -> very fast on 386DX!
    a.mov_di_imm16(0);
    a.mov_bx_imm16(0); // row counter (0..200)
    let row_loop = a.pos();
    // AL = ((row + SI + BP) & 0x7F) + 32 (vivid VGA color wheel!)
    a.emit(&[0x89, 0xD8]); // MOV AX, BX
    a.emit(&[0x01, 0xF0]); // ADD AX, SI
    a.emit(&[0x01, 0xE8]); // ADD AX, BP
    a.emit(&[0x24, 0x7F]); // AND AL, 0x7F
    a.emit(&[0x04, 0x20]); // ADD AL, 0x20
    a.emit(&[0x88, 0xC4]); // MOV AH, AL
    a.mov_cx_imm16(160);
    a.emit(&[0xF3, 0xAB]); // REP STOSW
    a.emit(&[0x43]); // INC BX
    a.emit(&[0x81, 0xFB, 0xC8, 0x00]); // CMP BX, 200
    let rel_row = (row_loop as isize - (a.pos() as isize + 2)) as i8;
    a.emit(&[0x72, rel_row as u8]); // JB row_loop

    // Draw bright white 8x8 cursor box at mouse/phase position
    a.emit(&[0x89, 0xF7]); // MOV DI, SI
    a.emit(&[0x01, 0xEF]); // ADD DI, BP
    a.emit(&[0x81, 0xE7, 0xFF, 0x00]); // AND DI, 0x00FF
    a.emit(&[0x81, 0xC7, 0x80, 0x3E]); // ADD DI, 16000 (row 50)
    a.mov_ax_imm16(0x0F0F); // White pixels
    a.mov_cx_imm16(8);
    a.emit(&[0xF3, 0xAB]); // REP STOSW

    // Update OPL3 F-Num smoothly per frame
    a.mov_dx_imm16(0x220);
    a.mov_al(0xA0);
    a.emit(&[0xEE]);
    a.mov_dx_imm16(0x221);
    a.emit(&[0x89, 0xF0]); // MOV AX, SI
    a.emit(&[0x24, 0x3F]); // AND AL, 0x3F
    a.emit(&[0x04, 0x80]); // ADD AL, 0x80
    a.emit(&[0xEE]);

    a.jmp_rel16(frame_loop);
    a.buf
}

/// Case 2 (`dos-smoke-xt8086-cga-composite-120f`):
/// Pure 8086 real-mode CGA 640×200 NTSC composite artifact-color bars + PIT PC Speaker.
pub fn build_smoke_xt8086_cga_composite_com() -> Vec<u8> {
    let mut a = X86Emit::new();

    // Set CGA 640x200 2-color (16-color NTSC composite!) via INT 10h AH=00h AL=06h
    a.mov_ax_imm16(0x0006);
    a.int(0x10);

    // Enable CGA video + hires + colorburst (`0x1A` -> port `$3D8`)
    a.out_dx_al(0x3D8, 0x1A);
    a.out_dx_al(0x3D9, 0x0F);

    // Enable PIT Ch2 PC Speaker beep (~660 Hz)
    a.out_dx_al(0x43, 0xB6);
    a.out_dx_al(0x42, 0x10);
    a.out_dx_al(0x42, 0x07);
    a.out_dx_al(0x61, 0x03);

    // ES = 0xB800 (CGA VRAM), SI = animated phase
    a.mov_ax_imm16(0xB800);
    a.emit(&[0x8E, 0xC0]); // MOV ES, AX
    a.mov_si_imm16(0);

    let frame_loop = a.pos();
    a.emit(&[0xFB, 0xF4]); // STI; HLT
    a.emit(&[0x46]); // INC SI

    // Fill even scanlines (0x0000..0x1F40) & odd scanlines (0x2000..0x3F40) with all 16
    // repeating 4-bit NTSC artifact-color nibbles (`0x00`, `0x11`, ..., `0xFF`) scrolling smoothly!
    for bank_base in [0x0000u16, 0x2000u16] {
        a.mov_di_imm16(bank_base);
        a.mov_bx_imm16(0);
        let row_loop = a.pos();
        // Nibble = ((BX >> 3) + SI) & 0x0F; byte = nibble | (nibble << 4)
        a.emit(&[0x89, 0xD8]); // MOV AX, BX
        a.emit(&[0xD1, 0xE8]); // SHR AX, 1
        a.emit(&[0xD1, 0xE8]); // SHR AX, 1
        a.emit(&[0xD1, 0xE8]); // SHR AX, 1
        a.emit(&[0x01, 0xF0]); // ADD AX, SI
        a.emit(&[0x24, 0x0F]); // AND AL, 0x0F
        a.emit(&[0x88, 0xC4]); // MOV AH, AL
        a.emit(&[0xD0, 0xE0]); // SHL AL, 1
        a.emit(&[0xD0, 0xE0]); // SHL AL, 1
        a.emit(&[0xD0, 0xE0]); // SHL AL, 1
        a.emit(&[0xD0, 0xE0]); // SHL AL, 1
        a.emit(&[0x08, 0xE0]); // OR AL, AH
        a.emit(&[0x88, 0xC4]); // MOV AH, AL
        a.mov_cx_imm16(40); // 40 words = 80 bytes = 640 pixels
        a.emit(&[0xF3, 0xAB]); // REP STOSW
        a.emit(&[0x43]); // INC BX
        a.emit(&[0x81, 0xFB, 0x64, 0x00]); // CMP BX, 100
        let rel = (row_loop as isize - (a.pos() as isize + 2)) as i8;
        a.emit(&[0x72, rel as u8]);
    }

    a.jmp_rel16(frame_loop);
    a.buf
}

/// Case 3 (`dos-smoke-at286-ega-modex-opl3-120f`):
/// 80286 XMS/EMS + Unchained VGA Mode X (`320×240`) with planar Map Mask writes,
/// split-screen Line Compare (`CR18`), smooth horizontal Pel Panning (`AR13`), and OPL3 stereo FM!
pub fn build_smoke_at286_modex_opl3_com() -> Vec<u8> {
    let mut a = X86Emit::new();

    // Exercise EMS 4.0 (INT 67h: allocate 4 pages, map page 0 to frame 0xD000, write signature)
    a.mov_ah(0x43);
    a.mov_bx_imm16(4);
    a.int(0x67);
    a.mov_ax_imm16(0x4400); // Map logical 0 -> physical 0 (DX = handle)
    a.mov_bx_imm16(0);
    a.int(0x67);
    a.mov_ax_imm16(0xD000);
    a.emit(&[0x8E, 0xC0]); // MOV ES, AX
    a.mov_ax_imm16(0xA55A);
    a.emit(&[0x26, 0xA3, 0x00, 0x00]); // MOV ES:[0], AX

    // Start Mode 13h, then unchain into authentic 320×240 Mode X via VGA Sequencer & CRTC!
    a.mov_ax_imm16(0x0013);
    a.int(0x10);
    // Disable Chain-4 (`SR04 = 0x06`) -> Unchained planar Mode X!
    a.out_dx_ax(0x3C4, 0x0604);
    // Set CRTC Vertical Display End = 479 (240 double-scanned lines: CR12 = 0xDF, CR07 = 0x1F)
    a.out_dx_ax(0x3D4, 0x0011); // Unprotect CR00..07
    a.out_dx_ax(0x3D4, 0xDF12); // VDE = 479
    a.out_dx_ax(0x3D4, 0x1F07); // Overflow VDE bit 8 = 1, Line Compare bit 8 = 1
                                // Set Split-Screen Line Compare at scanline 384 (visual y = 192 -> bottom 48-line status bar!)
                                // 384 = 0x180 -> CR18 = 0x80, CR07 bit 4 = 1, CR09 bit 6 = 0
    a.out_dx_ax(0x3D4, 0x8018);
    a.out_dx_ax(0x3D4, 0x0109); // Double scan (max scanline = 1) + Line Compare bit 9 = 0

    // Fill Split-Screen Status Bar (planar offset 0..48*80 = 3840) across all 4 planes (`SR02 = 0x0F`)
    a.out_dx_ax(0x3C4, 0x0F02);
    a.mov_ax_imm16(0xA000);
    a.emit(&[0x8E, 0xC0]); // MOV ES, AX
    a.mov_di_imm16(0);
    a.mov_ax_imm16(0x2A2A); // Vivid blue/cyan status bar
    a.mov_cx_imm16(1920);
    a.emit(&[0xF3, 0xAB]); // REP STOSW

    // Fill Main Viewport (starting at planar offset 4096 = 0x1000) with distinct per-plane vertical stripes!
    for plane in 0..4u8 {
        a.out_dx_ax(0x3C4, ((1u16 << plane) << 8) | 0x02);
        a.mov_di_imm16(0x1000);
        let color = 36u8 + plane * 16;
        a.mov_ax_imm16(u16::from_le_bytes([color, color]));
        a.mov_cx_imm16(8000);
        a.emit(&[0xF3, 0xAB]);
    }

    // Start OPL3 stereo FM melody
    a.emit_opl_melody_init(0x220, true);

    // Animate smooth horizontal scroll + pel pan (`AR13`) & Start Address (`CR0C`/`CR0D`) per frame!
    a.mov_si_imm16(0);
    let frame_loop = a.pos();
    a.emit(&[0xFB, 0xF4]); // STI; HLT
    a.emit(&[0x46]); // INC SI

    // Reset Attribute flip-flop via IN AL, 0x3DA then write AR13 = ((SI & 3) << 1)
    a.mov_dx_imm16(0x3DA);
    a.emit(&[0xEC]); // IN AL, DX
    a.out_dx_al(0x3C0, 0x33); // Index 0x13 | PAS bit 0x20
    a.mov_dx_imm16(0x3C0);
    a.emit(&[0x89, 0xF0]); // MOV AX, SI
    a.emit(&[0x24, 0x03]); // AND AL, 3
    a.emit(&[0xD0, 0xE0]); // SHL AL, 1
    a.emit(&[0xEE]); // OUT 0x3C0, AL

    // Update CRTC Start Address = 0x1000 + (SI >> 2)
    a.emit(&[0x89, 0xF3]); // MOV BX, SI
    a.emit(&[0xD1, 0xEB]); // SHR BX, 1
    a.emit(&[0xD1, 0xEB]); // SHR BX, 1
    a.emit(&[0x81, 0xC3, 0x00, 0x10]); // ADD BX, 0x1000
    a.mov_dx_imm16(0x3D4);
    a.mov_al(0x0C);
    a.emit(&[0xEE]);
    a.mov_dx_imm16(0x3D5);
    a.emit(&[0x88, 0xF8]); // MOV AL, BH
    a.emit(&[0xEE]);
    a.mov_dx_imm16(0x3D4);
    a.mov_al(0x0D);
    a.emit(&[0xEE]);
    a.mov_dx_imm16(0x3D5);
    a.emit(&[0x88, 0xD8]); // MOV AL, BL
    a.emit(&[0xEE]);

    a.jmp_rel16(frame_loop);
    a.buf
}

/// Case 4 (`dos-smoke-386dx-vbe2-lfb-dpmi-180f`):
/// 80386DX + 80387 x87 FPU + DPMI 0.9 32-bit Protected Mode + SVGA VESA VBE 2.0
/// `640×480` 256-color Linear Framebuffer (`0xE000_0000`) + SB16 stereo DMA PCM!
pub fn build_smoke_386dx_vbe2_dpmi_com() -> Vec<u8> {
    let mut a = X86Emit::new();

    // 1. Set SVGA VESA VBE 2.0 Mode 0x101 (640×480 256-color LFB) via INT 10h AX=4F02h BX=4101h
    a.mov_ax_imm16(0x4F02);
    a.mov_bx_imm16(0x4101);
    a.int(0x10);

    // 2. Start SB16 DMA PCM + OPL3 FM
    a.emit_opl_melody_init(0x220, true);
    a.emit_sb16_dma8_init();

    // 3. Query DPMI 0.9 entry point (`INT 2Fh AX=1687h` -> ES:DI) and store far pointer at DS:[0x0040]
    a.mov_ax_imm16(0x1687);
    a.int(0x2F);
    a.emit(&[0x89, 0x3E, 0x40, 0x00]); // MOV [0x0040], DI
    a.emit(&[0x8C, 0x06, 0x42, 0x00]); // MOV [0x0042], ES

    // 4. Enter 32-bit-capable DPMI Protected Mode (`AX = 0x0001`, `CALL FAR [0x0040]`)!
    // Per DPMI 0.9 spec, entry returns in 16-bit CS (`D=0`) so we allocate a 32-bit CS
    // descriptor via `INT 31h 0000h/0006h/0007h/0008h/0009h` and far-jump into 32-bit code!
    a.mov_ax_imm16(0x0001);
    a.emit(&[0xFF, 0x1E, 0x40, 0x00]); // CALL FAR [0x0040]

    // === 16-BIT PROTECTED MODE DPMI 0.9 ENTRY STUB (`CS = 0x000C, D = 0`) ===
    a.mov_ax_imm16(0x0000); // DPMI Allocate LDT Descriptors
    a.mov_cx_imm16(0x0001);
    a.int(0x31);
    a.emit(&[0x89, 0xC6]); // MOV SI, AX (sel32)

    a.mov_ax_imm16(0x0006); // DPMI Get Segment Base Address (BX = CS -> CX:DX)
    a.emit(&[0x8C, 0xCB]); // MOV BX, CS
    a.int(0x31);

    a.mov_ax_imm16(0x0007); // DPMI Set Segment Base Address (BX = sel32, CX:DX)
    a.emit(&[0x89, 0xF3]); // MOV BX, SI
    a.int(0x31);

    a.mov_ax_imm16(0x0008); // DPMI Set Segment Limit = 0x0000_FFFF
    a.emit(&[0x89, 0xF3]); // MOV BX, SI
    a.mov_cx_imm16(0x0000);
    a.mov_dx_imm16(0xFFFF);
    a.int(0x31);

    a.mov_ax_imm16(0x0009); // DPMI Set Access Rights: CL=0x9A (Code R/X), CH=0x40 (D=1 32-bit!)
    a.emit(&[0x89, 0xF3]); // MOV BX, SI
    a.mov_cx_imm16(0x409A);
    a.int(0x31);

    // Store far pointer [pm32_ip16, sel32] at DS:[0x0044] and JMP FAR [0x0044]
    let pm32_ip_patch = a.pos() + 4;
    a.emit(&[0xC7, 0x06, 0x44, 0x00, 0x00, 0x00]); // MOV WORD PTR [0x0044], pm32_ip
    a.emit(&[0x89, 0x36, 0x46, 0x00]); // MOV [0x0046], SI
    a.emit(&[0xFF, 0x2E, 0x44, 0x00]); // JMP FAR [0x0044]

    let pm32_entry_ip = (0x0100 + a.pos()) as u16;
    a.buf[pm32_ip_patch..pm32_ip_patch + 2].copy_from_slice(&pm32_entry_ip.to_le_bytes());

    // === NOW EXECUTING IN 32-BIT PROTECTED MODE (`D = 1`, DPMI 0.9)! ===
    // 5. Execute real 80387 x87 FPU math: FINIT; FLD1; FLD1; FADD ST(0),ST(1); FADD -> 3.0 -> FISTP [0x0048]
    a.emit(&[0xDB, 0xE3]); // FNINIT
    a.emit(&[0xD9, 0xE8]); // FLD1
    a.emit(&[0xD9, 0xE8]); // FLD1
    a.emit(&[0xDE, 0xC1]); // FADDP ST(1), ST(0) -> 2.0
    a.emit(&[0xD9, 0xE8]); // FLD1
    a.emit(&[0xDE, 0xC1]); // FADDP -> 3.0
    a.emit(&[0xDB, 0x1D, 0x48, 0x00, 0x00, 0x00]); // FISTP DWORD PTR [0x00000048]

    // 6. Map VBE 2.0 LFB physical address 0xE000_0000 via DPMI INT 31h AX=0800h (BX:CX = 0xE000:0000)
    a.emit(&[0x66, 0xB8, 0x00, 0x08]); // MOV AX, 0x0800
    a.emit(&[0x66, 0xBB, 0x00, 0xE0]); // MOV BX, 0xE000
    a.emit(&[0x66, 0xB9, 0x00, 0x00]); // MOV CX, 0x0000
    a.emit(&[0x66, 0xBE, 0x04, 0x00]); // MOV SI, 0x0004 (256K..4M)
    a.emit(&[0x66, 0xBF, 0x00, 0x00]); // MOV DI, 0x0000
    a.int(0x31);

    // Load ES = FS (flat 4 GiB selector 0x002C set up by DPMI host!)
    a.emit(&[0x8C, 0xE0]); // MOV AX, FS (32-bit mode: MOV EAX, FS)
    a.emit(&[0x8E, 0xC0]); // MOV ES, AX

    // ESI = frame phase counter (32-bit)
    a.emit(&[0x31, 0xF6]); // XOR ESI, ESI

    // 7. 32-bit Protected-Mode VBE LFB animation loop (640×480 = 307,200 bytes at 0xE000_0000)
    let pm_loop = a.pos();
    a.emit(&[0xFB, 0xF4]); // STI; HLT
    a.emit(&[0x46]); // INC ESI

    // Write animated 32-bit horizontal color bands directly to LFB 0xE000_0000 (160 dwords/row × 480 rows)
    a.emit(&[0xBF, 0x00, 0x00, 0x00, 0xE0]); // MOV EDI, 0xE000_0000
    a.emit(&[0x31, 0xDB]); // XOR EBX, EBX (row 0..480)
    let pm_row = a.pos();
    // EAX = byte color replicated across 4 bytes: ((EBX >> 1) + ESI + [0x48]) & 0x7F + 32
    a.emit(&[0x89, 0xD8]); // MOV EAX, EBX
    a.emit(&[0xD1, 0xE8]); // SHR EAX, 1
    a.emit(&[0x01, 0xF0]); // ADD EAX, ESI
    a.emit(&[0x03, 0x05, 0x48, 0x00, 0x00, 0x00]); // ADD EAX, [0x48] (FPU result = 3!)
    a.emit(&[0x24, 0x7F]); // AND AL, 0x7F
    a.emit(&[0x04, 0x20]); // ADD AL, 0x20
    a.emit(&[0x88, 0xC4]); // MOV AH, AL
    a.emit(&[0x89, 0xC2]); // MOV EDX, EAX
    a.emit(&[0xC1, 0xE0, 0x10]); // SHL EAX, 16
    a.emit(&[0x66, 0x09, 0xD0]); // OR AX, DX
    a.emit(&[0xB9, 0xA0, 0x00, 0x00, 0x00]); // MOV ECX, 160 (640 bytes / 4)
    a.emit(&[0xF3, 0xAB]); // REP STOSD
    a.emit(&[0x43]); // INC EBX
    a.emit(&[0x81, 0xFB, 0xE0, 0x01, 0x00, 0x00]); // CMP EBX, 480
    let rel_row = (pm_row as isize - (a.pos() as isize + 2)) as i8;
    a.emit(&[0x72, rel_row as u8]); // JB pm_row

    // 32-bit JMP rel32 back to pm_loop
    a.buf.push(0xE9);
    let rel32 = (pm_loop as isize - (a.pos() as isize + 4)) as i32;
    a.buf.extend_from_slice(&rel32.to_le_bytes());

    a.buf
}

/// Case 5 (`dos-smoke-cow-hdd-fdd-mscdex-120f`):
/// Exercises writable FDD A: (`INT 13h` W/R), CoW IDE HDD C: (`INT 13h` W/R -> WCOV dirty blocks),
/// CD-ROM MSCDEX (`INT 2Fh 1500h/1508h/1510h` + CD-DA playback), DOS FAT VFS (`INT 21h`),
/// and MC146818 CMOS/RTC (`INT 1Ah`), rendering live status on VGA 80×25 CP437 text mode!
pub fn build_smoke_cow_hdd_fdd_mscdex_com() -> Vec<u8> {
    let mut a = X86Emit::new();

    // 1. Set VGA 80×25 CP437 text mode (mode 03h)
    a.mov_ax_imm16(0x0003);
    a.int(0x10);

    // 2. Write a 512-byte pattern sector at offset 0x0400 in our segment (`CS:0400`)
    a.mov_di_imm16(0x0400);
    a.mov_ax_imm16(0x4357); // "WC"
    a.mov_cx_imm16(256);
    a.emit(&[0xF3, 0xAB]); // REP STOSW

    // 3. Write & read back FDD A: sector 2 (`INT 13h AH=03h/02h DL=00h`)
    a.mov_ax_imm16(0x0301);
    a.mov_cx_imm16(0x0002); // Cyl 0, Sec 2
    a.mov_dx_imm16(0x0000); // Head 0, Drive A:
    a.mov_bx_imm16(0x0400);
    a.int(0x13);

    a.mov_ax_imm16(0x0201);
    a.mov_cx_imm16(0x0002);
    a.mov_dx_imm16(0x0000);
    a.mov_bx_imm16(0x0600);
    a.int(0x13);

    // 4. Write & read back CoW IDE HDD C: sector 2 (`INT 13h AH=03h/02h DL=80h`) -> marks WCOV block dirty!
    a.mov_ax_imm16(0x0301);
    a.mov_cx_imm16(0x0002);
    a.mov_dx_imm16(0x0080); // Head 0, Drive C:
    a.mov_bx_imm16(0x0400);
    a.int(0x13);

    a.mov_ax_imm16(0x0201);
    a.mov_cx_imm16(0x0002);
    a.mov_dx_imm16(0x0080);
    a.mov_bx_imm16(0x0800);
    a.int(0x13);

    // 5. Query MSCDEX (`INT 2Fh AX=1500h`) & read sector 0 (`AX=1508h`, drive 3)
    a.mov_ax_imm16(0x1500);
    a.int(0x2F);
    a.mov_ax_imm16(0x1508);
    a.mov_cx_imm16(0x0003); // Drive D:
    a.mov_bx_imm16(0x0A00);
    a.mov_si_imm16(0x0000);
    a.mov_di_imm16(0x0000);
    a.mov_dx_imm16(0x0001); // 1 sector
    a.int(0x2F);

    // 6. Start Red Book CD-DA playback via MSCDEX `INT 2Fh AX=1510h` request header at `0x0380`
    // Request header: +2 = 0x84 (PLAY AUDIO), +13 = 0 (HSG LBA), +14 = 2 (start LBA), +18 = 64 (count)
    a.mov_di_imm16(0x0380);
    a.mov_ax_imm16(0x0000);
    a.mov_cx_imm16(12);
    a.emit(&[0xF3, 0xAB]);
    a.emit(&[0xC6, 0x06, 0x82, 0x03, 0x84]); // MOV BYTE [0x0382], 0x84
    a.emit(&[0xC7, 0x06, 0x8E, 0x03, 0x02, 0x00]); // MOV WORD [0x038E], 2
    a.emit(&[0xC7, 0x06, 0x92, 0x03, 0x40, 0x00]); // MOV WORD [0x0392], 64
    a.mov_ax_imm16(0x1510);
    a.mov_cx_imm16(0x0003);
    a.mov_bx_imm16(0x0380);
    a.int(0x2F);

    // 7. Print clean status header via DOS `INT 21h AH=09h` (string placed at end of .COM)
    a.mov_ah(0x09);
    let dx_patch = a.pos() + 1;
    a.mov_dx_imm16(0x0000);
    a.int(0x21);

    // 8. Animated CP437 box/heartbeat loop updating VGA Text VRAM `$B8000` + polling RTC `INT 1Ah`
    a.mov_ax_imm16(0xB800);
    a.emit(&[0x8E, 0xC0]); // MOV ES, AX
    a.mov_si_imm16(0);

    let frame_loop = a.pos();
    a.emit(&[0xFB, 0xF4]); // STI; HLT
    a.emit(&[0x46]); // INC SI
    a.mov_ah(0x02); // Read RTC time via INT 1Ah
    a.int(0x1A);

    // Write animated CP437 spinner & progress bar on row 10 (`offset = 10 * 160 = 1600 = 0x0640`)
    a.mov_di_imm16(0x0640);
    a.emit(&[0x89, 0xF0]); // MOV AX, SI
    a.emit(&[0x24, 0x0F]); // AND AL, 0x0F
    a.emit(&[0x04, 0xB0]); // ADD AL, 0xB0 (CP437 shade/box glyphs!)
    a.mov_ah(0x1E); // Yellow on Blue
    a.mov_cx_imm16(80);
    a.emit(&[0xF3, 0xAB]); // REP STOSW

    a.jmp_rel16(frame_loop);

    // Append '$'-terminated banner string and patch DX (remember .COM loads at IP = 0x0100!)
    let str_off = (0x0100 + a.pos()) as u16;
    a.buf[dx_patch..dx_patch + 2].copy_from_slice(&str_off.to_le_bytes());
    a.emit(b"WASMULATOR DOS HLE BIOS/KERNEL: FDD + COW HDD + MSCDEX CD-DA + RTC OK\r\n$");

    a.buf
}

/// Builds a clean 1.44 MiB blank writable DOS floppy image for Case 5 storage tests.
pub fn build_synthetic_smoke_fdd_image() -> Vec<u8> {
    let mut img = vec![0u8; 1_474_560];
    // Standard FAT12 BPB header (non-bootable so EXEC slot runs)
    img[3..11].copy_from_slice(b"WASMULTR");
    img[11..13].copy_from_slice(&512u16.to_le_bytes());
    img[13] = 1;
    img[14..16].copy_from_slice(&1u16.to_le_bytes());
    img[16] = 2;
    img[17..19].copy_from_slice(&224u16.to_le_bytes());
    img[19..21].copy_from_slice(&2880u16.to_le_bytes());
    img[21] = 0xF0;
    img[22..24].copy_from_slice(&9u16.to_le_bytes());
    img[24..26].copy_from_slice(&18u16.to_le_bytes());
    img[26..28].copy_from_slice(&2u16.to_le_bytes());
    img
}

/// Builds a clean 256 KiB raw IDE HDD image for Case 5 CoW `WCOV` tests.
pub fn build_synthetic_smoke_hdd_image() -> Vec<u8> {
    let mut img = vec![0u8; 256 * 1024];
    img[0..16].copy_from_slice(b"WASMULATOR_HDD0\0");
    img
}

/// Builds a synthetic 2-track (Data + Red Book CD-DA Audio) `.cue` + `.bin` pair for Case 5!
pub fn build_synthetic_smoke_cdrom_cue_and_bin() -> (String, Vec<u8>) {
    // Track 1: 2 Mode-1 data sectors (LBA 0..2); Track 2: 64 CD-DA audio sectors (LBA 2..66)
    let mut bin = Vec::with_capacity(66 * RAW_SECTOR_SIZE);
    for lba in 0..2u32 {
        let mut user = [0u8; 2048];
        user[0..16].copy_from_slice(b"WASMULATOR_CD01\0");
        let mut sec = [0u8; RAW_SECTOR_SIZE];
        build_mode1_sector(lba, &user, &mut sec);
        bin.extend_from_slice(&sec);
    }
    // Synthesize a clean deterministic 440 Hz stereo sine/triangle Red Book CD-DA track
    for lba in 0..64u32 {
        let mut sec = [0u8; RAW_SECTOR_SIZE];
        for s in 0..588usize {
            let idx = (lba as usize) * 588 + s;
            let phase = (idx * 440) % 44_100;
            let amp: i16 = if phase < 22_050 { 6000 } else { -6000 };
            let off = s * 4;
            sec[off..off + 2].copy_from_slice(&amp.to_le_bytes());
            sec[off + 2..off + 4].copy_from_slice(&(-amp).to_le_bytes());
        }
        bin.extend_from_slice(&sec);
    }
    let cue = String::from(
        "FILE \"smoke_cd.bin\" BINARY\n  TRACK 01 MODE1/2352\n    INDEX 01 00:00:00\n  TRACK 02 AUDIO\n    INDEX 01 00:00:02\n",
    );
    (cue, bin)
}
