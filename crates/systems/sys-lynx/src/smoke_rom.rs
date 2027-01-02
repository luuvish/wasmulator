// SPDX-License-Identifier: MIT
//! Clean-room synthetic WDC 65SC02 Atari Lynx smoke cartridges (`.lnx` & `.o`) matching ALL 5
//! required cases in `tests/suites/lynx.toml`:
//! 1. `lynx-smoke-lynx2-suzy-scb-math-120f` ([`LynxSmokeScenario::SuzyScbMath`])
//! 2. `lynx-smoke-lynx2-mikey-timers-hblank-stereo-120f` ([`LynxSmokeScenario::MikeyHblankStereo`])
//! 3. `lynx-smoke-tate-left90-remap-120f` ([`LynxSmokeScenario::TateLeft90`])
//! 4. `lynx-smoke-tate-right90-lynx1-mono-120f` ([`LynxSmokeScenario::TateRight90Lynx1`])
//! 5. `lynx-smoke-lnx-o-eeprom-93cxx-180f` ([`LynxSmokeScenario::LnxOEeprom93Cxx`])
//!
//! 100% clean-room programmatically assembled 65SC02 machine code (zero proprietary ROMs,
//! zero decryption keys, zero commercial titles).

use crate::cart::{build_bll_executable, build_lnx_image, WMLX_HLE_MAGIC};
use crate::eeprom::LynxEepromType;
use crate::profile::{LynxConfig, LynxEffectiveOrientation, LynxModel, LynxOrientation};

/// Default load & entry address in 64 KiB Main RAM (`$0400`).
pub const SMOKE_ENTRY_PC: u16 = 0x0400;

/// Known 64 KiB RAM telemetry addresses (`$0200..=$021F`, Region 0) updated live by smoke ROMs.
pub mod smoke_addrs {
    /// 65SC02 CMOS opcode verification signature (`0x65` on pass).
    pub const CPU_OK: u16 = 0x0200;
    /// Frame counter (`u8`, incremented on every VBlank `TIM2` IRQ).
    pub const FRAME_COUNT: u16 = 0x0201;
    /// Last polled Suzy `$FCB0` (`JOYSTICK`).
    pub const JOY_STATE: u16 = 0x0202;
    /// Last polled Suzy `$FCB1` (`SWITCHES`).
    pub const SW_STATE: u16 = 0x0203;
    /// Unsigned multiply `0x0123 * 0x0456 = 0x0004_EE32` (4 bytes LE at `$0204..=$0207`).
    pub const MUL_U32: u16 = 0x0204;
    /// Signed accumulated multiply `(-120 * 45) * 2 = -10800` (4 bytes LE at `$0208..=$020B`).
    pub const MUL_ACC_I32: u16 = 0x0208;
    /// Divide `0x0001_0005 / 0x0100`: quotient low 16-bit (`0x0100`) & remainder (`0x0005`).
    pub const DIV_QUOT_LO: u16 = 0x020C;
    pub const DIV_QUOT_HI: u16 = 0x020D;
    pub const DIV_REM_LO: u16 = 0x020E;
    pub const DIV_REM_HI: u16 = 0x020F;
    /// Hardware collision depository readback (`0x03` when player overlaps target SCB).
    pub const COLL_HIT: u16 = 0x0210;
    /// ComLynx UART single-wire loopback echo byte (`0xA5` on pass).
    pub const UART_ECHO: u16 = 0x0211;
    /// Player sprite X/Y position (updated by D-Pad / TATE remapped controls).
    pub const PLAYER_X: u16 = 0x0212;
    pub const PLAYER_Y: u16 = 0x0213;
    /// Bank 0 (`AUDIN=0`), Bank 0 (`AUDIN=1`), and Bank 1 (`RCART1`) readback signatures.
    pub const BANK0_LO_SIG: u16 = 0x0214;
    pub const BANK0_HI_SIG: u16 = 0x0215;
    pub const BANK1_SIG: u16 = 0x0216;
    /// 93C46 Serial EEPROM readback word (`0x3C`, `0x5A` -> `0x5A3C` on pass).
    pub const EEPROM_LO: u16 = 0x0217;
    pub const EEPROM_HI: u16 = 0x0218;
    /// HBlank `TIM0` IRQ counter (wrapping `u8`).
    pub const HBLANK_COUNT: u16 = 0x0219;
    /// Hardware screen-flip (`DISPCTL` bit 1) active toggle (`0` or `1`).
    pub const SCREEN_FLIP: u16 = 0x021A;
}

/// The 5 required clean-room verification scenarios matching `tests/suites/lynx.toml`.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub enum LynxSmokeScenario {
    /// `lynx-smoke-lynx2-suzy-scb-math-120f`
    #[default]
    SuzyScbMath,
    /// `lynx-smoke-lynx2-mikey-timers-hblank-stereo-120f`
    MikeyHblankStereo,
    /// `lynx-smoke-tate-left90-remap-120f`
    TateLeft90,
    /// `lynx-smoke-tate-right90-lynx1-mono-120f`
    TateRight90Lynx1,
    /// `lynx-smoke-lnx-o-eeprom-93cxx-180f`
    LnxOEeprom93Cxx,
}

impl LynxSmokeScenario {
    /// Parses a `tests/suites/lynx.toml` case name into its corresponding [`LynxSmokeScenario`].
    pub fn from_case_name(name: &str) -> Option<Self> {
        match name.trim() {
            "lynx-smoke-lynx2-suzy-scb-math-120f" => Some(Self::SuzyScbMath),
            "lynx-smoke-lynx2-mikey-timers-hblank-stereo-120f" => Some(Self::MikeyHblankStereo),
            "lynx-smoke-tate-left90-remap-120f" => Some(Self::TateLeft90),
            "lynx-smoke-tate-right90-lynx1-mono-120f" => Some(Self::TateRight90Lynx1),
            "lynx-smoke-lnx-o-eeprom-93cxx-180f" => Some(Self::LnxOEeprom93Cxx),
            _ => None,
        }
    }
}

/// Selects a default clean-room smoke scenario from a [`LynxConfig`].
pub const fn scenario_for_config(config: LynxConfig) -> LynxSmokeScenario {
    if matches!(config.model, LynxModel::Lynx1)
        || matches!(config.orientation, LynxOrientation::Right90)
    {
        LynxSmokeScenario::TateRight90Lynx1
    } else if matches!(config.orientation, LynxOrientation::Left90) {
        LynxSmokeScenario::TateLeft90
    } else if config.lcd_grid && !config.lcd_color_correction {
        LynxSmokeScenario::MikeyHblankStereo
    } else {
        LynxSmokeScenario::SuzyScbMath
    }
}

/// Minimal clean-room WDC 65SC02 CMOS assembler for synthetic Lynx smoke cartridges.
struct Asm65SC02 {
    base: u16,
    code: Vec<u8>,
}

#[allow(dead_code)]
impl Asm65SC02 {
    fn new(base: u16) -> Self {
        Self {
            base,
            code: Vec::with_capacity(1024),
        }
    }

    #[inline]
    fn pc(&self) -> u16 {
        self.base.wrapping_add(self.code.len() as u16)
    }

    #[inline]
    fn emit(&mut self, bytes: &[u8]) {
        self.code.extend_from_slice(bytes);
    }

    #[inline]
    fn emit16(&mut self, v: u16) {
        self.code.extend_from_slice(&v.to_le_bytes());
    }

    fn sei(&mut self) {
        self.emit(&[0x78]);
    }
    fn cli(&mut self) {
        self.emit(&[0x58]);
    }
    fn clc(&mut self) {
        self.emit(&[0x18]);
    }
    fn sec(&mut self) {
        self.emit(&[0x38]);
    }
    fn cld(&mut self) {
        self.emit(&[0xD8]);
    }
    fn rts(&mut self) {
        self.emit(&[0x60]);
    }
    fn rti(&mut self) {
        self.emit(&[0x40]);
    }
    fn wai(&mut self) {
        self.emit(&[0xCB]); // 65SC02 WAI
    }
    fn pha(&mut self) {
        self.emit(&[0x48]);
    }
    fn pla(&mut self) {
        self.emit(&[0x68]);
    }
    fn phx(&mut self) {
        self.emit(&[0xDA]); // 65SC02 PHX
    }
    fn plx(&mut self) {
        self.emit(&[0xFA]); // 65SC02 PLX
    }
    fn phy(&mut self) {
        self.emit(&[0x5A]); // 65SC02 PHY
    }
    fn ply(&mut self) {
        self.emit(&[0x7A]); // 65SC02 PLY
    }
    fn inc_a(&mut self) {
        self.emit(&[0x1A]); // 65SC02 INC A
    }
    fn dec_a(&mut self) {
        self.emit(&[0x3A]); // 65SC02 DEC A
    }
    fn asl_a(&mut self) {
        self.emit(&[0x0A]);
    }
    fn lsr_a(&mut self) {
        self.emit(&[0x4A]);
    }
    fn rol_a(&mut self) {
        self.emit(&[0x2A]);
    }
    fn inx(&mut self) {
        self.emit(&[0xE8]);
    }
    fn dex(&mut self) {
        self.emit(&[0xCA]);
    }
    fn iny(&mut self) {
        self.emit(&[0xC8]);
    }
    fn dey(&mut self) {
        self.emit(&[0x88]);
    }
    fn tax(&mut self) {
        self.emit(&[0xAA]);
    }
    fn txa(&mut self) {
        self.emit(&[0x8A]);
    }
    fn tay(&mut self) {
        self.emit(&[0xA8]);
    }
    fn tya(&mut self) {
        self.emit(&[0x98]);
    }
    fn txs(&mut self) {
        self.emit(&[0x9A]);
    }
    fn lda_imm(&mut self, v: u8) {
        self.emit(&[0xA9, v]);
    }
    fn ldx_imm(&mut self, v: u8) {
        self.emit(&[0xA2, v]);
    }
    fn ldy_imm(&mut self, v: u8) {
        self.emit(&[0xA0, v]);
    }
    fn lda_zp(&mut self, z: u8) {
        self.emit(&[0xA5, z]);
    }
    fn sta_zp(&mut self, z: u8) {
        self.emit(&[0x85, z]);
    }
    fn stz_zp(&mut self, z: u8) {
        self.emit(&[0x64, z]); // 65SC02 STZ zp
    }
    fn lda_abs(&mut self, a: u16) {
        self.emit(&[0xAD]);
        self.emit16(a);
    }
    fn sta_abs(&mut self, a: u16) {
        self.emit(&[0x8D]);
        self.emit16(a);
    }
    fn stx_abs(&mut self, a: u16) {
        self.emit(&[0x8E]);
        self.emit16(a);
    }
    fn sty_abs(&mut self, a: u16) {
        self.emit(&[0x8C]);
        self.emit16(a);
    }
    fn stz_abs(&mut self, a: u16) {
        self.emit(&[0x9C]); // 65SC02 STZ abs
        self.emit16(a);
    }
    fn lda_abs_x(&mut self, a: u16) {
        self.emit(&[0xBD]);
        self.emit16(a);
    }
    fn sta_abs_x(&mut self, a: u16) {
        self.emit(&[0x9D]);
        self.emit16(a);
    }
    fn inc_abs(&mut self, a: u16) {
        self.emit(&[0xEE]);
        self.emit16(a);
    }
    fn dec_abs(&mut self, a: u16) {
        self.emit(&[0xCE]);
        self.emit16(a);
    }
    fn and_imm(&mut self, v: u8) {
        self.emit(&[0x29, v]);
    }
    fn ora_imm(&mut self, v: u8) {
        self.emit(&[0x09, v]);
    }
    fn eor_imm(&mut self, v: u8) {
        self.emit(&[0x49, v]);
    }
    fn adc_imm(&mut self, v: u8) {
        self.emit(&[0x69, v]);
    }
    fn sbc_imm(&mut self, v: u8) {
        self.emit(&[0xE9, v]);
    }
    fn cmp_imm(&mut self, v: u8) {
        self.emit(&[0xC9, v]);
    }
    fn cpx_imm(&mut self, v: u8) {
        self.emit(&[0xE0, v]);
    }
    fn bit_imm(&mut self, v: u8) {
        self.emit(&[0x89, v]); // 65SC02 BIT #imm
    }
    fn bit_abs(&mut self, a: u16) {
        self.emit(&[0x2C]);
        self.emit16(a);
    }
    fn tsb_zp(&mut self, z: u8) {
        self.emit(&[0x04, z]); // 65SC02 TSB zp
    }
    fn trb_zp(&mut self, z: u8) {
        self.emit(&[0x14, z]); // 65SC02 TRB zp
    }
    fn jmp(&mut self, a: u16) {
        self.emit(&[0x4C]);
        self.emit16(a);
    }
    fn jsr(&mut self, a: u16) {
        self.emit(&[0x20]);
        self.emit16(a);
    }

    /// Emits a branch opcode with a placeholder offset; patch later via `patch_branch`.
    fn branch_placeholder(&mut self, opcode: u8) -> usize {
        self.emit(&[opcode, 0x00]);
        self.code.len() - 1
    }

    fn patch_branch(&mut self, fixup_idx: usize) {
        let target = self.code.len() as isize;
        let origin = (fixup_idx + 1) as isize;
        let rel = target - origin;
        assert!((-128..=127).contains(&rel), "branch out of range: {rel}");
        self.code[fixup_idx] = (rel as i8) as u8;
    }

    fn branch_back(&mut self, opcode: u8, target_pc: u16) {
        let next_pc = self.pc().wrapping_add(2);
        let rel = target_pc.wrapping_sub(next_pc) as i16;
        assert!((-128..=127).contains(&rel), "backward branch out of range: {rel}");
        self.emit(&[opcode, (rel as i8) as u8]);
    }

    fn beq_ph(&mut self) -> usize {
        self.branch_placeholder(0xF0)
    }
    fn bne_ph(&mut self) -> usize {
        self.branch_placeholder(0xD0)
    }
    fn bcc_ph(&mut self) -> usize {
        self.branch_placeholder(0x90)
    }
    fn bcs_ph(&mut self) -> usize {
        self.branch_placeholder(0xB0)
    }
    fn bra_ph(&mut self) -> usize {
        self.branch_placeholder(0x80) // 65SC02 BRA
    }
}

/// Emits a 16-bit LE store (`lo` then `hi`) to two consecutive registers.
fn emit_store16(a: &mut Asm65SC02, reg_lo: u16, val: u16) {
    let [lo, hi] = val.to_le_bytes();
    a.lda_imm(lo);
    a.sta_abs(reg_lo);
    a.lda_imm(hi);
    a.sta_abs(reg_lo + 1);
}

/// Builds a compact clean-room palette + sprite data + SCB table inside the smoke image.
struct SmokeLayout {
    scb_bg: u16,
    scb_road: u16,
    scb_player: u16,
    player_coll_dep: u16,
}

fn append_common_data(buf: &mut Vec<u8>, base_addr: u16) -> SmokeLayout {
    // Align to 16 bytes for neat RAM inspection.
    while (buf.len() & 0x0F) != 0 {
        buf.push(0x00);
    }

    // 1. Background 1×1 RLE-packed sprite scaled to 160×102 (`pen = 1`, 1bpp packed:
    //    hdr `0x10` (1 literal px) + 1-bit `1` + 5-bit `0` EOL = `10000_1_00000` -> 2 bytes `0x84, 0x00`)
    let data_bg = base_addr + buf.len() as u16;
    buf.extend_from_slice(&[
        0x03, 0x84, 0x00, // line 0: 1 pixel of pen index 1
        0x00, // end of sprite
    ]);

    // 2. Pseudo-3D / emblem 8×8 RLE-packed 4bpp sprite (uses RLE runs + literal runs!)
    let data_road = base_addr + buf.len() as u16;
    for row in 0..8u8 {
        // RLE run of 8 pixels (`hdr = 0b00111` = 8 pixels, 4-bit pen index = 2 + (row & 3), 5-bit EOL `00000`):
        // Bits: `00111` (5) + `pppp` (4) + `00000` (5) = 14 bits -> 2 bytes:
        // byte0 = `(0x07 << 3) | (pen >> 1)` = `0x38 | (pen >> 1)`
        // byte1 = `(pen & 1) << 7`
        let pen = (row & 3) + 2;
        let b0 = 0x38 | (pen >> 1);
        let b1 = (pen & 1) << 7;
        buf.extend_from_slice(&[0x03, b0, b1]);
    }
    buf.push(0x00); // end of sprite

    // 3. Player 8×8 Literal 2bpp sprite (2 bytes + 0x00 Suzy leftover-bit pad per scanline)
    let data_player = base_addr + buf.len() as u16;
    let player_rows: [[u8; 2]; 8] = [
        [0x05, 0x50], // ..1111..
        [0x1A, 0xA4], // .122221.
        [0x5F, 0xF5], // 11333311
        [0x6F, 0xF9], // 12333321
        [0x6F, 0xF9], // 12333321
        [0x5A, 0xA5], // 11222211
        [0x15, 0x54], // .111111.
        [0x05, 0x50], // ..1111..
    ];
    for row in &player_rows {
        buf.push(0x04); // offset = 4 (1 len + 2 data bytes + 0x00 pad byte)
        buf.extend_from_slice(row);
        buf.push(0x00);
    }
    buf.push(0x00);

    // 4. Small 4×4 literal 4bpp sprites (+ 0x00 pad byte) for XOR (Type 6), Shadow (Type 7), Boundary (Type 3)
    let data_xor = base_addr + buf.len() as u16;
    for _ in 0..4 {
        buf.extend_from_slice(&[0x04, 0x77, 0x77, 0x00]); // 4 pixels of pen 7 + pad
    }
    buf.push(0x00);

    let data_shadow = base_addr + buf.len() as u16;
    for _ in 0..4 {
        buf.extend_from_slice(&[0x04, 0xEE, 0xEE, 0x00]); // pen 0x0E = Shadow (draws video, no coll)
    }
    buf.push(0x00);

    let data_boundary = base_addr + buf.len() as u16;
    for _ in 0..4 {
        buf.extend_from_slice(&[0x04, 0xFF, 0xFF, 0x00]); // pen 0x0F = Boundary (coll only, no video)
    }
    buf.push(0x00);

    while (buf.len() & 0x0F) != 0 {
        buf.push(0x00);
    }

    // Reserve SCB linked list at aligned addresses (each SCB padded to 0x24 bytes with depository at +0x20).
    let scb_bg = base_addr + buf.len() as u16;
    let scb_road = scb_bg + 0x24;
    let scb_player = scb_road + 0x24;
    let scb_xor = scb_player + 0x24;
    let scb_shadow = scb_xor + 0x24;
    let scb_boundary = scb_shadow + 0x24;

    // Helper to append one 0x24-byte SCB (`COLLOFF = 0x20` depository slot inside each SCB).
    #[allow(clippy::too_many_arguments)]
    fn push_scb(
        buf: &mut Vec<u8>,
        ctl0: u8,
        ctl1: u8,
        coll: u8,
        next: u16,
        data: u16,
        x: i16,
        y: i16,
        hsiz: u16,
        vsiz: u16,
        stretch: i16,
        tilt: i16,
        pal: &[u8],
    ) {
        let start = buf.len();
        buf.push(ctl0);
        buf.push(ctl1);
        buf.push(coll);
        buf.extend_from_slice(&next.to_le_bytes());
        buf.extend_from_slice(&data.to_le_bytes());
        buf.extend_from_slice(&x.to_le_bytes());
        buf.extend_from_slice(&y.to_le_bytes());
        let depth = (ctl1 >> 4) & 3;
        if depth >= 1 {
            buf.extend_from_slice(&hsiz.to_le_bytes());
            buf.extend_from_slice(&vsiz.to_le_bytes());
        }
        if depth >= 2 {
            buf.extend_from_slice(&stretch.to_le_bytes());
        }
        if depth >= 3 {
            buf.extend_from_slice(&tilt.to_le_bytes());
        }
        if (ctl1 & 0x08) == 0 {
            buf.extend_from_slice(pal);
        }
        while buf.len() - start < 0x24 {
            buf.push(0x00);
        }
    }

    // SCB 0: Background (`Type 0`, 1bpp packed, scaled 160×102, coll_id = 0)
    push_scb(
        buf,
        0x00, // 1bpp, Type 0 Background
        0x10, // packed, reload HSIZ/VSIZ, load palette
        0x00, // coll ID 0
        scb_road,
        data_bg,
        0,
        0,
        160 * 0x0100,
        102 * 0x0100,
        0,
        0,
        &[0x01], // pen 0->0, pen 1->1 (background blue/indigo)
    );

    // SCB 1: Scaled + Stretched + Tilted Road/Emblem (`Type 4` Normal, 4bpp packed, coll_id = 3)
    push_scb(
        buf,
        0xC4, // 4bpp (bits 7..6=3), Type 4 Normal
        0x30, // packed, reload HSIZ/VSIZ/STRETCH/TILT, load palette
        0x03, // coll ID 3
        scb_player,
        data_road,
        52,
        28,
        0x0500, // 5x horizontal
        0x0400, // 4x vertical
        0x0018, // gentle horizontal stretch per scanline
        0x0020, // gentle tilt
        &[0x01, 0x23, 0x45, 0x67, 0x89, 0xAB, 0xCD, 0xEF],
    );

    // SCB 2: Player sprite (`Type 4` Normal, 2bpp literal, positioned over SCB 1 to trigger coll=3)
    push_scb(
        buf,
        0x44, // 2bpp (bits 7..6=1), Type 4 Normal
        0x90, // literal (0x80), reload HSIZ/VSIZ (0x10), load palette
        0x05, // coll ID 5
        scb_xor,
        data_player,
        68,
        42,
        0x0200, // 2x horizontal
        0x0200, // 2x vertical
        0,
        0,
        &[0x08, 0x9A], // 0->0 (transparent), 1->8, 2->9, 3->A
    );

    // SCB 3: XOR badge (`Type 6`, 4bpp literal, reuses palette)
    push_scb(
        buf,
        0xC6, // 4bpp, Type 6 XOR
        0x98, // literal, reload HSIZ/VSIZ, reuse palette
        0x06,
        scb_shadow,
        data_xor,
        16,
        14,
        0x0300,
        0x0300,
        0,
        0,
        &[],
    );

    // SCB 4: Shadow (`Type 7`, 4bpp literal, pen 0x0E draws without collision)
    push_scb(
        buf,
        0xC7, // 4bpp, Type 7 Shadow
        0x90, // literal, reload HSIZ/VSIZ, load 4bpp palette
        0x07,
        scb_boundary,
        data_shadow,
        124,
        74,
        0x0300,
        0x0300,
        0,
        0,
        &[0x01, 0x23, 0x45, 0x67, 0x89, 0xAB, 0xCD, 0xEF],
    );

    // SCB 5: Boundary (`Type 3`, 4bpp literal, pen 0x0F writes collision without video, list end)
    push_scb(
        buf,
        0xC3, // 4bpp, Type 3 Boundary
        0x98, // literal, reload HSIZ/VSIZ, reuse palette
        0x09,
        0x0000, // end of SCB linked list
        data_boundary,
        10,
        80,
        0x0200,
        0x0200,
        0,
        0,
        &[],
    );

    SmokeLayout {
        scb_bg,
        scb_road,
        scb_player,
        player_coll_dep: scb_player + 0x20,
    }
}

/// Emits a clean-room 65SC02 subroutine that sets up Mikey's 16-color RGB444 palette.
fn emit_init_palette(a: &mut Asm65SC02) {
    // 16 distinct vibrant clean-room RGB444 colors: (green, blue_hi | red_lo).
    const PALETTE: [(u8, u8); 16] = [
        (0x00, 0x00), // 0: black
        (0x02, 0x41), // 1: deep indigo background
        (0x05, 0x2E), // 2: crimson red
        (0x0A, 0x1F), // 3: warm orange
        (0x0E, 0x2E), // 4: gold yellow
        (0x0D, 0x42), // 5: emerald green
        (0x0C, 0xE2), // 6: cyan
        (0x07, 0xF4), // 7: royal blue
        (0x0F, 0xFF), // 8: bright white
        (0x0C, 0x4F), // 9: coral highlight
        (0x0F, 0x8F), // A: pale gold
        (0x04, 0xD8), // B: violet
        (0x08, 0x88), // C: mid slate
        (0x0B, 0xBB), // D: silver
        (0x01, 0x21), // E: dark shadow
        (0x0F, 0x0F), // F: bright magenta
    ];
    for (i, &(g, br)) in PALETTE.iter().enumerate() {
        a.lda_imm(g);
        a.sta_abs(0xFDA0 + i as u16);
        a.lda_imm(br);
        a.sta_abs(0xFDB0 + i as u16);
    }
}

/// Emits 65SC02 code exercising Suzy Hardware Math (unsigned mul, signed acc mul, 32/16 div).
fn emit_suzy_math_tests(a: &mut Asm65SC02) {
    // 1. Unsigned multiply: 0x0123 * 0x0456 = 0x0004_EE32 (`SPRSYS = 0x00`).
    a.stz_abs(0xFC92);
    a.lda_imm(0x56);
    a.sta_abs(0xFC52); // MATHD
    a.lda_imm(0x04);
    a.sta_abs(0xFC53); // MATHC
    a.lda_imm(0x23);
    a.sta_abs(0xFC54); // MATHB
    a.lda_imm(0x01);
    a.sta_abs(0xFC55); // MATHA -> triggers multiply
    for i in 0..4u16 {
        a.lda_abs(0xFC60 + i);
        a.sta_abs(smoke_addrs::MUL_U32 + i);
    }

    // 2. Signed multiply + accumulate: (-120 * 45) = -5400, accumulated twice = -10800 (0xFFFF_D5D0).
    a.stz_abs(0xFC6C); // clear JKLM
    a.stz_abs(0xFC6E);
    a.lda_imm(0xC0); // SIGNED_MATH (0x80) | ACCUMULATE (0x40)
    a.sta_abs(0xFC92);
    for _ in 0..2 {
        let neg120 = (-120i16) as u16;
        a.lda_imm(45);
        a.sta_abs(0xFC52);
        a.lda_imm(0);
        a.sta_abs(0xFC53);
        a.lda_imm(neg120 as u8);
        a.sta_abs(0xFC54);
        a.lda_imm((neg120 >> 8) as u8);
        a.sta_abs(0xFC55);
    }
    for i in 0..4u16 {
        a.lda_abs(0xFC6C + i);
        a.sta_abs(smoke_addrs::MUL_ACC_I32 + i);
    }

    // 3. Hardware 32/16 divide: 0x0001_0005 / 0x0100 = quotient 0x0100, remainder 0x0005.
    a.stz_abs(0xFC92);
    a.lda_imm(0x00);
    a.sta_abs(0xFC56); // MATHP
    a.lda_imm(0x01);
    a.sta_abs(0xFC57); // MATHN (divisor = 0x0100)
    a.lda_imm(0x05);
    a.sta_abs(0xFC60); // MATHH
    a.lda_imm(0x00);
    a.sta_abs(0xFC61); // MATHG
    a.lda_imm(0x01);
    a.sta_abs(0xFC62); // MATHF
    a.lda_imm(0x00);
    a.sta_abs(0xFC63); // MATHE -> triggers divide
    a.lda_abs(0xFC52);
    a.sta_abs(smoke_addrs::DIV_QUOT_LO);
    a.lda_abs(0xFC53);
    a.sta_abs(smoke_addrs::DIV_QUOT_HI);
    a.lda_abs(0xFC6C);
    a.sta_abs(smoke_addrs::DIV_REM_LO);
    a.lda_abs(0xFC6D);
    a.sta_abs(smoke_addrs::DIV_REM_HI);
}

/// Emits a 65SC02 helper that shifts 8-bit `block` into the cartridge address shifter via
/// `SYSCTL1` (`$FD87`) & `IODAT` (`$FD8B`) with `AUDIN` = `audin_bit`.
fn emit_set_cart_block(a: &mut Asm65SC02, block: u8, audin_bit: bool) {
    a.lda_imm(0x1A); // IODIR: AUDIN(4), NoExp(3), CartAddrData(1) outputs
    a.sta_abs(0xFD8A);
    let aud_mask: u8 = if audin_bit { 0x10 } else { 0x00 };
    for bit_idx in (0..8).rev() {
        let data_bit: u8 = if ((block >> bit_idx) & 1) != 0 { 0x02 } else { 0x00 };
        a.lda_imm(0x08 | aud_mask | data_bit);
        a.sta_abs(0xFD8B); // IODAT
        a.lda_imm(0x02); // strobe low
        a.sta_abs(0xFD87);
        a.lda_imm(0x03); // strobe high (rising edge clocks shifter & resets counter = 0)
        a.sta_abs(0xFD87);
    }
    a.lda_imm(0x02); // leave strobe low so RCART0/1 increments counter
    a.sta_abs(0xFD87);
}

/// Emits a 65SC02 Microwire 93C46 16-bit bit-bang routine (`EWEN`, `WRITE addr 2 = 0x5A3C`,
/// `READ addr 2`) exercising real `CS = A7`, `CLK = A1`, `DI/DO = AUDIN` cart pins!
fn emit_eeprom_93c46_exercise(a: &mut Asm65SC02) {
    // Helper inline: raise CS (`counter = 0x80` via 128 reads of `$FCB2` after resetting counter).
    let emit_raise_cs = |a: &mut Asm65SC02| {
        a.lda_imm(0x03);
        a.sta_abs(0xFD87); // strobe high -> counter = 0 (CS=0)
        a.lda_imm(0x02);
        a.sta_abs(0xFD87); // strobe low
        a.ldx_imm(128);
        let loop_pc = a.pc();
        a.lda_abs(0xFCB2); // increment counter
        a.dex();
        a.branch_back(0xD0, loop_pc); // BNE
    };

    // Helper inline: send 1 bit (`di = 0/1`) and pulse CLK (`A1`: 2 reads to rise, 2 reads to fall).
    let emit_send_bit = |a: &mut Asm65SC02, di: bool| {
        a.lda_imm(0x1A); // AUDIN = output
        a.sta_abs(0xFD8A);
        a.lda_imm(if di { 0x18 } else { 0x08 });
        a.sta_abs(0xFD8B);
        // 4 reads of RCART0 advance counter by 4 -> 1 rising + 1 falling edge on A1 (bit 1)!
        a.lda_abs(0xFCB2);
        a.lda_abs(0xFCB2);
        a.lda_abs(0xFCB2);
        a.lda_abs(0xFCB2);
    };

    // 1. EWEN (`start=1`, `op=00`, `addr=110000` -> 9 bits: `1_00_110000`).
    emit_raise_cs(a);
    for &bit in &[true, false, false, true, true, false, false, false, false] {
        emit_send_bit(a, bit);
    }

    // 2. WRITE word `0x5A3C` to address `2` (`1_01_000010` + 16 data bits MSB-first).
    emit_raise_cs(a);
    let write_cmd: u32 = (0b101 << 6) | 0b00_0010;
    for b in (0..9).rev() {
        emit_send_bit(a, ((write_cmd >> b) & 1) != 0);
    }
    let word: u16 = 0x5A3C;
    for b in (0..16).rev() {
        emit_send_bit(a, ((word >> b) & 1) != 0);
    }
    // Drop CS to initiate self-timed 93C46 WRITE programming cycle.
    a.lda_imm(0x03);
    a.sta_abs(0xFD87);
    a.lda_imm(0x02);
    a.sta_abs(0xFD87);

    // Poll 93C46 BUSY -> READY (`DO = 0 -> 1`) via `$FD86` (`AUDIN` bit 7 -> N flag) with CS high.
    a.lda_imm(0x0A); // AUDIN = input
    a.sta_abs(0xFD8A);
    emit_raise_cs(a);
    let busy_loop = a.pc();
    a.bit_abs(0xFD86); // bit 7 -> N flag
    a.branch_back(0x10, busy_loop); // BPL busy_loop (wait while DO == 0)
    // Drop CS cleanly before issuing READ.
    a.lda_imm(0x03);
    a.sta_abs(0xFD87);
    a.lda_imm(0x02);
    a.sta_abs(0xFD87);

    // 3. READ word from address `2` (`1_10_000010`), then clock 16 bits from AUDIN into `$0218:$0217`.
    emit_raise_cs(a);
    let read_cmd: u32 = (0b110 << 6) | 0b00_0010;
    for b in (0..9).rev() {
        emit_send_bit(a, ((read_cmd >> b) & 1) != 0);
    }
    // Switch AUDIN to input (`IODIR = 0x0A`, bit 4 = 0).
    a.lda_imm(0x0A);
    a.sta_abs(0xFD8A);
    a.stz_zp(0x40); // hi byte accumulator
    a.stz_zp(0x41); // lo byte accumulator

    // Read 8 high bits into zp $40, then 8 low bits into zp $41.
    for target_zp in [0x40u8, 0x41u8] {
        a.ldx_imm(8);
        let rloop = a.pc();
        a.lda_abs(0xFCB2);
        a.lda_abs(0xFCB2); // A1 rising edge -> shifts next bit onto DO (AUDIN bit 4)
        a.lda_abs(0xFD8B); // IODAT
        a.and_imm(0x10);
        a.clc();
        let zero_br = a.beq_ph();
        a.sec();
        a.patch_branch(zero_br);
        a.lda_zp(target_zp);
        a.rol_a();
        a.sta_zp(target_zp);
        a.lda_abs(0xFCB2);
        a.lda_abs(0xFCB2); // A1 falling edge
        a.dex();
        a.branch_back(0xD0, rloop);
    }
    a.lda_zp(0x41);
    a.sta_abs(smoke_addrs::EEPROM_LO);
    a.lda_zp(0x40);
    a.sta_abs(smoke_addrs::EEPROM_HI);
    // Drop CS cleanly.
    a.lda_imm(0x03);
    a.sta_abs(0xFD87);
    a.lda_imm(0x02);
    a.sta_abs(0xFD87);
}

/// Builds the complete clean-room 65SC02 RAM payload (`load_addr = SMOKE_ENTRY_PC`) for `scenario`.
pub fn build_smoke_payload(scenario: LynxSmokeScenario) -> Vec<u8> {
    // We place sprite data + SCB tables at a fixed offset `$1000` inside the payload (`0x0C00` byte
    // code region + data starting at `$1000`), leaving ample room for 65SC02 code before `$A000`.
    const DATA_BASE: u16 = 0x1000;
    let mut data_buf = Vec::with_capacity(512);
    let layout = append_common_data(&mut data_buf, DATA_BASE);

    let mut a = Asm65SC02::new(SMOKE_ENTRY_PC);
    a.sei();
    a.cld();
    a.ldx_imm(0xFF);
    a.txs();

    // Ensure RAM vectors are mapped (`MAPCTL = 0x0C`: Suzy/Mikey ON, ROM/Vectors -> RAM).
    a.lda_imm(0x0C);
    a.sta_abs(0xFFF9);

    // Verify 65SC02 CMOS instructions (`STZ`, `TSB`, `TRB`, `PHX`/`PLX`, `INC A`, `BRA`).
    a.stz_zp(0x10);
    a.lda_imm(0x64);
    a.tsb_zp(0x10);
    a.lda_imm(0x02);
    a.trb_zp(0x10);
    a.lda_zp(0x10);
    a.inc_a(); // 0x65!
    a.tax();
    a.phx();
    a.ldx_imm(0x00);
    a.plx();
    a.stx_abs(smoke_addrs::CPU_OK);

    // Initialize Mikey video & Suzy sprite engine registers.
    emit_init_palette(&mut a);
    emit_store16(&mut a, 0xFD94, 0xA000); // DISPADR = $A000
    a.lda_imm(0x0D); // DISPCTL: color + DMA + 4bpp
    a.sta_abs(0xFD92);
    emit_store16(&mut a, 0xFC08, 0xA000); // VIDBAS = $A000
    emit_store16(&mut a, 0xFC0A, 0xC000); // COLLBAS = $C000
    emit_store16(&mut a, 0xFC04, 0x0000); // HOFF = 0
    emit_store16(&mut a, 0xFC06, 0x0000); // VOFF = 0
    emit_store16(&mut a, 0xFC28, 0x007F); // HSIZOFF = 0x007F
    emit_store16(&mut a, 0xFC2A, 0x007F); // VSIZOFF = 0x007F
    emit_store16(&mut a, 0xFC24, 0x0020); // COLLOFF = 0x0020
    a.lda_imm(0x01);
    a.sta_abs(0xFC90); // SUZYBUSEN = 1

    // Run Suzy Hardware Math verification (all scenarios verify hardware math cleanly).
    emit_suzy_math_tests(&mut a);

    // Initialize player position telemetry.
    a.lda_imm(68);
    a.sta_abs(smoke_addrs::PLAYER_X);
    a.lda_imm(42);
    a.sta_abs(smoke_addrs::PLAYER_Y);
    a.stz_abs(smoke_addrs::FRAME_COUNT);
    a.stz_abs(smoke_addrs::HBLANK_COUNT);
    a.stz_abs(smoke_addrs::SCREEN_FLIP);

    // Scenario-specific startup hardware exercises.
    match scenario {
        LynxSmokeScenario::MikeyHblankStereo => {
            // Configure TIM4 (baud clock) + ComLynx UART single-wire loopback test.
            a.lda_imm(0x04);
            a.sta_abs(0xFD10); // TIM4BKUP
            a.sta_abs(0xFD12); // TIM4CNT
            a.lda_imm(0x18); // 1 MHz, enable count & reload
            a.sta_abs(0xFD11); // TIM4CTLA
            a.lda_imm(0x00);
            a.sta_abs(0xFD8C); // SERCTL
            a.lda_imm(0xA5);
            a.sta_abs(0xFD8D); // SERDAT TX -> loopback echo on TIM4 borrow!

            // Configure all 4 Mikey stereo audio channels (`MPAN`, `ATTEN_A..D`, `MSTEREO`).
            a.lda_imm(0x00);
            a.sta_abs(0xFD50); // MSTEREO: all L+R enabled
            a.lda_imm(0xFF);
            a.sta_abs(0xFD44); // MPAN: enable attenuation on all L+R
            a.lda_imm(0xF2);
            a.sta_abs(0xFD40); // ATTEN_A: panned Left (L=15, R=2)
            a.lda_imm(0x2F);
            a.sta_abs(0xFD41); // ATTEN_B: panned Right (L=2, R=15)
            a.lda_imm(0xAA);
            a.sta_abs(0xFD42); // ATTEN_C: centered
            a.lda_imm(0xCC);
            a.sta_abs(0xFD43); // ATTEN_D: PCM DAC centered

            // Ch0: tonal LFSR
            a.lda_imm(0x38);
            a.sta_abs(0xFD20); // AUD0VOL
            a.lda_imm(0x15);
            a.sta_abs(0xFD21); // AUD0SHFTFB
            a.lda_imm(0x40);
            a.sta_abs(0xFD24); // AUD0TBACK
            a.sta_abs(0xFD26);
            a.lda_imm(0x1B); // 125 kHz, enable+reload
            a.sta_abs(0xFD25);

            // Ch1: LFSR noise
            a.lda_imm(0x24);
            a.sta_abs(0xFD28);
            a.lda_imm(0xE1);
            a.sta_abs(0xFD29);
            a.lda_imm(0x20);
            a.sta_abs(0xFD2C);
            a.sta_abs(0xFD2E);
            a.lda_imm(0x9C); // tap7 + 62.5 kHz + enable + reload
            a.sta_abs(0xFD2D);

            // Ch2: Integrate-mode triangle wave
            a.lda_imm(0x10);
            a.sta_abs(0xFD30);
            a.lda_imm(0x01);
            a.sta_abs(0xFD31);
            a.lda_imm(0x30);
            a.sta_abs(0xFD34);
            a.sta_abs(0xFD36);
            a.lda_imm(0x3B); // integrate + 125 kHz + enable + reload
            a.sta_abs(0xFD35);
        }
        LynxSmokeScenario::LnxOEeprom93Cxx => {
            // Read Bank 0 (block 1, AUDIN=0), Bank 0 (block 1, AUDIN=1), and Bank 1 (block 0).
            emit_set_cart_block(&mut a, 1, false);
            a.lda_abs(0xFCB2);
            a.sta_abs(smoke_addrs::BANK0_LO_SIG);

            emit_set_cart_block(&mut a, 1, true);
            a.lda_abs(0xFCB2);
            a.sta_abs(smoke_addrs::BANK0_HI_SIG);

            emit_set_cart_block(&mut a, 0, false);
            a.lda_abs(0xFCB3);
            a.sta_abs(smoke_addrs::BANK1_SIG);

            // Exercise real 93C46 16-bit Microwire EEPROM EWEN/WRITE/READ!
            emit_eeprom_93c46_exercise(&mut a);

            // Light tonal audio on Ch0.
            a.lda_imm(0x30);
            a.sta_abs(0xFD20);
            a.lda_imm(0x11);
            a.sta_abs(0xFD21);
            a.lda_imm(0x50);
            a.sta_abs(0xFD24);
            a.sta_abs(0xFD26);
            a.lda_imm(0x1B);
            a.sta_abs(0xFD25);
        }
        _ => {
            // Configure Ch0 & Ch1 tonal/noise LFSR for deterministic stereo/mono audio.
            a.lda_imm(0x30);
            a.sta_abs(0xFD20);
            a.lda_imm(0x11);
            a.sta_abs(0xFD21);
            a.lda_imm(0x48);
            a.sta_abs(0xFD24);
            a.sta_abs(0xFD26);
            a.lda_imm(0x1B);
            a.sta_abs(0xFD25);

            a.lda_imm(0x18);
            a.sta_abs(0xFD28);
            a.lda_imm(0x41);
            a.sta_abs(0xFD29);
            a.lda_imm(0x60);
            a.sta_abs(0xFD2C);
            a.sta_abs(0xFD2E);
            a.lda_imm(0x1C);
            a.sta_abs(0xFD2D);
        }
    }

    // Reserve jump past IRQ handler and install `$FFFE/$FFFF` RAM IRQ vector.
    let skip_irq = a.bra_ph();

    // ---- IRQ Handler (TIM0 HBlank + TIM2 VBlank) ----
    let irq_pc = a.pc();
    a.pha();
    a.phx();

    // Read pending interrupt mask (`$FD81 INTSET`).
    a.lda_abs(0xFD81);
    a.tax();
    // Acknowledge all observed bits (`$FD80 INTRST`).
    a.sta_abs(0xFD80);

    // Check TIM0 HBlank (bit 0).
    a.txa();
    a.bit_imm(0x01);
    let no_hblank = a.beq_ph();
    a.inc_abs(smoke_addrs::HBLANK_COUNT);
    if scenario == LynxSmokeScenario::MikeyHblankStereo {
        // Dynamic mid-frame TIM0 HBlank palette split (>16 simultaneous RGB444 colors!)
        // + Ch3 8-bit direct PCM DAC sawtooth wave.
        a.lda_abs(smoke_addrs::HBLANK_COUNT);
        a.and_imm(0x0F);
        a.sta_abs(0xFDA1); // GREEN1 varies per scanline!
        a.lda_abs(smoke_addrs::HBLANK_COUNT);
        a.asl_a();
        a.ora_imm(0x03);
        a.sta_abs(0xFDB1); // BLUERED1 varies per scanline!
        a.lda_abs(smoke_addrs::HBLANK_COUNT);
        a.asl_a();
        a.sta_abs(0xFD3A); // AUD3OUTVAL: direct 8-bit signed PCM DAC sample!
    }
    a.patch_branch(no_hblank);

    // Check TIM2 VBlank (bit 2).
    a.txa();
    a.bit_imm(0x04);
    let no_vblank = a.beq_ph();
    a.lda_imm(0x01);
    a.sta_zp(0x20); // VBlank flag for main loop
    a.inc_abs(smoke_addrs::FRAME_COUNT);
    a.patch_branch(no_vblank);

    a.plx();
    a.pla();
    a.rti();

    // Patch BRA over IRQ handler.
    a.patch_branch(skip_irq);

    // Install IRQ vector at `$FFFE/$FFFF`.
    emit_store16(&mut a, 0xFFFE, irq_pc);

    // Enable TIM0 (HBlank; with IRQ enabled in MikeyHblankStereo) and TIM2 (VBlank IRQ enabled).
    a.lda_imm(0x9E); // 158 -> 159 us/line
    a.sta_abs(0xFD00);
    a.sta_abs(0xFD02);
    let tim0_ctla = if scenario == LynxSmokeScenario::MikeyHblankStereo {
        0x98 // IRQ + reload + count + 1 MHz
    } else {
        0x18 // reload + count + 1 MHz
    };
    a.lda_imm(tim0_ctla);
    a.sta_abs(0xFD01);

    a.lda_imm(0x68); // 104 -> 105 lines/frame (~60 Hz)
    a.sta_abs(0xFD08);
    a.sta_abs(0xFD0A);
    a.lda_imm(0x9F); // IRQ + reload + count + linked to TIM0
    a.sta_abs(0xFD09);

    a.lda_imm(0xFF);
    a.sta_abs(0xFD80); // clear stale IRQs
    a.stz_zp(0x20);
    a.cli();

    // ---- Main Per-Frame Loop ----
    let main_loop = a.pc();

    // Poll ComLynx UART echo if received (`SERCTL` bit 6 = RXRDY).
    if scenario == LynxSmokeScenario::MikeyHblankStereo {
        a.lda_abs(0xFD8C);
        a.bit_imm(0x40);
        let no_rx = a.beq_ph();
        a.lda_abs(0xFD8D);
        a.sta_abs(smoke_addrs::UART_ECHO);
        a.patch_branch(no_rx);
    }

    // Read Suzy JOYSTICK (`$FCB0`) & SWITCHES (`$FCB1`) into telemetry RAM.
    a.lda_abs(0xFCB0);
    a.sta_abs(smoke_addrs::JOY_STATE);
    a.lda_abs(0xFCB1);
    a.sta_abs(smoke_addrs::SW_STATE);

    // Move player sprite from D-Pad bits (`7:UP, 6:DOWN, 5:LEFT, 4:RIGHT`).
    a.lda_abs(smoke_addrs::JOY_STATE);
    a.bit_imm(0x80); // UP
    let no_up = a.beq_ph();
    a.dec_abs(smoke_addrs::PLAYER_Y);
    a.patch_branch(no_up);

    a.lda_abs(smoke_addrs::JOY_STATE);
    a.bit_imm(0x40); // DOWN
    let no_dn = a.beq_ph();
    a.inc_abs(smoke_addrs::PLAYER_Y);
    a.patch_branch(no_dn);

    a.lda_abs(smoke_addrs::JOY_STATE);
    a.bit_imm(0x20); // LEFT
    let no_lf = a.beq_ph();
    a.dec_abs(smoke_addrs::PLAYER_X);
    a.patch_branch(no_lf);

    a.lda_abs(smoke_addrs::JOY_STATE);
    a.bit_imm(0x10); // RIGHT
    let no_rt = a.beq_ph();
    a.inc_abs(smoke_addrs::PLAYER_X);
    a.patch_branch(no_rt);

    // Hardware screen-flip combo check (`OPT2` = `$FCB0` bit 2 & `PAUSE` = `$FCB1` bit 0).
    a.lda_abs(smoke_addrs::JOY_STATE);
    a.bit_imm(0x04);
    let no_flip = a.beq_ph();
    a.lda_abs(smoke_addrs::SW_STATE);
    a.bit_imm(0x01);
    let no_flip2 = a.beq_ph();
    a.lda_imm(0x01);
    a.sta_abs(smoke_addrs::SCREEN_FLIP);
    a.patch_branch(no_flip);
    a.patch_branch(no_flip2);

    // Update Player SCB HPOS/VPOS (`scb_player + 7`, `scb_player + 9`) & animate Road SCB tilt.
    a.lda_abs(smoke_addrs::PLAYER_X);
    a.sta_abs(layout.scb_player + 7);
    a.lda_abs(smoke_addrs::PLAYER_Y);
    a.sta_abs(layout.scb_player + 9);

    // Animate SCB 1 (`scb_road`) horizontal position subtly by frame counter for live motion.
    a.lda_abs(smoke_addrs::FRAME_COUNT);
    a.and_imm(0x1F);
    a.clc();
    a.adc_imm(36);
    a.sta_abs(layout.scb_road + 7);

    // Animate Ch0 pitch slightly by frame counter for lively deterministic audio.
    a.lda_abs(smoke_addrs::FRAME_COUNT);
    a.and_imm(0x1F);
    a.clc();
    a.adc_imm(0x38);
    a.sta_abs(0xFD24);

    // Launch Suzy SCB linked-list blitter via authentic SPRGO -> SDONEACK -> CPUSLEEP handshake.
    emit_store16(&mut a, 0xFC10, layout.scb_bg);
    a.lda_imm(0x05);
    a.sta_abs(0xFC91); // SPRGO = 0x05 (GO + EVERON)
    a.stz_abs(0xFD90); // SDONEACK
    a.stz_abs(0xFD91); // CPUSLEEP
    a.emit(&[0xEA]);   // NOP guard after CPUSLEEP

    // On Lynx1 Right-90 heavy DMA scenario, fire a second burst to exercise Suzy bus-halt arbitration.
    if scenario == LynxSmokeScenario::TateRight90Lynx1 {
        emit_store16(&mut a, 0xFC10, layout.scb_road);
        a.lda_imm(0x01);
        a.sta_abs(0xFC91);
        a.stz_abs(0xFD90);
        a.stz_abs(0xFD91);
        a.emit(&[0xEA]);
    }

    // Copy Player SCB collision depository result into `$0210`.
    a.lda_abs(layout.player_coll_dep);
    a.sta_abs(smoke_addrs::COLL_HIT);

    // Wait for next VBlank IRQ using authentic GTE/CMD 65SC02 spin loop (zero WAI/STP dependency).
    let wait_vb = a.pc();
    a.lda_zp(0x20);
    a.branch_back(0xF0, wait_vb); // BEQ wait_vb
    a.stz_zp(0x20);
    a.jmp(main_loop);

    assert!(
        a.pc() <= DATA_BASE,
        "smoke code ({:#06X}) overflowed DATA_BASE ({:#06X})",
        a.pc(),
        DATA_BASE
    );

    let mut payload = a.code;
    payload.resize(usize::from(DATA_BASE - SMOKE_ENTRY_PC), 0x00);
    payload.extend_from_slice(&data_buf);
    payload
}

/// Builds a complete `.lnx` cartridge image for the given [`LynxSmokeScenario`].
pub fn build_smoke_lnx(scenario: LynxSmokeScenario) -> Vec<u8> {
    let payload = build_smoke_payload(scenario);
    let mut bank0 = Vec::with_capacity(10 + payload.len());
    bank0.extend_from_slice(&WMLX_HLE_MAGIC);
    bank0.extend_from_slice(&SMOKE_ENTRY_PC.to_le_bytes());
    bank0.extend_from_slice(&SMOKE_ENTRY_PC.to_le_bytes());
    bank0.extend_from_slice(&(payload.len() as u16).to_le_bytes());
    bank0.extend_from_slice(&payload);

    let (name, page0, page1, rot, audin, eep, bank1) = match scenario {
        LynxSmokeScenario::SuzyScbMath => (
            "WASMULATOR SUZY MATH",
            512u16,
            0u16,
            LynxEffectiveOrientation::Normal,
            false,
            LynxEepromType::E93C46,
            Vec::new(),
        ),
        LynxSmokeScenario::MikeyHblankStereo => (
            "WASMULATOR HBLANK STEREO",
            512,
            0,
            LynxEffectiveOrientation::Normal,
            false,
            LynxEepromType::None,
            Vec::new(),
        ),
        LynxSmokeScenario::TateLeft90 => (
            "WASMULATOR TATE LEFT90",
            512,
            0,
            LynxEffectiveOrientation::Left90,
            false,
            LynxEepromType::None,
            Vec::new(),
        ),
        LynxSmokeScenario::TateRight90Lynx1 => (
            "WASMULATOR TATE RIGHT90",
            512,
            0,
            LynxEffectiveOrientation::Right90,
            false,
            LynxEepromType::None,
            Vec::new(),
        ),
        LynxSmokeScenario::LnxOEeprom93Cxx => {
            // Populate Bank 0 block 1 (AUDIN=0) -> 0xB0, block 257 (AUDIN=1) -> 0xB1, Bank 1 -> 0xC1.
            let page0 = 512usize;
            if bank0.len() < page0 * 258 {
                bank0.resize(page0 * 258, 0xFF);
            }
            bank0[page0] = 0xB0; // block 1, AUDIN=0
            bank0[page0 * 257] = 0xB1; // block 1, AUDIN=1
            let mut b1 = vec![0xFFu8; 256];
            b1[0] = 0xC1;
            (
                "WASMULATOR LNX EEPROM",
                512,
                256,
                LynxEffectiveOrientation::Normal,
                true,
                LynxEepromType::E93C46,
                b1,
            )
        }
    };

    build_lnx_image(
        name,
        "WASMULATOR",
        page0,
        page1,
        rot,
        audin,
        eep,
        false,
        &bank0,
        &bank1,
    )
}

/// Builds a standalone BLL `.o` homebrew executable image running [`LynxSmokeScenario::SuzyScbMath`].
pub fn build_smoke_bll_o() -> Vec<u8> {
    let payload = build_smoke_payload(LynxSmokeScenario::SuzyScbMath);
    build_bll_executable(SMOKE_ENTRY_PC, &payload)
}
