// SPDX-License-Identifier: MIT
//! Clean-room Game Boy / Game Boy Color Scanline & Mid-Line Catch-Up PPU (`160 × 144`).
//!
//! Models Mode 2 (OAM Scan), Mode 3 (Pixel Transfer with SCX/Window/OBJ variable duration and
//! incremental mid-line catch-up on register/VRAM/palette writes), Mode 0 (HBlank), Mode 1
//! (VBlank), exact single-line rising-edge `STAT` IRQ blocking, `LY`/`LYC` compare timing,
//! LCD off/on behavior, DMG vs CGB sprite priority & 10-OBJ limit, internal Window line counter,
//! VRAM Bank 0/1, CGB BG tile attributes, 8 BG + 8 OBJ RGB555 palettes (`BCPS/BCPD`, `OCPS/OCPD`),
//! CGB DMG-compat palettes, and optional CGB LCD color correction.

use serde::{Deserialize, Serialize};

use crate::profile::{
    CgbColorLut, CgbDmgCompatPalettes, GbEffectiveMode, GB_DISPLAY_HEIGHT, GB_DISPLAY_WIDTH,
    GB_DOTS_PER_SCANLINE,
};

/// PPU mode constants matching `STAT` bits 0..1.
pub const MODE_HBLANK: u8 = 0;
pub const MODE_VBLANK: u8 = 1;
pub const MODE_OAM_SCAN: u8 = 2;
pub const MODE_DRAWING: u8 = 3;

/// Single OAM sprite entry evaluated during Mode 2 (max 10 per scanline).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct OamSprite {
    pub y: u8,
    pub x: u8,
    pub tile: u8,
    pub attr: u8,
    pub oam_index: u8,
}

/// Output events emitted by ticking or writing PPU registers.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct PpuEvents {
    pub vblank_irq: bool,
    pub stat_irq: bool,
    /// Pulsed `true` on transition into Mode 0 (HBlank) on visible scanlines `LY < 144`
    /// to trigger CGB HBlank DMA (HDMA).
    pub entered_hblank: bool,
}

/// Complete DMG / CGB Picture Processing Unit (`160 × 144`).
#[derive(Clone, Serialize, Deserialize)]
pub struct Ppu {
    pub mode_kind: GbEffectiveMode,
    /// 2 × 8 KiB VRAM banks (`vram[0]` = DMG/CGB Bank 0, `vram[1]` = CGB Bank 1).
    pub vram: Vec<u8>,
    /// 160-byte Object Attribute Memory (`$FE00..=$FE9F`).
    pub oam: Vec<u8>,
    /// 64-byte CGB BG Palette RAM (8 palettes × 4 RGB555 colors).
    pub bg_cram: Vec<u8>,
    /// 64-byte CGB OBJ Palette RAM (8 palettes × 4 RGB555 colors).
    pub obj_cram: Vec<u8>,

    // PPU MMIO registers
    pub lcdc: u8,
    pub stat: u8,
    pub scy: u8,
    pub scx: u8,
    pub ly: u8,
    pub lyc: u8,
    pub bgp: u8,
    pub obp0: u8,
    pub obp1: u8,
    pub wy: u8,
    pub wx: u8,
    pub vbk: u8,
    pub bcps: u8,
    pub ocps: u8,
    /// CGB object priority mode register (`$FF6C` `OPRI`: bit 0 = 1 -> DMG X-priority, 0 -> CGB OAM-index).
    pub opri: u8,

    // Timing & state machine
    pub ppu_mode: u8,
    /// Mode reported to CPU `STAT` reads & OAM unlock (trails internal Mode 2/3/0 by 4 dots on DMG).
    pub stat_mode: u8,
    pub dot: u16,
    pub mode3_end: u16,
    pub rendered_x: u8,
    pub stat_irq_line: bool,
    pub lyc_coincidence: bool,
    pub wy_triggered: bool,
    pub win_line: u8,
    pub win_used_on_line: bool,
    /// True on the very first frame after LCD transitions `0 -> 1` (blank white frame + short line 0).
    pub lcd_first_frame: bool,
    pub lcd_just_enabled_line0: bool,
    pub lcd_first_line0_short: bool,
    pub frame_complete: bool,
    pub frame_count: u64,

    // Mode 2 latched sprites (up to 10 per scanline)
    pub line_sprites: [OamSprite; 10],
    pub line_sprite_count: u8,

    // Active runtime presentation configuration (kept outside guest-state equality if changed by host)
    #[serde(skip)]
    pub dmg_palette: [[u8; 3]; 4],
    #[serde(skip)]
    pub color_correction: bool,
    #[serde(skip)]
    pub color_lut: CgbColorLut,
    #[serde(skip)]
    pub framebuffer: Vec<u8>,
    #[serde(skip)]
    pub present_video: bool,
}

impl Default for Ppu {
    fn default() -> Self {
        Self::new(GbEffectiveMode::Dmg)
    }
}

impl Ppu {
    pub fn new(mode_kind: GbEffectiveMode) -> Self {
        let mut ppu = Self {
            mode_kind,
            vram: vec![0u8; 16_384],
            oam: vec![0u8; 160],
            bg_cram: vec![0xFFu8; 64],
            obj_cram: vec![0xFFu8; 64],
            lcdc: 0x91,
            stat: 0x85,
            scy: 0,
            scx: 0,
            ly: 0,
            lyc: 0,
            bgp: 0xFC,
            obp0: 0xFF,
            obp1: 0xFF,
            wy: 0,
            wx: 0,
            vbk: 0,
            bcps: 0,
            ocps: 0,
            opri: 0,
            ppu_mode: MODE_VBLANK,
            stat_mode: MODE_VBLANK,
            dot: 0,
            mode3_end: 252,
            rendered_x: 0,
            stat_irq_line: false,
            lyc_coincidence: true,
            wy_triggered: false,
            win_line: 0,
            win_used_on_line: false,
            lcd_first_frame: false,
            lcd_just_enabled_line0: false,
            lcd_first_line0_short: false,
            frame_complete: false,
            frame_count: 0,
            line_sprites: [OamSprite::default(); 10],
            line_sprite_count: 0,
            dmg_palette: crate::profile::DMG_PALETTE_CLASSIC_OLIVE,
            color_correction: true,
            color_lut: CgbColorLut::new(),
            framebuffer: vec![0xFFu8; GB_DISPLAY_WIDTH * GB_DISPLAY_HEIGHT * 4],
            present_video: true,
        };
        ppu.reset_post_boot(mode_kind, None);
        ppu
    }

    /// Cold power-on state (for BYO boot ROM execution: LCD off, VRAM/OAM zeroed).
    pub fn power_on(&mut self, mode_kind: GbEffectiveMode) {
        self.mode_kind = mode_kind;
        self.vram.fill(0);
        self.oam.fill(0);
        self.bg_cram.fill(0xFF);
        self.obj_cram.fill(0xFF);
        self.lcdc = 0x00;
        self.stat = 0x80;
        self.scy = 0;
        self.scx = 0;
        self.ly = 0;
        self.lyc = 0;
        self.bgp = 0xFC;
        self.obp0 = 0xFF;
        self.obp1 = 0xFF;
        self.wy = 0;
        self.wx = 0;
        self.vbk = 0;
        self.bcps = 0;
        self.ocps = 0;
        self.opri = u8::from(!mode_kind.is_cgb_native());
        self.ppu_mode = MODE_HBLANK;
        self.stat_mode = MODE_HBLANK;
        self.dot = 0;
        self.mode3_end = 252;
        self.rendered_x = 0;
        self.stat_irq_line = false;
        self.lyc_coincidence = true;
        self.wy_triggered = false;
        self.win_line = 0;
        self.win_used_on_line = false;
        self.lcd_first_frame = false;
        self.lcd_just_enabled_line0 = false;
        self.lcd_first_line0_short = false;
        self.frame_complete = false;
        self.frame_count = 0;
        self.line_sprite_count = 0;
        self.clear_framebuffer_white();
    }

    /// Clean-room post-boot PPU state aligned with DMG-ABC / CGB / CGB-DMG-compat boot ROM exit.
    pub fn reset_post_boot(
        &mut self,
        mode_kind: GbEffectiveMode,
        compat_palettes: Option<CgbDmgCompatPalettes>,
    ) {
        self.power_on(mode_kind);
        self.lcdc = 0x91;
        self.bgp = 0xFC;
        self.obp0 = 0xFF;
        self.obp1 = 0xFF;
        self.opri = u8::from(!mode_kind.is_cgb_native());

        if mode_kind == GbEffectiveMode::Dmg {
            // DMG-ABC boot ROM exit timing: LY=0, Mode 1 -> dot 404 (matches boot_hwio-dmgABCmgb).
            self.ly = 0x00;
            self.ppu_mode = MODE_VBLANK;
            self.stat_mode = MODE_VBLANK;
            self.dot = 404;
            self.lyc_coincidence = true;
            self.stat = 0x85;
        } else {
            // CGB post-boot: LY=0x90 Mode 1; CGB boot ROM leaves BCPS=$88 (readback $C8) in DMG-compat.
            self.ly = 0x90;
            self.ppu_mode = MODE_VBLANK;
            self.stat_mode = MODE_VBLANK;
            self.dot = 0;
            self.lyc_coincidence = false;
            self.stat = 0x81;
            if mode_kind == GbEffectiveMode::CgbDmgCompat {
                self.bcps = 0x88;
                self.ocps = 0x90;
            }
            if let Some(pal) = compat_palettes {
                self.load_dmg_compat_palettes(pal);
            }
        }
        self.stat_irq_line = self.compute_stat_irq_line();
    }

    /// Loads CGB DMG-compatibility RGB555 palettes into BG palette 0 and OBJ palettes 0 & 1.
    pub fn load_dmg_compat_palettes(&mut self, pal: CgbDmgCompatPalettes) {
        for (i, &c) in pal.bg.iter().enumerate() {
            let [lo, hi] = c.to_le_bytes();
            self.bg_cram[i * 2] = lo;
            self.bg_cram[i * 2 + 1] = hi;
        }
        for (i, &c) in pal.obj0.iter().enumerate() {
            let [lo, hi] = c.to_le_bytes();
            self.obj_cram[i * 2] = lo;
            self.obj_cram[i * 2 + 1] = hi;
        }
        for (i, &c) in pal.obj1.iter().enumerate() {
            let [lo, hi] = c.to_le_bytes();
            self.obj_cram[8 + i * 2] = lo;
            self.obj_cram[8 + i * 2 + 1] = hi;
        }
    }

    /// Restores skipped runtime fields after `load_state`.
    pub fn post_load_init(&mut self, dmg_palette: [[u8; 3]; 4], color_correction: bool) {
        self.dmg_palette = dmg_palette;
        self.color_correction = color_correction;
        self.color_lut = CgbColorLut::new();
        self.framebuffer = vec![0xFFu8; GB_DISPLAY_WIDTH * GB_DISPLAY_HEIGHT * 4];
        self.present_video = true;
    }

    #[inline]
    pub const fn lcd_enabled(&self) -> bool {
        (self.lcdc & 0x80) != 0
    }

    #[inline]
    pub fn framebuffer(&self) -> &[u8] {
        &self.framebuffer
    }

    /// Fills the framebuffer with the system's LCD-off blank white color.
    pub fn clear_framebuffer_white(&mut self) {
        let white = if self.mode_kind.is_cgb_hardware() {
            self.color_lut.lookup(0x7FFF, self.color_correction)
        } else {
            let c = self.dmg_palette[0];
            [c[0], c[1], c[2], 0xFF]
        };
        for px in self.framebuffer.chunks_exact_mut(4) {
            px.copy_from_slice(&white);
        }
    }

    #[inline]
    fn compute_stat_irq_line(&self) -> bool {
        let lyc_en = (self.stat & 0x40) != 0;
        if !self.lcd_enabled() {
            // Hardware keeps the frozen LYC coincidence comparator active on the internal STAT line
            // while LCD is off so re-enabling LCD with LYC==0 does not re-trigger (`stat_lyc_onoff`).
            return lyc_en && self.lyc_coincidence;
        }
        let m2_en = (self.stat & 0x20) != 0;
        let m1_en = (self.stat & 0x10) != 0;
        let m0_en = (self.stat & 0x08) != 0;

        (lyc_en && self.lyc_coincidence)
            || (m0_en && self.ppu_mode == MODE_HBLANK)
            || (m1_en && self.ppu_mode == MODE_VBLANK)
            || (m2_en && self.ppu_mode == MODE_OAM_SCAN)
    }

    #[inline]
    fn update_stat_irq(&mut self, events: &mut PpuEvents) {
        let new_line = self.compute_stat_irq_line();
        if !self.stat_irq_line && new_line {
            events.stat_irq = true;
        }
        self.stat_irq_line = new_line;
    }

    /// Updates `LYC == LY` coincidence flag and STAT IRQ line.
    #[inline]
    fn check_lyc(&mut self, events: &mut PpuEvents) {
        self.lyc_coincidence = self.ly == self.lyc;
        self.update_stat_irq(events);
    }

    /// Returns whether CPU VRAM reads (`$8000..=$9FFF`) are currently blocked by Mode 3.
    ///
    /// On DMG hardware (`lcdon_timing-GS`), VRAM reads are blocked as soon as the internal
    /// Mode 2 -> Mode 3 transition begins (`dot == 80`, 4 dots before `STAT` switches to Mode 3).
    #[inline]
    pub const fn vram_read_blocked(&self) -> bool {
        self.lcd_enabled() && (self.ppu_mode == MODE_DRAWING || self.stat_mode == MODE_DRAWING)
    }

    /// Returns whether CPU VRAM writes (`$8000..=$9FFF`) and CGB palette writes are blocked by Mode 3.
    #[inline]
    pub const fn vram_blocked(&self) -> bool {
        self.lcd_enabled() && self.stat_mode == MODE_DRAWING
    }

    /// Returns whether CPU OAM reads (`$FE00..=$FE9F`) are currently blocked by Mode 2 or 3.
    #[inline]
    pub const fn oam_blocked(&self) -> bool {
        self.lcd_enabled()
            && (self.ppu_mode == MODE_OAM_SCAN
                || self.stat_mode == MODE_OAM_SCAN
                || self.stat_mode == MODE_DRAWING)
    }

    /// Returns whether CPU OAM writes (`$FE00..=$FE9F`) are currently blocked.
    ///
    /// On DMG hardware (`lcdon_write_timing-GS`), OAM writes briefly succeed during the 4-dot
    /// Mode 2 -> Mode 3 transition (`ppu_mode == MODE_DRAWING && stat_mode == MODE_OAM_SCAN`).
    #[inline]
    pub const fn oam_write_blocked(&self) -> bool {
        if !self.lcd_enabled() {
            return false;
        }
        (self.stat_mode == MODE_OAM_SCAN && self.ppu_mode == MODE_OAM_SCAN)
            || self.stat_mode == MODE_DRAWING
    }

    /// Reads VRAM through the active bank (`VBK` bit 0 on CGB).
    #[inline]
    pub fn cpu_read_vram(&self, addr: u16) -> u8 {
        if self.vram_read_blocked() {
            return 0xFF;
        }
        let bank = if self.mode_kind.is_cgb_native() {
            usize::from(self.vbk & 1)
        } else {
            0
        };
        self.vram[bank * 8192 + usize::from(addr & 0x1FFF)]
    }

    /// Writes VRAM through the active bank (`VBK` bit 0 on CGB). Returns `Some(dirty_page_idx)` if written.
    #[inline]
    pub fn cpu_write_vram(&mut self, addr: u16, val: u8) -> Option<usize> {
        if self.vram_blocked() {
            return None;
        }
        let bank = if self.mode_kind.is_cgb_native() {
            usize::from(self.vbk & 1)
        } else {
            0
        };
        let idx = bank * 8192 + usize::from(addr & 0x1FFF);
        self.vram[idx] = val;
        Some(idx >> 12)
    }

    /// Direct VRAM write used by CGB GDMA/HDMA (bypasses CPU Mode 3 lock when LCD off or HBlank).
    #[inline]
    pub fn dma_write_vram(&mut self, offset: u16, val: u8) -> usize {
        let bank = if self.mode_kind.is_cgb_native() {
            usize::from(self.vbk & 1)
        } else {
            0
        };
        let idx = bank * 8192 + usize::from(offset & 0x1FFF);
        self.vram[idx] = val;
        idx >> 12
    }

    #[inline]
    pub fn cpu_read_oam(&self, addr: u16) -> u8 {
        if self.oam_blocked() {
            return 0xFF;
        }
        self.oam[usize::from(addr - 0xFE00)]
    }

    #[inline]
    pub fn cpu_write_oam(&mut self, addr: u16, val: u8) {
        if self.oam_write_blocked() {
            return;
        }
        self.oam[usize::from(addr - 0xFE00)] = val;
    }

    /// Reads PPU MMIO register (`$FF40..=$FF4B`, `$FF4F`, `$FF68..=$FF6C`).
    pub fn read_reg(&self, addr: u16) -> u8 {
        match addr {
            0xFF40 => self.lcdc,
            0xFF41 => {
                let mode_bits = if self.lcd_enabled() {
                    self.stat_mode & 0x03
                } else {
                    0
                };
                0x80 | (self.stat & 0x78) | (u8::from(self.lyc_coincidence) << 2) | mode_bits
            }
            0xFF42 => self.scy,
            0xFF43 => self.scx,
            0xFF44 => self.ly,
            0xFF45 => self.lyc,
            0xFF47 => self.bgp,
            0xFF48 => self.obp0,
            0xFF49 => self.obp1,
            0xFF4A => self.wy,
            0xFF4B => self.wx,
            0xFF4F => {
                if self.mode_kind.is_cgb_hardware() {
                    (self.vbk & 0x01) | 0xFE
                } else {
                    0xFF
                }
            }
            0xFF68 => {
                if self.mode_kind.is_cgb_hardware() {
                    (self.bcps & 0xBF) | 0x40
                } else {
                    0xFF
                }
            }
            0xFF69 => {
                if !self.mode_kind.is_cgb_native() || self.vram_blocked() {
                    0xFF
                } else {
                    self.bg_cram[usize::from(self.bcps & 0x3F)]
                }
            }
            0xFF6A => {
                if self.mode_kind.is_cgb_hardware() {
                    (self.ocps & 0xBF) | 0x40
                } else {
                    0xFF
                }
            }
            0xFF6B => {
                if !self.mode_kind.is_cgb_native() || self.vram_blocked() {
                    0xFF
                } else {
                    self.obj_cram[usize::from(self.ocps & 0x3F)]
                }
            }
            0xFF6C if self.mode_kind.is_cgb_native() => (self.opri & 0x01) | 0xFE,
            _ => 0xFF,
        }
    }

    /// Writes PPU MMIO register (`$FF40..=$FF4B`, `$FF4F`, `$FF68..=$FF6C`), catching up
    /// mid-line pixel rendering when modified during Mode 3.
    pub fn write_reg(&mut self, addr: u16, val: u8) -> PpuEvents {
        let mut events = PpuEvents::default();

        // Mid-line catch-up before mutating rendering registers during Mode 3.
        if self.lcd_enabled()
            && self.ppu_mode == MODE_DRAWING
            && matches!(
                addr,
                0xFF40 | 0xFF42 | 0xFF43 | 0xFF47 | 0xFF48 | 0xFF49 | 0xFF4A | 0xFF4B
            )
        {
            self.catch_up_mode3_pixels();
        }

        match addr {
            0xFF40 => {
                let was_on = self.lcd_enabled();
                let now_on = (val & 0x80) != 0;
                self.lcdc = val;
                if was_on && !now_on {
                    // Turning LCD OFF: reset LY, dot, mode -> 0 (preserve LYC coincidence & STAT line).
                    self.ly = 0;
                    self.dot = 0;
                    self.ppu_mode = MODE_HBLANK;
                    self.stat_mode = MODE_HBLANK;
                    self.rendered_x = 0;
                    self.wy_triggered = false;
                    self.win_line = 0;
                    self.win_used_on_line = false;
                    self.lcd_first_frame = false;
                    self.lcd_just_enabled_line0 = false;
                    self.lcd_first_line0_short = false;
                    self.stat_irq_line = self.compute_stat_irq_line();
                    self.clear_framebuffer_white();
                } else if !was_on && now_on {
                    // Turning LCD ON: starts at LY=0 in Mode 0 for 76 dots (line 0 is 452 dots),
                    // first frame blank.
                    self.ly = 0;
                    self.dot = 0;
                    self.ppu_mode = MODE_HBLANK;
                    self.stat_mode = MODE_HBLANK;
                    self.rendered_x = 0;
                    self.wy_triggered = self.wy == 0;
                    self.win_line = 0;
                    self.win_used_on_line = false;
                    self.lcd_first_frame = true;
                    self.lcd_just_enabled_line0 = true;
                    self.lcd_first_line0_short = true;
                    self.line_sprite_count = 0;
                    self.check_lyc(&mut events);
                }
            }
            0xFF41 => {
                // DMG STAT write bug: writing STAT during Mode 0, Mode 1, or LY==LYC briefly
                // enables all STAT sources, causing a rising edge if stat_irq_line was low.
                if !self.mode_kind.is_cgb_hardware()
                    && self.lcd_enabled()
                    && !self.stat_irq_line
                    && (self.ppu_mode == MODE_HBLANK
                        || self.ppu_mode == MODE_VBLANK
                        || self.lyc_coincidence)
                {
                    events.stat_irq = true;
                    self.stat_irq_line = true;
                }
                self.stat = (val & 0x78) | 0x80;
                self.update_stat_irq(&mut events);
            }
            0xFF42 => self.scy = val,
            0xFF43 => self.scx = val,
            0xFF44 => {
                // LY is read-only.
            }
            0xFF45 => {
                self.lyc = val;
                if self.lcd_enabled() {
                    self.check_lyc(&mut events);
                }
            }
            0xFF47 => self.bgp = val,
            0xFF48 => self.obp0 = val,
            0xFF49 => self.obp1 = val,
            0xFF4A => {
                self.wy = val;
                if self.lcd_enabled() && self.ly < 144 && self.ly == self.wy {
                    self.wy_triggered = true;
                }
            }
            0xFF4B => self.wx = val,
            0xFF4F => {
                if self.mode_kind.is_cgb_native() {
                    self.vbk = val & 0x01;
                }
            }
            0xFF68 => {
                if self.mode_kind.is_cgb_hardware() {
                    self.bcps = val & 0xBF;
                }
            }
            0xFF69 => {
                if self.mode_kind.is_cgb_hardware() {
                    if self.mode_kind.is_cgb_native() && !self.vram_blocked() {
                        let idx = usize::from(self.bcps & 0x3F);
                        self.bg_cram[idx] = val;
                    }
                    // Auto-increment ALWAYS advances even when blocked during Mode 3
                    // (`samesuite/ppu/blocking_bgpi_increase.gb`)!
                    if (self.bcps & 0x80) != 0 {
                        self.bcps = 0x80 | ((self.bcps.wrapping_add(1)) & 0x3F);
                    }
                }
            }
            0xFF6A => {
                if self.mode_kind.is_cgb_hardware() {
                    self.ocps = val & 0xBF;
                }
            }
            0xFF6B => {
                if self.mode_kind.is_cgb_hardware() {
                    if self.mode_kind.is_cgb_native() && !self.vram_blocked() {
                        let idx = usize::from(self.ocps & 0x3F);
                        self.obj_cram[idx] = val;
                    }
                    if (self.ocps & 0x80) != 0 {
                        self.ocps = 0x80 | ((self.ocps.wrapping_add(1)) & 0x3F);
                    }
                }
            }
            0xFF6C if self.mode_kind.is_cgb_native() => {
                self.opri = val & 0x01;
            }
            _ => {}
        }

        events
    }

    /// Evaluates up to 10 OAM sprites intersecting `self.ly` during Mode 2 (OAM index order `0..40`).
    fn scan_oam_line(&mut self) {
        let sprite_h: i32 = if (self.lcdc & 0x04) != 0 { 16 } else { 8 };
        let ly = i32::from(self.ly);
        let mut count = 0usize;
        for idx in 0..40usize {
            let base = idx * 4;
            let raw_y = self.oam[base];
            let sy = i32::from(raw_y) - 16;
            if ly >= sy && ly < sy + sprite_h {
                self.line_sprites[count] = OamSprite {
                    y: raw_y,
                    x: self.oam[base + 1],
                    tile: self.oam[base + 2],
                    attr: self.oam[base + 3],
                    oam_index: idx as u8,
                };
                count += 1;
                if count == 10 {
                    break;
                }
            }
        }
        self.line_sprite_count = count as u8;
    }

    /// Computes Mode 3 duration in dots (base 172 + SCX fine scroll + Window + OBJ penalties).
    fn compute_mode3_duration(&self) -> u16 {
        let mut dots: u16 = 172;
        // SCX & 7 initial pixel discard penalty.
        let scx_mod = u16::from(self.scx & 7);
        dots += scx_mod;

        // Window activation penalty (+6 dots when window activates on this scanline).
        let win_active = self.wy_triggered
            && (self.lcdc & 0x20) != 0
            && self.wx <= 166
            && (self.mode_kind.is_cgb_native() || (self.lcdc & 0x01) != 0);
        if win_active {
            dots += 6;
        }

        // Sprite fetch penalties: 6 dots per visible sprite + tile alignment stall per distinct tile column.
        if (self.lcdc & 0x02) != 0 && self.line_sprite_count > 0 {
            let mut seen_cols = 0u32;
            for i in 0..usize::from(self.line_sprite_count) {
                let sp = self.line_sprites[i];
                if sp.x >= 168 {
                    continue;
                }
                dots += 6;
                let col_pos = if sp.x == 0 {
                    0u16
                } else {
                    (u16::from(sp.x) + scx_mod) >> 3
                };
                let col_bit = 1u32 << (col_pos & 31);
                if (seen_cols & col_bit) == 0 {
                    seen_cols |= col_bit;
                    let align = if sp.x == 0 {
                        5u16
                    } else {
                        5u16.saturating_sub((u16::from(sp.x) + scx_mod) & 7)
                    };
                    dots += align;
                }
            }
        }

        dots.min(289)
    }

    /// Catches up scanline pixel rendering up to the current Mode 3 dot position.
    #[inline]
    fn catch_up_mode3_pixels(&mut self) {
        if !self.present_video || self.lcd_first_frame || self.ly >= 144 {
            return;
        }
        // Pixels emit roughly starting ~12 dots into Mode 3 (`dot >= 92`).
        let elapsed = self.dot.saturating_sub(80 + 12);
        let target_x = elapsed.min(GB_DISPLAY_WIDTH as u16) as u8;
        if target_x > self.rendered_x {
            self.render_scanline_range(self.rendered_x, target_x);
            self.rendered_x = target_x;
        }
    }

    /// Renders pixels `[start_x, end_x)` of scanline `self.ly` into `self.framebuffer`.
    fn render_scanline_range(&mut self, start_x: u8, end_x: u8) {
        if start_x >= end_x || self.ly >= 144 {
            return;
        }
        let ly = self.ly;
        let row_base = usize::from(ly) * GB_DISPLAY_WIDTH * 4;
        let is_cgb_native = self.mode_kind.is_cgb_native();
        let is_cgb_hw = self.mode_kind.is_cgb_hardware();
        let dmg_obj_prio = !is_cgb_native || (self.opri & 0x01) != 0;

        let bg_master_enable = (self.lcdc & 0x01) != 0;
        let obj_enable = (self.lcdc & 0x02) != 0;
        let obj_16 = (self.lcdc & 0x04) != 0;
        let bg_map_base: usize = if (self.lcdc & 0x08) != 0 {
            0x1C00
        } else {
            0x1800
        };
        let signed_tiles = (self.lcdc & 0x10) == 0;
        let win_enable = (self.lcdc & 0x20) != 0 && self.wy_triggered;
        let win_map_base: usize = if (self.lcdc & 0x40) != 0 {
            0x1C00
        } else {
            0x1800
        };

        let sprite_h: i32 = if obj_16 { 16 } else { 8 };
        let sprite_count = usize::from(self.line_sprite_count);

        for x in start_x..end_x {
            // 1. Evaluate Background or Window pixel.
            let mut bg_color_id = 0u8;
            let mut bg_palette_idx = 0u8;
            let mut bg_priority_bit = false;

            let use_window = win_enable
                && (is_cgb_native || bg_master_enable)
                && i32::from(x) + 7 >= i32::from(self.wx);

            if use_window {
                self.win_used_on_line = true;
                let wx = (i32::from(x) + 7 - i32::from(self.wx)) as usize;
                let wy = usize::from(self.win_line);
                let tile_col = (wx >> 3) & 31;
                let tile_row = (wy >> 3) & 31;
                let map_idx = win_map_base + tile_row * 32 + tile_col;
                let tile_num = self.vram[map_idx];
                let attr = if is_cgb_native {
                    self.vram[8192 + map_idx]
                } else {
                    0
                };
                bg_palette_idx = attr & 0x07;
                bg_priority_bit = (attr & 0x80) != 0;
                let tile_bank = if is_cgb_native && (attr & 0x08) != 0 {
                    8192usize
                } else {
                    0
                };
                let fine_x = if (attr & 0x20) != 0 {
                    wx & 7
                } else {
                    7 - (wx & 7)
                };
                let fine_y = if (attr & 0x40) != 0 {
                    7 - (wy & 7)
                } else {
                    wy & 7
                };
                let tile_addr = tile_data_offset(tile_num, signed_tiles) + fine_y * 2;
                let lo = self.vram[tile_bank + tile_addr];
                let hi = self.vram[tile_bank + tile_addr + 1];
                bg_color_id = (((hi >> fine_x) & 1) << 1) | ((lo >> fine_x) & 1);
            } else if is_cgb_native || bg_master_enable {
                let bx = usize::from(x.wrapping_add(self.scx));
                let by = usize::from(ly.wrapping_add(self.scy));
                let tile_col = (bx >> 3) & 31;
                let tile_row = (by >> 3) & 31;
                let map_idx = bg_map_base + tile_row * 32 + tile_col;
                let tile_num = self.vram[map_idx];
                let attr = if is_cgb_native {
                    self.vram[8192 + map_idx]
                } else {
                    0
                };
                bg_palette_idx = attr & 0x07;
                bg_priority_bit = (attr & 0x80) != 0;
                let tile_bank = if is_cgb_native && (attr & 0x08) != 0 {
                    8192usize
                } else {
                    0
                };
                let fine_x = if (attr & 0x20) != 0 {
                    bx & 7
                } else {
                    7 - (bx & 7)
                };
                let fine_y = if (attr & 0x40) != 0 {
                    7 - (by & 7)
                } else {
                    by & 7
                };
                let tile_addr = tile_data_offset(tile_num, signed_tiles) + fine_y * 2;
                let lo = self.vram[tile_bank + tile_addr];
                let hi = self.vram[tile_bank + tile_addr + 1];
                bg_color_id = (((hi >> fine_x) & 1) << 1) | ((lo >> fine_x) & 1);
            }

            // 2. Evaluate highest-priority non-transparent OBJ pixel overlapping `x`.
            let mut best_obj_color = 0u8;
            let mut best_obj_attr = 0u8;
            let mut best_obj_x = u16::MAX;
            let mut best_obj_oam = u8::MAX;

            if obj_enable && sprite_count > 0 {
                let px_i = i32::from(x);
                for i in 0..sprite_count {
                    let sp = self.line_sprites[i];
                    let sx = i32::from(sp.x) - 8;
                    if px_i < sx || px_i >= sx + 8 {
                        continue;
                    }
                    // Priority check before VRAM fetch: skip sprites strictly lower priority than current winner.
                    if best_obj_color != 0 {
                        if dmg_obj_prio {
                            let sp_x = u16::from(sp.x);
                            if sp_x > best_obj_x
                                || (sp_x == best_obj_x && sp.oam_index > best_obj_oam)
                            {
                                continue;
                            }
                        } else if sp.oam_index > best_obj_oam {
                            continue;
                        }
                    }

                    let mut local_y = i32::from(ly) - (i32::from(sp.y) - 16);
                    if (sp.attr & 0x40) != 0 {
                        local_y = (sprite_h - 1) - local_y;
                    }
                    let tile_idx = if obj_16 {
                        (sp.tile & 0xFE) + u8::from(local_y >= 8)
                    } else {
                        sp.tile
                    };
                    let row_in_tile = (local_y & 7) as usize;
                    let local_x = (px_i - sx) as usize;
                    let bit = if (sp.attr & 0x20) != 0 {
                        local_x
                    } else {
                        7 - local_x
                    };
                    let vram_bank = if is_cgb_native && (sp.attr & 0x08) != 0 {
                        8192usize
                    } else {
                        0
                    };
                    let addr = vram_bank + usize::from(tile_idx) * 16 + row_in_tile * 2;
                    let lo = self.vram[addr];
                    let hi = self.vram[addr + 1];
                    let c = (((hi >> bit) & 1) << 1) | ((lo >> bit) & 1);
                    if c != 0 {
                        best_obj_color = c;
                        best_obj_attr = sp.attr;
                        best_obj_x = u16::from(sp.x);
                        best_obj_oam = sp.oam_index;
                    }
                }
            }

            // 3. Resolve BG vs OBJ priority and map final color to RGBA8888.
            let obj_wins = if best_obj_color == 0 {
                false
            } else if bg_color_id == 0 {
                true
            } else if is_cgb_native {
                if !bg_master_enable {
                    true
                } else {
                    !bg_priority_bit && (best_obj_attr & 0x80) == 0
                }
            } else {
                (best_obj_attr & 0x80) == 0
            };

            let rgba = if obj_wins {
                if is_cgb_native {
                    let pal = usize::from(best_obj_attr & 0x07);
                    let off = pal * 8 + usize::from(best_obj_color) * 2;
                    let rgb555 = u16::from_le_bytes([self.obj_cram[off], self.obj_cram[off + 1]]);
                    self.color_lut.lookup(rgb555, self.color_correction)
                } else {
                    let use_obp1 = (best_obj_attr & 0x10) != 0;
                    let reg = if use_obp1 { self.obp1 } else { self.obp0 };
                    let shade = (reg >> (best_obj_color * 2)) & 0x03;
                    if is_cgb_hw {
                        let pal = usize::from(use_obp1);
                        let off = pal * 8 + usize::from(shade) * 2;
                        let rgb555 =
                            u16::from_le_bytes([self.obj_cram[off], self.obj_cram[off + 1]]);
                        self.color_lut.lookup(rgb555, self.color_correction)
                    } else {
                        let c = self.dmg_palette[usize::from(shade)];
                        [c[0], c[1], c[2], 0xFF]
                    }
                }
            } else if is_cgb_native {
                let off = usize::from(bg_palette_idx) * 8 + usize::from(bg_color_id) * 2;
                let rgb555 = u16::from_le_bytes([self.bg_cram[off], self.bg_cram[off + 1]]);
                self.color_lut.lookup(rgb555, self.color_correction)
            } else {
                let shade = if bg_master_enable {
                    (self.bgp >> (bg_color_id * 2)) & 0x03
                } else {
                    0
                };
                if is_cgb_hw {
                    let off = usize::from(shade) * 2;
                    let rgb555 = u16::from_le_bytes([self.bg_cram[off], self.bg_cram[off + 1]]);
                    self.color_lut.lookup(rgb555, self.color_correction)
                } else {
                    let c = self.dmg_palette[usize::from(shade)];
                    [c[0], c[1], c[2], 0xFF]
                }
            };

            let dst = row_base + usize::from(x) * 4;
            self.framebuffer[dst..dst + 4].copy_from_slice(&rgba);
        }
    }

    /// Advances the PPU by `dot_cycles` (at `4.194304 MHz`: `4` normal speed, `2` CGB double-speed).
    pub fn tick_dots(&mut self, dot_cycles: u16) -> PpuEvents {
        let mut events = PpuEvents::default();
        if !self.lcd_enabled() {
            return events;
        }

        let mut rem = dot_cycles;
        while rem > 0 {
            let step = rem.min(2);
            rem -= step;
            self.dot += step;

            if self.ppu_mode != MODE_VBLANK {
                let line_len: u16 = if self.lcd_first_line0_short {
                    452
                } else {
                    GB_DOTS_PER_SCANLINE as u16
                };

                // Visible scanline (0..=143).
                if self.lcd_just_enabled_line0 {
                    // First line after LCD enabled starts in Mode 0 until dot 80, then enters Mode 3.
                    if self.ppu_mode == MODE_HBLANK && self.dot >= 80 && self.dot < 252 {
                        self.lcd_just_enabled_line0 = false;
                        self.ppu_mode = MODE_DRAWING;
                        self.stat_mode = MODE_DRAWING;
                        self.rendered_x = 0;
                        self.win_used_on_line = false;
                        self.mode3_end = 80 + self.compute_mode3_duration();
                        self.update_stat_irq(&mut events);
                    }
                } else {
                    // On visible lines 1..143 (and line 0 after line 153), STAT mode bits, OAM lock,
                    // and LYC coincidence latch 4 dots after LY increments (`lcdon_timing-GS` $6F).
                    if self.ppu_mode == MODE_OAM_SCAN
                        && self.stat_mode != MODE_OAM_SCAN
                        && self.dot >= 4
                    {
                        self.stat_mode = MODE_OAM_SCAN;
                        self.check_lyc(&mut events);
                    }
                    // Mode 2 -> Mode 3 internal transition at dot 80; STAT/VRAM lock switches at dot 84.
                    if self.ppu_mode == MODE_OAM_SCAN && self.dot >= 80 {
                        self.scan_oam_line();
                        self.ppu_mode = MODE_DRAWING;
                        self.rendered_x = 0;
                        self.win_used_on_line = false;
                        self.mode3_end = 80 + self.compute_mode3_duration();
                        self.update_stat_irq(&mut events);
                    }
                    if self.ppu_mode == MODE_DRAWING
                        && self.stat_mode == MODE_OAM_SCAN
                        && self.dot >= 84
                    {
                        self.stat_mode = MODE_DRAWING;
                    }
                    if self.ppu_mode == MODE_DRAWING && self.dot >= self.mode3_end {
                        // Mode 3 -> Mode 0 (HBlank) internal transition: finish rendering & fire Mode 0 IRQ.
                        if self.present_video && !self.lcd_first_frame && self.rendered_x < 160 {
                            self.render_scanline_range(self.rendered_x, 160);
                            self.rendered_x = 160;
                        }
                        if self.win_used_on_line {
                            self.win_line = self.win_line.wrapping_add(1);
                        }
                        self.ppu_mode = MODE_HBLANK;
                        events.entered_hblank = true;
                        self.update_stat_irq(&mut events);
                    }
                    if self.ppu_mode == MODE_HBLANK
                        && self.stat_mode == MODE_DRAWING
                        && self.dot
                            >= self.mode3_end + if self.lcd_first_line0_short { 0 } else { 1 }
                    {
                        self.stat_mode = MODE_HBLANK;
                    }
                }

                // CGB VBlank Mode 2 STAT quirk fires 4 dots before VBlank (`ly == 143, dot == 452`).
                if self.mode_kind.is_cgb_hardware()
                    && self.ly == 143
                    && self.dot == 452
                    && (self.stat & 0x20) != 0
                    && !self.stat_irq_line
                {
                    events.stat_irq = true;
                    self.stat_irq_line = true;
                }

                if self.dot >= line_len {
                    self.dot -= line_len;
                    self.lcd_first_line0_short = false;
                    self.ly += 1;
                    if self.ly == 144 {
                        // Enter VBlank (Mode 1).
                        self.ppu_mode = MODE_VBLANK;
                        self.stat_mode = MODE_VBLANK;
                        events.vblank_irq = true;
                        // DMG hardware quirk (`vblank_stat_intr-GS`): OAM STAT interrupt (bit 5)
                        // also triggers when entering VBlank at LY=144.
                        if !self.mode_kind.is_cgb_hardware()
                            && (self.stat & 0x20) != 0
                            && !self.stat_irq_line
                        {
                            events.stat_irq = true;
                            self.stat_irq_line = true;
                        }
                        self.check_lyc(&mut events);
                        self.wy_triggered = false;
                        self.win_line = 0;
                        if self.lcd_first_frame {
                            self.clear_framebuffer_white();
                            self.lcd_first_frame = false;
                        }
                        self.frame_complete = true;
                        self.frame_count = self.frame_count.wrapping_add(1);
                    } else {
                        self.ppu_mode = MODE_OAM_SCAN;
                        // STAT bits 0..1, OAM write lock, and LYC==LY stay cleared for the first
                        // 4 dots (`dot < 4`, `lcdon_timing-GS` Cycle $6F) while LY transitions.
                        self.stat_mode = MODE_HBLANK;
                        self.lyc_coincidence = false;
                        if self.ly == self.wy {
                            self.wy_triggered = true;
                        }
                        self.update_stat_irq(&mut events);
                    }
                }
            } else {
                // VBlank scanlines (144..=153).
                // On line 153, LY switches from 153 -> 0 after 4 dots while remaining in Mode 1.
                if self.ly == 153 && self.dot >= 4 {
                    self.ly = 0;
                    self.check_lyc(&mut events);
                }
                if self.dot >= GB_DOTS_PER_SCANLINE as u16 {
                    self.dot -= GB_DOTS_PER_SCANLINE as u16;
                    if self.ly == 0 {
                        // Finished line 153 (LY already wrapped to 0 at dot 4) -> enter line 0 Mode 2.
                        self.ppu_mode = MODE_OAM_SCAN;
                        self.stat_mode = MODE_OAM_SCAN;
                        self.wy_triggered = self.wy == 0;
                        self.win_line = 0;
                        self.check_lyc(&mut events);
                    } else {
                        self.ly += 1;
                        self.check_lyc(&mut events);
                    }
                }
            }
        }

        events
    }

    /// Renders a 256×192 RGBA8888 tile data debug atlas of VRAM Bank 0 (384 tiles, 16×24 grid)
    /// for [`wasmulator_core_api::DebugInspector::inspect_video_state`].
    pub fn render_tile_atlas(&self) -> Vec<u8> {
        let atlas_w = 16 * 8; // 128 px
        let atlas_h = 24 * 8; // 192 px
        let mut out = vec![0xFFu8; atlas_w * atlas_h * 4];
        for tile in 0..384usize {
            let tx = (tile % 16) * 8;
            let ty = (tile / 16) * 8;
            let base = tile * 16;
            for row in 0..8usize {
                let lo = self.vram[base + row * 2];
                let hi = self.vram[base + row * 2 + 1];
                for col in 0..8usize {
                    let bit = 7 - col;
                    let cid = (((hi >> bit) & 1) << 1) | ((lo >> bit) & 1);
                    let c = self.dmg_palette[usize::from(cid)];
                    let dst = ((ty + row) * atlas_w + (tx + col)) * 4;
                    out[dst] = c[0];
                    out[dst + 1] = c[1];
                    out[dst + 2] = c[2];
                    out[dst + 3] = 0xFF;
                }
            }
        }
        out
    }
}

/// Computes VRAM tile byte offset (`0x0000..=0x17FF`) for BG/Window tile number.
#[inline]
const fn tile_data_offset(tile_num: u8, signed_mode: bool) -> usize {
    if signed_mode {
        // `$8800` addressing: signed index `-128..=127` around `$9000` (offset `0x1000`).
        (0x1000isize + (tile_num as i8 as isize) * 16) as usize
    } else {
        // `$8000` addressing: unsigned index `0..=255`.
        (tile_num as usize) * 16
    }
}
