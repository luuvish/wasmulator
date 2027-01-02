// SPDX-License-Identifier: MIT
//! Complete Commodore Amiga 500 (OCS/ECS) & Amiga 1200 (AGA) system bus implementing
//! [`wasmulator_cpu_m68k::BusM68k`] statically (zero `dyn` in hot loops):
//! - Chip RAM (`$000000..$1FFFFF`, `512`/`1024`/`2048` KiB) with `CIAA OVL` Kickstart overlay
//! - Zorro II Autoconfig Fast RAM (`$200000..$9FFFFF`, `0`/`2`/`4`/`8` MiB)
//! - Slow / Ranger RAM (`$C00000..$C7FFFF`, `0`/`512` KiB on A500)
//! - Dual MOS 8520 CIA (`CIAA` `$BFE001` -> Level 2 `PORTS`, `CIAB` `$BFD000` -> Level 6 `EXTER`)
//! - Custom Chipset (`$DFF000..$DFF1FF`: Paula `DMACON`/`INTENA`/`INTREQ`/`ADKCON`/Audio/Floppy,
//!   Agnus/Alice Copper & 4-ch Blitter, Denise/Lisa OCS/ECS/AGA Video)
//! - A1200 Gayle IDE (`$DA0000..$DA3FFF`, `$DE1000`) & Autoconfig (`$E80000..$E8FFFF`)
//! - Deterministic BCD Real-Time Clock (`$DC0000..$DCFFFF`)
//! - Kickstart ROM (`$F80000..$FFFFFF`, 512 KiB clean-room HLE stub or 256/512 KiB BYO ROM)
//! - 4 KiB Dirty-Page bitset write-watch across Chip, Slow, and Fast RAM for Adaptive Rewind.

use serde::{Deserialize, Serialize};
use wasmulator_cpu_m68k::BusM68k;

use crate::audio::PaulaAudio;
use crate::blitter::AmigaBlitter;
use crate::cia::{AmigaKeyboard, Cia8520};
use crate::copper::AmigaCopper;
use crate::hle_kickstart::{build_hle_kickstart_rom, HleKickstartState};
use crate::input::AmigaInputState;
use crate::profile::{
    AmigaConfig, AmigaModel, AmigaRegion, AMIGA_CCK_PER_LINE, AMIGA_KICKSTART_512K,
    AMIGA_MAX_CHIP_RAM_BYTES, AMIGA_MAX_FAST_RAM_BYTES, AMIGA_MAX_SLOW_RAM_BYTES,
};
use crate::storage::{AutoconfigController, GayleIdeController, PaulaFloppyController};
use crate::video::AmigaVideo;

/// Total tracked 4 KiB pages: 512 (2M Chip) + 128 (512K Slow) + 2048 (8M Fast) = 2688 pages = 42 u64 words.
pub const DIRTY_PAGE_WORDS: usize =
    (AMIGA_MAX_CHIP_RAM_BYTES + AMIGA_MAX_SLOW_RAM_BYTES + AMIGA_MAX_FAST_RAM_BYTES) / (4096 * 64);

const CHIP_PAGE_BASE: usize = 0;
const SLOW_PAGE_BASE: usize = AMIGA_MAX_CHIP_RAM_BYTES / 4096;
const FAST_PAGE_BASE: usize = (AMIGA_MAX_CHIP_RAM_BYTES + AMIGA_MAX_SLOW_RAM_BYTES) / 4096;

/// Paula `INTREQ`/`INTENA` bit masks.
pub mod int_bits {
    pub const TBE: u16 = 1 << 0;
    pub const DSKBLK: u16 = 1 << 1;
    pub const SOFT: u16 = 1 << 2;
    pub const PORTS: u16 = 1 << 3;
    pub const COPER: u16 = 1 << 4;
    pub const VERTB: u16 = 1 << 5;
    pub const BLIT: u16 = 1 << 6;
    pub const AUD0: u16 = 1 << 7;
    pub const AUD1: u16 = 1 << 8;
    pub const AUD2: u16 = 1 << 9;
    pub const AUD3: u16 = 1 << 10;
    pub const RBF: u16 = 1 << 11;
    pub const DSKSYN: u16 = 1 << 12;
    pub const EXTER: u16 = 1 << 13;
    pub const INTEN: u16 = 1 << 14;
}

/// Paula `DMACON` bit masks.
pub mod dma_bits {
    pub const AUD0EN: u16 = 1 << 0;
    pub const AUD1EN: u16 = 1 << 1;
    pub const AUD2EN: u16 = 1 << 2;
    pub const AUD3EN: u16 = 1 << 3;
    pub const DSKEN: u16 = 1 << 4;
    pub const SPREN: u16 = 1 << 5;
    pub const BLTEN: u16 = 1 << 6;
    pub const COPEN: u16 = 1 << 7;
    pub const BPLEN: u16 = 1 << 8;
    pub const DMAEN: u16 = 1 << 9;
    pub const BLTPRI: u16 = 1 << 10;
    pub const BZERO: u16 = 1 << 13;
    pub const BBUSY: u16 = 1 << 14;
}

/// Serializable snapshot of core custom-chip control registers (`DMACON`/`INTENA`/`INTREQ`/`ADKCON`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CustomControlSaveState {
    pub dmacon: u16,
    pub intena: u16,
    pub intreq: u16,
    pub adkcon: u16,
    pub serdatr: u16,
    pub serper: u16,
    pub beam_vpos: u16,
    pub beam_hpos: u16,
    pub copper_line_hpos: u16,
    pub eclk_rem: u32,
    pub frame_counter_rtc: u64,
    pub rtc_ctrl: [u8; 3],
}

/// Complete Commodore Amiga 500 / 1200 concrete hardware bus.
pub struct AmigaBus {
    pub config: AmigaConfig,

    /// Chip RAM (`512` / `1024` / `2048` KiB).
    pub chip_ram: Vec<u8>,
    /// Slow / Ranger RAM (`0` / `512` KiB at `$C00000`, A500 only).
    pub slow_ram: Vec<u8>,
    /// Zorro II Fast RAM (`0` / `2` / `4` / `8` MiB at `$200000`).
    pub fast_ram: Vec<u8>,
    /// 512 KiB Kickstart ROM (`$F80000..$FFFFFF`; 256 KiB BYO mirrored into both halves).
    pub kickstart_rom: Vec<u8>,
    pub using_byo_kickstart: bool,

    /// Core Paula/Agnus control registers (bits 0..14; bit 15 is set/clear on write).
    pub dmacon: u16,
    pub intena: u16,
    pub intreq: u16,
    pub adkcon: u16,
    pub serdatr: u16,
    pub serper: u16,

    /// Live beam position exposed via `VPOSR` (`$004`) & `VHPOSR` (`$006`).
    pub beam_vpos: u16,
    pub beam_hpos: u16,
    /// Horizontal color-clock cursor reached by Copper on the current scanline (`0..=227`).
    pub copper_line_hpos: u16,
    /// Remainder accumulator converting CCK ticks into CIA E-clocks (`CCK / 5`).
    pub eclk_rem: u32,
    /// Deterministic frame counter used by `$DC0000` RTC (zero wall-clock entropy!).
    pub frame_counter_rtc: u64,
    /// Writable MSM6242B RTC control registers `$D` (`[0]`), `$E` (`[1]`), `$F` (`[2]`).
    pub rtc_ctrl: [u8; 3],

    pub ciaa: Cia8520,
    pub ciab: Cia8520,
    pub keyboard: AmigaKeyboard,
    pub input: AmigaInputState,
    pub copper: AmigaCopper,
    pub blitter: AmigaBlitter,
    pub video: AmigaVideo,
    pub audio: PaulaAudio,
    pub floppy: PaulaFloppyController,
    pub ide: GayleIdeController,
    pub autoconfig: AutoconfigController,
    pub hle: HleKickstartState,

    /// 4 KiB dirty-page write-watch bitset for Adaptive Dirty-Page Rewind.
    dirty_pages: [u64; DIRTY_PAGE_WORDS],
}

impl AmigaBus {
    pub fn new(config: AmigaConfig) -> Self {
        let cfg = config.normalized();
        let kickstart_rom = build_hle_kickstart_rom(cfg);
        let mut bus = Self {
            config: cfg,
            chip_ram: vec![0u8; cfg.chip_ram_bytes()],
            slow_ram: vec![0u8; cfg.slow_ram_bytes()],
            fast_ram: vec![0u8; cfg.fast_ram_bytes()],
            kickstart_rom,
            using_byo_kickstart: false,
            dmacon: 0,
            intena: 0,
            intreq: 0,
            adkcon: 0,
            serdatr: 0x3000, // TBE | TSRE
            serper: 0,
            beam_vpos: 0,
            beam_hpos: 0,
            copper_line_hpos: 0,
            eclk_rem: 0,
            frame_counter_rtc: 0,
            rtc_ctrl: [0x00, 0x00, 0x04],
            ciaa: Cia8520::new_ciaa(),
            ciab: Cia8520::new_ciab(),
            keyboard: AmigaKeyboard::new(),
            input: AmigaInputState::new(),
            copper: AmigaCopper::new(),
            blitter: AmigaBlitter::new(),
            video: AmigaVideo::new(cfg.model.is_aga(), cfg.region, cfg.deinterlace),
            audio: PaulaAudio::new(cfg.region, cfg.audio_filter, cfg.stereo_separation),
            floppy: PaulaFloppyController::new(),
            ide: GayleIdeController::new(),
            autoconfig: AutoconfigController::new(cfg.fast_ram_mb),
            hle: HleKickstartState::new(),
            dirty_pages: [0u64; DIRTY_PAGE_WORDS],
        };
        bus.video.is_ecs = cfg.model.is_aga() || cfg.chip_ram_kb > 512;
        bus.apply_live_options(cfg);
        bus
    }

    /// Returns `true` when the active chipset is ECS (Fat Agnus/Super Denise, >512K Chip) or AGA.
    #[inline]
    pub const fn is_ecs_or_aga(&self) -> bool {
        self.config.model.is_aga() || self.config.chip_ram_kb > 512
    }

    /// Total raster scanlines in the active frame (honoring `VPOSW` `LOF` & ECS/AGA `BEAMCON0` PAL).
    #[inline]
    pub const fn lines_per_frame(&self) -> u16 {
        let effective_region = if self.is_ecs_or_aga() {
            if (self.video.beamcon0 & 0x0020) != 0 {
                AmigaRegion::Pal
            } else {
                AmigaRegion::Ntsc
            }
        } else {
            self.config.region
        };
        effective_region.lines_per_frame(self.video.long_frame)
    }

    /// Reallocates Chip/Slow/Fast RAM & updates AGA/PAL/NTSC subsystems when model/region/RAM changes.
    pub fn reconfigure_hardware(&mut self, config: AmigaConfig) {
        let cfg = config.normalized();
        self.config = cfg;
        self.chip_ram.resize(cfg.chip_ram_bytes(), 0);
        self.slow_ram.resize(cfg.slow_ram_bytes(), 0);
        self.fast_ram.resize(cfg.fast_ram_bytes(), 0);
        self.video.is_aga = cfg.model.is_aga();
        self.video.is_ecs = cfg.model.is_aga() || cfg.chip_ram_kb > 512;
        self.video.region = cfg.region;
        self.audio.set_region(cfg.region);
        self.apply_live_options(cfg);
        if !self.using_byo_kickstart {
            self.kickstart_rom = build_hle_kickstart_rom(cfg);
        }
        self.mark_all_pages_dirty();
    }

    /// Applies non-reset live toggles (deinterlace, audio filter, stereo separation, floppy turbo, CD32 pad).
    pub fn apply_live_options(&mut self, config: AmigaConfig) {
        let cfg = config.normalized();
        self.config.deinterlace = cfg.deinterlace;
        self.config.audio_filter = cfg.audio_filter;
        self.config.stereo_separation = cfg.stereo_separation;
        self.config.floppy_turbo = cfg.floppy_turbo;
        self.config.cd32_pad = cfg.cd32_pad;
        self.video.deinterlace = cfg.deinterlace;
        self.audio
            .set_options(cfg.audio_filter, cfg.stereo_separation);
        self.floppy.turbo = cfg.floppy_turbo;
        self.input.cd32_pad_enabled = cfg.cd32_pad;
    }

    /// Hard or soft resets all Amiga chipset state, preserving mounted media & BYO Kickstart ROM.
    pub fn reset(&mut self, hard: bool) {
        if hard {
            self.chip_ram.fill(0);
            self.slow_ram.fill(0);
            self.fast_ram.fill(0);
        }
        if !self.using_byo_kickstart {
            self.kickstart_rom = build_hle_kickstart_rom(self.config);
        }
        self.dmacon = 0;
        self.intena = 0;
        self.intreq = 0;
        self.adkcon = 0;
        self.serdatr = 0x3000;
        self.serper = 0;
        self.beam_vpos = 0;
        self.beam_hpos = 0;
        self.copper_line_hpos = 0;
        self.eclk_rem = 0;
        self.frame_counter_rtc = 0;
        self.rtc_ctrl = [0x00, 0x00, 0x04];
        self.ciaa = Cia8520::new_ciaa();
        self.ciab = Cia8520::new_ciab();
        self.keyboard.reset();
        self.input.reset();
        self.copper.reset();
        self.blitter.reset();
        self.video.reset();
        self.audio.reset();
        self.audio.led_filter_hw_on = self.ciaa.led_filter_active();
        self.floppy.reset();
        self.ide.reset();
        // Pre-configure Fast RAM in HLE mode so bootblocks can access Fast RAM immediately,
        // while keeping full $E80000 Autoconfig live for BYO Kickstart ROMs!
        self.autoconfig
            .reset(self.config.fast_ram_mb, !self.using_byo_kickstart);
        self.hle.reset();
        self.mark_all_pages_dirty();
    }

    #[inline]
    pub fn chip_ram_mask(&self) -> u32 {
        (self.chip_ram.len().saturating_sub(1)) as u32
    }

    #[inline]
    pub fn mark_chip_dirty(&mut self, offset: u32) {
        let page = CHIP_PAGE_BASE + ((offset as usize) >> 12);
        let word = page >> 6;
        if word < self.dirty_pages.len() {
            self.dirty_pages[word] |= 1u64 << (page & 63);
        }
    }

    #[inline]
    pub fn mark_chip_range_dirty(&mut self, offset: u32, len: usize) {
        if len == 0 {
            return;
        }
        let start_page = (offset as usize) >> 12;
        let end_page = (offset as usize + len - 1) >> 12;
        for page in start_page..=end_page {
            self.mark_chip_dirty((page << 12) as u32);
        }
    }

    #[inline]
    pub fn mark_slow_dirty(&mut self, offset: u32) {
        let page = SLOW_PAGE_BASE + ((offset as usize) >> 12);
        let word = page >> 6;
        if word < self.dirty_pages.len() {
            self.dirty_pages[word] |= 1u64 << (page & 63);
        }
    }

    #[inline]
    pub fn mark_slow_range_dirty(&mut self, offset: u32, len: usize) {
        if len == 0 {
            return;
        }
        let start_page = (offset as usize) >> 12;
        let end_page = (offset as usize + len - 1) >> 12;
        for page in start_page..=end_page {
            self.mark_slow_dirty((page << 12) as u32);
        }
    }

    #[inline]
    pub fn mark_fast_dirty(&mut self, offset: u32) {
        let page = FAST_PAGE_BASE + ((offset as usize) >> 12);
        let word = page >> 6;
        if word < self.dirty_pages.len() {
            self.dirty_pages[word] |= 1u64 << (page & 63);
        }
    }

    #[inline]
    pub fn mark_fast_range_dirty(&mut self, offset: u32, len: usize) {
        if len == 0 {
            return;
        }
        let start_page = (offset as usize) >> 12;
        let end_page = (offset as usize + len - 1) >> 12;
        for page in start_page..=end_page {
            self.mark_fast_dirty((page << 12) as u32);
        }
    }

    pub fn mark_all_pages_dirty(&mut self) {
        self.dirty_pages.fill(u64::MAX);
    }

    pub fn take_dirty_pages(&mut self, out: &mut [u64]) {
        let n = out.len().min(self.dirty_pages.len());
        out[..n].copy_from_slice(&self.dirty_pages[..n]);
        if n < out.len() {
            out[n..].fill(0);
        }
        self.dirty_pages.fill(0);
    }

    /// Synchronizes `CIAA` IRQ -> Paula `PORTS` (Level 2) and `CIAB` IRQ -> Paula `EXTER` (Level 6).
    #[inline]
    pub fn sync_cia_irqs(&mut self) {
        if self.ciaa.irq_active() || self.ide.irq_active() {
            self.intreq |= int_bits::PORTS;
        }
        if self.ciab.irq_active() {
            self.intreq |= int_bits::EXTER;
        }
    }

    /// Advances CIA Timers, Blitter, and Paula Audio by `cck_cycles` color clocks.
    pub fn step_chipset_cck(&mut self, cck_cycles: u32) {
        if cck_cycles == 0 {
            return;
        }

        // 1) CIA 8520 Timers A & B clocked at E-clock = CCK / 5.
        let total_cck = self.eclk_rem.saturating_add(cck_cycles);
        let e_clocks = total_cck / 5;
        self.eclk_rem = total_cck % 5;
        if e_clocks > 0 {
            self.ciaa.tick_e_clocks(e_clocks);
            self.ciab.tick_e_clocks(e_clocks);
        }

        // 2) Agnus/Alice 4-Channel Blitter (cycle-paced DMA).
        let chip_ram = &mut self.chip_ram;
        let dirty_pages = &mut self.dirty_pages;
        let (blit_done, _) = self
            .blitter
            .step_cck(cck_cycles, self.dmacon, chip_ram, |off| {
                let page = CHIP_PAGE_BASE + ((off as usize) >> 12);
                let word = page >> 6;
                if word < dirty_pages.len() {
                    dirty_pages[word] |= 1u64 << (page & 63);
                }
            });
        if blit_done {
            self.intreq |= int_bits::BLIT;
        }

        // 3) Paula 4-Channel DMA Audio + ADKCON modulation + A500 LED filter.
        let aud_irqs = self
            .audio
            .step_cck(cck_cycles, self.dmacon, self.adkcon, &self.chip_ram);
        self.intreq |= aud_irqs;

        self.sync_cia_irqs();
    }

    /// Advances Paula MFM floppy DMA by one scanline with exact 4 KiB dirty-page tracking.
    pub fn step_floppy_scanline(&mut self) {
        let dmacon = self.dmacon;
        let chip_ram = &mut self.chip_ram;
        let dirty_pages = &mut self.dirty_pages;
        let (dsk_irqs, idx_pulse) = self.floppy.step_scanline(dmacon, chip_ram, |off| {
            let page = CHIP_PAGE_BASE + ((off as usize) >> 12);
            let word = page >> 6;
            if word < dirty_pages.len() {
                dirty_pages[word] |= 1u64 << (page & 63);
            }
        });
        if dsk_irqs != 0 {
            self.intreq |= dsk_irqs;
        }
        if idx_pulse {
            self.ciab.raise_flag(crate::cia::icr::FLG);
        }
        self.sync_cia_irqs();
    }

    /// Advances Copper at current `(beam_vpos, beam_hpos)` (single-point helper for direct tests).
    pub fn step_copper_at_beam(&mut self, max_instrs: u32) {
        let h = self.beam_hpos;
        self.step_copper_internal(h, h, false, max_instrs);
    }

    /// Advances Copper across horizontal span `[h_start..=h_limit]` on `beam_vpos`, reading live
    /// `self.blitter.busy` and `self.dmacon` on every iteration, advancing `copper_line_hpos` by
    /// 4 CCK per instruction, wrapping `WAIT $FFDF,$FFFE` (`HP >= $DE`) cleanly onto the next line,
    /// and recording mid-scanline visual `MOVE` writes at their exact `h_lores`.
    pub fn step_copper_in_span(&mut self, h_start: u16, h_limit: u16, max_instrs: u32) {
        self.step_copper_internal(h_start, h_limit, true, max_instrs);
    }

    fn step_copper_internal(
        &mut self,
        h_start: u16,
        h_limit: u16,
        advance_h: bool,
        max_instrs: u32,
    ) {
        if advance_h && self.copper_line_hpos >= AMIGA_CCK_PER_LINE as u16 {
            return;
        }
        // Temporarily extract Copper to avoid overlapping `&mut self` borrows while invoking register writes.
        let mut copper = core::mem::take(&mut self.copper);
        let vpos = self.beam_vpos;
        let ecs_or_aga = self.is_ecs_or_aga();
        let chip_mask = self.chip_ram_mask() & !1;
        let mut cop_h = if advance_h {
            self.copper_line_hpos.max(h_start)
        } else {
            h_start
        };

        if !copper.halted && !self.chip_ram.is_empty() {
            for _ in 0..max_instrs {
                // Live DMACON (DMAEN | COPEN) & live Blitter BBUSY checked on EVERY iteration!
                if copper.halted || (self.dmacon & 0x0280) != 0x0280 {
                    break;
                }
                if advance_h && cop_h > h_limit {
                    break;
                }
                let blt_busy = self.blitter.busy;
                let cmp_h = if advance_h { h_limit } else { cop_h };

                if copper.waiting {
                    if !AmigaCopper::beam_matches(
                        copper.wait_ir1,
                        copper.wait_ir2,
                        vpos,
                        cmp_h,
                        blt_busy,
                    ) {
                        break;
                    }
                    let vp = (copper.wait_ir1 >> 8) as u8;
                    let hp = (copper.wait_ir1 & 0x00FE) as u8;
                    let vm = (((copper.wait_ir2 >> 8) as u8) & 0x7F) | 0x80;
                    let hm = (copper.wait_ir2 & 0x00FE) as u8;
                    let cur_v = (vpos & 0xFF) as u8;
                    let h_wake = if (cur_v & vm) == (vp & vm) {
                        cop_h.max(u16::from(hp & hm)).min(cmp_h)
                    } else {
                        cop_h
                    };
                    copper.waiting = false;
                    if advance_h {
                        if h_wake >= 0x00DE {
                            // End-of-line WAIT (e.g. PAL `WAIT $FFDF,$FFFE` at H=$DE=222):
                            // wake + next instruction fetch crosses CCK 227 onto line `vpos + 1`!
                            cop_h = AMIGA_CCK_PER_LINE as u16;
                            break;
                        }
                        cop_h = h_wake;
                    }
                }

                let a1 = (copper.pc & chip_mask) as usize;
                let a2 = (copper.pc.wrapping_add(2) & chip_mask) as usize;
                let ir1 = u16::from_be_bytes([self.chip_ram[a1], self.chip_ram[a1 + 1]]);
                let ir2 = u16::from_be_bytes([self.chip_ram[a2], self.chip_ram[a2 + 1]]);
                copper.pc = copper.pc.wrapping_add(4) & chip_mask;
                copper.total_instrs = copper.total_instrs.wrapping_add(1);

                let skip = copper.skip_next;
                copper.skip_next = false;

                if (ir1 & 0x0001) == 0 {
                    // Real Agnus/Alice: SKIP only inhibits a following MOVE instruction!
                    if skip {
                        if advance_h {
                            cop_h = cop_h.saturating_add(4);
                        }
                        continue;
                    }
                    let reg = ir1 & 0x01FE;
                    let danger = copper.danger_limit(ecs_or_aga);
                    if reg < danger {
                        copper.halted = true;
                        break;
                    }
                    copper.moves_this_frame = copper.moves_this_frame.wrapping_add(1);
                    if reg == 0x0088 {
                        copper.strobe_jmp1(chip_mask);
                    } else if reg == 0x008A {
                        copper.strobe_jmp2(chip_mask);
                    } else {
                        match reg {
                            0x02E => copper.copcon = ir2,
                            0x080 => {
                                copper.cop1lc = ((copper.cop1lc & 0x0000_FFFF)
                                    | ((u32::from(ir2) & 0x001F) << 16))
                                    & chip_mask
                            }
                            0x082 => {
                                copper.cop1lc = ((copper.cop1lc & 0x001F_0000)
                                    | u32::from(ir2 & 0xFFFE))
                                    & chip_mask
                            }
                            0x084 => {
                                copper.cop2lc = ((copper.cop2lc & 0x0000_FFFF)
                                    | ((u32::from(ir2) & 0x001F) << 16))
                                    & chip_mask
                            }
                            0x086 => {
                                copper.cop2lc = ((copper.cop2lc & 0x001F_0000)
                                    | u32::from(ir2 & 0xFFFE))
                                    & chip_mask
                            }
                            _ => self.write_custom_reg_non_copper_at(
                                reg,
                                ir2,
                                cop_h.saturating_mul(2),
                            ),
                        }
                    }
                    if advance_h {
                        cop_h = cop_h.saturating_add(4);
                    }
                } else if (ir2 & 0x0001) == 0 {
                    // WAIT (never skipped by SKIP!)
                    let live_blt_busy = self.blitter.busy;
                    if !AmigaCopper::beam_matches(ir1, ir2, vpos, cmp_h, live_blt_busy) {
                        copper.waiting = true;
                        copper.wait_ir1 = ir1;
                        copper.wait_ir2 = ir2;
                        break;
                    }
                    if advance_h {
                        let vp = (ir1 >> 8) as u8;
                        let hp = (ir1 & 0x00FE) as u8;
                        let vm = (((ir2 >> 8) as u8) & 0x7F) | 0x80;
                        let hm = (ir2 & 0x00FE) as u8;
                        let cur_v = (vpos & 0xFF) as u8;
                        let h_wake = if (cur_v & vm) == (vp & vm) {
                            cop_h.max(u16::from(hp & hm)).min(cmp_h)
                        } else {
                            cop_h
                        };
                        if h_wake >= 0x00DE {
                            cop_h = AMIGA_CCK_PER_LINE as u16;
                            break;
                        }
                        cop_h = h_wake;
                    }
                } else {
                    // SKIP (never skipped by a preceding SKIP!)
                    let live_blt_busy = self.blitter.busy;
                    if AmigaCopper::beam_matches(ir1, ir2, vpos, cop_h, live_blt_busy) {
                        copper.skip_next = true;
                    }
                    if advance_h {
                        cop_h = cop_h.saturating_add(4);
                    }
                }
            }
        }
        if advance_h {
            self.copper_line_hpos = cop_h;
        }
        self.copper = copper;
    }

    /// Computes live `VPOSR` (`$004`) value (shared by `read_custom_reg` and `peek_custom_reg`).
    #[inline]
    pub fn vposr_value(&self) -> u16 {
        let chip_id: u16 = match (self.config.model, self.config.region) {
            (AmigaModel::Amiga500, AmigaRegion::Pal) => {
                if self.config.chip_ram_kb > 512 {
                    0x2000 // ECS Fat Agnus PAL
                } else {
                    0x0000 // OCS Agnus PAL
                }
            }
            (AmigaModel::Amiga500, AmigaRegion::Ntsc) => {
                if self.config.chip_ram_kb > 512 {
                    0x3000 // ECS Fat Agnus NTSC
                } else {
                    0x1000 // OCS Agnus NTSC
                }
            }
            (AmigaModel::Amiga1200, AmigaRegion::Pal) => 0x2200, // AGA Alice PAL
            (AmigaModel::Amiga1200, AmigaRegion::Ntsc) => 0x3200, // AGA Alice NTSC
        };
        let lof = if self.video.long_frame { 0x8000 } else { 0 };
        lof | chip_id | ((self.beam_vpos >> 8) & 0x0007)
    }

    /// Reads a 16-bit custom chipset register (`reg` in `0x000..=0x1FE`, even).
    pub fn read_custom_reg(&mut self, reg: u16) -> u16 {
        match reg & 0x01FE {
            0x002 => {
                // DMACONR: bits 0..10 + BZERO (bit 13) + BBUSY (bit 14)
                let mut v = self.dmacon & 0x07FF;
                if self.blitter.bzero {
                    v |= dma_bits::BZERO;
                }
                if self.blitter.busy {
                    v |= dma_bits::BBUSY;
                }
                v
            }
            0x004 => self.vposr_value(),
            0x006 => {
                // VHPOSR: V7..V0 in high byte, H8..H1 in low byte
                ((self.beam_vpos & 0x00FF) << 8) | (self.beam_hpos & 0x00FF)
            }
            0x00A => self.input.read_joy0dat(),
            0x00C => self.input.read_joy1dat(),
            0x00E => self.video.read_clxdat(),
            0x010 => self.adkcon & 0x7FFF,
            0x012 => 0x0000, // POT0DAT
            0x014 => 0x0000, // POT1DAT
            0x016 => self.input.read_potgor(self.ciaa.ddra),
            0x018 => self.serdatr,
            0x01A => self.floppy.read_dskbytr(),
            0x01C => self.intena & 0x7FFF,
            0x01E => self.intreq & 0x7FFF,
            0x07C => {
                // DENISEID / LISAID
                if self.config.model.is_aga() {
                    0x00F8 // AGA Lisa
                } else if self.config.chip_ram_kb > 512 {
                    0xFFFC // ECS Super Denise
                } else {
                    0xFFFF // OCS Denise
                }
            }
            0x088 => {
                let mask = self.chip_ram_mask() & !1;
                self.copper.strobe_jmp1(mask);
                0xFFFF
            }
            0x08A => {
                let mask = self.chip_ram_mask() & !1;
                self.copper.strobe_jmp2(mask);
                0xFFFF
            }
            _ => 0xFFFF,
        }
    }

    /// Side-effect-free peek of a custom chipset register for debugger inspection.
    pub fn peek_custom_reg(&self, reg: u16) -> u16 {
        match reg & 0x01FE {
            0x002 => {
                let mut v = self.dmacon & 0x07FF;
                if self.blitter.bzero {
                    v |= dma_bits::BZERO;
                }
                if self.blitter.busy {
                    v |= dma_bits::BBUSY;
                }
                v
            }
            0x004 => self.vposr_value(),
            0x006 => ((self.beam_vpos & 0x00FF) << 8) | (self.beam_hpos & 0x00FF),
            0x00A => self.input.read_joy0dat(),
            0x00C => self.input.read_joy1dat(),
            0x00E => self.video.clxdat | 0x8000,
            0x010 => self.adkcon & 0x7FFF,
            0x016 => self.input.read_potgor(self.ciaa.ddra),
            0x018 => self.serdatr,
            0x01A => self.floppy.peek_dskbytr(),
            0x01C => self.intena & 0x7FFF,
            0x01E => self.intreq & 0x7FFF,
            0x07C => {
                if self.config.model.is_aga() {
                    0x00F8
                } else if self.config.chip_ram_kb > 512 {
                    0xFFFC
                } else {
                    0xFFFF
                }
            }
            _ => 0,
        }
    }

    /// Writes any custom chipset register (`$DFF000..$DFF1FE`).
    pub fn write_custom_reg(&mut self, reg: u16, val: u16) {
        let r = reg & 0x01FE;
        let chip_mask = self.chip_ram_mask() & !1;
        match r {
            0x02E => self.copper.copcon = val,
            0x080 => {
                self.copper.cop1lc = ((self.copper.cop1lc & 0x0000_FFFF)
                    | ((u32::from(val) & 0x001F) << 16))
                    & chip_mask
            }
            0x082 => {
                self.copper.cop1lc =
                    ((self.copper.cop1lc & 0x001F_0000) | u32::from(val & 0xFFFE)) & chip_mask
            }
            0x084 => {
                self.copper.cop2lc = ((self.copper.cop2lc & 0x0000_FFFF)
                    | ((u32::from(val) & 0x001F) << 16))
                    & chip_mask
            }
            0x086 => {
                self.copper.cop2lc =
                    ((self.copper.cop2lc & 0x001F_0000) | u32::from(val & 0xFFFE)) & chip_mask
            }
            0x088 => self.copper.strobe_jmp1(chip_mask),
            0x08A => self.copper.strobe_jmp2(chip_mask),
            _ => self.write_custom_reg_non_copper_at(r, val, self.beam_hpos.saturating_mul(2)),
        }
    }

    fn write_custom_reg_non_copper_at(&mut self, r: u16, val: u16, h_lores: u16) {
        let chip_mask = self.chip_ram_mask() & !1;
        match r {
            0x020 | 0x022 | 0x024 | 0x07E => {
                self.floppy.write_reg(r, val, self.adkcon, chip_mask);
            }
            0x02A => {
                // VPOSW (bit 15 = LOF parity)
                self.video.write_reg(r, val, chip_mask);
            }
            0x030 => {
                // SERDAT
                self.serdatr = 0x3000 | (val & 0x01FF);
                self.intreq |= int_bits::TBE;
            }
            0x032 => self.serper = val,
            0x034 => self.input.write_potgo(val),
            0x036 => self.input.write_joytest(val),
            0x040..=0x074 => {
                let _started = self.blitter.write_reg(r, val, chip_mask);
            }
            0x096 => {
                // DMACONW (set/clear bit 15 convention)
                let bits = val & 0x07FF;
                if (val & 0x8000) != 0 {
                    self.dmacon |= bits;
                } else {
                    self.dmacon &= !bits;
                }
                let aud_irqs = self.audio.sync_dmacon(self.dmacon, &self.chip_ram);
                self.intreq |= aud_irqs;
            }
            0x09A => {
                // INTENA (set/clear bit 15)
                let bits = val & 0x7FFF;
                if (val & 0x8000) != 0 {
                    self.intena |= bits;
                } else {
                    self.intena &= !bits;
                }
            }
            0x09C => {
                // INTREQ (set/clear bit 15)
                let bits = val & 0x7FFF;
                if (val & 0x8000) != 0 {
                    self.intreq |= bits;
                } else {
                    self.intreq &= !bits;
                }
                self.sync_cia_irqs();
            }
            0x09E => {
                // ADKCON (set/clear bit 15)
                let bits = val & 0x7FFF;
                if (val & 0x8000) != 0 {
                    self.adkcon |= bits;
                } else {
                    self.adkcon &= !bits;
                }
            }
            0x0A0..=0x0DE => {
                let ch = usize::from((r - 0x0A0) >> 4);
                let sub = (r - 0x0A0) & 0x0F;
                if ch < 4 {
                    self.audio.write_reg(ch, sub, val);
                }
            }
            0x08E..=0x094 | 0x098 | 0x0E0..=0x1FE
                if !self.video.maybe_record_midline_write(h_lores, r, val) =>
            {
                self.video.write_reg(r, val, chip_mask);
            }
            _ => {}
        }
    }

    /// Computes live `CIAA PRA` external input pin levels.
    fn ciaa_pra_inputs(&self) -> u8 {
        let mut pins = 0xC3u8; // bits 7,6,1,0 high by default
        pins |= self.floppy.ciaa_pra_status_bits(); // bits 5..2
        if self.input.port0_fire0_pressed() {
            pins &= !0x40; // /FIR0 active low (bit 6)
        }
        if self.input.port1_fire0_pressed() {
            pins &= !0x80; // /FIR1 active low (bit 7)
        }
        pins
    }

    /// Deterministic MSM6242B BCD real-time clock read at `$DC0000` (only decoded on `addr & 3 == 3`).
    fn read_rtc(&self, addr: u32) -> u8 {
        if (addr & 3) != 3 {
            return 0xFF;
        }
        let reg = ((addr >> 2) & 0x0F) as u8;
        let fps = u64::from(self.config.region.vblank_frequency_hz());
        let secs = self.frame_counter_rtc / fps;
        let s = (secs % 60) as u8;
        let m = ((secs / 60) % 60) as u8;
        let h = ((secs / 3600) % 24) as u8;
        match reg {
            0x0 => s % 10,
            0x1 => s / 10,
            0x2 => m % 10,
            0x3 => m / 10,
            0x4 => h % 10,
            0x5 => h / 10,
            0x6 => 1, // Day = 01
            0x7 => 0,
            0x8 => 1, // Month = 01
            0x9 => 0,
            0xA => 2, // Year = 92 (Amiga 1200 launch year)
            0xB => 9,
            0xC => 3, // Weekday
            0xD => self.rtc_ctrl[0] & 0x0F,
            0xE => self.rtc_ctrl[1] & 0x0F,
            0xF => self.rtc_ctrl[2] & 0x0F,
            _ => 0,
        }
    }

    /// Writes writable MSM6242B RTC control registers `$D..$F` on `addr & 3 == 3`
    /// (required for Kickstart `battclock.resource` probe detection!).
    fn write_rtc(&mut self, addr: u32, val: u8) {
        if (addr & 3) != 3 {
            return;
        }
        match ((addr >> 2) & 0x0F) as u8 {
            0xD => self.rtc_ctrl[0] = val & 0x0D, // Bit 1 (BUSY) is read-only 0
            0xE => self.rtc_ctrl[1] = val & 0x0F,
            0xF => self.rtc_ctrl[2] = val & 0x0F,
            _ => {}
        }
    }

    #[inline]
    fn normalize_addr(&self, addr: u32) -> u32 {
        // On A500 MC68000, bus is 24-bit. On A1200 MC68020, 32-bit addresses in $00000000..$00FFFFFF
        // map identically to the 24-bit Amiga chipset & RAM space.
        if self.config.model.is_aga() {
            addr
        } else {
            addr & 0x00FF_FFFF
        }
    }

    #[inline]
    fn read_kickstart_u8(&self, offset: usize) -> u8 {
        let len = self.kickstart_rom.len();
        if len == 0 {
            return 0xFF;
        }
        self.kickstart_rom[offset & (len - 1)]
    }

    /// Reads 16-bit big-endian word from Chip RAM without side effects.
    #[inline]
    pub fn read_chip_u16(&self, addr: u32) -> u16 {
        let mask = self.chip_ram.len().saturating_sub(1);
        let a = ((addr as usize) & !1) & mask;
        if a + 1 < self.chip_ram.len() {
            u16::from_be_bytes([self.chip_ram[a], self.chip_ram[a + 1]])
        } else {
            0
        }
    }

    /// Writes 16-bit big-endian word directly to Chip RAM with dirty-page tracking.
    #[inline]
    pub fn write_chip_u16(&mut self, addr: u32, val: u16) {
        let mask = self.chip_ram.len().saturating_sub(1);
        let a = ((addr as usize) & !1) & mask;
        if a + 1 < self.chip_ram.len() {
            let [hi, lo] = val.to_be_bytes();
            self.chip_ram[a] = hi;
            self.chip_ram[a + 1] = lo;
            self.mark_chip_dirty(a as u32);
        }
    }

    pub fn save_control_state(&self) -> CustomControlSaveState {
        CustomControlSaveState {
            dmacon: self.dmacon,
            intena: self.intena,
            intreq: self.intreq,
            adkcon: self.adkcon,
            serdatr: self.serdatr,
            serper: self.serper,
            beam_vpos: self.beam_vpos,
            beam_hpos: self.beam_hpos,
            copper_line_hpos: self.copper_line_hpos,
            eclk_rem: self.eclk_rem,
            frame_counter_rtc: self.frame_counter_rtc,
            rtc_ctrl: self.rtc_ctrl,
        }
    }

    pub fn load_control_state(&mut self, s: &CustomControlSaveState) {
        self.dmacon = s.dmacon;
        self.intena = s.intena;
        self.intreq = s.intreq;
        self.adkcon = s.adkcon;
        self.serdatr = s.serdatr;
        self.serper = s.serper;
        self.beam_vpos = s.beam_vpos;
        self.beam_hpos = s.beam_hpos;
        self.copper_line_hpos = s.copper_line_hpos;
        self.eclk_rem = s.eclk_rem;
        self.frame_counter_rtc = s.frame_counter_rtc;
        self.rtc_ctrl = s.rtc_ctrl;
    }
}

impl BusM68k for AmigaBus {
    fn read8(&mut self, raw_addr: u32) -> u8 {
        let addr = self.normalize_addr(raw_addr);

        // 1) Chip RAM ($000000..$1FFFFF) + OVL Kickstart ROM overlay ($000000..$07FFFF)
        if addr < 0x0020_0000 {
            if self.ciaa.ovl_active() && addr < (AMIGA_KICKSTART_512K as u32) {
                return self.read_kickstart_u8(addr as usize);
            }
            let len = self.chip_ram.len();
            if len == 0 {
                return 0xFF;
            }
            // Mirror 512K/1M OCS/ECS Chip RAM within 2 MiB window
            let off = (addr as usize) & (len - 1);
            return self.chip_ram[off];
        }

        // 2) Zorro II Fast RAM ($200000..$9FFFFF)
        if (0x0020_0000..0x00A0_0000).contains(&addr) {
            if self.autoconfig.fast_ram_mapped && !self.fast_ram.is_empty() {
                let base = self.autoconfig.fast_ram_base;
                if addr >= base {
                    let off = (addr - base) as usize;
                    if off < self.fast_ram.len() {
                        return self.fast_ram[off];
                    }
                }
            }
            return 0xFF;
        }

        // 3) Dual CIA 8520 ($BFC000..$BFFFFF):
        //    - CIA-A (A12=0) sits exclusively on odd /LDS lane (`addr & 1 == 1`)
        //    - CIA-B (A13=0) sits exclusively on even /UDS lane (`addr & 1 == 0`)
        //    - $BFCxxx has both A12=0 & A13=0 (even->CIAB, odd->CIAA); mismatched lane -> open-bus 0xFF!
        if (0x00BF_C000..0x00C0_0000).contains(&addr) {
            let reg = ((addr >> 8) & 0x0F) as u8;
            if (addr & 1) == 1 {
                if (addr & 0x0000_1000) == 0 {
                    let pra_in = self.ciaa_pra_inputs();
                    return self.ciaa.read_reg(reg, pra_in, 0xFF);
                }
            } else if (addr & 0x0000_2000) == 0 {
                return self.ciab.read_reg(reg, 0xFF, 0xFF);
            }
            return 0xFF;
        }

        // 4) Slow / Ranger RAM ($C00000..$D7FFFF)
        if (0x00C0_0000..0x00D8_0000).contains(&addr) {
            if !self.slow_ram.is_empty() {
                let off = (addr - 0x00C0_0000) as usize;
                if off < self.slow_ram.len() {
                    return self.slow_ram[off];
                }
            }
            return 0xFF;
        }

        // 5) A1200 Gayle IDE & ID ($DA0000..$DAFFFF, $DE0000..$DE1FFF)
        if (0x00DA_0000..0x00DB_0000).contains(&addr) || (0x00DE_0000..0x00DE_2000).contains(&addr)
        {
            if self.config.model.is_aga() || self.ide.is_mounted() {
                return self.ide.read8(addr);
            }
            return 0xFF;
        }

        // 6) Deterministic BCD RTC ($DC0000..$DCFFFF)
        if (0x00DC_0000..0x00DD_0000).contains(&addr) {
            return self.read_rtc(addr);
        }

        // 7) Custom Chipset Registers ($DFF000..$DFFFFF)
        if (0x00DF_F000..0x00E0_0000).contains(&addr) {
            let word = self.read_custom_reg((addr & 0x01FE) as u16);
            return if (addr & 1) == 0 {
                (word >> 8) as u8
            } else {
                (word & 0xFF) as u8
            };
        }

        // 8) Zorro II Autoconfig ($E80000..$E8FFFF)
        if (0x00E8_0000..0x00E9_0000).contains(&addr) {
            return self.autoconfig.read8(addr & 0xFFFF);
        }

        // 9) Kickstart ROM ($F80000..$FFFFFF)
        if (0x00F8_0000..0x0100_0000).contains(&addr) {
            return self.read_kickstart_u8((addr - 0x00F8_0000) as usize);
        }

        0xFF
    }

    fn read16(&mut self, raw_addr: u32) -> u16 {
        let addr = self.normalize_addr(raw_addr);

        // Fast-path aligned Chip RAM
        if addr < 0x0020_0000 {
            if self.ciaa.ovl_active() && addr < (AMIGA_KICKSTART_512K as u32) {
                let hi = self.read_kickstart_u8(addr as usize);
                let lo = self.read_kickstart_u8((addr + 1) as usize);
                return u16::from_be_bytes([hi, lo]);
            }
            let len = self.chip_ram.len();
            if len >= 2 {
                let off = (addr as usize) & (len - 1);
                let off1 = (off + 1) & (len - 1);
                return u16::from_be_bytes([self.chip_ram[off], self.chip_ram[off1]]);
            }
            return 0xFFFF;
        }

        // Fast-path aligned Zorro II Fast RAM
        if (0x0020_0000..0x00A0_0000).contains(&addr) {
            if self.autoconfig.fast_ram_mapped && !self.fast_ram.is_empty() {
                let base = self.autoconfig.fast_ram_base;
                if addr >= base {
                    let off = (addr - base) as usize;
                    if off + 1 < self.fast_ram.len() {
                        return u16::from_be_bytes([self.fast_ram[off], self.fast_ram[off + 1]]);
                    }
                }
            }
            return 0xFFFF;
        }

        // Fast-path Slow RAM
        if (0x00C0_0000..0x00D8_0000).contains(&addr) && !self.slow_ram.is_empty() {
            let off = (addr - 0x00C0_0000) as usize;
            if off + 1 < self.slow_ram.len() {
                return u16::from_be_bytes([self.slow_ram[off], self.slow_ram[off + 1]]);
            }
            return 0xFFFF;
        }

        // Gayle IDE 16-bit DATA register (`$DA0000..$DA0003` and `$DA2000..$DA2003` mirror)
        if (addr & 0xFFFF_DFF0) == 0x00DA_0000
            && (addr & 0x0F) < 4
            && (self.config.model.is_aga() || self.ide.is_mounted())
        {
            return self.ide.read_data16();
        }

        // Custom Chipset Registers ($DFF000..$DFFFFF)
        if (0x00DF_F000..0x00E0_0000).contains(&addr) {
            return self.read_custom_reg((addr & 0x01FE) as u16);
        }

        // Kickstart ROM ($F80000..$FFFFFF)
        if (0x00F8_0000..0x0100_0000).contains(&addr) {
            let off = (addr - 0x00F8_0000) as usize;
            return u16::from_be_bytes([
                self.read_kickstart_u8(off),
                self.read_kickstart_u8(off + 1),
            ]);
        }

        let hi = self.read8(addr);
        let lo = self.read8(addr.wrapping_add(1));
        u16::from_be_bytes([hi, lo])
    }

    fn write8(&mut self, raw_addr: u32, val: u8) {
        let addr = self.normalize_addr(raw_addr);

        // 1) Chip RAM ($000000..$1FFFFF); writes to $000000..$07FFFF ignored while CIAA OVL == 1!
        if addr < 0x0020_0000 {
            if self.ciaa.ovl_active() && addr < (AMIGA_KICKSTART_512K as u32) {
                return;
            }
            let len = self.chip_ram.len();
            if len > 0 {
                let off = (addr as usize) & (len - 1);
                self.chip_ram[off] = val;
                self.mark_chip_dirty(off as u32);
            }
            return;
        }

        // 2) Zorro II Fast RAM ($200000..$9FFFFF)
        if (0x0020_0000..0x00A0_0000).contains(&addr) {
            if self.autoconfig.fast_ram_mapped && !self.fast_ram.is_empty() {
                let base = self.autoconfig.fast_ram_base;
                if addr >= base {
                    let off = (addr - base) as usize;
                    if off < self.fast_ram.len() {
                        self.fast_ram[off] = val;
                        self.mark_fast_dirty(off as u32);
                    }
                }
            }
            return;
        }

        // 3) Dual CIA 8520 ($BFC000..$BFFFFF):
        //    - CIA-A (A12=0) exclusively on odd /LDS lane (`addr & 1 == 1`)
        //    - CIA-B (A13=0) exclusively on even /UDS lane (`addr & 1 == 0`)
        if (0x00BF_C000..0x00C0_0000).contains(&addr) {
            let reg = ((addr >> 8) & 0x0F) as u8;
            if (addr & 1) == 1 {
                if (addr & 0x0000_1000) == 0 {
                    self.ciaa.write_reg(reg, val);
                    if reg == 0x00 || reg == 0x02 {
                        self.audio.led_filter_hw_on = self.ciaa.led_filter_active();
                        self.input
                            .on_ciaa_port_a_write(self.ciaa.pra, self.ciaa.ddra);
                    } else if reg == 0x0E {
                        self.keyboard
                            .on_ciaa_cra_write(self.ciaa.cra, &mut self.ciaa);
                    }
                    self.sync_cia_irqs();
                }
            } else if (addr & 0x0000_2000) == 0 {
                self.ciab.write_reg(reg, val);
                if reg == 0x01 || reg == 0x03 {
                    let prb_out = self.ciab.effective_prb_out();
                    self.floppy.on_ciab_prb_write(prb_out);
                }
                self.sync_cia_irqs();
            }
            return;
        }

        // 4) Slow / Ranger RAM ($C00000..$D7FFFF)
        if (0x00C0_0000..0x00D8_0000).contains(&addr) {
            if !self.slow_ram.is_empty() {
                let off = (addr - 0x00C0_0000) as usize;
                if off < self.slow_ram.len() {
                    self.slow_ram[off] = val;
                    self.mark_slow_dirty(off as u32);
                }
            }
            return;
        }

        // 5) A1200 Gayle IDE ($DA0000..$DAFFFF, $DE0000..$DE1FFF)
        if (0x00DA_0000..0x00DB_0000).contains(&addr) || (0x00DE_0000..0x00DE_2000).contains(&addr)
        {
            if self.config.model.is_aga() || self.ide.is_mounted() {
                self.ide.write8(addr, val);
                self.sync_cia_irqs();
            }
            return;
        }

        // 5b) MSM6242B RTC control registers ($DC0000..$DCFFFF, `addr & 3 == 3`)
        if (0x00DC_0000..0x00DD_0000).contains(&addr) {
            self.write_rtc(addr, val);
            return;
        }

        // 6) Custom Chipset byte write (rare on 68k, mirrors byte to both halves like hardware)
        if (0x00DF_F000..0x00E0_0000).contains(&addr) {
            let w = (u16::from(val) << 8) | u16::from(val);
            self.write_custom_reg((addr & 0x01FE) as u16, w);
            return;
        }

        // 7) Zorro II Autoconfig ($E80000..$E8FFFF)
        if (0x00E8_0000..0x00E9_0000).contains(&addr) {
            self.autoconfig.write8(addr & 0xFFFF, val);
        }
    }

    fn write16(&mut self, raw_addr: u32, val: u16) {
        let addr = self.normalize_addr(raw_addr);

        // Fast-path aligned Chip RAM (ignore writes to $000000..$07FFFF while CIAA OVL == 1!)
        if addr < 0x0020_0000 {
            if self.ciaa.ovl_active() && addr < (AMIGA_KICKSTART_512K as u32) {
                if addr + 1 >= (AMIGA_KICKSTART_512K as u32) {
                    self.write8(addr + 1, (val & 0xFF) as u8);
                }
                return;
            }
            let len = self.chip_ram.len();
            if len >= 2 {
                let off = (addr as usize) & (len - 1);
                let off1 = (off + 1) & (len - 1);
                let [hi, lo] = val.to_be_bytes();
                self.chip_ram[off] = hi;
                self.chip_ram[off1] = lo;
                self.mark_chip_dirty(off as u32);
                self.mark_chip_dirty(off1 as u32);
            }
            return;
        }

        // Fast-path Zorro II Fast RAM
        if (0x0020_0000..0x00A0_0000).contains(&addr) {
            if self.autoconfig.fast_ram_mapped && !self.fast_ram.is_empty() {
                let base = self.autoconfig.fast_ram_base;
                if addr >= base {
                    let off = (addr - base) as usize;
                    if off + 1 < self.fast_ram.len() {
                        let [hi, lo] = val.to_be_bytes();
                        self.fast_ram[off] = hi;
                        self.fast_ram[off + 1] = lo;
                        self.mark_fast_dirty(off as u32);
                        self.mark_fast_dirty((off + 1) as u32);
                    }
                }
            }
            return;
        }

        // Fast-path Slow RAM
        if (0x00C0_0000..0x00D8_0000).contains(&addr) {
            if !self.slow_ram.is_empty() {
                let off = (addr - 0x00C0_0000) as usize;
                if off + 1 < self.slow_ram.len() {
                    let [hi, lo] = val.to_be_bytes();
                    self.slow_ram[off] = hi;
                    self.slow_ram[off + 1] = lo;
                    self.mark_slow_dirty(off as u32);
                    self.mark_slow_dirty((off + 1) as u32);
                }
            }
            return;
        }

        // Gayle IDE 16-bit DATA write (`$DA0000..$DA0003` and `$DA2000..$DA2003` mirror)
        if (addr & 0xFFFF_DFF0) == 0x00DA_0000
            && (addr & 0x0F) < 4
            && (self.config.model.is_aga() || self.ide.is_mounted())
        {
            self.ide.write_data16(val);
            self.sync_cia_irqs();
            return;
        }

        // Custom Chipset Registers ($DFF000..$DFFFFF)
        if (0x00DF_F000..0x00E0_0000).contains(&addr) {
            self.write_custom_reg((addr & 0x01FE) as u16, val);
            return;
        }

        let [hi, lo] = val.to_be_bytes();
        self.write8(addr, hi);
        self.write8(addr.wrapping_add(1), lo);
    }

    fn peek8(&self, raw_addr: u32) -> u8 {
        let addr = self.normalize_addr(raw_addr);
        if addr < 0x0020_0000 {
            if self.ciaa.ovl_active() && addr < (AMIGA_KICKSTART_512K as u32) {
                return self.read_kickstart_u8(addr as usize);
            }
            let len = self.chip_ram.len();
            if len > 0 {
                return self.chip_ram[(addr as usize) & (len - 1)];
            }
            return 0xFF;
        }
        if (0x0020_0000..0x00A0_0000).contains(&addr) {
            if self.autoconfig.fast_ram_mapped && !self.fast_ram.is_empty() {
                let base = self.autoconfig.fast_ram_base;
                if addr >= base {
                    let off = (addr - base) as usize;
                    if off < self.fast_ram.len() {
                        return self.fast_ram[off];
                    }
                }
            }
            return 0xFF;
        }
        if (0x00BF_C000..0x00C0_0000).contains(&addr) {
            let reg = ((addr >> 8) & 0x0F) as u8;
            if (addr & 1) == 1 {
                if (addr & 0x0000_1000) == 0 {
                    return self.ciaa.peek_reg(reg, self.ciaa_pra_inputs(), 0xFF);
                }
            } else if (addr & 0x0000_2000) == 0 {
                return self.ciab.peek_reg(reg, 0xFF, 0xFF);
            }
            return 0xFF;
        }
        if (0x00C0_0000..0x00D8_0000).contains(&addr) {
            let off = (addr - 0x00C0_0000) as usize;
            return self.slow_ram.get(off).copied().unwrap_or(0xFF);
        }
        if (0x00DA_0000..0x00DB_0000).contains(&addr) || (0x00DE_0000..0x00DE_2000).contains(&addr)
        {
            if self.config.model.is_aga() || self.ide.is_mounted() {
                return self.ide.peek8(addr);
            }
            return 0xFF;
        }
        if (0x00DC_0000..0x00DD_0000).contains(&addr) {
            return self.read_rtc(addr);
        }
        if (0x00DF_F000..0x00E0_0000).contains(&addr) {
            let w = self.peek_custom_reg((addr & 0x01FE) as u16);
            return if (addr & 1) == 0 {
                (w >> 8) as u8
            } else {
                (w & 0xFF) as u8
            };
        }
        if (0x00E8_0000..0x00E9_0000).contains(&addr) {
            return self.autoconfig.read8(addr & 0xFFFF);
        }
        if (0x00F8_0000..0x0100_0000).contains(&addr) {
            return self.read_kickstart_u8((addr - 0x00F8_0000) as usize);
        }
        0xFF
    }

    #[inline]
    fn irq_level(&self) -> u8 {
        if (self.intena & int_bits::INTEN) == 0 {
            return 0;
        }
        let active = self.intena & self.intreq & 0x3FFF;
        if active == 0 {
            return 0;
        }
        if (active & int_bits::EXTER) != 0 {
            6
        } else if (active & (int_bits::DSKSYN | int_bits::RBF)) != 0 {
            5
        } else if (active & (int_bits::AUD3 | int_bits::AUD2 | int_bits::AUD1 | int_bits::AUD0))
            != 0
        {
            4
        } else if (active & (int_bits::BLIT | int_bits::VERTB | int_bits::COPER)) != 0 {
            3
        } else if (active & int_bits::PORTS) != 0 {
            2
        } else {
            1
        }
    }

    #[inline]
    fn should_yield(&self) -> bool {
        // Honor Blitter Nasty (`BLTPRI` bit 10 + `DMAEN` + `BLTEN` while Blitter busy)
        // on A500 Chip-bus contention so Blitter finishes cleanly before CPU resumes.
        !self.config.model.is_aga()
            && self.blitter.busy
            && (self.dmacon & (dma_bits::DMAEN | dma_bits::BLTEN | dma_bits::BLTPRI))
                == (dma_bits::DMAEN | dma_bits::BLTEN | dma_bits::BLTPRI)
    }

    fn on_reset(&mut self) {
        // External M68k `RESET` instruction resets peripherals without clearing RAM or CPU PC.
        self.dmacon = 0;
        self.intena = 0;
        self.intreq = 0;
        self.adkcon = 0;
        self.ciaa = Cia8520::new_ciaa();
        self.ciab = Cia8520::new_ciab();
        self.blitter.reset();
        self.copper.reset();
    }
}
