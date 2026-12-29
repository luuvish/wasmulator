// SPDX-License-Identifier: MIT
//! Cycle-accurate Game Boy / Game Boy Color SoC & M-Cycle System Bus (`BusSm83`).
//!
//! Coordinates SM83 M-cycle peripheral stepping (Timer, PPU, APU, Serial, OAM DMA, CGB GDMA/HDMA,
//! KEY1 double-speed, Joypad P1/JOYP, SVBK/VBK/RP/FF72..FF75), optional BYO boot ROM overlay
//! (`gb-boot` / `gbc-boot` locked via `$FF50`), 4 KiB Fastmem with Copy-on-Write ROM cheat pages,
//! Dirty-Page write-watching for Rewind, and GameShark/Raw RAM cheat application.

use serde::{Deserialize, Serialize};
use wasmulator_core_api::{button_bits, CheatEntry, CheatKind, CheatTable, InputFrame};
use wasmulator_cpu_sm83::{interrupts, BusSm83, StopOutcome, CGB_SPEED_SWITCH_M_CYCLES};
use wasmulator_runtime_common::{
    FastmemPageTable, GbGameSharkDecoder, GB_CHEAT_REGION_RAM, GB_CHEAT_REGION_SRAM,
};

use crate::apu::Apu;
use crate::cartridge::{BatterySaveSlot, Cartridge};
use crate::ppu::{Ppu, PpuEvents, MODE_HBLANK};
use crate::profile::{
    select_cgb_dmg_compat_palettes, GbConfig, GbEffectiveMode, SgbBridgeHook, GBC_BOOT_ROM_BYTES,
    GB_BOOT_ROM_BYTES,
};
use crate::timer::Timer;

/// WRAM total capacity: 8 banks × 4 KiB = 32 KiB (DMG uses banks 0 & 1; CGB uses banks 0..=7).
pub const WRAM_BYTES: usize = 32_768;
/// HRAM capacity: 127 bytes (`$FF80..=$FFFE`).
pub const HRAM_BYTES: usize = 127;

/// Dirty-page offsets within [`FastmemPageTable::dirty_bitset`]:
/// - Pages `0..8`: WRAM (8 × 4 KiB)
/// - Pages `8..12`: VRAM (4 × 4 KiB)
/// - Pages `12..44`: Cartridge SRAM (up to 32 × 4 KiB = 128 KiB)
const DIRTY_PAGE_WRAM_BASE: usize = 0;
const DIRTY_PAGE_VRAM_BASE: usize = 8;
const DIRTY_PAGE_SRAM_BASE: usize = 12;
const TOTAL_DIRTY_PAGES: usize = 44;

/// Serializable mutable bus / SoC state for deterministic SaveStates (excludes immutable ROM
/// and BYO boot ROM bytes).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct GbBusSaveState {
    pub mode: GbEffectiveMode,
    pub double_speed: bool,
    pub key1_armed: bool,
    pub hram: Vec<u8>,
    pub svbk: u8,
    pub if_reg: u8,
    pub ie_reg: u8,
    pub joyp_select: u8,
    pub buttons_dpad: u8,
    pub buttons_action: u8,
    pub prev_joyp_low: u8,
    pub sb: u8,
    pub sc: u8,
    pub serial_bits_left: u8,
    pub prev_serial_clk: bool,
    pub boot_rom_enabled: bool,
    pub oam_dma_reg: u8,
    pub oam_dma_active: bool,
    pub oam_dma_src: u16,
    pub oam_dma_index: u8,
    pub oam_dma_pending: Option<u8>,
    pub oam_dma_start_delay: u8,
    pub hdma_src: u16,
    pub hdma_dst: u16,
    pub hdma_blocks_left: u8,
    pub hdma_active: bool,
    pub hdma_cancelled: bool,
    pub rp: u8,
    pub ff72: u8,
    pub ff73: u8,
    pub ff74: u8,
    pub ff75: u8,
    pub frame_dots: u32,
    pub total_dots: u64,
    pub sgb_hook: SgbBridgeHook,
}

/// Complete GB / GBC system bus implementing static-dispatch [`BusSm83`].
pub struct GbBus {
    pub config: GbConfig,
    pub mode: GbEffectiveMode,
    pub double_speed: bool,
    pub key1_armed: bool,

    // Core memory arrays
    pub wram: Vec<u8>,
    pub hram: [u8; HRAM_BYTES],
    pub svbk: u8,

    // Interrupt registers (`IF` = `$FF0F`, `IE` = `$FFFF`)
    pub if_reg: u8,
    pub ie_reg: u8,

    // Joypad (`$FF00`) — active-low nibbles (`0` = pressed, `1` = released)
    pub joyp_select: u8,
    pub buttons_dpad: u8,
    pub buttons_action: u8,
    pub prev_joyp_low: u8,

    // Serial (`SB` `$FF01`, `SC` `$FF02`) + test capture hook
    pub sb: u8,
    pub sc: u8,
    pub serial_bits_left: u8,
    pub prev_serial_clk: bool,
    pub serial_log: Vec<u8>,

    // Optional BYO Boot ROMs (NEVER committed to Git; loaded at runtime via firmware slots)
    pub dmg_boot_rom: Option<[u8; GB_BOOT_ROM_BYTES]>,
    pub cgb_boot_rom: Option<Box<[u8; GBC_BOOT_ROM_BYTES]>>,
    pub boot_rom_enabled: bool,

    // OAM DMA (`$FF46`)
    pub oam_dma_reg: u8,
    pub oam_dma_active: bool,
    pub oam_dma_src: u16,
    pub oam_dma_index: u8,
    pub oam_dma_pending: Option<u8>,
    pub oam_dma_start_delay: u8,

    // CGB GDMA / HDMA (`$FF51..=$FF55`)
    pub hdma_src: u16,
    pub hdma_dst: u16,
    pub hdma_blocks_left: u8,
    pub hdma_active: bool,
    pub hdma_cancelled: bool,

    // CGB IR & undocumented registers (`$FF56`, `$FF72..=$FF75`)
    pub rp: u8,
    pub ff72: u8,
    pub ff73: u8,
    pub ff74: u8,
    pub ff75: u8,

    // Subsystems
    pub timer: Timer,
    pub ppu: Ppu,
    pub apu: Apu,
    pub cart: Option<Cartridge>,
    pub battery_slot: Option<BatterySaveSlot>,
    pub fastmem: FastmemPageTable,
    pub active_rom_cheats: Vec<CheatEntry>,
    pub last_cheat_revision: u64,

    // Timing & Platform v2 SGB bridge seam
    pub frame_dots: u32,
    pub total_dots: u64,
    pub sgb_hook: SgbBridgeHook,

    // Debug breakpoint memory tracking (disabled during normal run_frame -> zero overhead)
    pub track_mem_access: bool,
    pub last_mem_access: Option<(u16, u8, bool)>,
    /// Optional execution hook detecting Mooneye/SameSuite `LD B, B` (`0x40`) software breakpoint.
    pub saw_ld_b_b: bool,
}

impl GbBus {
    pub fn new(config: GbConfig) -> Self {
        let mode = config.profile.resolve(0x00);
        let mut fastmem = FastmemPageTable::new(16, TOTAL_DIRTY_PAGES);
        for p in 0..16 {
            fastmem.map_mmio_page(p, p as u16);
        }

        let mut bus = Self {
            config,
            mode,
            double_speed: false,
            key1_armed: false,
            wram: vec![0u8; WRAM_BYTES],
            hram: [0u8; HRAM_BYTES],
            svbk: 0,
            if_reg: 0x01,
            ie_reg: 0x00,
            joyp_select: 0x30,
            buttons_dpad: 0x0F,
            buttons_action: 0x0F,
            prev_joyp_low: 0x0F,
            sb: 0x00,
            sc: 0x7E,
            serial_bits_left: 0,
            prev_serial_clk: false,
            serial_log: Vec::new(),
            dmg_boot_rom: None,
            cgb_boot_rom: None,
            boot_rom_enabled: false,
            oam_dma_reg: 0xFF,
            oam_dma_active: false,
            oam_dma_src: 0,
            oam_dma_index: 0,
            oam_dma_pending: None,
            oam_dma_start_delay: 0,
            hdma_src: 0,
            hdma_dst: 0,
            hdma_blocks_left: 0,
            hdma_active: false,
            hdma_cancelled: false,
            rp: 0x3E,
            ff72: 0,
            ff73: 0,
            ff74: 0,
            ff75: 0,
            timer: Timer::new(),
            ppu: Ppu::new(mode),
            apu: Apu::new(mode.is_cgb_hardware()),
            cart: None,
            battery_slot: None,
            fastmem,
            active_rom_cheats: Vec::new(),
            last_cheat_revision: u64::MAX,
            frame_dots: 0,
            total_dots: 0,
            sgb_hook: SgbBridgeHook::default(),
            track_mem_access: false,
            last_mem_access: None,
            saw_ld_b_b: false,
        };
        bus.apply_display_config();
        bus
    }

    /// Synchronizes live host display config (DMG palette + CGB LCD color correction) to the PPU.
    pub fn apply_display_config(&mut self) {
        self.ppu.dmg_palette = self.config.dmg_palette;
        self.ppu.color_correction = self.config.color_correction;
    }

    /// Resolves effective DMG/CGB mode from `self.config.profile` and mounted cartridge `$0143`.
    pub fn resolve_mode(&self) -> GbEffectiveMode {
        let cgb_flag = self.cart.as_ref().map_or(0x00, |c| c.header.cgb_flag);
        self.config.profile.resolve(cgb_flag)
    }

    /// Returns `true` if a matching optional BYO boot ROM is mounted for `mode`.
    #[inline]
    pub fn has_boot_rom_for(&self, mode: GbEffectiveMode) -> bool {
        if mode.is_cgb_hardware() {
            self.cgb_boot_rom.is_some()
        } else {
            self.dmg_boot_rom.is_some()
        }
    }

    /// Resets all SoC peripherals to either cold power-on (when a matching BYO boot ROM is mounted)
    /// or Clean-Room Instant Fast-Boot post-boot state. Returns `true` if booting from BYO boot ROM.
    pub fn reset(&mut self, hard: bool) -> bool {
        self.mode = self.resolve_mode();
        let use_boot_rom = self.has_boot_rom_for(self.mode);

        self.double_speed = false;
        self.key1_armed = false;
        if hard {
            self.wram.fill(0);
            self.hram.fill(0);
            self.fastmem.dirty_bitset_mut().mark_all_dirty();
        }
        self.svbk = 0;
        self.ie_reg = 0x00;
        self.joyp_select = if use_boot_rom || self.mode.is_cgb_hardware() {
            0x30
        } else {
            0x00
        };
        self.buttons_dpad = 0x0F;
        self.buttons_action = 0x0F;
        self.prev_joyp_low = 0x0F;
        self.sb = 0x00;
        self.sc = if self.mode.is_cgb_native() {
            0x7C
        } else {
            0x7E
        };
        self.serial_bits_left = 0;
        self.serial_log.clear();
        self.oam_dma_reg = if self.mode.is_cgb_hardware() {
            0x00
        } else {
            0xFF
        };
        self.oam_dma_active = false;
        self.oam_dma_src = 0;
        self.oam_dma_index = 0;
        self.oam_dma_pending = None;
        self.oam_dma_start_delay = 0;
        self.hdma_src = 0;
        self.hdma_dst = 0;
        self.hdma_blocks_left = 0;
        self.hdma_active = false;
        self.hdma_cancelled = false;
        self.rp = 0x3E;
        self.ff72 = 0;
        self.ff73 = 0;
        self.ff74 = 0;
        self.ff75 = 0;
        self.frame_dots = 0;
        self.total_dots = 0;
        self.sgb_hook.reset();
        self.saw_ld_b_b = false;

        if let Some(cart) = self.cart.as_mut() {
            cart.reset(hard);
        }

        if use_boot_rom {
            self.boot_rom_enabled = true;
            self.if_reg = 0x00;
            self.timer.power_on();
            self.ppu.power_on(self.mode);
            self.apu.power_on(self.mode.is_cgb_hardware());
        } else {
            self.boot_rom_enabled = false;
            self.if_reg = 0x01; // VBlank flag set at post-boot exit (`boot_hwio-*`).
            self.timer.reset_post_boot(self.mode.is_cgb_hardware());
            let compat_pal = if self.mode == GbEffectiveMode::CgbDmgCompat {
                let (title_sum, old_lic, new_lic) =
                    self.cart.as_ref().map_or((0, 0, [0, 0]), |c| {
                        (
                            c.header.title_checksum,
                            c.header.old_licensee,
                            c.header.new_licensee,
                        )
                    });
                Some(select_cgb_dmg_compat_palettes(title_sum, old_lic, new_lic))
            } else {
                None
            };
            self.ppu.reset_post_boot(self.mode, compat_pal);
            self.apu.reset_post_boot(self.mode.is_cgb_hardware());
        }

        self.prev_serial_clk = self.serial_clock_bit();
        self.apply_display_config();
        self.refresh_rom_fastmem();
        use_boot_rom
    }

    /// Updates Fastmem 4 KiB ROM page mappings (`pages 0..=7`) and re-applies CoW ROM cheats.
    pub fn refresh_rom_fastmem(&mut self) {
        let Some(cart) = self.cart.as_ref() else {
            for p in 0..8 {
                self.fastmem.unmap_page(p);
            }
            return;
        };
        self.fastmem.clear_rom_cheats();
        for p in 0..8 {
            self.fastmem.map_rom_page(p, cart.rom_page_offset(p));
        }
        if !self.active_rom_cheats.is_empty() {
            self.fastmem
                .apply_rom_cheats(&cart.rom, &self.active_rom_cheats);
        }
    }

    /// Updates active gamepad state from a canonical 128-byte [`InputFrame`].
    pub fn set_input_frame(&mut self, input: &InputFrame) {
        let p0 = input.pad_buttons[0];
        let mut dpad = 0x0Fu8;
        if (p0 & button_bits::RIGHT) != 0 {
            dpad &= !(1 << 0);
        }
        if (p0 & button_bits::LEFT) != 0 {
            dpad &= !(1 << 1);
        }
        if (p0 & button_bits::UP) != 0 {
            dpad &= !(1 << 2);
        }
        if (p0 & button_bits::DOWN) != 0 {
            dpad &= !(1 << 3);
        }

        let mut action = 0x0Fu8;
        if (p0 & button_bits::A) != 0 {
            action &= !(1 << 0);
        }
        if (p0 & button_bits::B) != 0 {
            action &= !(1 << 1);
        }
        if (p0 & button_bits::SELECT) != 0 {
            action &= !(1 << 2);
        }
        if (p0 & button_bits::START) != 0 {
            action &= !(1 << 3);
        }

        self.buttons_dpad = dpad;
        self.buttons_action = action;
        self.update_joypad_irq();
    }

    #[inline]
    fn current_joyp_low(&self) -> u8 {
        let mut low = 0x0Fu8;
        if (self.joyp_select & 0x10) == 0 {
            low &= self.buttons_dpad;
        }
        if (self.joyp_select & 0x20) == 0 {
            low &= self.buttons_action;
        }
        low
    }

    #[inline]
    fn update_joypad_irq(&mut self) {
        let new_low = self.current_joyp_low();
        // High-to-low transition on any of P10..P13 triggers Joypad IRQ.
        if (self.prev_joyp_low & !new_low) != 0 {
            self.if_reg |= interrupts::JOYPAD;
        }
        self.prev_joyp_low = new_low;
    }

    #[inline]
    fn read_joyp(&self) -> u8 {
        0xC0 | (self.joyp_select & 0x30) | self.current_joyp_low()
    }

    #[inline]
    const fn serial_clock_bit(&self) -> bool {
        // Internal serial clock is driven by sys_counter bit 8 (512 T-cycles = 8192 Hz)
        // or bit 3 (16 T-cycles = 262144 Hz / 524288 Hz) in CGB fast serial mode (`SC` bit 1).
        let bit = if self.mode.is_cgb_native() && (self.sc & 0x02) != 0 {
            3
        } else {
            8
        };
        ((self.timer.sys_counter >> bit) & 1) != 0
    }

    #[inline]
    fn apply_ppu_events(&mut self, ev: PpuEvents) {
        if ev.vblank_irq {
            self.if_reg |= interrupts::VBLANK;
        }
        if ev.stat_irq {
            self.if_reg |= interrupts::STAT;
        }
        if ev.entered_hblank && self.hdma_active && self.hdma_blocks_left > 0 {
            self.run_hdma_block();
        }
    }

    /// Reads one byte for OAM DMA (`$FF46`) source bus (with `$E000..=$FFFF` mirrored to WRAM).
    fn read_oam_dma_source(&self, addr: u16) -> u8 {
        let eff = if addr >= 0xE000 { addr - 0x2000 } else { addr };
        match eff {
            0x0000..=0x7FFF => {
                if self.boot_rom_enabled {
                    if let Some(b) = self.read_boot_rom_byte(eff) {
                        return b;
                    }
                }
                self.cart.as_ref().map_or(0xFF, |c| c.read_rom(eff))
            }
            0x8000..=0x9FFF => {
                let bank = if self.mode.is_cgb_native() {
                    usize::from(self.ppu.vbk & 1)
                } else {
                    0
                };
                self.ppu.vram[bank * 8192 + usize::from(eff & 0x1FFF)]
            }
            0xA000..=0xBFFF => self.cart.as_ref().map_or(0xFF, |c| c.read_ram(eff)),
            0xC000..=0xCFFF => self.wram[usize::from(eff - 0xC000)],
            0xD000..=0xDFFF => {
                let bank = self.active_wram_bank();
                self.wram[bank * 4096 + usize::from(eff - 0xD000)]
            }
            _ => 0xFF,
        }
    }

    /// Reads one byte for CGB GDMA/HDMA source (`$0000..=$7FFF` ROM, `$A000..=$DFFF` RAM/WRAM).
    fn read_hdma_source(&self, addr: u16) -> u8 {
        match addr {
            0x0000..=0x7FFF => self.cart.as_ref().map_or(0xFF, |c| c.read_rom(addr)),
            0xA000..=0xBFFF => self.cart.as_ref().map_or(0xFF, |c| c.read_ram(addr)),
            0xC000..=0xCFFF => self.wram[usize::from(addr - 0xC000)],
            0xD000..=0xDFFF => {
                let bank = self.active_wram_bank();
                self.wram[bank * 4096 + usize::from(addr - 0xD000)]
            }
            // CGB hardware mirrors `$E000..=$FFFF` onto cartridge external RAM (`$A000..=$BFFF`).
            0xE000..=0xFFFF => self
                .cart
                .as_ref()
                .map_or(0xFF, |c| c.read_ram(0xA000 | (addr & 0x1FFF))),
            _ => 0xFF,
        }
    }

    /// Transfers one 16-byte CGB GDMA/HDMA block into VRAM and ticks peripherals by the exact
    /// transfer duration (`8` normal M-cycles = `16` fast M-cycles = `32` dot cycles).
    fn run_hdma_block(&mut self) {
        if self.hdma_blocks_left == 0 {
            self.hdma_active = false;
            return;
        }
        // Advance peripherals by 8 normal M-cycles (16 M-cycles in double speed) while copying 16 B.
        // We step 2 bytes per normal M-cycle (or 1 byte per double-speed M-cycle) so Timer/APU/PPU
        // remain phase-aligned throughout the DMA stall!
        let m_cycles_per_block = if self.double_speed { 16u16 } else { 8u16 };
        let bytes_per_m = if self.double_speed { 1u16 } else { 2u16 };
        for _ in 0..m_cycles_per_block {
            for _ in 0..bytes_per_m {
                let byte = self.read_hdma_source(self.hdma_src);
                let dirty_vram = self.ppu.dma_write_vram(self.hdma_dst, byte);
                self.fastmem
                    .dirty_bitset_mut()
                    .mark_dirty(DIRTY_PAGE_VRAM_BASE + dirty_vram);
                self.hdma_src = self.hdma_src.wrapping_add(1);
                self.hdma_dst = (self.hdma_dst.wrapping_add(1)) & 0x1FFF;
            }
            self.tick_m_cycle_pre(false);
            self.tick_m_cycle_post(false);
        }
        self.hdma_blocks_left -= 1;
        if self.hdma_blocks_left == 0 {
            self.hdma_active = false;
            self.hdma_cancelled = false;
        }
    }

    /// Advances all peripherals by 1 full CPU M-cycle (`4` CPU T-cycles) for internal/idle cycles.
    #[inline]
    pub fn tick_m_cycle(&mut self) {
        self.tick_m_cycle_pre(true);
        self.tick_m_cycle_post(true);
    }

    /// Pre-access half of a CPU M-cycle (T0..T1): advances Timer by 2 T-cycles, Serial, OAM DMA,
    /// APU, Cartridge, and PPU so CPU reads/writes observe exact mid-M-cycle hardware state.
    #[inline]
    fn tick_m_cycle_pre(&mut self, allow_hdma: bool) {
        let dot_cycles: u16 = if self.double_speed { 2 } else { 4 };

        // 1. First half of Timer M-cycle (+2 CPU T-cycles before CPU access at T2).
        let t_ev = self.timer.tick_half_pre(self.double_speed);
        if t_ev.timer_irq {
            self.if_reg |= interrupts::TIMER;
        }
        if t_ev.apu_div_tick {
            self.apu.clock_frame_sequencer();
        }

        // 2. Advance OAM DMA (`$FF46`, 1 byte per CPU M-cycle with 1-M-cycle startup delay).
        if self.oam_dma_active {
            if self.oam_dma_index >= 160 {
                self.oam_dma_active = false;
            } else {
                let src = self.oam_dma_src.wrapping_add(u16::from(self.oam_dma_index));
                let byte = self.read_oam_dma_source(src);
                self.ppu.oam[usize::from(self.oam_dma_index)] = byte;
                self.oam_dma_index += 1;
            }
        }
        if self.oam_dma_start_delay > 0 {
            self.oam_dma_start_delay -= 1;
            if self.oam_dma_start_delay == 0 {
                if let Some(page) = self.oam_dma_pending.take() {
                    self.oam_dma_src = u16::from(page) << 8;
                    self.oam_dma_index = 0;
                    self.oam_dma_active = true;
                    let byte = self.read_oam_dma_source(self.oam_dma_src);
                    self.ppu.oam[0] = byte;
                    self.oam_dma_index = 1;
                }
            }
        }

        // 3. Advance APU, Cartridge RTC/Rumble, and PPU by `dot_cycles` (4 normal / 2 double-speed).
        self.apu.tick_t_cycles(dot_cycles);
        if let Some(cart) = self.cart.as_mut() {
            cart.tick_dots(u32::from(dot_cycles));
        }
        self.frame_dots += u32::from(dot_cycles);
        self.total_dots += u64::from(dot_cycles);

        let ppu_ev = self.ppu.tick_dots(dot_cycles);
        if ppu_ev.vblank_irq {
            self.if_reg |= interrupts::VBLANK;
        }
        if ppu_ev.stat_irq {
            self.if_reg |= interrupts::STAT;
        }
        if allow_hdma && ppu_ev.entered_hblank && self.hdma_active && self.hdma_blocks_left > 0 {
            self.run_hdma_block();
        }
    }

    /// Post-access half of a CPU M-cycle (T2..T3): completes Timer (+2 T-cycles + overflow/reload
    /// pipeline) and Serial internal clock falling edge after CPU read/write.
    #[inline]
    fn tick_m_cycle_post(&mut self, _allow_hdma: bool) {
        let t_ev = self.timer.tick_half_post(self.double_speed);
        if t_ev.timer_irq {
            self.if_reg |= interrupts::TIMER;
        }
        if t_ev.apu_div_tick {
            self.apu.clock_frame_sequencer();
        }

        // Advance Serial internal clock on DIV bit falling edge.
        let new_ser_clk = self.serial_clock_bit();
        if self.prev_serial_clk
            && !new_ser_clk
            && (self.sc & 0x81) == 0x81
            && self.serial_bits_left > 0
        {
            self.sb = (self.sb << 1) | 1;
            self.serial_bits_left -= 1;
            if self.serial_bits_left == 0 {
                self.sc &= !0x80;
                self.if_reg |= interrupts::SERIAL;
            }
        }
        self.prev_serial_clk = new_ser_clk;
    }

    #[inline]
    fn active_wram_bank(&self) -> usize {
        if self.mode.is_cgb_native() {
            let b = self.svbk & 0x07;
            if b == 0 {
                1
            } else {
                usize::from(b)
            }
        } else {
            1
        }
    }

    #[inline]
    fn read_boot_rom_byte(&self, addr: u16) -> Option<u8> {
        if !self.boot_rom_enabled {
            return None;
        }
        if self.mode.is_cgb_hardware() {
            if let Some(rom) = self.cgb_boot_rom.as_ref() {
                if addr < 0x0100 || (0x0200..0x0900).contains(&addr) {
                    return Some(rom[usize::from(addr)]);
                }
            }
        } else if addr < 0x0100 {
            if let Some(rom) = self.dmg_boot_rom.as_ref() {
                return Some(rom[usize::from(addr)]);
            }
        }
        None
    }

    /// Reads an MMIO register (`$FF00..=$FF7F`).
    fn read_io(&self, addr: u16) -> u8 {
        match addr {
            0xFF00 => self.read_joyp(),
            0xFF01 => self.sb,
            0xFF02 => {
                if self.mode.is_cgb_native() {
                    (self.sc & 0x83) | 0x7C
                } else {
                    (self.sc & 0x81) | 0x7E
                }
            }
            0xFF04 => self.timer.read_div(),
            0xFF05 => self.timer.read_tima(),
            0xFF06 => self.timer.read_tma(),
            0xFF07 => self.timer.read_tac(),
            0xFF0F => (self.if_reg & 0x1F) | 0xE0,
            0xFF10..=0xFF3F => self.apu.read_reg(addr),
            0xFF40..=0xFF45 | 0xFF47..=0xFF4B | 0xFF4F | 0xFF68..=0xFF6C => self.ppu.read_reg(addr),
            0xFF46 => self.oam_dma_reg,
            0xFF4D => {
                if self.mode.is_cgb_native() {
                    (u8::from(self.double_speed) << 7) | 0x7E | u8::from(self.key1_armed)
                } else {
                    0xFF
                }
            }
            0xFF51..=0xFF54 => 0xFF, // HDMA1..4 are write-only
            0xFF55 => {
                if !self.mode.is_cgb_native() {
                    0xFF
                } else if self.hdma_active && self.hdma_blocks_left > 0 {
                    (self.hdma_blocks_left - 1) & 0x7F
                } else if self.hdma_cancelled && self.hdma_blocks_left > 0 {
                    0x80 | ((self.hdma_blocks_left - 1) & 0x7F)
                } else {
                    0xFF
                }
            }
            0xFF56 => {
                if self.mode.is_cgb_native() {
                    (self.rp & 0xC1) | 0x3E
                } else {
                    0xFF
                }
            }
            0xFF70 => {
                if self.mode.is_cgb_native() {
                    (self.svbk & 0x07) | 0xF8
                } else {
                    0xFF
                }
            }
            0xFF72 => {
                if self.mode.is_cgb_hardware() {
                    self.ff72
                } else {
                    0xFF
                }
            }
            0xFF73 => {
                if self.mode.is_cgb_hardware() {
                    self.ff73
                } else {
                    0xFF
                }
            }
            0xFF74 => {
                if self.mode.is_cgb_native() {
                    self.ff74
                } else {
                    0xFF
                }
            }
            0xFF75 => {
                if self.mode.is_cgb_hardware() {
                    (self.ff75 & 0x70) | 0x8F
                } else {
                    0xFF
                }
            }
            0xFF76 => {
                if self.mode.is_cgb_hardware() {
                    self.apu.read_pcm12()
                } else {
                    0xFF
                }
            }
            0xFF77 if self.mode.is_cgb_hardware() => self.apu.read_pcm34(),
            _ => 0xFF,
        }
    }

    /// Writes an MMIO register (`$FF00..=$FF7F`).
    fn write_io(&mut self, addr: u16, val: u8) {
        match addr {
            0xFF00 => {
                let prev = self.joyp_select;
                self.joyp_select = val & 0x30;
                self.sgb_hook.on_joyp_write(prev, self.joyp_select);
                self.update_joypad_irq();
            }
            0xFF01 => {
                self.sb = val;
            }
            0xFF02 => {
                let mask = if self.mode.is_cgb_native() {
                    0x83
                } else {
                    0x81
                };
                self.sc = (val & mask) | (!mask);
                if (val & 0x81) == 0x81 {
                    if self.serial_bits_left == 0 {
                        self.serial_log.push(self.sb);
                    }
                    self.serial_bits_left = 8;
                } else if (val & 0x80) == 0 {
                    self.serial_bits_left = 0;
                }
            }
            0xFF04 => {
                let ev = self.timer.write_div(self.double_speed);
                if ev.apu_div_tick {
                    self.apu.clock_frame_sequencer();
                }
                // DIV reset can also trigger a serial clock falling edge.
                let new_ser = self.serial_clock_bit();
                if self.prev_serial_clk
                    && !new_ser
                    && (self.sc & 0x81) == 0x81
                    && self.serial_bits_left > 0
                {
                    self.sb = (self.sb << 1) | 1;
                    self.serial_bits_left -= 1;
                    if self.serial_bits_left == 0 {
                        self.sc &= !0x80;
                        self.if_reg |= interrupts::SERIAL;
                    }
                }
                self.prev_serial_clk = new_ser;
            }
            0xFF05 => self.timer.write_tima(val),
            0xFF06 => self.timer.write_tma(val),
            0xFF07 => {
                let ev = self.timer.write_tac(val, self.double_speed);
                if ev.apu_div_tick {
                    self.apu.clock_frame_sequencer();
                }
            }
            0xFF0F => {
                self.if_reg = val & 0x1F;
            }
            0xFF10..=0xFF3F => {
                let div_high = self.timer.apu_div_bit(self.double_speed);
                self.apu.write_reg(addr, val, div_high);
            }
            0xFF40..=0xFF45 | 0xFF47..=0xFF4B | 0xFF4F | 0xFF68..=0xFF6C => {
                let ev = self.ppu.write_reg(addr, val);
                self.apply_ppu_events(ev);
            }
            0xFF46 => {
                self.oam_dma_reg = val;
                self.oam_dma_pending = Some(val);
                // M0 = this write, M1 = setup delay (OAM still accessible if not restarting),
                // M2 = DMA activates and transfers byte 0.
                self.oam_dma_start_delay = 2;
            }
            0xFF4C => {
                // CGB KEY0: only writable while CGB boot ROM is still mapped; bit 2 = DMG-compat lock.
                if self.boot_rom_enabled && self.mode.is_cgb_hardware() && (val & 0x04) != 0 {
                    self.mode = GbEffectiveMode::CgbDmgCompat;
                    self.ppu.mode_kind = GbEffectiveMode::CgbDmgCompat;
                }
            }
            0xFF4D => {
                if self.mode.is_cgb_native() {
                    self.key1_armed = (val & 0x01) != 0;
                }
            }
            0xFF50 => {
                // Writing any non-zero value permanently unmaps the boot ROM until hard reset.
                if self.boot_rom_enabled && val != 0 {
                    self.boot_rom_enabled = false;
                }
            }
            0xFF51 => {
                if self.mode.is_cgb_native() {
                    self.hdma_src = (self.hdma_src & 0x00F0) | (u16::from(val) << 8);
                }
            }
            0xFF52 => {
                if self.mode.is_cgb_native() {
                    self.hdma_src = (self.hdma_src & 0xFF00) | u16::from(val & 0xF0);
                }
            }
            0xFF53 => {
                if self.mode.is_cgb_native() {
                    self.hdma_dst = (self.hdma_dst & 0x00F0) | (u16::from(val & 0x1F) << 8);
                }
            }
            0xFF54 => {
                if self.mode.is_cgb_native() {
                    self.hdma_dst = (self.hdma_dst & 0x1F00) | u16::from(val & 0xF0);
                }
            }
            0xFF55 => {
                if self.mode.is_cgb_native() {
                    let blocks = (val & 0x7F) + 1;
                    let is_hblank_mode = (val & 0x80) != 0;
                    if !is_hblank_mode && self.hdma_active {
                        // Writing bit 7 == 0 while HDMA is active cancels HDMA and updates HDMA5 length bits.
                        self.hdma_active = false;
                        self.hdma_cancelled = true;
                        self.hdma_blocks_left = blocks;
                    } else if !is_hblank_mode {
                        // General-Purpose DMA (GDMA): transfers all blocks immediately.
                        self.hdma_active = false;
                        self.hdma_cancelled = false;
                        self.hdma_blocks_left = blocks;
                        while self.hdma_blocks_left > 0 {
                            self.run_hdma_block();
                        }
                    } else {
                        // HBlank DMA (HDMA): transfers 16 bytes per HBlank (or immediately if LCD off / Mode 0).
                        self.hdma_blocks_left = blocks;
                        self.hdma_active = true;
                        self.hdma_cancelled = false;
                        if !self.ppu.lcd_enabled()
                            || (self.ppu.ly < 144 && self.ppu.ppu_mode == MODE_HBLANK)
                        {
                            self.run_hdma_block();
                        }
                    }
                }
            }
            0xFF56 => {
                if self.mode.is_cgb_native() {
                    self.rp = (val & 0xC1) | 0x3E;
                }
            }
            0xFF70 => {
                if self.mode.is_cgb_native() {
                    self.svbk = val & 0x07;
                }
            }
            0xFF72 => {
                if self.mode.is_cgb_hardware() {
                    self.ff72 = val;
                }
            }
            0xFF73 => {
                if self.mode.is_cgb_hardware() {
                    self.ff73 = val;
                }
            }
            0xFF74 => {
                if self.mode.is_cgb_native() {
                    self.ff74 = val;
                }
            }
            0xFF75 if self.mode.is_cgb_hardware() => {
                self.ff75 = val & 0x70;
            }
            _ => {}
        }
    }

    /// Applies frame-level Raw/GameShark RAM cheats and updates CoW Fastmem ROM cheat pages
    /// (zero hot-loop cost during CPU execution).
    pub fn sync_cheats(&mut self, cheats: &CheatTable) {
        for entry in cheats.active_ram_cheats() {
            let CheatKind::RamWrite {
                region_id,
                addr,
                value,
                width,
                compare,
            } = entry.kind
            else {
                continue;
            };
            let byte_len = width.byte_len();
            let val_bytes = value.to_le_bytes();
            let cmp_bytes = compare.map(u32::to_le_bytes);

            for i in 0..byte_len {
                let target = addr.wrapping_add(i as u32);
                let cur = self.read_cheat_byte(region_id, target);
                if let Some(cb) = cmp_bytes {
                    if cur != cb[i] {
                        continue;
                    }
                }
                self.write_cheat_byte(region_id, target, val_bytes[i]);
            }
        }

        // Refresh CoW ROM pages only when CheatTable revision changes.
        if cheats.revision() != self.last_cheat_revision {
            self.last_cheat_revision = cheats.revision();
            self.active_rom_cheats = cheats.active_rom_cheats().cloned().collect();
            self.refresh_rom_fastmem();
        }
    }

    fn read_cheat_byte(&self, region_id: u8, encoded_addr: u32) -> u8 {
        match region_id {
            GB_CHEAT_REGION_SRAM => {
                let cpu = GbGameSharkDecoder::cpu_addr(encoded_addr);
                let bank = GbGameSharkDecoder::sram_bank(encoded_addr);
                let off = usize::from(cpu.wrapping_sub(0xA000)) & 0x1FFF;
                self.cart
                    .as_ref()
                    .map_or(0xFF, |c| c.read_sram_banked(bank, off))
            }
            GB_CHEAT_REGION_RAM => {
                let cpu = GbGameSharkDecoder::cpu_addr(encoded_addr);
                if let Some(bank) = GbGameSharkDecoder::wram_bank(encoded_addr) {
                    let off = usize::from(cpu & 0x0FFF);
                    self.wram[usize::from(bank & 7) * 4096 + off]
                } else if encoded_addr < 0x8000 {
                    // Direct WRAM offset (`0x0000..0x7FFF`) for Raw RAM cheats (`0010:8:42`).
                    self.wram[encoded_addr as usize % WRAM_BYTES]
                } else {
                    self.peek(cpu)
                }
            }
            _ => self.peek((encoded_addr & 0xFFFF) as u16),
        }
    }

    fn write_cheat_byte(&mut self, region_id: u8, encoded_addr: u32, val: u8) {
        match region_id {
            GB_CHEAT_REGION_SRAM => {
                let cpu = GbGameSharkDecoder::cpu_addr(encoded_addr);
                let bank = GbGameSharkDecoder::sram_bank(encoded_addr);
                let off = usize::from(cpu.wrapping_sub(0xA000)) & 0x1FFF;
                if let Some(cart) = self.cart.as_mut() {
                    if let Some(idx) = cart.write_sram_banked(bank, off, val) {
                        self.fastmem
                            .dirty_bitset_mut()
                            .mark_dirty(DIRTY_PAGE_SRAM_BASE + ((idx >> 12) & 31));
                    }
                }
            }
            GB_CHEAT_REGION_RAM => {
                let cpu = GbGameSharkDecoder::cpu_addr(encoded_addr);
                if let Some(bank) = GbGameSharkDecoder::wram_bank(encoded_addr) {
                    let b = usize::from(bank & 7);
                    let off = usize::from(cpu & 0x0FFF);
                    self.wram[b * 4096 + off] = val;
                    self.fastmem
                        .dirty_bitset_mut()
                        .mark_dirty(DIRTY_PAGE_WRAM_BASE + b);
                } else if encoded_addr < 0x8000 {
                    let idx = encoded_addr as usize % WRAM_BYTES;
                    self.wram[idx] = val;
                    self.fastmem
                        .dirty_bitset_mut()
                        .mark_dirty(DIRTY_PAGE_WRAM_BASE + (idx >> 12));
                } else {
                    self.poke_ram_bus(cpu, val);
                }
            }
            _ => self.poke_ram_bus((encoded_addr & 0xFFFF) as u16, val),
        }
    }

    /// Side-effect-free RAM write on the 16-bit GB CPU bus (used by cheats & `DebugInspector`).
    pub fn poke_ram_bus(&mut self, addr: u16, val: u8) {
        match addr {
            0x8000..=0x9FFF => {
                let bank = if self.mode.is_cgb_native() {
                    usize::from(self.ppu.vbk & 1)
                } else {
                    0
                };
                let idx = bank * 8192 + usize::from(addr & 0x1FFF);
                self.ppu.vram[idx] = val;
                self.fastmem
                    .dirty_bitset_mut()
                    .mark_dirty(DIRTY_PAGE_VRAM_BASE + (idx >> 12));
            }
            0xA000..=0xBFFF => {
                if let Some(cart) = self.cart.as_mut() {
                    if let Some(idx) = cart.write_ram(addr, val) {
                        self.fastmem
                            .dirty_bitset_mut()
                            .mark_dirty(DIRTY_PAGE_SRAM_BASE + ((idx >> 12) & 31));
                    }
                }
            }
            0xC000..=0xCFFF | 0xE000..=0xEFFF => {
                let off = usize::from(addr & 0x0FFF);
                self.wram[off] = val;
                self.fastmem
                    .dirty_bitset_mut()
                    .mark_dirty(DIRTY_PAGE_WRAM_BASE);
            }
            0xD000..=0xDFFF | 0xF000..=0xFDFF => {
                let bank = self.active_wram_bank();
                let off = usize::from(addr & 0x0FFF);
                self.wram[bank * 4096 + off] = val;
                self.fastmem
                    .dirty_bitset_mut()
                    .mark_dirty(DIRTY_PAGE_WRAM_BASE + bank);
            }
            0xFE00..=0xFE9F => {
                self.ppu.oam[usize::from(addr - 0xFE00)] = val;
            }
            0xFF80..=0xFFFE => {
                self.hram[usize::from(addr - 0xFF80)] = val;
            }
            _ => {}
        }
    }

    pub fn save_state(&self) -> GbBusSaveState {
        GbBusSaveState {
            mode: self.mode,
            double_speed: self.double_speed,
            key1_armed: self.key1_armed,
            hram: self.hram.to_vec(),
            svbk: self.svbk,
            if_reg: self.if_reg,
            ie_reg: self.ie_reg,
            joyp_select: self.joyp_select,
            buttons_dpad: self.buttons_dpad,
            buttons_action: self.buttons_action,
            prev_joyp_low: self.prev_joyp_low,
            sb: self.sb,
            sc: self.sc,
            serial_bits_left: self.serial_bits_left,
            prev_serial_clk: self.prev_serial_clk,
            boot_rom_enabled: self.boot_rom_enabled,
            oam_dma_reg: self.oam_dma_reg,
            oam_dma_active: self.oam_dma_active,
            oam_dma_src: self.oam_dma_src,
            oam_dma_index: self.oam_dma_index,
            oam_dma_pending: self.oam_dma_pending,
            oam_dma_start_delay: self.oam_dma_start_delay,
            hdma_src: self.hdma_src,
            hdma_dst: self.hdma_dst,
            hdma_blocks_left: self.hdma_blocks_left,
            hdma_active: self.hdma_active,
            hdma_cancelled: self.hdma_cancelled,
            rp: self.rp,
            ff72: self.ff72,
            ff73: self.ff73,
            ff74: self.ff74,
            ff75: self.ff75,
            frame_dots: self.frame_dots,
            total_dots: self.total_dots,
            sgb_hook: self.sgb_hook.clone(),
        }
    }

    pub fn load_state(&mut self, s: GbBusSaveState) {
        self.mode = s.mode;
        self.double_speed = s.double_speed;
        self.key1_armed = s.key1_armed;
        if s.hram.len() == HRAM_BYTES {
            self.hram.copy_from_slice(&s.hram);
        }
        self.svbk = s.svbk;
        self.if_reg = s.if_reg;
        self.ie_reg = s.ie_reg;
        self.joyp_select = s.joyp_select;
        self.buttons_dpad = s.buttons_dpad;
        self.buttons_action = s.buttons_action;
        self.prev_joyp_low = s.prev_joyp_low;
        self.sb = s.sb;
        self.sc = s.sc;
        self.serial_bits_left = s.serial_bits_left;
        self.prev_serial_clk = s.prev_serial_clk;
        self.boot_rom_enabled = s.boot_rom_enabled;
        self.oam_dma_reg = s.oam_dma_reg;
        self.oam_dma_active = s.oam_dma_active;
        self.oam_dma_src = s.oam_dma_src;
        self.oam_dma_index = s.oam_dma_index;
        self.oam_dma_pending = s.oam_dma_pending;
        self.oam_dma_start_delay = s.oam_dma_start_delay;
        self.hdma_src = s.hdma_src;
        self.hdma_dst = s.hdma_dst;
        self.hdma_blocks_left = s.hdma_blocks_left;
        self.hdma_active = s.hdma_active;
        self.hdma_cancelled = s.hdma_cancelled;
        self.rp = s.rp;
        self.ff72 = s.ff72;
        self.ff73 = s.ff73;
        self.ff74 = s.ff74;
        self.ff75 = s.ff75;
        self.frame_dots = s.frame_dots;
        self.total_dots = s.total_dots;
        self.sgb_hook = s.sgb_hook;
        self.refresh_rom_fastmem();
        self.fastmem.dirty_bitset_mut().mark_all_dirty();
    }
}

impl BusSm83 for GbBus {
    #[inline]
    fn read_opcode(&mut self, addr: u16) -> u8 {
        let op = self.read(addr);
        if op == 0x40 {
            self.saw_ld_b_b = true;
        }
        op
    }

    #[inline]
    fn read(&mut self, addr: u16) -> u8 {
        self.tick_m_cycle_pre(true);
        let val = match addr {
            0x0000..=0x7FFF => {
                if self.boot_rom_enabled {
                    if let Some(b) = self.read_boot_rom_byte(addr) {
                        self.tick_m_cycle_post(true);
                        return b;
                    }
                }
                if let Some(cart) = self.cart.as_ref() {
                    self.fastmem
                        .read_u8(u32::from(addr), &[], &cart.rom)
                        .unwrap_or_else(|| cart.read_rom(addr))
                } else {
                    0xFF
                }
            }
            0x8000..=0x9FFF => self.ppu.cpu_read_vram(addr),
            0xA000..=0xBFFF => self.cart.as_ref().map_or(0xFF, |c| c.read_ram(addr)),
            0xC000..=0xCFFF | 0xE000..=0xEFFF => self.wram[usize::from(addr & 0x0FFF)],
            0xD000..=0xDFFF | 0xF000..=0xFDFF => {
                let bank = self.active_wram_bank();
                self.wram[bank * 4096 + usize::from(addr & 0x0FFF)]
            }
            0xFE00..=0xFE9F => {
                if self.oam_dma_active {
                    0xFF
                } else {
                    self.ppu.cpu_read_oam(addr)
                }
            }
            0xFEA0..=0xFEFF => {
                if self.oam_dma_active || self.ppu.oam_blocked() {
                    0xFF
                } else {
                    0x00
                }
            }
            0xFF00..=0xFF7F => self.read_io(addr),
            0xFF80..=0xFFFE => self.hram[usize::from(addr - 0xFF80)],
            0xFFFF => self.ie_reg,
        };
        self.tick_m_cycle_post(true);
        if self.track_mem_access {
            self.last_mem_access = Some((addr, val, false));
        }
        val
    }

    #[inline]
    fn write(&mut self, addr: u16, val: u8) {
        self.tick_m_cycle_pre(true);
        match addr {
            0x0000..=0x7FFF => {
                let rom_changed = self
                    .cart
                    .as_mut()
                    .is_some_and(|c| c.write_rom_control(addr, val));
                if rom_changed {
                    self.refresh_rom_fastmem();
                }
            }
            0x8000..=0x9FFF => {
                if let Some(dirty_vram) = self.ppu.cpu_write_vram(addr, val) {
                    self.fastmem
                        .dirty_bitset_mut()
                        .mark_dirty(DIRTY_PAGE_VRAM_BASE + dirty_vram);
                }
            }
            0xA000..=0xBFFF => {
                if let Some(cart) = self.cart.as_mut() {
                    if let Some(idx) = cart.write_ram(addr, val) {
                        self.fastmem
                            .dirty_bitset_mut()
                            .mark_dirty(DIRTY_PAGE_SRAM_BASE + ((idx >> 12) & 31));
                    }
                }
            }
            0xC000..=0xCFFF | 0xE000..=0xEFFF => {
                self.wram[usize::from(addr & 0x0FFF)] = val;
                self.fastmem
                    .dirty_bitset_mut()
                    .mark_dirty(DIRTY_PAGE_WRAM_BASE);
            }
            0xD000..=0xDFFF | 0xF000..=0xFDFF => {
                let bank = self.active_wram_bank();
                self.wram[bank * 4096 + usize::from(addr & 0x0FFF)] = val;
                self.fastmem
                    .dirty_bitset_mut()
                    .mark_dirty(DIRTY_PAGE_WRAM_BASE + bank);
            }
            0xFE00..=0xFE9F => {
                if !self.oam_dma_active {
                    self.ppu.cpu_write_oam(addr, val);
                }
            }
            0xFEA0..=0xFEFF => {}
            0xFF00..=0xFF7F => self.write_io(addr, val),
            0xFF80..=0xFFFE => {
                self.hram[usize::from(addr - 0xFF80)] = val;
            }
            0xFFFF => {
                self.ie_reg = val;
            }
        }
        self.tick_m_cycle_post(true);
        if self.track_mem_access {
            self.last_mem_access = Some((addr, val, true));
        }
    }

    fn peek(&self, addr: u16) -> u8 {
        match addr {
            0x0000..=0x7FFF => {
                if self.boot_rom_enabled {
                    if let Some(b) = self.read_boot_rom_byte(addr) {
                        return b;
                    }
                }
                if let Some(cart) = self.cart.as_ref() {
                    self.fastmem
                        .read_u8(u32::from(addr), &[], &cart.rom)
                        .unwrap_or_else(|| cart.read_rom(addr))
                } else {
                    0xFF
                }
            }
            0x8000..=0x9FFF => {
                let bank = if self.mode.is_cgb_native() {
                    usize::from(self.ppu.vbk & 1)
                } else {
                    0
                };
                self.ppu.vram[bank * 8192 + usize::from(addr & 0x1FFF)]
            }
            0xA000..=0xBFFF => self.cart.as_ref().map_or(0xFF, |c| c.read_ram(addr)),
            0xC000..=0xCFFF | 0xE000..=0xEFFF => self.wram[usize::from(addr & 0x0FFF)],
            0xD000..=0xDFFF | 0xF000..=0xFDFF => {
                let bank = self.active_wram_bank();
                self.wram[bank * 4096 + usize::from(addr & 0x0FFF)]
            }
            0xFE00..=0xFE9F => self.ppu.oam[usize::from(addr - 0xFE00)],
            0xFEA0..=0xFEFF => 0x00,
            0xFF00..=0xFF7F => self.read_io(addr),
            0xFF80..=0xFFFE => self.hram[usize::from(addr - 0xFF80)],
            0xFFFF => self.ie_reg,
        }
    }

    #[inline]
    fn tick_internal(&mut self) {
        self.tick_m_cycle();
    }

    #[inline]
    fn pending_interrupts(&self) -> u8 {
        self.ie_reg & self.if_reg & interrupts::ALL
    }

    #[inline]
    fn acknowledge_interrupt(&mut self, bit: u8) {
        self.if_reg &= !(1u8 << bit);
    }

    fn on_stop(&mut self, double_speed: bool, pending_irqs: u8) -> StopOutcome {
        let button_held = (self.read_joyp() & 0x0F) != 0x0F;
        if self.mode.is_cgb_native() && self.key1_armed {
            self.key1_armed = false;
            let ev = self.timer.reset_div_on_stop(double_speed);
            if ev.apu_div_tick {
                self.apu.clock_frame_sequencer();
            }
            self.prev_serial_clk = self.serial_clock_bit();
            return StopOutcome::SpeedSwitch {
                skip_byte: pending_irqs == 0,
                stall_m_cycles: CGB_SPEED_SWITCH_M_CYCLES,
            };
        }
        if button_held {
            if pending_irqs != 0 {
                StopOutcome::Continue
            } else {
                StopOutcome::EnterHaltSkipByte
            }
        } else {
            let ev = self.timer.reset_div_on_stop(double_speed);
            if ev.apu_div_tick {
                self.apu.clock_frame_sequencer();
            }
            self.prev_serial_clk = self.serial_clock_bit();
            if pending_irqs != 0 {
                StopOutcome::EnterStop
            } else {
                StopOutcome::EnterStopSkipByte
            }
        }
    }

    #[inline]
    fn stop_wake_requested(&self) -> bool {
        (self.read_joyp() & 0x0F) != 0x0F
    }

    fn on_speed_changed(&mut self, new_double_speed: bool) {
        self.double_speed = new_double_speed;
        self.timer.on_speed_changed(new_double_speed);
    }
}
