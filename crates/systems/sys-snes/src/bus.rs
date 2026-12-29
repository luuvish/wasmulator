// SPDX-License-Identifier: MIT
//! Complete 24-bit SNES 5A22 memory bus, 4 KiB Fastmem page table with Copy-on-Write ROM cheat
//! pages and Dirty-Page tracking, FastROM/SlowROM/XSlow cycle accounting, DRAM refresh,
//! 8-ch DMA/HDMA wiring, catch-up SPC700/S-DSP sync, and static-dispatch routing for all 9 v1
//! cartridge coprocessors.

use serde::{Deserialize, Serialize};
use wasmulator_core_api::{CheatEntry, CheatKind, CheatTable, CoreError, RegisterEntry};
use wasmulator_cpu_65816::Bus65816;
use wasmulator_cpu_spc700::{SnesApu, SPC700_CLOCK_HZ};
use wasmulator_runtime_common::{FastmemPageTable, PAGE_SIZE};
use wasmulator_snes_coproc::{
    Cx4, Dsp1, Dsp1Variant, Dsp2, Dsp3, Dsp4, Obc1, Sdd1, SuperFx, SuperFxVariant,
    DEFAULT_GAME_PAK_RAM_SIZE, MAX_GAME_PAK_RAM_SIZE,
};

use crate::cartridge::{mirror_rom_offset, Cartridge, CoprocessorKind, MappingMode};
use crate::dma::{DmaBus, DmaController};
use crate::input::SnesInputController;
use crate::ppu::Ppu;
use crate::profile::{
    SnesConfig, SnesRegion, SnesVideoOptions, SNES_MASTER_CYCLES_PER_SCANLINE,
    SNES_SHORT_SCANLINE_MASTER_CYCLES,
};
use crate::sa1::Sa1;

/// SNES main Work RAM size (128 KiB: banks `$7E..=$7F`).
pub const WRAM_BYTES: usize = 128 * 1024;
/// Number of 4 KiB pages covering 128 KiB WRAM.
pub const WRAM_PAGES: usize = WRAM_BYTES / PAGE_SIZE;
/// Number of 4 KiB pages covering the entire 24-bit SNES address space (`16 MiB / 4 KiB`).
pub const SNES_VIRTUAL_PAGES: usize = 4096;
/// Maximum dirty-tracked RAM pages (32 WRAM + up to 64 SRAM/BW-RAM = 96 pages = 2 `u64` words).
pub const SNES_DIRTY_PAGES: usize = WRAM_PAGES + 64;
/// Pre-allocated 32 kHz stereo sample scratch buffer capacity (`4096` floats = 2048 stereo frames).
const AUDIO_BUF_CAPACITY: usize = 4096;

// MMIO handler tags inside `FastmemPageTable::PageKind::Mmio`
const MMIO_PPU_APU_SA1: u16 = 1;
const MMIO_EXPANSION: u16 = 2;
const MMIO_CPU_DMA: u16 = 3;
const MMIO_SRAM: u16 = 4;
const MMIO_COPROC: u16 = 5;
const MMIO_SA1_VECTOR_PAGE: u16 = 6;

/// Unified static-dispatch container for all 9 Phase 3 v1 SNES enhancement coprocessors.
///
/// Zero `dyn` dispatch in hot loops and directly serializable into the WMLT `COPROCESSOR`
/// SaveState section.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum ActiveCoprocessor {
    #[default]
    None,
    Dsp1(Box<Dsp1>),
    Dsp2(Box<Dsp2>),
    Dsp3(Box<Dsp3>),
    Dsp4(Box<Dsp4>),
    SuperFx(Box<SuperFx>),
    Sa1(Box<Sa1>),
    Cx4(Box<Cx4>),
    Sdd1(Box<Sdd1>),
    Obc1(Box<Obc1>),
}

impl ActiveCoprocessor {
    /// Instantiates the appropriate v1 coprocessor for a parsed cartridge header.
    pub fn from_cartridge(cart: &Cartridge) -> Result<Self, CoreError> {
        match cart.header.coprocessor {
            CoprocessorKind::None => Ok(Self::None),
            CoprocessorKind::Dsp1 => Ok(Self::Dsp1(Box::new(Dsp1::new(Dsp1Variant::Dsp1)))),
            CoprocessorKind::Dsp1B => Ok(Self::Dsp1(Box::new(Dsp1::new(Dsp1Variant::Dsp1B)))),
            CoprocessorKind::Dsp2 => Ok(Self::Dsp2(Box::default())),
            CoprocessorKind::Dsp3 => Ok(Self::Dsp3(Box::default())),
            CoprocessorKind::Dsp4 => Ok(Self::Dsp4(Box::default())),
            CoprocessorKind::SuperFx1 => {
                let ram = if cart.header.sram_bytes > 0 {
                    cart.header
                        .sram_bytes
                        .clamp(DEFAULT_GAME_PAK_RAM_SIZE, MAX_GAME_PAK_RAM_SIZE)
                } else {
                    DEFAULT_GAME_PAK_RAM_SIZE
                };
                Ok(Self::SuperFx(Box::new(SuperFx::new(
                    SuperFxVariant::Gsu1,
                    ram,
                ))))
            }
            CoprocessorKind::SuperFx2 => {
                let ram = if cart.header.sram_bytes > 0 {
                    cart.header
                        .sram_bytes
                        .clamp(64 * 1024, MAX_GAME_PAK_RAM_SIZE)
                } else {
                    MAX_GAME_PAK_RAM_SIZE
                };
                Ok(Self::SuperFx(Box::new(SuperFx::new(
                    SuperFxVariant::Gsu2,
                    ram,
                ))))
            }
            CoprocessorKind::Sa1 => Ok(Self::Sa1(Box::new(Sa1::new(cart.header.sram_bytes)))),
            CoprocessorKind::Cx4 => Ok(Self::Cx4(Box::default())),
            CoprocessorKind::Sdd1 => Ok(Self::Sdd1(Box::default())),
            CoprocessorKind::Obc1 => Ok(Self::Obc1(Box::default())),
            CoprocessorKind::UnsupportedV2(chip) => Err(CoreError::UnsupportedFormat(format!(
                "SNES enhancement chip '{chip}' is deferred to v2 and not supported in Phase 3 v1"
            ))),
        }
    }

    /// Returns the human-readable name of the active coprocessor.
    #[inline]
    pub fn name(&self) -> &'static str {
        match self {
            Self::None => "None",
            Self::Dsp1(c) => match c.variant() {
                Dsp1Variant::Dsp1 => "DSP-1",
                Dsp1Variant::Dsp1B => "DSP-1B",
            },
            Self::Dsp2(_) => "DSP-2",
            Self::Dsp3(_) => "DSP-3",
            Self::Dsp4(_) => "DSP-4",
            Self::SuperFx(c) => match c.variant() {
                SuperFxVariant::Gsu1 => "SuperFX (GSU-1)",
                SuperFxVariant::Gsu2 => "SuperFX 2 (GSU-2)",
            },
            Self::Sa1(_) => "SA-1",
            Self::Cx4(_) => "Cx4",
            Self::Sdd1(_) => "S-DD1",
            Self::Obc1(_) => "OBC1",
        }
    }

    /// Returns `true` when an enhancement chip is mounted.
    #[inline]
    pub const fn is_present(&self) -> bool {
        !matches!(self, Self::None)
    }

    /// Resets the active coprocessor.
    pub fn reset(&mut self, hard: bool) {
        match self {
            Self::None => {}
            Self::Dsp1(c) => c.reset(),
            Self::Dsp2(c) => c.reset(),
            Self::Dsp3(c) => c.reset(),
            Self::Dsp4(c) => c.reset(),
            Self::SuperFx(c) => {
                c.reset();
                if hard {
                    c.ram_mut().fill(0);
                }
            }
            Self::Sa1(c) => c.reset(hard),
            Self::Cx4(c) => c.reset(),
            Self::Sdd1(c) => c.reset(),
            Self::Obc1(c) => {
                c.reset();
                if hard {
                    c.sram_mut().fill(0);
                }
            }
        }
    }

    /// Advances the active coprocessor by `master_cycles` (21.477 MHz SNES master clock).
    #[inline]
    pub fn step(&mut self, master_cycles: u32, rom: &[u8]) {
        match self {
            Self::None | Self::Sdd1(_) | Self::Obc1(_) => {}
            Self::Dsp1(c) => {
                if c.is_lle_active() {
                    c.step((master_cycles.saturating_mul(3)) >> 3);
                }
            }
            Self::Dsp2(c) => {
                if c.is_lle_active() {
                    c.step((master_cycles.saturating_mul(3)) >> 3);
                }
            }
            Self::Dsp3(c) => {
                if c.is_lle_active() {
                    c.step((master_cycles.saturating_mul(3)) >> 3);
                }
            }
            Self::Dsp4(c) => {
                if c.is_lle_active() {
                    c.step((master_cycles.saturating_mul(3)) >> 3);
                }
            }
            Self::SuperFx(c) => {
                let _ = c.step(master_cycles, rom);
            }
            Self::Sa1(c) => c.step(master_cycles, rom),
            Self::Cx4(c) => c.step(master_cycles),
        }
    }

    /// Returns `true` if the active coprocessor is asserting an IRQ to the SNES 5A22 CPU.
    #[inline]
    pub fn irq_pending(&self) -> bool {
        match self {
            Self::SuperFx(c) => c.irq_pending(),
            Self::Sa1(c) => c.snes_irq_pending(),
            _ => false,
        }
    }

    /// Returns `true` when BYO uPD77C25 LLE firmware is active on DSP-1..4.
    pub fn is_lle_active(&self) -> bool {
        match self {
            Self::Dsp1(c) => c.is_lle_active(),
            Self::Dsp2(c) => c.is_lle_active(),
            Self::Dsp3(c) => c.is_lle_active(),
            Self::Dsp4(c) => c.is_lle_active(),
            _ => false,
        }
    }

    /// Produces a structured register inspection snapshot for `DebugInspector`.
    pub fn debug_registers(&self) -> Vec<RegisterEntry> {
        match self {
            Self::None => Vec::new(),
            Self::Dsp1(c) => c.debug_registers(),
            Self::Dsp2(c) => c.debug_registers(),
            Self::Dsp3(c) => c.debug_registers(),
            Self::Dsp4(c) => c.debug_registers(),
            Self::SuperFx(c) => c.debug_registers(),
            Self::Sa1(c) => c.debug_registers(),
            Self::Cx4(c) => c.debug_registers(),
            Self::Sdd1(c) => c.debug_registers(),
            Self::Obc1(c) => c.debug_registers(),
        }
    }
}

/// Complete serializable scheduler, 5A22 register, input, and resampler snapshot for the
/// `"SCHEDULER"` WMLT SaveState section.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SnesSchedulerState {
    pub config: SnesConfig,
    pub frame_number: u64,
    pub master_cycles: u64,
    pub scanline: u16,
    pub line_cycle: u32,
    pub total_scanlines: u16,
    pub odd_frame: bool,
    pub dram_refreshed: bool,
    pub hdma_init_done: bool,
    pub line_rendered: bool,
    pub hdma_step_done: bool,
    pub frame_complete: bool,
    pub apu_cycle_accum: u64,
    pub coproc_cycle_accum: u32,
    pub open_bus: u8,
    pub wmadd: u32,
    pub nmitimen: u8,
    pub wrio: u8,
    pub wrmpya: u8,
    pub wrdiv: u16,
    pub rddiv: u16,
    pub rdmpy: u16,
    pub htime: u16,
    pub vtime: u16,
    pub memsel: u8,
    pub rdnmi: bool,
    pub timeup: bool,
    pub auto_joy_busy_cycles: u32,
    pub pending_nmi: bool,
    pub input: SnesInputController,
    pub resampler: wasmulator_runtime_common::DrcResamplerSnapshot,
    pub pending_audio_samples: Vec<f32>,
}

/// Complete SNES 5A22 24-bit system bus implementing [`Bus65816`].
pub struct SnesBus {
    /// 128 KiB Main Work RAM (`$7E:0000..=$7F:FFFF` + `$00..$3F/$80..$BF:$0000..=$1FFF`).
    pub wram: Vec<u8>,
    /// S-PPU1 / S-PPU2 scanline renderer & tile cache.
    pub ppu: Ppu,
    /// Sony SPC700 + S-DSP + 64 KiB ARAM audio unit (boxed to keep stack footprint small).
    pub apu: Box<SnesApu>,
    /// 8-channel General DMA (`$420B`) + HBlank HDMA (`$420C`) controller.
    pub dma: DmaController,
    /// 2P Gamepad + SNES Mouse serial & Auto-Joypad controller.
    pub input: SnesInputController,
    /// Loaded cartridge image (ROM + battery SRAM).
    pub cart: Option<Cartridge>,
    /// Active enhancement chip (static-dispatch enum covering all 9 v1 chips).
    pub coproc: ActiveCoprocessor,
    /// 24-bit 4 KiB Fastmem page table (WRAM, ROM, CoW ROM cheats, Dirty-Page tracking).
    pub fastmem: FastmemPageTable,

    // ---- 5A22 Hardware Registers ----
    pub open_bus: u8,
    pub wmadd: u32,
    pub nmitimen: u8,
    pub wrio: u8,
    pub wrmpya: u8,
    pub wrdiv: u16,
    pub rddiv: u16,
    pub rdmpy: u16,
    pub htime: u16,
    pub vtime: u16,
    pub memsel: u8,
    pub rdnmi: bool,
    pub timeup: bool,
    pub auto_joy_busy_cycles: u32,
    pub pending_nmi: bool,

    // ---- Scanline / Frame Scheduler ----
    pub region: SnesRegion,
    pub video_options: SnesVideoOptions,
    pub master_cycles: u64,
    pub scanline: u16,
    pub line_cycle: u32,
    pub total_scanlines: u16,
    pub odd_frame: bool,
    pub dram_refreshed: bool,
    pub hdma_init_done: bool,
    pub line_rendered: bool,
    pub hdma_step_done: bool,
    pub frame_complete: bool,
    /// Master cycles accumulated during the active `Cpu65816::step` call.
    pub step_master_cycles: u32,

    // ---- Catch-up Sync & Pre-Allocated Audio Scratch ----
    pub apu_cycle_accum: u64,
    pub coproc_cycle_accum: u32,
    pub audio_samples: Vec<f32>,
    /// Tracks whether SuperFX/OBC1 battery-backed RAM was written since load/flush.
    pub coproc_sram_dirty: bool,
    /// Tracks whether SuperFX currently owns the ROM bus (`G && RON`), avoiding unnecessary remaps.
    superfx_rom_locked: bool,

    // ---- Cached ROM Cheats (reapplied on bank remap; zero hot-loop cost) ----
    cached_rom_cheats: Vec<CheatEntry>,
    last_rom_cheat_rev: u64,

    // ---- Debug Memory Access Watch (only active during `step_cycles`/`step_instruction` with BPs) ----
    pub track_mem_access: bool,
    pub last_mem_access: Option<(u32, u8, bool)>,
}

impl SnesBus {
    /// Allocates a new SNES bus configured for `config`.
    pub fn new(config: SnesConfig) -> Self {
        let mut input = SnesInputController::new();
        input.set_mouse_port(config.mouse_port);
        let mut bus = Self {
            wram: vec![0u8; WRAM_BYTES],
            ppu: Ppu::new(config.region),
            apu: SnesApu::new_boxed(),
            dma: DmaController::new(),
            input,
            cart: None,
            coproc: ActiveCoprocessor::None,
            fastmem: FastmemPageTable::new(SNES_VIRTUAL_PAGES, SNES_DIRTY_PAGES),
            open_bus: 0,
            wmadd: 0,
            nmitimen: 0,
            wrio: 0xFF,
            wrmpya: 0xFF,
            wrdiv: 0xFFFF,
            rddiv: 0,
            rdmpy: 0,
            htime: 0x01FF,
            vtime: 0x01FF,
            memsel: 0,
            rdnmi: false,
            timeup: false,
            auto_joy_busy_cycles: 0,
            pending_nmi: false,
            region: config.region,
            video_options: config.video,
            master_cycles: 0,
            scanline: 0,
            line_cycle: 0,
            total_scanlines: config.region.base_scanlines(),
            odd_frame: false,
            dram_refreshed: false,
            hdma_init_done: false,
            line_rendered: false,
            hdma_step_done: false,
            frame_complete: false,
            step_master_cycles: 0,
            apu_cycle_accum: 0,
            coproc_cycle_accum: 0,
            audio_samples: Vec::with_capacity(AUDIO_BUF_CAPACITY),
            coproc_sram_dirty: false,
            superfx_rom_locked: false,
            cached_rom_cheats: Vec::new(),
            last_rom_cheat_rev: u64::MAX,
            track_mem_access: false,
            last_mem_access: None,
        };
        bus.rebuild_fastmem();
        bus
    }

    /// Resets bus registers, PPU, APU, DMA, input, coprocessor, and scheduler state.
    pub fn reset(&mut self, hard: bool) {
        if hard {
            self.wram.fill(0);
            self.apu.reset();
        }
        self.ppu.reset(hard);
        self.dma.reset(hard);
        self.input.reset();
        self.coproc.reset(hard);

        self.open_bus = 0;
        self.wmadd = 0;
        self.nmitimen = 0;
        self.wrio = 0xFF;
        self.wrmpya = 0xFF;
        self.wrdiv = 0xFFFF;
        self.rddiv = 0;
        self.rdmpy = 0;
        self.htime = 0x01FF;
        self.vtime = 0x01FF;
        self.memsel = 0;
        self.rdnmi = false;
        self.timeup = false;
        self.auto_joy_busy_cycles = 0;
        self.pending_nmi = false;

        self.master_cycles = 0;
        self.scanline = 0;
        self.line_cycle = 0;
        self.total_scanlines = self.region.base_scanlines();
        self.odd_frame = false;
        self.dram_refreshed = false;
        self.hdma_init_done = false;
        self.line_rendered = false;
        self.hdma_step_done = false;
        self.frame_complete = false;
        self.step_master_cycles = 0;
        self.apu_cycle_accum = 0;
        self.coproc_cycle_accum = 0;
        self.audio_samples.clear();
        self.coproc_sram_dirty = false;
        self.superfx_rom_locked = false;

        self.ppu.begin_frame();
        self.rebuild_fastmem();
        self.fastmem.dirty_bitset_mut().mark_all_dirty();
    }

    /// Updates video timing region (`Ntsc` or `Pal`).
    pub fn set_region(&mut self, region: SnesRegion) {
        self.region = region;
        self.ppu.set_region(region);
        self.total_scanlines = region
            .scanlines_per_frame(self.ppu.regs.interlace() && self.ppu.regs.interlace_odd_field);
    }

    /// Returns `true` if either the 5A22 HV-Timer or the active coprocessor is asserting IRQ.
    #[inline]
    pub fn irq_asserted(&self) -> bool {
        self.timeup || self.coproc.irq_pending()
    }

    /// Consumes a latched VBlank NMI edge if pending.
    #[inline]
    pub fn take_pending_nmi(&mut self) -> bool {
        let p = self.pending_nmi;
        self.pending_nmi = false;
        p
    }

    /// Exact master-cycle length of the active scanline (`1360` on NTSC non-interlaced odd line 240).
    #[inline]
    pub fn current_scanline_cycles(&self) -> u32 {
        if self.region == SnesRegion::Ntsc
            && self.odd_frame
            && !self.ppu.regs.interlace()
            && self.scanline == 240
        {
            SNES_SHORT_SCANLINE_MASTER_CYCLES
        } else {
            SNES_MASTER_CYCLES_PER_SCANLINE
        }
    }

    /// Exact 5A22 FastROM / SlowROM / XSlow memory access timing in master cycles (`6` / `8` / `12`).
    #[inline(always)]
    pub const fn access_master_cycles(&self, addr: u32) -> u32 {
        let bank = ((addr >> 16) & 0xFF) as u8;
        let off = (addr & 0xFFFF) as u16;
        if bank >= 0xC0 {
            if (self.memsel & 1) != 0 {
                6
            } else {
                8
            }
        } else if (bank & 0x7F) >= 0x40 {
            8
        } else if off >= 0x8000 {
            if bank >= 0x80 && (self.memsel & 1) != 0 {
                6
            } else {
                8
            }
        } else if off < 0x2000 || off >= 0x6000 {
            8
        } else if off >= 0x4000 && off < 0x4200 {
            12
        } else {
            6
        }
    }

    // =========================================================================
    // 24-bit Fastmem Page Table Construction & CoW ROM Cheat Synchronization
    // =========================================================================

    /// Rebuilds the entire 4096-page 24-bit `FastmemPageTable` for the mounted cartridge and
    /// active coprocessor, then reapplies any active CoW Game Genie ROM cheat patches.
    pub fn rebuild_fastmem(&mut self) {
        // 1. Clear all pages to Unmapped.
        for p in 0..SNES_VIRTUAL_PAGES {
            self.fastmem.unmap_page(p);
        }

        // 2. Map 128 KiB WRAM ($7E..=$7F) and low 8 KiB WRAM mirror ($00..$3F / $80..$BF : $0000..$1FFF).
        for bank in 0x7E..=0x7Fusize {
            let bank_ram_off = (bank - 0x7E) << 16;
            let bank_dirty_base = (bank - 0x7E) << 4;
            for page in 0..16usize {
                self.fastmem.map_ram_page(
                    (bank << 4) | page,
                    bank_ram_off + (page << 12),
                    bank_dirty_base + page,
                );
            }
        }

        for bank in 0..256usize {
            let low_bank = bank & 0x7F;
            if low_bank <= 0x3F {
                // $0000..=$1FFF: WRAM mirror
                self.fastmem.map_ram_page(bank << 4, 0x0000, 0);
                self.fastmem.map_ram_page((bank << 4) | 1, 0x1000, 1);
                // $2000..=$2FFF: PPU / APU / WRAM port / SA-1 regs
                self.fastmem
                    .map_mmio_page((bank << 4) | 2, MMIO_PPU_APU_SA1);
                // $3000..=$3FFF: SuperFX regs / SA-1 I-RAM
                self.fastmem.map_mmio_page((bank << 4) | 3, MMIO_EXPANSION);
                // $4000..=$4FFF: Joypad / 5A22 CPU / DMA / S-DD1 regs
                self.fastmem.map_mmio_page((bank << 4) | 4, MMIO_CPU_DMA);
            }
        }

        // 3. Map cartridge ROM, SRAM, and coprocessor windows.
        self.rebuild_cartridge_fastmem_pages();
    }

    /// Maps (or remaps) all cartridge ROM, SRAM, and coprocessor pages in `FastmemPageTable`
    /// and reapplies active Copy-on-Write ROM cheat pages.
    pub fn rebuild_cartridge_fastmem_pages(&mut self) {
        let Some(cart) = self.cart.as_ref() else {
            return;
        };
        let rom = cart.rom();
        let rom_len = rom.len();
        let mapping = cart.header.mapping;
        let has_sram = !cart.sram().is_empty();

        // Helper to map one 4 KiB virtual page to a linear ROM offset if contiguous in `rom`.
        let map_rom_4k = |pt: &mut FastmemPageTable, vpage: usize, linear_start: usize| {
            let off0 = mirror_rom_offset(linear_start, rom_len);
            let off_end = mirror_rom_offset(linear_start + PAGE_SIZE - 1, rom_len);
            if off0 + PAGE_SIZE <= rom_len && off_end == off0 + PAGE_SIZE - 1 {
                pt.map_rom_page(vpage, off0);
            } else {
                pt.map_mmio_page(vpage, MMIO_COPROC);
            }
        };

        match &self.coproc {
            ActiveCoprocessor::Sa1(sa1) => {
                // SA-1 MMC ROM banks ($00..$3F/$80..$BF:$8000..$FFFF and $C0..$FF:$0000..$FFFF)
                for bank in 0..256usize {
                    let b = bank as u8;
                    let low = bank & 0x7F;
                    if low <= 0x3F {
                        // $6000..=$7FFF: 8 KiB banked BW-RAM window
                        self.fastmem.map_mmio_page((bank << 4) | 6, MMIO_COPROC);
                        self.fastmem.map_mmio_page((bank << 4) | 7, MMIO_COPROC);
                        for page in 8..16usize {
                            let off = sa1.map_rom_offset(b, (page << 12) as u16, rom_len);
                            map_rom_4k(&mut self.fastmem, (bank << 4) | page, off);
                        }
                    } else if (0x40..=0x43).contains(&bank) {
                        // $40..=$43: Linear 256 KiB BW-RAM
                        for page in 0..16usize {
                            self.fastmem.map_mmio_page((bank << 4) | page, MMIO_COPROC);
                        }
                    } else if bank >= 0xC0 {
                        for page in 0..16usize {
                            let off = sa1.map_rom_offset(b, (page << 12) as u16, rom_len);
                            map_rom_4k(&mut self.fastmem, (bank << 4) | page, off);
                        }
                    }
                }
                // Intercept page $00F if SA-1 overrides SNES NMI/IRQ vectors ($00:FFEA..$FFEF).
                if sa1.any_snes_vector_override() {
                    self.fastmem.map_mmio_page(0x00F, MMIO_SA1_VECTOR_PAGE);
                }
            }
            ActiveCoprocessor::Sdd1(sdd1) => {
                for bank in 0..256usize {
                    let low = bank & 0x7F;
                    if low <= 0x3F {
                        for page in 8..16usize {
                            let snes_addr = ((bank as u32) << 16) | ((page as u32) << 12);
                            let off = sdd1.map_rom_addr(snes_addr, rom_len);
                            map_rom_4k(&mut self.fastmem, (bank << 4) | page, off);
                        }
                    } else if bank >= 0xC0 {
                        for page in 0..16usize {
                            let snes_addr = ((bank as u32) << 16) | ((page as u32) << 12);
                            let off = sdd1.map_rom_addr(snes_addr, rom_len);
                            map_rom_4k(&mut self.fastmem, (bank << 4) | page, off);
                        }
                    } else if (0x70..=0x73).contains(&bank) && has_sram {
                        for page in 0..8usize {
                            self.fastmem.map_mmio_page((bank << 4) | page, MMIO_SRAM);
                        }
                    }
                }
            }
            ActiveCoprocessor::SuperFx(sfx) => {
                let rom_locked = sfx.is_running() && sfx.rom_bus_owned_by_gsu();
                self.superfx_rom_locked = rom_locked;
                for bank in 0..256usize {
                    let low = bank & 0x7F;
                    if low <= 0x3F {
                        // $6000..=$7FFF: 8 KiB mirror of Game Pak RAM
                        self.fastmem.map_mmio_page((bank << 4) | 6, MMIO_COPROC);
                        self.fastmem.map_mmio_page((bank << 4) | 7, MMIO_COPROC);
                        for page in 8..16usize {
                            if rom_locked {
                                self.fastmem.map_mmio_page((bank << 4) | page, MMIO_COPROC);
                            } else {
                                let linear = (low << 15) | ((page & 7) << 12);
                                map_rom_4k(&mut self.fastmem, (bank << 4) | page, linear);
                            }
                        }
                    } else if (0x40..=0x5F).contains(&low) {
                        for page in 0..16usize {
                            if rom_locked {
                                self.fastmem.map_mmio_page((bank << 4) | page, MMIO_COPROC);
                            } else {
                                let linear = ((low - 0x40) << 16) | (page << 12);
                                map_rom_4k(&mut self.fastmem, (bank << 4) | page, linear);
                            }
                        }
                    } else if bank == 0x70 || bank == 0x71 {
                        // $70..=$71: Game Pak RAM (up to 128 KiB)
                        for page in 0..16usize {
                            self.fastmem.map_mmio_page((bank << 4) | page, MMIO_COPROC);
                        }
                    }
                }
            }
            _ => {
                // Standard LoROM / HiROM / ExHiROM + DSP-1..4 / Cx4 / OBC1 overlays
                match mapping {
                    MappingMode::LoRom => {
                        for bank in 0..256usize {
                            if bank == 0x7E || bank == 0x7F {
                                continue;
                            }
                            let low = bank & 0x7F;
                            for page in 8..16usize {
                                let linear = (low << 15) | ((page & 7) << 12);
                                map_rom_4k(&mut self.fastmem, (bank << 4) | page, linear);
                            }
                            if low >= 0x40 {
                                if has_sram && (0x70..=0x7D).contains(&low) {
                                    for page in 0..8usize {
                                        self.fastmem.map_mmio_page((bank << 4) | page, MMIO_SRAM);
                                    }
                                } else {
                                    for page in 0..8usize {
                                        let linear = (low << 15) | (page << 12);
                                        map_rom_4k(&mut self.fastmem, (bank << 4) | page, linear);
                                    }
                                }
                            }
                        }
                    }
                    MappingMode::HiRom => {
                        for bank in 0..256usize {
                            if bank == 0x7E || bank == 0x7F {
                                continue;
                            }
                            let low = bank & 0x7F;
                            if low <= 0x3F {
                                if has_sram && low >= 0x20 {
                                    self.fastmem.map_mmio_page((bank << 4) | 6, MMIO_SRAM);
                                    self.fastmem.map_mmio_page((bank << 4) | 7, MMIO_SRAM);
                                }
                                for page in 8..16usize {
                                    let linear = ((bank & 0x3F) << 16) | (page << 12);
                                    map_rom_4k(&mut self.fastmem, (bank << 4) | page, linear);
                                }
                            } else {
                                for page in 0..16usize {
                                    let linear = ((bank & 0x3F) << 16) | (page << 12);
                                    map_rom_4k(&mut self.fastmem, (bank << 4) | page, linear);
                                }
                            }
                        }
                    }
                    MappingMode::ExHiRom => {
                        for bank in 0..256usize {
                            if bank == 0x7E || bank == 0x7F {
                                continue;
                            }
                            let low = bank & 0x7F;
                            let a22 = usize::from((bank & 0x80) == 0) << 22;
                            if low <= 0x3F {
                                if has_sram && (0x20..=0x3F).contains(&low) {
                                    self.fastmem.map_mmio_page((bank << 4) | 6, MMIO_SRAM);
                                    self.fastmem.map_mmio_page((bank << 4) | 7, MMIO_SRAM);
                                }
                                for page in 8..16usize {
                                    let linear = a22 | ((bank & 0x3F) << 16) | (page << 12);
                                    map_rom_4k(&mut self.fastmem, (bank << 4) | page, linear);
                                }
                            } else {
                                for page in 0..16usize {
                                    let linear = a22 | ((bank & 0x3F) << 16) | (page << 12);
                                    map_rom_4k(&mut self.fastmem, (bank << 4) | page, linear);
                                }
                            }
                        }
                    }
                }

                // Overlay DSP-1..4, Cx4, and OBC1 windows.
                match &self.coproc {
                    ActiveCoprocessor::Cx4(_) | ActiveCoprocessor::Obc1(_) => {
                        for bank in 0..256usize {
                            if (bank & 0x7F) <= 0x3F {
                                self.fastmem.map_mmio_page((bank << 4) | 6, MMIO_COPROC);
                                self.fastmem.map_mmio_page((bank << 4) | 7, MMIO_COPROC);
                            }
                        }
                    }
                    ActiveCoprocessor::Dsp1(_)
                    | ActiveCoprocessor::Dsp2(_)
                    | ActiveCoprocessor::Dsp3(_)
                    | ActiveCoprocessor::Dsp4(_) => match mapping {
                        MappingMode::HiRom | MappingMode::ExHiRom => {
                            for bank in (0x00..=0x1Fusize).chain(0x80..=0x9Fusize) {
                                self.fastmem.map_mmio_page((bank << 4) | 6, MMIO_COPROC);
                                self.fastmem.map_mmio_page((bank << 4) | 7, MMIO_COPROC);
                            }
                        }
                        MappingMode::LoRom => {
                            let is_dsp23 = matches!(
                                self.coproc,
                                ActiveCoprocessor::Dsp2(_) | ActiveCoprocessor::Dsp3(_)
                            );
                            let is_dsp1_large = matches!(self.coproc, ActiveCoprocessor::Dsp1(_))
                                && rom_len > 0x10_0000;
                            if is_dsp23 {
                                for bank in (0x20..=0x3Fusize).chain(0xA0..=0xBFusize) {
                                    for page in 8..16usize {
                                        self.fastmem.map_mmio_page((bank << 4) | page, MMIO_COPROC);
                                    }
                                }
                            } else if !is_dsp1_large {
                                for bank in (0x30..=0x3Fusize).chain(0xB0..=0xBFusize) {
                                    for page in 8..16usize {
                                        self.fastmem.map_mmio_page((bank << 4) | page, MMIO_COPROC);
                                    }
                                }
                            }
                            if matches!(self.coproc, ActiveCoprocessor::Dsp1(_)) {
                                for bank in (0x60..=0x6Fusize).chain(0xE0..=0xEFusize) {
                                    for page in 0..8usize {
                                        self.fastmem.map_mmio_page((bank << 4) | page, MMIO_COPROC);
                                    }
                                }
                            }
                        }
                    },
                    _ => {}
                }
            }
        }

        self.reapply_cached_rom_cheats();
    }

    /// Re-syncs Copy-on-Write ROM cheat pages whenever the host cheat table changes.
    pub fn sync_rom_cheats(&mut self, table: &CheatTable) {
        let rev = table.revision();
        if rev == self.last_rom_cheat_rev {
            return;
        }
        self.last_rom_cheat_rev = rev;
        self.cached_rom_cheats.clear();
        for entry in table.active_entries() {
            if matches!(entry.kind, CheatKind::RomCompareReplace { .. }) {
                self.cached_rom_cheats.push(entry.clone());
            }
        }
        self.reapply_cached_rom_cheats();
    }

    /// Applies cached SNES Game Genie / ROM compare-replace cheats onto `FastmemPageTable` CoW
    /// pages, automatically mirroring across bank bit 7 (`$00..$7F` <-> `$80..$FF`) when both
    /// virtual pages point at the exact same underlying ROM offset.
    fn reapply_cached_rom_cheats(&mut self) {
        self.fastmem.clear_rom_cheats();
        let Some(cart) = self.cart.as_ref() else {
            return;
        };
        if self.cached_rom_cheats.is_empty() {
            return;
        }
        let mut expanded = Vec::with_capacity(self.cached_rom_cheats.len() * 2);
        for entry in &self.cached_rom_cheats {
            expanded.push(entry.clone());
            if let CheatKind::RomCompareReplace {
                addr,
                value,
                compare,
            } = entry.kind
            {
                let mirror_addr = (addr ^ 0x0080_0000) & 0x00FF_FFFF;
                let p_orig = self.fastmem.entry((addr as usize) >> 12).kind;
                let p_mir = self.fastmem.entry((mirror_addr as usize) >> 12).kind;
                if p_orig == p_mir {
                    let mut m = entry.clone();
                    m.kind = CheatKind::RomCompareReplace {
                        addr: mirror_addr,
                        value,
                        compare,
                    };
                    expanded.push(m);
                }
            }
        }
        let _ = self.fastmem.apply_rom_cheats(cart.rom(), &expanded);
    }

    #[inline]
    fn sync_dynamic_coproc_maps(&mut self) {
        match &mut self.coproc {
            ActiveCoprocessor::Sa1(sa1) => {
                if sa1.take_bus_map_dirty() {
                    self.rebuild_cartridge_fastmem_pages();
                }
            }
            ActiveCoprocessor::SuperFx(sfx) => {
                let locked = sfx.is_running() && sfx.rom_bus_owned_by_gsu();
                if locked != self.superfx_rom_locked {
                    self.rebuild_cartridge_fastmem_pages();
                }
            }
            _ => {}
        }
    }

    // =========================================================================
    // Catch-up Synchronization (SPC700/S-DSP & Coprocessors)
    // =========================================================================

    /// Catches up the SPC700 + S-DSP audio unit using exact rational master-to-SPC700 timing,
    /// pushing generated 32 kHz stereo samples into the pre-allocated `audio_samples` buffer.
    #[inline]
    pub fn catch_up_apu(&mut self) {
        let master_hz = u64::from(self.region.master_clock_hz());
        let spc_cycles = (self.apu_cycle_accum / master_hz) as u32;
        if spc_cycles == 0 {
            return;
        }
        self.apu_cycle_accum %= master_hz;
        let buf = &mut self.audio_samples;
        let mut sink = |l: f32, r: f32| {
            if buf.len() + 2 <= buf.capacity() {
                buf.push(l);
                buf.push(r);
            }
        };
        let _ = self.apu.step_cycles(spc_cycles, &mut sink);
    }

    /// Catches up the active coprocessor (SA-1, SuperFX, Cx4, DSP-1..4 LLE) to the current
    /// master-cycle clock.
    #[inline]
    pub fn catch_up_coprocessor(&mut self) {
        let cyc = self.coproc_cycle_accum;
        if cyc == 0 {
            return;
        }
        self.coproc_cycle_accum = 0;
        if matches!(
            self.coproc,
            ActiveCoprocessor::None | ActiveCoprocessor::Sdd1(_) | ActiveCoprocessor::Obc1(_)
        ) {
            return;
        }
        let rom = self.cart.as_ref().map_or(&[][..], Cartridge::rom);
        self.coproc.step(cyc, rom);
        self.sync_dynamic_coproc_maps();
    }

    /// Catches up both APU and active coprocessor (e.g., at end of frame or SaveState).
    #[inline]
    pub fn catch_up_all(&mut self) {
        self.catch_up_coprocessor();
        self.catch_up_apu();
    }

    // =========================================================================
    // Scanline Scheduler & Event Dispatch
    // =========================================================================

    /// Advances the SNES scanline/dot scheduler by `dt` master cycles (including DRAM refresh,
    /// HDMA init/steps, visible scanline rendering, VBlank NMI, Auto-Joypad Read, and H/V-IRQ).
    #[inline(always)]
    pub fn advance_master_cycles(&mut self, dt: u32) {
        let prev = self.line_cycle;
        let next = prev.saturating_add(dt);
        if next < SNES_SHORT_SCANLINE_MASTER_CYCLES {
            let no_hirq = (self.nmitimen & 0x10) == 0 || {
                let target = u32::from(self.htime) << 2;
                next < target || prev >= target
            };
            if no_hirq {
                let no_hdma_init = self.scanline != 0 || self.hdma_init_done || next < 24;
                let quiet = no_hdma_init
                    && (next < 538
                        || (self.dram_refreshed
                            && (next < 1096
                                || (self.line_rendered && self.hdma_step_done)
                                || self.scanline > self.ppu.visible_scanlines())));
                if quiet {
                    self.line_cycle = next;
                    self.add_clock_cycles(dt);
                    return;
                }
            }
        }
        self.advance_master_cycles_slow(dt);
    }

    #[inline(never)]
    fn advance_master_cycles_slow(&mut self, dt: u32) {
        let mut remaining = dt;
        self.add_clock_cycles(dt);

        while remaining > 0 {
            let line_len = self.current_scanline_cycles();
            let prev = self.line_cycle;
            let step = remaining.min(line_len.saturating_sub(prev));
            let next = prev + step;
            self.line_cycle = next;
            remaining -= step;

            // Check H-IRQ / HV-IRQ crossing within (prev, next].
            let hv_mode = (self.nmitimen >> 4) & 0x03;
            if hv_mode == 1 || (hv_mode == 3 && self.scanline == self.vtime) {
                let target = u32::from(self.htime) * 4;
                if prev < target && next >= target {
                    self.timeup = true;
                }
            }

            // Scanline 0, dot 6 (~24 master cycles): HDMA frame initialization.
            if !self.hdma_init_done && self.scanline == 0 && self.line_cycle >= 24 {
                self.hdma_init_done = true;
                if self.dma.hdma_enable != 0 {
                    let cyc = self.run_hdma_init();
                    if cyc > 0 {
                        remaining = remaining.saturating_add(cyc);
                        self.add_clock_cycles(cyc);
                    }
                }
            }

            // Every scanline around dot 134.5 (~538 master cycles): 40-master-cycle WRAM DRAM refresh.
            if !self.dram_refreshed && self.line_cycle >= 538 {
                self.dram_refreshed = true;
                remaining = remaining.saturating_add(40);
                self.add_clock_cycles(40);
            }

            // Visible scanlines 1..=visible_lines: render scanline at HBlank start (dot 274 = 1096).
            if !self.line_rendered
                && self.scanline >= 1
                && self.scanline <= self.ppu.visible_scanlines()
                && self.line_cycle >= 1096
            {
                self.line_rendered = true;
                self.ppu.render_scanline(self.scanline, self.video_options);
            }

            // Active scanlines 0..visible_lines: HBlank HDMA step (dot 278 = 1112).
            if !self.hdma_step_done
                && self.scanline < self.ppu.visible_scanlines()
                && self.line_cycle >= 1112
            {
                self.hdma_step_done = true;
                if self.dma.hdma_enable != 0 {
                    let cyc = self.run_hdma_step();
                    if cyc > 0 {
                        remaining = remaining.saturating_add(cyc);
                        self.add_clock_cycles(cyc);
                    }
                }
            }

            // End of scanline transition.
            if self.line_cycle >= line_len {
                self.catch_up_coprocessor();
                self.line_cycle = 0;
                self.dram_refreshed = false;
                self.hdma_init_done = false;
                self.line_rendered = false;
                self.hdma_step_done = false;
                self.scanline += 1;

                if self.scanline >= self.total_scanlines {
                    self.scanline = 0;
                    self.rdnmi = false;
                    self.frame_complete = true;
                }

                self.on_scanline_start();
            }
        }
    }

    #[inline(always)]
    fn add_clock_cycles(&mut self, dt: u32) {
        self.master_cycles = self.master_cycles.wrapping_add(u64::from(dt));
        self.apu_cycle_accum = self
            .apu_cycle_accum
            .wrapping_add(u64::from(dt) * u64::from(SPC700_CLOCK_HZ));
        self.coproc_cycle_accum = self.coproc_cycle_accum.saturating_add(dt);
        self.auto_joy_busy_cycles = self.auto_joy_busy_cycles.saturating_sub(dt);
    }

    fn on_scanline_start(&mut self) {
        let vblank_start = self.ppu.visible_scanlines() + 1;
        if self.scanline == vblank_start {
            self.rdnmi = true;
            if (self.nmitimen & 0x80) != 0 {
                self.pending_nmi = true;
            }
            if (self.nmitimen & 0x01) != 0 {
                self.input.perform_auto_joypad_read();
                self.auto_joy_busy_cycles = 4224;
            }
            if !self.ppu.regs.forced_blank() {
                self.ppu.regs.oam_addr = (self.ppu.regs.oam_reload_addr << 1) & 0x03FF;
            }
        }

        // Dot-0 V-IRQ / H-IRQ / HV-IRQ triggers.
        let hv_mode = (self.nmitimen >> 4) & 0x03;
        match hv_mode {
            1 if self.htime == 0 => self.timeup = true,
            2 if self.scanline == self.vtime => self.timeup = true,
            3 if self.scanline == self.vtime && self.htime == 0 => self.timeup = true,
            _ => {}
        }
    }

    /// Finalizes the PPU field/frame boundary AFTER `present_to_sink` has presented the completed
    /// frame (so `frame_hires` and `interlace_odd_field` stay intact during presentation).
    pub fn finish_frame_boundary(&mut self) {
        self.frame_complete = false;
        self.odd_frame = !self.odd_frame;
        self.ppu.end_frame();
        self.ppu.begin_frame();
        self.total_scanlines = self
            .region
            .scanlines_per_frame(self.ppu.regs.interlace() && self.ppu.regs.interlace_odd_field);
    }

    // =========================================================================
    // DMA / HDMA Execution Helpers
    // =========================================================================

    fn run_general_dma(&mut self, mask: u8) -> u32 {
        let mut dma = core::mem::take(&mut self.dma);
        let master_now = self.master_cycles;
        let mut adapter = SnesDmaAdapter {
            bus: self,
            sdd1_stream_base: None,
        };
        let cyc = dma.execute_general_dma_aligned(&mut adapter, mask, master_now);
        self.dma = dma;
        cyc
    }

    fn run_hdma_init(&mut self) -> u32 {
        let mut dma = core::mem::take(&mut self.dma);
        let mut adapter = SnesDmaAdapter {
            bus: self,
            sdd1_stream_base: None,
        };
        let cyc = dma.hdma_init(&mut adapter);
        self.dma = dma;
        cyc
    }

    fn run_hdma_step(&mut self) -> u32 {
        let mut dma = core::mem::take(&mut self.dma);
        let mut adapter = SnesDmaAdapter {
            bus: self,
            sdd1_stream_base: None,
        };
        let cyc = dma.hdma_step_scanline(&mut adapter);
        self.dma = dma;
        cyc
    }

    // =========================================================================
    // Slow-Path MMIO / SRAM / Coprocessor Read & Write Dispatch
    // =========================================================================

    #[inline]
    fn current_h_dot(&self) -> u16 {
        (self.line_cycle >> 2) as u16
    }

    fn read_b_bus(&mut self, b_addr: u8) -> u8 {
        match b_addr {
            0x00..=0x3F => {
                if b_addr == 0x37 {
                    let h = self.current_h_dot();
                    self.ppu.set_hv_counters(h, self.scanline);
                }
                self.ppu
                    .read_register(0x2100 | u16::from(b_addr), self.open_bus)
            }
            0x40..=0x7F => {
                self.catch_up_apu();
                self.apu.read_port(b_addr & 0x03)
            }
            0x80 => {
                let idx = (self.wmadd as usize) & (WRAM_BYTES - 1);
                let val = self.wram[idx];
                self.wmadd = (self.wmadd + 1) & 0x1_FFFF;
                val
            }
            _ => self.open_bus,
        }
    }

    fn write_b_bus(&mut self, b_addr: u8, val: u8) {
        match b_addr {
            0x00..=0x3F => {
                self.ppu.write_register(0x2100 | u16::from(b_addr), val);
            }
            0x40..=0x7F => {
                self.catch_up_apu();
                self.apu.write_port(b_addr & 0x03, val);
            }
            0x80 => {
                let idx = (self.wmadd as usize) & (WRAM_BYTES - 1);
                self.wram[idx] = val;
                self.fastmem.dirty_bitset_mut().mark_dirty(idx >> 12);
                self.wmadd = (self.wmadd + 1) & 0x1_FFFF;
            }
            0x81 => self.wmadd = (self.wmadd & 0x1_FF00) | u32::from(val),
            0x82 => self.wmadd = (self.wmadd & 0x1_00FF) | (u32::from(val) << 8),
            0x83 => self.wmadd = (self.wmadd & 0x0_FFFF) | (u32::from(val & 1) << 16),
            _ => {}
        }
    }

    fn sram_offset(&self, bank: u8, off: u16) -> usize {
        let mapping = self
            .cart
            .as_ref()
            .map_or(MappingMode::LoRom, |c| c.header.mapping);
        match mapping {
            MappingMode::LoRom => (usize::from(bank & 0x0F) << 15) | usize::from(off & 0x7FFF),
            MappingMode::HiRom | MappingMode::ExHiRom => {
                (usize::from(bank & 0x1F) << 13) | usize::from(off & 0x1FFF)
            }
        }
    }

    fn read_sram_at(&self, bank: u8, off: u16) -> u8 {
        let Some(cart) = self.cart.as_ref() else {
            return self.open_bus;
        };
        if cart.sram().is_empty() {
            return self.open_bus;
        }
        cart.read_sram(self.sram_offset(bank, off))
    }

    fn write_sram_at(&mut self, bank: u8, off: u16, val: u8) {
        let offset = self.sram_offset(bank, off);
        let Some(cart) = self.cart.as_mut() else {
            return;
        };
        let len = cart.sram().len();
        if len == 0 {
            return;
        }
        let idx = offset % len;
        cart.write_sram(idx, val);
        let dirty_page = WRAM_PAGES + ((idx >> 12).min(63));
        self.fastmem.dirty_bitset_mut().mark_dirty(dirty_page);
    }

    #[inline]
    fn dsp_is_sr(mapping: MappingMode, off: u16) -> bool {
        match mapping {
            MappingMode::HiRom | MappingMode::ExHiRom => (off & 0x1000) != 0,
            MappingMode::LoRom => (off & 0x4000) != 0,
        }
    }

    fn read_coproc_space(&mut self, bank: u8, off: u16) -> u8 {
        let mapping = self
            .cart
            .as_ref()
            .map_or(MappingMode::LoRom, |c| c.header.mapping);
        self.catch_up_coprocessor();
        let rom = self.cart.as_ref().map_or(&[][..], Cartridge::rom);
        match &mut self.coproc {
            ActiveCoprocessor::Dsp1(c) => {
                if Self::dsp_is_sr(mapping, off) {
                    c.read_sr()
                } else {
                    c.read_dr()
                }
            }
            ActiveCoprocessor::Dsp2(c) => {
                if Self::dsp_is_sr(mapping, off) {
                    c.read_sr()
                } else {
                    c.read_dr()
                }
            }
            ActiveCoprocessor::Dsp3(c) => {
                if Self::dsp_is_sr(mapping, off) {
                    c.read_sr()
                } else {
                    c.read_dr()
                }
            }
            ActiveCoprocessor::Dsp4(c) => {
                if Self::dsp_is_sr(mapping, off) {
                    c.read_sr()
                } else {
                    c.read_dr()
                }
            }
            ActiveCoprocessor::SuperFx(sfx) => {
                if bank == 0x70 || bank == 0x71 {
                    let ram_off = (usize::from(bank - 0x70) << 16) | usize::from(off);
                    sfx.snes_read_ram(ram_off)
                } else if (bank & 0x7F) <= 0x3F && (0x6000..=0x7FFF).contains(&off) {
                    sfx.snes_read_ram(usize::from(off - 0x6000))
                } else {
                    sfx.snes_read_rom(bank, off, rom)
                }
            }
            ActiveCoprocessor::Sa1(sa1) => {
                if (0x40..=0x43).contains(&bank) {
                    let b_off = (usize::from(bank - 0x40) << 16) | usize::from(off);
                    sa1.snes_read_bwram_linear(b_off)
                } else if (bank & 0x7F) <= 0x3F && (0x6000..=0x7FFF).contains(&off) {
                    sa1.snes_read_bwram_window(off)
                } else if !rom.is_empty() {
                    rom[sa1.map_rom_offset(bank, off, rom.len())]
                } else {
                    self.open_bus
                }
            }
            ActiveCoprocessor::Cx4(cx4) => cx4.read(off),
            ActiveCoprocessor::Obc1(obc1) => obc1.read(off),
            ActiveCoprocessor::Sdd1(sdd1) => {
                let snes_addr = (u32::from(bank) << 16) | u32::from(off);
                sdd1.read_rom(rom, snes_addr)
            }
            ActiveCoprocessor::None => {
                if let Some(cart) = self.cart.as_ref() {
                    cart.read_rom(bank, off)
                } else {
                    self.open_bus
                }
            }
        }
    }

    fn write_coproc_space(&mut self, bank: u8, off: u16, val: u8) {
        let mapping = self
            .cart
            .as_ref()
            .map_or(MappingMode::LoRom, |c| c.header.mapping);
        self.catch_up_coprocessor();
        let rom = self.cart.as_ref().map_or(&[][..], Cartridge::rom);
        let mut mark_sram_page: Option<usize> = None;

        match &mut self.coproc {
            ActiveCoprocessor::Dsp1(c) => {
                if !Self::dsp_is_sr(mapping, off) {
                    c.write_dr(val);
                }
            }
            ActiveCoprocessor::Dsp2(c) => {
                if !Self::dsp_is_sr(mapping, off) {
                    c.write_dr(val);
                }
            }
            ActiveCoprocessor::Dsp3(c) => {
                if !Self::dsp_is_sr(mapping, off) {
                    c.write_dr(val);
                }
            }
            ActiveCoprocessor::Dsp4(c) => {
                if !Self::dsp_is_sr(mapping, off) {
                    c.write_dr(val);
                }
            }
            ActiveCoprocessor::SuperFx(sfx) => {
                if bank == 0x70 || bank == 0x71 {
                    let ram_off = (usize::from(bank - 0x70) << 16) | usize::from(off);
                    sfx.snes_write_ram(ram_off, val);
                    self.coproc_sram_dirty = true;
                    mark_sram_page = Some(ram_off >> 12);
                } else if (bank & 0x7F) <= 0x3F && (0x6000..=0x7FFF).contains(&off) {
                    let ram_off = usize::from(off - 0x6000);
                    sfx.snes_write_ram(ram_off, val);
                    self.coproc_sram_dirty = true;
                    mark_sram_page = Some(ram_off >> 12);
                }
            }
            ActiveCoprocessor::Sa1(sa1) => {
                if (0x40..=0x43).contains(&bank) {
                    let b_off = (usize::from(bank - 0x40) << 16) | usize::from(off);
                    sa1.snes_write_bwram_linear(b_off, val);
                    mark_sram_page = Some(b_off >> 12);
                } else if (bank & 0x7F) <= 0x3F && (0x6000..=0x7FFF).contains(&off) {
                    sa1.snes_write_bwram_window(off, val);
                    mark_sram_page = Some(usize::from((off - 0x6000) >> 12));
                }
            }
            ActiveCoprocessor::Cx4(cx4) => cx4.write(off, val, rom),
            ActiveCoprocessor::Obc1(obc1) => {
                obc1.write(off, val);
                if (0x6000..=0x7FFF).contains(&off) {
                    self.coproc_sram_dirty = true;
                    mark_sram_page = Some(usize::from((off - 0x6000) >> 12));
                }
            }
            _ => {}
        }

        if let Some(p) = mark_sram_page {
            self.fastmem
                .dirty_bitset_mut()
                .mark_dirty(WRAM_PAGES + p.min(63));
        }
    }

    fn read_slow(&mut self, addr: u32) -> u8 {
        let bank = ((addr >> 16) & 0xFF) as u8;
        let off = (addr & 0xFFFF) as u16;
        let handler = match self.fastmem.entry((addr as usize) >> 12).kind {
            wasmulator_runtime_common::PageKind::Mmio { handler_id } => handler_id,
            _ => return self.open_bus,
        };

        match handler {
            MMIO_PPU_APU_SA1 => match off {
                0x2100..=0x21FF => self.read_b_bus((off & 0xFF) as u8),
                0x2200..=0x23FF => {
                    self.catch_up_coprocessor();
                    let rom = self.cart.as_ref().map_or(&[][..], Cartridge::rom);
                    if let ActiveCoprocessor::Sa1(sa1) = &mut self.coproc {
                        sa1.snes_read_mmio(off, rom)
                    } else {
                        self.open_bus
                    }
                }
                _ => self.open_bus,
            },
            MMIO_EXPANSION => {
                self.catch_up_coprocessor();
                match &mut self.coproc {
                    ActiveCoprocessor::SuperFx(sfx) if (0x3000..=0x32FF).contains(&off) => {
                        sfx.snes_read_mmio(off)
                    }
                    ActiveCoprocessor::Sa1(sa1) if (0x3000..=0x37FF).contains(&off) => {
                        sa1.snes_read_iram(usize::from(off - 0x3000))
                    }
                    _ => self.open_bus,
                }
            }
            MMIO_CPU_DMA => match off {
                0x4016 => self.input.read_joyser0(self.open_bus),
                0x4017 => self.input.read_joyser1(self.open_bus),
                0x4210 => {
                    let v = (u8::from(self.rdnmi) << 7) | (self.open_bus & 0x70) | 0x02;
                    self.rdnmi = false;
                    v
                }
                0x4211 => {
                    let v = (u8::from(self.timeup) << 7) | (self.open_bus & 0x7F);
                    self.timeup = false;
                    v
                }
                0x4212 => {
                    let in_vblank = self.scanline > self.ppu.visible_scanlines();
                    let h = self.current_h_dot();
                    let in_hblank = !(22..278).contains(&h);
                    let joy_busy = self.auto_joy_busy_cycles > 0;
                    (u8::from(in_vblank) << 7)
                        | (u8::from(in_hblank) << 6)
                        | (self.open_bus & 0x3E)
                        | u8::from(joy_busy)
                }
                0x4213 => self.wrio,
                0x4214 => (self.rddiv & 0xFF) as u8,
                0x4215 => (self.rddiv >> 8) as u8,
                0x4216 => (self.rdmpy & 0xFF) as u8,
                0x4217 => (self.rdmpy >> 8) as u8,
                0x4218..=0x421F => self.input.read_auto_joy_reg(off),
                0x4300..=0x437F => self.dma.read_register(off, self.open_bus),
                0x4800..=0x4807 => {
                    if let ActiveCoprocessor::Sdd1(sdd1) = &self.coproc {
                        sdd1.read_mmio(off)
                    } else {
                        self.open_bus
                    }
                }
                _ => self.open_bus,
            },
            MMIO_SRAM => self.read_sram_at(bank, off),
            MMIO_COPROC => self.read_coproc_space(bank, off),
            MMIO_SA1_VECTOR_PAGE => {
                if let ActiveCoprocessor::Sa1(sa1) = &self.coproc {
                    if let Some(v) = sa1.snes_vector_override(off) {
                        return v;
                    }
                    let rom = self.cart.as_ref().map_or(&[][..], Cartridge::rom);
                    if !rom.is_empty() {
                        return rom[sa1.map_rom_offset(bank, off, rom.len())];
                    }
                }
                self.open_bus
            }
            _ => self.open_bus,
        }
    }

    fn write_slow(&mut self, addr: u32, val: u8) {
        let bank = ((addr >> 16) & 0xFF) as u8;
        let off = (addr & 0xFFFF) as u16;
        let handler = match self.fastmem.entry((addr as usize) >> 12).kind {
            wasmulator_runtime_common::PageKind::Mmio { handler_id } => handler_id,
            _ => return,
        };

        match handler {
            MMIO_PPU_APU_SA1 => match off {
                0x2100..=0x21FF => self.write_b_bus((off & 0xFF) as u8, val),
                0x2200..=0x23FF => {
                    self.catch_up_coprocessor();
                    let rom = self.cart.as_ref().map_or(&[][..], Cartridge::rom);
                    if let ActiveCoprocessor::Sa1(sa1) = &mut self.coproc {
                        sa1.snes_write_mmio(off, val, rom);
                    }
                    self.sync_dynamic_coproc_maps();
                }
                _ => {}
            },
            MMIO_EXPANSION => {
                self.catch_up_coprocessor();
                let rom = self.cart.as_ref().map_or(&[][..], Cartridge::rom);
                match &mut self.coproc {
                    ActiveCoprocessor::SuperFx(sfx) if (0x3000..=0x32FF).contains(&off) => {
                        sfx.snes_write_mmio(off, val, rom);
                    }
                    ActiveCoprocessor::Sa1(sa1) if (0x3000..=0x37FF).contains(&off) => {
                        sa1.snes_write_iram(usize::from(off - 0x3000), val);
                    }
                    _ => {}
                }
                self.sync_dynamic_coproc_maps();
            }
            MMIO_CPU_DMA => match off {
                0x4016 => self.input.write_strobe(val),
                0x4200 => {
                    let prev_nmi_en = (self.nmitimen & 0x80) != 0;
                    let new_nmi_en = (val & 0x80) != 0;
                    if !prev_nmi_en && new_nmi_en && self.rdnmi {
                        self.pending_nmi = true;
                    }
                    if (val & 0x30) == 0 {
                        self.timeup = false;
                    }
                    self.nmitimen = val;
                }
                0x4201 => {
                    // WRIO bit 7 falling edge latches PPU H/V counters.
                    if (self.wrio & 0x80) != 0 && (val & 0x80) == 0 {
                        let h = self.current_h_dot();
                        self.ppu.set_hv_counters(h, self.scanline);
                        self.ppu.latch_hv_counters();
                    }
                    self.wrio = val;
                }
                0x4202 => self.wrmpya = val,
                0x4203 => {
                    self.rdmpy = u16::from(self.wrmpya) * u16::from(val);
                }
                0x4204 => self.wrdiv = (self.wrdiv & 0xFF00) | u16::from(val),
                0x4205 => self.wrdiv = (self.wrdiv & 0x00FF) | (u16::from(val) << 8),
                0x4206 => {
                    if val == 0 {
                        self.rddiv = 0xFFFF;
                        self.rdmpy = self.wrdiv;
                    } else {
                        let d = u16::from(val);
                        self.rddiv = self.wrdiv / d;
                        self.rdmpy = self.wrdiv % d;
                    }
                }
                0x4207 => self.htime = (self.htime & 0x0100) | u16::from(val),
                0x4208 => self.htime = (self.htime & 0x00FF) | (u16::from(val & 1) << 8),
                0x4209 => self.vtime = (self.vtime & 0x0100) | u16::from(val),
                0x420A => self.vtime = (self.vtime & 0x00FF) | (u16::from(val & 1) << 8),
                0x420B => {
                    if val != 0 {
                        let dma_cyc = self.run_general_dma(val);
                        self.step_master_cycles = self.step_master_cycles.saturating_add(dma_cyc);
                        self.advance_master_cycles(dma_cyc);
                    }
                }
                0x420C => self.dma.write_hdma_enable(val),
                0x420D => self.memsel = val & 0x01,
                0x4300..=0x437F => self.dma.write_register(off, val),
                0x4800..=0x4807 => {
                    let remap = (0x4804..=0x4807).contains(&off);
                    if let ActiveCoprocessor::Sdd1(sdd1) = &mut self.coproc {
                        sdd1.write_mmio(off, val);
                    }
                    if remap {
                        self.rebuild_cartridge_fastmem_pages();
                    }
                }
                _ => {}
            },
            MMIO_SRAM => self.write_sram_at(bank, off, val),
            MMIO_COPROC => self.write_coproc_space(bank, off, val),
            _ => {}
        }
    }

    // ---- DMA A-Bus Accessors ----

    fn dma_read_a(&mut self, bank: u8, off: u16) -> u8 {
        let addr = (u32::from(bank) << 16) | u32::from(off);
        // Hardware forbids A-bus DMA from accessing internal B-bus/DMA registers ($2100..$21FF, $4200..$43FF).
        if (bank & 0x7F) <= 0x3F
            && ((0x2100..=0x21FF).contains(&off) || (0x4200..=0x43FF).contains(&off))
        {
            return self.open_bus;
        }
        let rom = self.cart.as_ref().map_or(&[][..], Cartridge::rom);
        if let Some(b) = self.fastmem.read_u8(addr, &self.wram, rom) {
            self.open_bus = b;
            b
        } else {
            let b = self.read_slow(addr);
            self.open_bus = b;
            b
        }
    }

    fn dma_write_a(&mut self, bank: u8, off: u16, val: u8) {
        let addr = (u32::from(bank) << 16) | u32::from(off);
        if (bank & 0x7F) <= 0x3F
            && ((0x2100..=0x21FF).contains(&off) || (0x4200..=0x43FF).contains(&off))
        {
            return;
        }
        self.open_bus = val;
        if !self.fastmem.write_u8(addr, val, &mut self.wram) {
            self.write_slow(addr, val);
        }
    }

    /// Writes a byte directly to WRAM, cartridge SRAM, or coprocessor RAM (`$40..=$43` SA-1
    /// BW-RAM / `$70..=$71` SuperFX RAM) without advancing bus/scheduler clocks or triggering
    /// hardware MMIO side effects (used by cheat application and `DebugInspector`).
    pub(crate) fn write_bus_ram_no_clock(&mut self, addr: u32, val: u8) {
        let a = addr & 0x00FF_FFFF;
        if self.fastmem.write_u8(a, val, &mut self.wram) {
            return;
        }
        let bank = ((a >> 16) & 0xFF) as u8;
        let off = (a & 0xFFFF) as u16;
        match self.fastmem.entry((a as usize) >> 12).kind {
            wasmulator_runtime_common::PageKind::Mmio {
                handler_id: MMIO_SRAM,
            } => self.write_sram_at(bank, off, val),
            wasmulator_runtime_common::PageKind::Mmio {
                handler_id: MMIO_COPROC,
            } if (0x40..=0x43).contains(&bank) || bank == 0x70 || bank == 0x71 => {
                self.write_coproc_space(bank, off, val);
            }
            _ => {}
        }
    }

    /// Side-effect-free 24-bit memory peek for disassemblers, debuggers, and tracing.
    pub fn peek_24(&self, addr: u32) -> u8 {
        let a = addr & 0x00FF_FFFF;
        let rom = self.cart.as_ref().map_or(&[][..], Cartridge::rom);
        if let Some(b) = self.fastmem.read_u8(a, &self.wram, rom) {
            return b;
        }
        let bank = ((a >> 16) & 0xFF) as u8;
        let off = (a & 0xFFFF) as u16;
        let handler = match self.fastmem.entry((a as usize) >> 12).kind {
            wasmulator_runtime_common::PageKind::Mmio { handler_id } => handler_id,
            _ => return self.open_bus,
        };
        match handler {
            MMIO_PPU_APU_SA1 => match off {
                0x2100..=0x213F => self.ppu.peek_register(off, self.open_bus),
                0x2140..=0x217F => self.apu.read_port((off & 0x03) as u8),
                0x2180 => self.wram[(self.wmadd as usize) & (WRAM_BYTES - 1)],
                0x2200..=0x23FF => {
                    if let ActiveCoprocessor::Sa1(sa1) = &self.coproc {
                        sa1.peek_mmio(off, rom)
                    } else {
                        self.open_bus
                    }
                }
                _ => self.open_bus,
            },
            MMIO_EXPANSION => match &self.coproc {
                ActiveCoprocessor::Sa1(sa1) if (0x3000..=0x37FF).contains(&off) => {
                    sa1.snes_read_iram(usize::from(off - 0x3000))
                }
                _ => self.open_bus,
            },
            MMIO_CPU_DMA => match off {
                0x4210 => (u8::from(self.rdnmi) << 7) | (self.open_bus & 0x70) | 0x02,
                0x4211 => (u8::from(self.timeup) << 7) | (self.open_bus & 0x7F),
                0x4212 => {
                    let in_vblank = self.scanline > self.ppu.visible_scanlines();
                    let h = self.current_h_dot();
                    let in_hblank = !(22..278).contains(&h);
                    (u8::from(in_vblank) << 7)
                        | (u8::from(in_hblank) << 6)
                        | (self.open_bus & 0x3E)
                        | u8::from(self.auto_joy_busy_cycles > 0)
                }
                0x4213 => self.wrio,
                0x4214 => (self.rddiv & 0xFF) as u8,
                0x4215 => (self.rddiv >> 8) as u8,
                0x4216 => (self.rdmpy & 0xFF) as u8,
                0x4217 => (self.rdmpy >> 8) as u8,
                0x4218..=0x421F => self.input.read_auto_joy_reg(off),
                0x4300..=0x437F => self.dma.read_register(off, self.open_bus),
                0x4800..=0x4807 => {
                    if let ActiveCoprocessor::Sdd1(sdd1) = &self.coproc {
                        sdd1.read_mmio(off)
                    } else {
                        self.open_bus
                    }
                }
                _ => self.open_bus,
            },
            MMIO_SRAM => self.read_sram_at(bank, off),
            MMIO_COPROC => match &self.coproc {
                ActiveCoprocessor::SuperFx(sfx) => {
                    if bank == 0x70 || bank == 0x71 {
                        sfx.snes_read_ram((usize::from(bank - 0x70) << 16) | usize::from(off))
                    } else if (bank & 0x7F) <= 0x3F && (0x6000..=0x7FFF).contains(&off) {
                        sfx.snes_read_ram(usize::from(off - 0x6000))
                    } else {
                        sfx.snes_read_rom(bank, off, rom)
                    }
                }
                ActiveCoprocessor::Sa1(sa1) => {
                    if (0x40..=0x43).contains(&bank) {
                        sa1.snes_read_bwram_linear(
                            (usize::from(bank - 0x40) << 16) | usize::from(off),
                        )
                    } else if (bank & 0x7F) <= 0x3F && (0x6000..=0x7FFF).contains(&off) {
                        sa1.snes_read_bwram_window(off)
                    } else if !rom.is_empty() {
                        rom[sa1.map_rom_offset(bank, off, rom.len())]
                    } else {
                        self.open_bus
                    }
                }
                ActiveCoprocessor::Cx4(cx4) => cx4.read(off),
                ActiveCoprocessor::Obc1(obc1) => obc1.read(off),
                ActiveCoprocessor::Sdd1(sdd1) => sdd1.read_rom(rom, a),
                ActiveCoprocessor::Dsp1(c) => c.read_sr(),
                ActiveCoprocessor::Dsp2(c) => c.read_sr(),
                ActiveCoprocessor::Dsp3(c) => c.read_sr(),
                ActiveCoprocessor::Dsp4(c) => c.read_sr(),
                ActiveCoprocessor::None => self
                    .cart
                    .as_ref()
                    .map_or(self.open_bus, |c| c.read_rom(bank, off)),
            },
            MMIO_SA1_VECTOR_PAGE => {
                if let ActiveCoprocessor::Sa1(sa1) = &self.coproc {
                    if let Some(v) = sa1.snes_vector_override(off) {
                        return v;
                    }
                    if !rom.is_empty() {
                        return rom[sa1.map_rom_offset(bank, off, rom.len())];
                    }
                }
                self.open_bus
            }
            _ => self.open_bus,
        }
    }
}

impl Bus65816 for SnesBus {
    #[inline(always)]
    fn read(&mut self, addr: u32) -> u8 {
        let a = addr & 0x00FF_FFFF;
        let cyc = self.access_master_cycles(a);
        self.step_master_cycles = self.step_master_cycles.saturating_add(cyc);
        self.advance_master_cycles(cyc);
        let rom = self.cart.as_ref().map_or(&[][..], Cartridge::rom);
        let val = if let Some(b) = self.fastmem.read_u8(a, &self.wram, rom) {
            b
        } else {
            self.read_slow(a)
        };
        self.open_bus = val;
        if self.track_mem_access {
            self.last_mem_access = Some((a, val, false));
        }
        val
    }

    #[inline(always)]
    fn write(&mut self, addr: u32, val: u8) {
        let a = addr & 0x00FF_FFFF;
        let cyc = self.access_master_cycles(a);
        self.step_master_cycles = self.step_master_cycles.saturating_add(cyc);
        self.advance_master_cycles(cyc);
        self.open_bus = val;
        if !self.fastmem.write_u8(a, val, &mut self.wram) {
            self.write_slow(a, val);
        }
        if self.track_mem_access {
            self.last_mem_access = Some((a, val, true));
        }
    }

    #[inline]
    fn peek(&self, addr: u32) -> u8 {
        self.peek_24(addr)
    }

    #[inline(always)]
    fn idle(&mut self) {
        self.step_master_cycles = self.step_master_cycles.saturating_add(6);
        self.advance_master_cycles(6);
    }

    #[inline]
    fn read_vector(&mut self, addr: u32) -> u8 {
        let a = addr & 0x00FF_FFFF;
        let cyc = self.access_master_cycles(a);
        self.step_master_cycles = self.step_master_cycles.saturating_add(cyc);
        self.advance_master_cycles(cyc);
        if let ActiveCoprocessor::Sa1(sa1) = &self.coproc {
            if let Some(v) = sa1.snes_vector_override(a as u16) {
                self.open_bus = v;
                return v;
            }
        }
        let rom = self.cart.as_ref().map_or(&[][..], Cartridge::rom);
        let val = if let Some(b) = self.fastmem.read_u8(a, &self.wram, rom) {
            b
        } else {
            self.read_slow(a)
        };
        self.open_bus = val;
        if self.track_mem_access {
            self.last_mem_access = Some((a, val, false));
        }
        val
    }
}

/// Zero-cost monomorphized [`DmaBus`] adapter connecting [`DmaController`] to [`SnesBus`]
/// with S-DD1 base-address decompression streaming across incrementing transfers.
struct SnesDmaAdapter<'a> {
    bus: &'a mut SnesBus,
    sdd1_stream_base: Option<u32>,
}

impl DmaBus for SnesDmaAdapter<'_> {
    #[inline]
    fn begin_dma_channel(&mut self, ch: u8, bank: u8, start_addr: u16, b_to_a: bool) {
        self.sdd1_stream_base = None;
        if b_to_a {
            return;
        }
        let is_rom_source = bank >= 0xC0 || ((bank & 0x7F) <= 0x3F && start_addr >= 0x8000);
        if !is_rom_source {
            return;
        }
        if let ActiveCoprocessor::Sdd1(sdd1) = &mut self.bus.coproc {
            if sdd1.is_dma_channel_active(ch) {
                let base = (u32::from(bank) << 16) | u32::from(start_addr);
                let rom = self.bus.cart.as_ref().map_or(&[][..], Cartridge::rom);
                sdd1.start_stream(rom, base);
                self.sdd1_stream_base = Some(base);
            }
        }
    }

    #[inline]
    fn end_dma_channel(&mut self, ch: u8) {
        if self.sdd1_stream_base.take().is_some() {
            if let ActiveCoprocessor::Sdd1(sdd1) = &mut self.bus.coproc {
                sdd1.finish_stream();
                let cur = sdd1.read_mmio(0x4801);
                sdd1.write_mmio(0x4801, cur & !(1u8 << (ch & 7)));
            }
        }
    }

    #[inline]
    fn read_a(&mut self, bank: u8, addr: u16) -> u8 {
        if let Some(base) = self.sdd1_stream_base {
            let rom = self.bus.cart.as_ref().map_or(&[][..], Cartridge::rom);
            if let ActiveCoprocessor::Sdd1(sdd1) = &mut self.bus.coproc {
                let b = sdd1.read_decompressed_byte(rom, base);
                self.bus.open_bus = b;
                return b;
            }
        }
        self.bus.dma_read_a(bank, addr)
    }

    #[inline]
    fn write_a(&mut self, bank: u8, addr: u16, val: u8) {
        self.bus.dma_write_a(bank, addr, val);
    }

    #[inline]
    fn read_b(&mut self, b_addr: u8) -> u8 {
        self.bus.read_b_bus(b_addr)
    }

    #[inline]
    fn write_b(&mut self, b_addr: u8, val: u8) {
        self.bus.write_b_bus(b_addr, val);
    }
}
