// SPDX-License-Identifier: MIT
//! NES system bus (`Bus6502`), Fastmem + CoW ROM cheats, Dirty-Page tracking, OAM/DMC DMA,
//! 2P controller latches, `EventScheduler`, and cycle-exact penultimate-cycle IRQ/NMI polling.

use serde::{Deserialize, Serialize};
use wasmulator_core_api::{button_bits, CheatEntry, CheatTable, InputFrame};
use wasmulator_cpu_6502::Bus6502;
use wasmulator_runtime_common::{EventScheduler, FastmemPageTable, SchedulerSnapshot};

use crate::apu::Apu;
use crate::cartridge::BatterySaveSlot;
use crate::mappers::{Cartridge, PrgPageMapping};
use crate::palette::NesPalette;
use crate::ppu::Ppu;
use crate::NesRegion;

/// Hardware events tracked in the stack-allocated [`EventScheduler`].
#[derive(Copy, Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum NesEvent {
    VBlankStart,
    PreRenderClear,
    ScanlineSync,
    FrameComplete,
}

/// Serializable controller strobe and shift register state (SaveState section `"INPUT_LATCH"`).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct InputLatchState {
    pub strobe: bool,
    pub pad0_state: u8,
    pub pad1_state: u8,
    pub pad0_shift: u8,
    pub pad1_shift: u8,
}

/// Serializable scheduler, cycle counters, open bus, and interrupt latch state
/// (SaveState section `"SCHEDULER"`).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct NesSchedulerState {
    pub scheduler: SchedulerSnapshot<NesEvent>,
    pub cpu_cycle: u64,
    pub ppu_dot_accum: u32,
    pub pending_ppu_dots: u32,
    pub open_bus: u8,
    pub pending_oam_dma: Option<u8>,
    pub curr_nmi_line: bool,
    pub nmi_edge_latched: bool,
    pub prev_nmi_pending: bool,
    pub prev2_nmi_pending: bool,
    pub curr_irq_line: bool,
    pub prev_irq_line: bool,
    pub prev2_irq_line: bool,
}

/// Complete NES memory/IO bus connecting `Cpu6502`, `Ppu`, `Apu`, `Cartridge`, and `FastmemPageTable`.
pub struct NesBus {
    pub region: NesRegion,
    pub wram: [u8; 2048],
    pub fastmem: FastmemPageTable,
    pub active_rom_cheats: Vec<CheatEntry>,
    pub last_cheat_revision: u64,
    pub ppu: Ppu,
    pub apu: Apu,
    pub palette: NesPalette,
    pub cart: Option<Cartridge>,
    pub battery_slot: Option<BatterySaveSlot>,
    pub scheduler: EventScheduler<NesEvent, 16>,
    pub input: InputLatchState,

    // Cycle-accurate timing & open bus
    pub cpu_cycle: u64,
    pub ppu_dot_accum: u32,
    pub pending_ppu_dots: u32,
    pub open_bus: u8,
    pub present_video: bool,
    pub pending_oam_dma: Option<u8>,

    // 3-cycle interrupt polling history (models 6502 asynchronous NMI edge detector +
    // penultimate-cycle and 3-cycle taken-branch polling)
    pub curr_nmi_line: bool,
    pub nmi_edge_latched: bool,
    pub prev_nmi_pending: bool,
    pub prev2_nmi_pending: bool,
    pub curr_irq_line: bool,
    pub prev_irq_line: bool,
    pub prev2_irq_line: bool,

    // Optional debug read/write access log (disabled during run_frame -> zero overhead)
    pub track_mem_access: bool,
    pub last_mem_access: Option<(u16, u8, bool)>,
}

impl NesBus {
    pub fn new(region: NesRegion) -> Self {
        // 16 virtual 4 KiB pages ($0000..$FFFF); 17 tracked writable RAM dirty pages
        // (page 0 = 2 KiB WRAM, pages 1..=16 = up to 64 KiB cartridge PRG-RAM).
        let mut fastmem = FastmemPageTable::new(16, 17);
        fastmem.map_mmio_page(0, 0);
        fastmem.map_mmio_page(1, 0);
        for p in 2..16 {
            fastmem.map_mmio_page(p, p as u16);
        }

        let mut bus = Self {
            region,
            wram: [0u8; 2048],
            fastmem,
            active_rom_cheats: Vec::new(),
            last_cheat_revision: u64::MAX,
            ppu: Ppu::new(region),
            apu: Apu::new(region),
            palette: NesPalette::ntsc_mathematical(),
            cart: None,
            battery_slot: None,
            scheduler: EventScheduler::new(),
            input: InputLatchState::default(),
            cpu_cycle: 0,
            ppu_dot_accum: 0,
            pending_ppu_dots: 0,
            open_bus: 0,
            present_video: true,
            pending_oam_dma: None,
            curr_nmi_line: false,
            nmi_edge_latched: false,
            prev_nmi_pending: false,
            prev2_nmi_pending: false,
            curr_irq_line: false,
            prev_irq_line: false,
            prev2_irq_line: false,
            track_mem_access: false,
            last_mem_access: None,
        };
        bus.reschedule_ppu_events();
        bus
    }

    pub fn reset(&mut self, hard: bool) {
        if hard {
            self.wram.fill(0);
            self.fastmem.dirty_bitset_mut().mark_all_dirty();
            self.cpu_cycle = 0;
            self.ppu_dot_accum = 0;
            self.pending_ppu_dots = 0;
            self.open_bus = 0;
            self.input = InputLatchState::default();
        }
        self.pending_oam_dma = None;
        self.curr_nmi_line = false;
        self.nmi_edge_latched = false;
        self.prev_nmi_pending = false;
        self.prev2_nmi_pending = false;
        self.curr_irq_line = false;
        self.prev_irq_line = false;
        self.prev2_irq_line = false;
        self.ppu.reset(hard);
        self.apu.reset(hard);
        if let Some(cart) = self.cart.as_mut() {
            cart.reset(hard);
        }
        self.refresh_prg_fastmem();
        self.scheduler.reset();
        self.reschedule_ppu_events();
    }

    /// Refreshes Fastmem page table entries for `$8000..=$FFFF` (pages `8..=15`) and re-applies
    /// any active Copy-on-Write ROM cheat pages (zero cost when no ROM cheats are active).
    pub fn refresh_prg_fastmem(&mut self) {
        let Some(cart) = self.cart.as_ref() else {
            for p in 8..16 {
                self.fastmem.unmap_page(p);
            }
            return;
        };
        self.fastmem.clear_rom_cheats();
        let prg_rom_len = cart.prg_rom.len();
        let prg_ram_len = cart.prg_ram.len();
        for p in 8..16 {
            match cart.mapper.prg_page_mapping(p, prg_rom_len, prg_ram_len) {
                PrgPageMapping::Rom(offset) => self.fastmem.map_rom_page(p, offset),
                PrgPageMapping::Ram(offset) => {
                    let dirty_idx = 1 + ((offset >> 12) & 0x0F);
                    self.fastmem.map_ram_page(p, offset, dirty_idx);
                }
            }
        }
        if !self.active_rom_cheats.is_empty() {
            self.fastmem
                .apply_rom_cheats(&cart.prg_rom, &self.active_rom_cheats);
        }
    }

    /// Synchronizes frame-level RAM cheats and CoW ROM cheat pages with zero hot-loop cost.
    pub fn sync_cheats(&mut self, cheats: &CheatTable) {
        // Apply active RAM cheats once at frame boundary.
        for entry in cheats.active_ram_cheats() {
            if let wasmulator_core_api::CheatKind::RamWrite {
                region_id,
                addr,
                value,
                width,
                compare,
            } = entry.kind
            {
                let byte_len = width.byte_len();
                let val_bytes = value.to_le_bytes();
                let cmp_bytes = compare.map(u32::to_le_bytes);
                for i in 0..byte_len {
                    let target = addr.wrapping_add(i as u32);
                    let cur = match region_id {
                        0 => self.wram[(target as usize) & 0x07FF],
                        1 => self
                            .cart
                            .as_ref()
                            .and_then(|c| c.prg_ram.get((target as usize) & 0x1FFF).copied())
                            .unwrap_or(0),
                        _ => self.peek(target as u16),
                    };
                    if let Some(cb) = cmp_bytes {
                        if cur != cb[i] {
                            continue;
                        }
                    }
                    match region_id {
                        0 => {
                            self.wram[(target as usize) & 0x07FF] = val_bytes[i];
                            self.fastmem.dirty_bitset_mut().mark_dirty(0);
                        }
                        1 => {
                            if let Some(c) = self.cart.as_mut() {
                                let idx = (target as usize) & 0x1FFF;
                                if let Some(cell) = c.prg_ram.get_mut(idx) {
                                    *cell = val_bytes[i];
                                    c.prg_ram_dirty = true;
                                    self.fastmem
                                        .dirty_bitset_mut()
                                        .mark_dirty(1 + ((idx >> 12) & 0x0F));
                                }
                            }
                        }
                        _ => {
                            if target < 0x2000 {
                                self.wram[(target as usize) & 0x07FF] = val_bytes[i];
                                self.fastmem.dirty_bitset_mut().mark_dirty(0);
                            } else if (0x6000..=0x7FFF).contains(&target) {
                                if let Some(c) = self.cart.as_mut() {
                                    let idx = (target as usize) & 0x1FFF;
                                    if let Some(cell) = c.prg_ram.get_mut(idx) {
                                        *cell = val_bytes[i];
                                        c.prg_ram_dirty = true;
                                        self.fastmem
                                            .dirty_bitset_mut()
                                            .mark_dirty(1 + ((idx >> 12) & 0x0F));
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        // Refresh CoW ROM patch pages ONLY when cheat table revision changed.
        if cheats.revision() != self.last_cheat_revision {
            self.last_cheat_revision = cheats.revision();
            self.active_rom_cheats.clear();
            for entry in cheats.active_rom_cheats() {
                self.active_rom_cheats.push(entry.clone());
            }
            if let Some(cart) = self.cart.as_ref() {
                self.fastmem
                    .apply_rom_cheats(&cart.prg_rom, &self.active_rom_cheats);
            }
        }
    }

    /// Updates live 2P gamepad buttons from the host [`InputFrame`].
    #[inline]
    pub fn set_input_frame(&mut self, frame: &InputFrame) {
        self.input.pad0_state = pack_nes_pad(frame.pad_buttons[0]);
        self.input.pad1_state = pack_nes_pad(frame.pad_buttons[1]);
        if self.input.strobe {
            self.input.pad0_shift = self.input.pad0_state;
            self.input.pad1_shift = self.input.pad1_state;
        }
    }

    /// Schedules the next PPU milestone event in the stack-allocated `EventScheduler` (in PPU dots).
    fn reschedule_ppu_events(&mut self) {
        let now = self.ppu.total_dots;
        self.scheduler.advance_to(now);
        let pre_render = self.ppu.pre_render_scanline();
        let sl = self.ppu.scanline;
        let dot = self.ppu.dot;

        let line_len: u16 = if sl == pre_render
            && self.ppu.rendering_enabled()
            && self.region == NesRegion::Ntsc
            && self.ppu.odd_frame
        {
            340
        } else {
            341
        };

        let dots_to_next_stop: u64 = if (sl == 241 || sl == pre_render) && dot < 1 {
            u64::from(1 - dot)
        } else if sl < 240 || sl == pre_render {
            // Stop right AFTER dot 260 (at 261) and dot 324 (at 325) for MMC3/MMC5 A12/IRQ
            // so IRQ asserts on the exact hardware dot, else at end of scanline.
            let has_scanline_irq = matches!(
                self.cart.as_ref().map(|c| &c.mapper),
                Some(crate::mappers::Mapper::Mmc3(_) | crate::mappers::Mapper::Mmc5(_))
            );
            if has_scanline_irq && self.ppu.rendering_enabled() {
                if sl == pre_render && dot < 5 {
                    u64::from(5 - dot)
                } else if dot < 261 {
                    u64::from(261 - dot)
                } else if dot < 325 {
                    u64::from(325 - dot)
                } else {
                    u64::from(line_len.saturating_sub(dot)).max(1)
                }
            } else {
                u64::from(line_len.saturating_sub(dot)).max(1)
            }
        } else if sl == 240 {
            // Jump directly to scanline 241 dot 1 (VBL start)!
            u64::from(341 - dot) + 1
        } else {
            // VBlank scanlines 241..pre_render: jump directly to pre-render dot 1!
            let lines_left = u64::from(pre_render.saturating_sub(sl + 1));
            u64::from(341 - dot) + lines_left * 341 + 1
        };

        let kind = if sl == 241 && dot < 1 {
            NesEvent::VBlankStart
        } else if sl == pre_render && dot < 1 {
            NesEvent::PreRenderClear
        } else if sl == pre_render && dot >= 1 {
            NesEvent::FrameComplete
        } else {
            NesEvent::ScanlineSync
        };

        let _ = self
            .scheduler
            .schedule_unique_at(now.saturating_add(dots_to_next_stop.max(1)), kind);
    }

    /// Catches up the PPU by `dots` pending PPU dots and refreshes scheduler events.
    #[inline]
    pub fn catch_up_ppu_dots(&mut self, dots: u32) {
        if dots == 0 {
            return;
        }
        let step = dots.min(self.pending_ppu_dots);
        if step == 0 {
            return;
        }
        self.pending_ppu_dots -= step;
        self.ppu
            .step_dots(step, self.cart.as_mut(), &self.palette, self.present_video);
        let now = self.ppu.total_dots;
        self.scheduler.advance_to(now);
        while self.scheduler.pop_due().is_some() {}
        if self.scheduler.is_empty() {
            self.reschedule_ppu_events();
        }
    }

    /// Catches up ALL pending PPU dots completely.
    #[inline]
    pub fn catch_up_ppu(&mut self) {
        let rem = self.pending_ppu_dots;
        if rem > 0 {
            self.catch_up_ppu_dots(rem);
        }
    }

    /// Advances all hardware clocks by 1 CPU cycle (phase split: `dots_before` before CPU bus op,
    /// `dots_after` queued after CPU bus op for exact 2C02 φ2 register timing).
    #[inline(always)]
    fn begin_cpu_cycle(&mut self) -> u32 {
        // Shift 3-cycle interrupt sample history before this cycle executes.
        self.prev2_nmi_pending = self.prev_nmi_pending;
        self.prev_nmi_pending = self.nmi_edge_latched;
        self.prev2_irq_line = self.prev_irq_line;
        self.prev_irq_line = self.curr_irq_line;

        self.cpu_cycle = self.cpu_cycle.wrapping_add(1);

        let ppu_dots = match self.region {
            NesRegion::Ntsc => 3u32,
            NesRegion::Pal => {
                self.ppu_dot_accum += 16;
                let d = self.ppu_dot_accum / 5;
                self.ppu_dot_accum %= 5;
                d
            }
        };
        self.pending_ppu_dots += ppu_dots;
        ppu_dots
    }

    #[inline(always)]
    fn finish_cpu_cycle(&mut self) {
        // Tick mapper CPU-cycle counters & expansion audio if present.
        let exp_sample = if let Some(cart) = self.cart.as_mut() {
            if cart.mapper.needs_cpu_clock() {
                cart.mapper.step_cpu_cycles(1);
                cart.mapper.expansion_audio_sample()
            } else {
                0.0
            }
        } else {
            0.0
        };

        // Tick APU by 1 CPU cycle.
        self.apu.tick_cpu_cycle(exp_sample);

        // Catch up PPU lazily ONLY when pending dots reach the next scheduled PPU milestone!
        let target_dot = self
            .ppu
            .total_dots
            .saturating_add(u64::from(self.pending_ppu_dots));
        if target_dot >= self.scheduler.next_event_cycle() {
            self.catch_up_ppu();
        }

        // Sample current NMI (asynchronous rising-edge detector) & IRQ lines at end of CPU cycle.
        let mapper_irq = self.cart.as_ref().is_some_and(|c| c.mapper.irq_pending());
        let new_nmi = self.ppu.nmi_line;
        if new_nmi && !self.curr_nmi_line {
            self.nmi_edge_latched = true;
        }
        self.curr_nmi_line = new_nmi;
        self.curr_irq_line = self.apu.irq_pending() || mapper_irq;
    }

    /// Executes any pending OAM DMA (`$4014`) or APU DMC DMA stalls, returning total extra CPU cycles.
    pub fn service_pending_dma(&mut self) -> u32 {
        let mut extra_cycles = 0u32;

        // 1. DMC DMA read stall (4 CPU cycles)
        if let Some(dmc_addr) = self.apu.take_pending_dmc_dma() {
            // 3 halt/alignment cycles + 1 read cycle
            for _ in 0..3 {
                self.begin_cpu_cycle();
                self.finish_cpu_cycle();
                extra_cycles += 1;
            }
            let byte = self.read(dmc_addr);
            extra_cycles += 1;
            self.apu.complete_dmc_dma(byte);
        }

        // 2. OAM DMA ($4014): 513 cycles on APU get cycle, 514 cycles on APU put cycle.
        // Note: APU get/put parity flips inside `tick_cpu_cycle()`, so an APU put write on
        // `STA $4014` leaves `(self.cpu_cycle & 1) == 0` right after `finish_cpu_cycle()`.
        if let Some(page) = self.pending_oam_dma.take() {
            // 1 halt cycle + 1 alignment cycle if STA $4014 landed on an APU put cycle
            let align_cycles = if (self.cpu_cycle & 1) == 0 { 2 } else { 1 };
            for _ in 0..align_cycles {
                self.begin_cpu_cycle();
                self.finish_cpu_cycle();
                extra_cycles += 1;
            }

            let base_addr = u16::from(page) << 8;
            for i in 0..256u16 {
                // Handle interleaved DMC DMA fetch if it triggers during OAM DMA!
                if let Some(dmc_addr) = self.apu.take_pending_dmc_dma() {
                    for _ in 0..3 {
                        self.begin_cpu_cycle();
                        self.finish_cpu_cycle();
                        extra_cycles += 1;
                    }
                    let dmc_byte = self.read(dmc_addr);
                    extra_cycles += 1;
                    self.apu.complete_dmc_dma(dmc_byte);
                }

                let byte = self.read(base_addr | i);
                self.write(0x2004, byte);
                extra_cycles += 2;
            }
        }

        extra_cycles
    }

    /// Reads controller port shift register (`port = 0` for `$4016`, `1` for `$4017`).
    fn read_controller(&mut self, port: usize) -> u8 {
        let bit = if port == 0 {
            if self.input.strobe {
                self.input.pad0_state & 1
            } else {
                let b = self.input.pad0_shift & 1;
                self.input.pad0_shift = (self.input.pad0_shift >> 1) | 0x80;
                b
            }
        } else if self.input.strobe {
            self.input.pad1_state & 1
        } else {
            let b = self.input.pad1_shift & 1;
            self.input.pad1_shift = (self.input.pad1_shift >> 1) | 0x80;
            b
        };
        // Upper 3 bits come from CPU open bus (NES hardware accuracy).
        (self.open_bus & 0xE0) | (bit & 0x01)
    }

    pub fn scheduler_state(&self) -> NesSchedulerState {
        NesSchedulerState {
            scheduler: self.scheduler.snapshot(),
            cpu_cycle: self.cpu_cycle,
            ppu_dot_accum: self.ppu_dot_accum,
            pending_ppu_dots: self.pending_ppu_dots,
            open_bus: self.open_bus,
            pending_oam_dma: self.pending_oam_dma,
            curr_nmi_line: self.curr_nmi_line,
            nmi_edge_latched: self.nmi_edge_latched,
            prev_nmi_pending: self.prev_nmi_pending,
            prev2_nmi_pending: self.prev2_nmi_pending,
            curr_irq_line: self.curr_irq_line,
            prev_irq_line: self.prev_irq_line,
            prev2_irq_line: self.prev2_irq_line,
        }
    }

    pub fn restore_scheduler_state(&mut self, st: &NesSchedulerState) {
        let _ = self.scheduler.restore(&st.scheduler);
        self.cpu_cycle = st.cpu_cycle;
        self.ppu_dot_accum = st.ppu_dot_accum;
        self.pending_ppu_dots = st.pending_ppu_dots;
        self.open_bus = st.open_bus;
        self.pending_oam_dma = st.pending_oam_dma;
        self.curr_nmi_line = st.curr_nmi_line;
        self.nmi_edge_latched = st.nmi_edge_latched;
        self.prev_nmi_pending = st.prev_nmi_pending;
        self.prev2_nmi_pending = st.prev2_nmi_pending;
        self.curr_irq_line = st.curr_irq_line;
        self.prev_irq_line = st.prev_irq_line;
        self.prev2_irq_line = st.prev2_irq_line;
    }
}

impl Bus6502 for NesBus {
    #[inline]
    fn read(&mut self, addr: u16) -> u8 {
        self.begin_cpu_cycle();

        let val = match addr {
            // Fast path 1: 2 KiB internal WRAM ($0000..=$1FFF mirrored 4x)
            0x0000..=0x1FFF => {
                let v = self.wram[usize::from(addr & 0x07FF)];
                self.open_bus = v;
                v
            }
            // Fast path 2: PRG-ROM / CoW Game Genie ROM / MMC5 PRG-RAM ($8000..=$FFFF)
            0x8000..=0xFFFF => {
                let v = if let Some(cart) = self.cart.as_ref() {
                    self.fastmem
                        .read_u8(u32::from(addr), &cart.prg_ram, &cart.prg_rom)
                        .unwrap_or(self.open_bus)
                } else {
                    self.open_bus
                };
                self.open_bus = v;
                v
            }
            // PPU registers ($2000..=$3FFF mirrored every 8 bytes)
            0x2000..=0x3FFF => {
                // Exact φ2 clock phase: catch up all dots EXCEPT the final 1 dot of this CPU cycle
                // before latching the PPU register, then complete the final dot right after!
                let pre = self.pending_ppu_dots.saturating_sub(1);
                if pre > 0 {
                    self.catch_up_ppu_dots(pre);
                }
                let v = self.ppu.cpu_read((addr & 7) as u8, self.cart.as_mut());
                self.catch_up_ppu();
                self.open_bus = v;
                v
            }
            // APU & Controller I/O ($4000..=$401F)
            0x4000..=0x401F => match addr {
                0x4015 => {
                    // Internal CPU register: does NOT overwrite external open bus!
                    self.apu.read_status(self.open_bus)
                }
                0x4016 => {
                    let v = self.read_controller(0);
                    self.open_bus = v;
                    v
                }
                0x4017 => {
                    let v = self.read_controller(1);
                    self.open_bus = v;
                    v
                }
                _ => self.open_bus,
            },
            // Cartridge expansion registers & PRG-RAM ($4020..=$7FFF)
            0x4020..=0x7FFF => {
                // Catch up PPU before MMC5 status reads ($5204 In-Frame / Scanline IRQ)!
                if addr == 0x5204 {
                    self.catch_up_ppu();
                }
                let ob = self.open_bus;
                let v = if let Some(cart) = self.cart.as_mut() {
                    cart.cpu_read_low(addr, ob)
                } else {
                    ob
                };
                self.open_bus = v;
                v
            }
        };

        self.finish_cpu_cycle();
        if self.track_mem_access {
            self.last_mem_access = Some((addr, val, false));
        }
        val
    }

    #[inline]
    fn write(&mut self, addr: u16, val: u8) {
        self.begin_cpu_cycle();
        self.open_bus = val;

        match addr {
            // Fast path 1: 2 KiB internal WRAM ($0000..=$1FFF) + branchless dirty-page mark
            0x0000..=0x1FFF => {
                self.wram[usize::from(addr & 0x07FF)] = val;
                self.fastmem.dirty_bitset_mut().mark_dirty(0);
            }
            // PPU registers ($2000..=$3FFF)
            0x2000..=0x3FFF => {
                // Catch up to exact φ2 phase (all dots minus final 1 dot) before mutating PPU state!
                let pre = self.pending_ppu_dots.saturating_sub(1);
                if pre > 0 {
                    self.catch_up_ppu_dots(pre);
                }
                self.ppu
                    .cpu_write((addr & 7) as u8, val, self.cart.as_mut());
                self.catch_up_ppu();
                // Reschedule PPU events in case rendering enabled/disabled or NMI changed.
                self.reschedule_ppu_events();
            }
            // APU, OAM DMA, and Controller strobe ($4000..=$401F)
            0x4000..=0x401F => match addr {
                0x4014 => {
                    self.pending_oam_dma = Some(val);
                }
                0x4016 => {
                    let new_strobe = (val & 0x01) != 0;
                    if new_strobe || (self.input.strobe && !new_strobe) {
                        self.input.pad0_shift = self.input.pad0_state;
                        self.input.pad1_shift = self.input.pad1_state;
                    }
                    self.input.strobe = new_strobe;
                }
                _ => {
                    self.apu.write_reg(addr, val);
                }
            },
            // Cartridge registers & PRG-RAM ($4020..=$FFFF)
            0x4020..=0xFFFF => {
                // Catch up PPU before CHR/mirroring/IRQ mapper register writes so mid-frame bank
                // switches & splits take effect at the exact scanline dot!
                if addr >= 0x8000
                    || (0x5100..=0x5FFF).contains(&addr)
                    || (0x7FFD..=0x7FFF).contains(&addr)
                {
                    self.catch_up_ppu();
                }
                let cyc = self.cpu_cycle;
                let prg_changed = if let Some(cart) = self.cart.as_mut() {
                    if (0x6000..=0x7FFF).contains(&addr) {
                        self.fastmem
                            .dirty_bitset_mut()
                            .mark_dirty(1 + usize::from((addr - 0x6000) >> 12));
                    }
                    cart.cpu_write(addr, val, cyc)
                } else {
                    false
                };
                if prg_changed {
                    self.refresh_prg_fastmem();
                }
            }
        }

        self.finish_cpu_cycle();
        if self.track_mem_access {
            self.last_mem_access = Some((addr, val, true));
        }
    }

    fn peek(&self, addr: u16) -> u8 {
        match addr {
            0x0000..=0x1FFF => self.wram[usize::from(addr & 0x07FF)],
            0x2000..=0x3FFF => self.ppu.cpu_peek((addr & 7) as u8),
            0x4015 => self.apu.peek_status(),
            0x4000..=0x401F => 0,
            0x4020..=0x7FFF => self.cart.as_ref().map_or(0, |c| c.cpu_peek_low(addr)),
            0x8000..=0xFFFF => self
                .cart
                .as_ref()
                .and_then(|c| {
                    self.fastmem
                        .read_u8(u32::from(addr), &c.prg_ram, &c.prg_rom)
                })
                .unwrap_or(0),
        }
    }

    #[inline]
    fn take_nmi_hijack(&mut self) -> bool {
        if self.prev_nmi_pending {
            self.nmi_edge_latched = false;
            self.prev_nmi_pending = false;
            self.prev2_nmi_pending = false;
            true
        } else {
            false
        }
    }
}

/// Converts canonical `core-api::button_bits` into the 8-bit NES controller serial order:
/// bit 0 = A, bit 1 = B, bit 2 = Select, bit 3 = Start, bit 4 = Up, bit 5 = Down, bit 6 = Left, bit 7 = Right.
#[inline]
pub const fn pack_nes_pad(buttons: u32) -> u8 {
    let mut out = 0u8;
    if (buttons & button_bits::A) != 0 {
        out |= 1 << 0;
    }
    if (buttons & button_bits::B) != 0 {
        out |= 1 << 1;
    }
    if (buttons & button_bits::SELECT) != 0 {
        out |= 1 << 2;
    }
    if (buttons & button_bits::START) != 0 {
        out |= 1 << 3;
    }
    if (buttons & button_bits::UP) != 0 {
        out |= 1 << 4;
    }
    if (buttons & button_bits::DOWN) != 0 {
        out |= 1 << 5;
    }
    if (buttons & button_bits::LEFT) != 0 {
        out |= 1 << 6;
    }
    if (buttons & button_bits::RIGHT) != 0 {
        out |= 1 << 7;
    }
    out
}
