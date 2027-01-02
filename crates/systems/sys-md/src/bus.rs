// SPDX-License-Identifier: MIT
//! Sega Mega Drive / Genesis Dual-CPU System Bus (`68000` 24-bit bus + `Z80` 16-bit sub-bus):
//! - Implements `wasmulator_cpu_m68k::BusM68k` on [`MdBus`] with `tas_allows_write() -> false`
//!   (authentic Mega Drive `TAS` bus-lock write-suppress quirk!).
//! - Implements `wasmulator_cpu_z80::BusZ80` on [`Z80BusView`] with zero dynamic dispatch.
//! - Handles Z80 `BUSREQ` (`$A11100`), `RESET` (`$A11200`), 9-bit serial bank latch (`$6000`),
//!   TMSS clean-room latch (`$A14000`), `!TIME` SRAM/SSF2 (`$A130F1..=$A130FF`), SVP comm
//!   (`$A15000..=$A1500F`), VDP/PSG (`$C00000..=$C0001F`), and 64 KiB 68k Work RAM
//!   (`$E00000..=$FFFFFF`) with 4 KiB [`DirtyPageBitset`] tracking for Rewind.

use wasmulator_core_api::{CheatEntry, CheatKind, CheatWidth};
use wasmulator_cpu_m68k::BusM68k;
use wasmulator_cpu_z80::BusZ80;
use wasmulator_runtime::DirtyPageBitset;

use crate::audio::MdAudio;
use crate::cartridge::MdCartridge;
use crate::input::MdIoController;
use crate::profile::{MdEffectiveRegion, MdVideoOptions, MD_M68K_CLOCK_DIV};
use crate::vdp::{MdVdp, Pending68kDma};

/// 68000 main Work RAM size (`64 KiB`, mirrored across `0xE00000..=0xFFFFFF`).
pub const MD_WRAM_BYTES: usize = 65_536;
/// Z80 sound Sub-CPU RAM size (`8 KiB`, mirrored across `0x0000..=0x3FFF`).
pub const MD_Z80_RAM_BYTES: usize = 8_192;
/// Inclusive start of the Sega Mega-CD Gate Array register window on Main 68k (`$A12000`).
pub const MCD_GATE_ARRAY_START: u32 = 0x00A1_2000;
/// Inclusive end of the Sega Mega-CD Gate Array register window on Main 68k (`$A1203F`).
pub const MCD_GATE_ARRAY_END: u32 = 0x00A1_203F;

/// Concrete Sega Mega Drive 68000 & shared-peripheral system bus.
pub struct MdBus {
    /// 64 KiB 68000 Work RAM (`0xE00000..=0xFFFFFF`).
    pub wram: Box<[u8; MD_WRAM_BYTES]>,
    /// 8 KiB Z80 Sound RAM (`0xA00000..=0xA03FFF` from 68k; `0x0000..=0x3FFF` from Z80).
    pub z80_ram: Box<[u8; MD_Z80_RAM_BYTES]>,
    /// Optional mounted Mega Drive cartridge (ROM + SSF2 + SRAM + EEPROM + SVP).
    pub cart: Option<MdCartridge>,
    /// Yamaha YM7101 VDP.
    pub vdp: MdVdp,
    /// YM2612 + SN76489 + 48 kHz SIMD Sinc DRC audio subsystem.
    pub audio: MdAudio,
    /// `$A10000..=$A1001F` I/O version & 3/6-button/4P controllers.
    pub input: MdIoController,
    /// Resolved active hardware region (`NtscU` / `NtscJ` / `Pal`).
    pub effective_region: MdEffectiveRegion,
    /// `true` when an expansion unit (such as Sega Mega-CD) is attached, clearing bit 5 (`FCD`)
    /// of `$A10001` Version Register so BIOS/software detect the expansion unit.
    pub expansion_attached: bool,

    /// 68k-controlled Z80 bus request (`$A11100`: `true` = 68k owns Z80 bus).
    pub z80_busreq: bool,
    /// 68k-controlled Z80 reset line (`$A11200`: `true` = Z80 held in reset).
    pub z80_reset: bool,
    /// Edge flag set when 68k asserts Z80 reset so `MdMachine` resets `CpuZ80`.
    pub z80_reset_strobe: bool,
    /// 9-bit serial bank register (`$6000`), selecting 32 KiB 68k window `(bank << 15)`.
    pub z80_bank: u16,
    /// Clean-room 4-byte TMSS latch (`$A14000..=$A14003`; passthrough with zero proprietary ROM).
    pub tmss_latch: [u8; 4],

    /// Pending master cycles accumulated for YM2612 + PSG catch-up.
    pub pending_audio_master_cycles: u32,
    /// Remaining 68000 DMA bus-freeze stall duration in master cycles.
    pub dma_stall_master_cycles: u32,
    /// Master-cycle offset tracked during the current scanline for HV counter accuracy.
    pub line_master_offset: u32,

    /// 4 KiB dirty-page bitset covering 64 KiB `wram` (`16` pages) for `RewindBuffer`.
    pub dirty_pages: DirtyPageBitset,

    /// Debug memory-watchpoint tracking (disabled during normal `run_frame` -> zero overhead).
    pub track_mem_access: bool,
    /// Tracked `(cpu_id, addr, value, is_write)` events during a debug step.
    pub step_mem_accesses: Vec<(u8, u32, u32, bool)>,
}

impl MdBus {
    pub fn new(region: MdEffectiveRegion, video_options: MdVideoOptions) -> Self {
        Self {
            wram: Box::new([0u8; MD_WRAM_BYTES]),
            z80_ram: Box::new([0u8; MD_Z80_RAM_BYTES]),
            cart: None,
            vdp: MdVdp::new(region.is_pal(), video_options),
            audio: MdAudio::new(region, video_options.ym2612_ladder),
            input: MdIoController::new(),
            effective_region: region,
            expansion_attached: false,
            z80_busreq: false,
            z80_reset: true, // Hardware boots with Z80 held in reset until 68k releases `$A11200`
            z80_reset_strobe: false,
            z80_bank: 0,
            tmss_latch: [0; 4],
            pending_audio_master_cycles: 0,
            dma_stall_master_cycles: 0,
            line_master_offset: 0,
            dirty_pages: DirtyPageBitset::for_byte_len(MD_WRAM_BYTES),
            track_mem_access: false,
            step_mem_accesses: Vec::new(),
        }
    }

    pub fn reset(&mut self, hard: bool) {
        if hard {
            self.wram.fill(0);
            self.z80_ram.fill(0);
            self.tmss_latch = [0; 4];
        }
        self.vdp.reset(self.effective_region.is_pal());
        self.audio.reset();
        self.input.reset();
        if let Some(cart) = self.cart.as_mut() {
            cart.reset();
        }
        self.z80_busreq = false;
        self.z80_reset = true;
        self.z80_reset_strobe = true;
        self.z80_bank = 0;
        self.pending_audio_master_cycles = 0;
        self.dma_stall_master_cycles = 0;
        self.line_master_offset = 0;
        self.dirty_pages.clear();
        self.step_mem_accesses.clear();
    }

    /// Catches up YM2612 and SN76489 audio synthesis to the exact current master-cycle timestamp.
    #[inline]
    pub fn catch_up_audio(&mut self) {
        let pending = self.pending_audio_master_cycles;
        if pending > 0 {
            self.pending_audio_master_cycles = 0;
            self.audio.advance_master_cycles(pending);
        }
    }

    /// Catches up YM2612 and SN76489 audio synthesis while invoking `external_sample` once per
    /// native FM sample (`MD_MASTER_CYCLES_PER_FM_SAMPLE`) so add-ons (such as Mega-CD RF5C68
    /// 8-ch PCM + CD-DA or 32X PWM) mix sample-accurately into the 48 kHz DRC resampler.
    #[inline]
    pub fn catch_up_audio_with_mixer<F>(&mut self, external_sample: F)
    where
        F: FnMut() -> (f32, f32),
    {
        let pending = self.pending_audio_master_cycles;
        if pending > 0 {
            self.pending_audio_master_cycles = 0;
            self.audio
                .advance_master_cycles_with_mixer(pending, external_sample);
        }
    }

    /// Configures whether a Mega-CD expansion unit is attached (clears `$A10001` bit 5 `FCD`).
    #[inline]
    pub fn set_expansion_attached(&mut self, attached: bool) {
        self.expansion_attached = attached;
    }

    /// Returns `true` when an expansion unit is attached (`$A10001` bit 5 `FCD == 0`).
    #[inline]
    pub const fn is_expansion_attached(&self) -> bool {
        self.expansion_attached
    }

    /// True when the 68000 can access Z80 address space (`$A00000..=$A0FFFF`).
    #[inline]
    pub const fn m68k_owns_z80_bus(&self) -> bool {
        self.z80_busreq && !self.z80_reset
    }

    /// True when the Z80 CPU is allowed to execute instructions.
    #[inline]
    pub const fn z80_can_run(&self) -> bool {
        !self.z80_reset && !self.z80_busreq
    }

    /// Writes to the Z80 9-bit serial bank register (`$6000`).
    #[inline]
    pub fn write_z80_bank(&mut self, val: u8) {
        self.z80_bank = (self.z80_bank >> 1) | (u16::from(val & 1) << 8);
    }

    // ---- Clean Subsystem Accessors & Bus Composition Helpers (for `sys-32x` reuse) ----

    /// Immutable reference to 64 KiB 68000 Work RAM (`$E00000..=$FFFFFF`).
    #[inline]
    pub fn m68k_ram(&self) -> &[u8; MD_WRAM_BYTES] {
        &self.wram
    }

    /// Mutable reference to 64 KiB 68000 Work RAM (`$E00000..=$FFFFFF`).
    #[inline]
    pub fn m68k_ram_mut(&mut self) -> &mut [u8; MD_WRAM_BYTES] {
        &mut self.wram
    }

    /// Immutable reference to 8 KiB Z80 Sound RAM (`$A00000..=$A03FFF`).
    #[inline]
    pub fn z80_ram(&self) -> &[u8; MD_Z80_RAM_BYTES] {
        &self.z80_ram
    }

    /// Mutable reference to 8 KiB Z80 Sound RAM (`$A00000..=$A03FFF`).
    #[inline]
    pub fn z80_ram_mut(&mut self) -> &mut [u8; MD_Z80_RAM_BYTES] {
        &mut self.z80_ram
    }

    /// Immutable reference to the Yamaha YM7101 Mega Drive VDP.
    #[inline]
    pub const fn vdp(&self) -> &MdVdp {
        &self.vdp
    }

    /// Mutable reference to the Yamaha YM7101 Mega Drive VDP.
    #[inline]
    pub fn vdp_mut(&mut self) -> &mut MdVdp {
        &mut self.vdp
    }

    /// Immutable reference to the `$A10000..=$A1001F` I/O & 3/6-button/4P controller block.
    #[inline]
    pub const fn io(&self) -> &MdIoController {
        &self.input
    }

    /// Mutable reference to the `$A10000..=$A1001F` I/O & 3/6-button/4P controller block.
    #[inline]
    pub fn io_mut(&mut self) -> &mut MdIoController {
        &mut self.input
    }

    /// Immutable reference to the mounted cartridge (if any).
    #[inline]
    pub const fn cartridge(&self) -> Option<&MdCartridge> {
        self.cart.as_ref()
    }

    /// Mutable reference to the mounted cartridge (if any).
    #[inline]
    pub fn cartridge_mut(&mut self) -> Option<&mut MdCartridge> {
        self.cart.as_mut()
    }

    /// Immutable reference to the YM2612 + SN76489 + DRC audio subsystem.
    #[inline]
    pub const fn audio(&self) -> &MdAudio {
        &self.audio
    }

    /// Mutable reference to the YM2612 + SN76489 + DRC audio subsystem.
    #[inline]
    pub fn audio_mut(&mut self) -> &mut MdAudio {
        &mut self.audio
    }

    /// Inherent forwarding helper for 8-bit 68000 bus reads (ergonomic for wrapper buses).
    #[inline]
    pub fn read_m68k_8(&mut self, addr: u32) -> u8 {
        <Self as BusM68k>::read8(self, addr)
    }

    /// Inherent forwarding helper for 16-bit big-endian 68000 bus reads.
    #[inline]
    pub fn read_m68k_16(&mut self, addr: u32) -> u16 {
        <Self as BusM68k>::read16(self, addr)
    }

    /// Inherent forwarding helper for 8-bit 68000 bus writes.
    #[inline]
    pub fn write_m68k_8(&mut self, addr: u32, val: u8) {
        <Self as BusM68k>::write8(self, addr, val);
    }

    /// Inherent forwarding helper for 16-bit big-endian 68000 bus writes.
    #[inline]
    pub fn write_m68k_16(&mut self, addr: u32, val: u16) {
        <Self as BusM68k>::write16(self, addr, val);
    }

    /// Inherent forwarding helper for side-effect-free 8-bit 68000 bus peeks.
    #[inline]
    pub fn peek_m68k_8(&self, addr: u32) -> u8 {
        <Self as BusM68k>::peek8(self, addr)
    }

    /// Inherent forwarding helper for current Mega Drive 68000 interrupt level (`0/2/4/6`).
    #[inline]
    pub fn m68k_irq_level(&self) -> u8 {
        <Self as BusM68k>::irq_level(self)
    }

    /// Inherent forwarding helper for acknowledging a Mega Drive 68000 interrupt level.
    #[inline]
    pub fn m68k_ack_irq(&mut self, level: u8) -> Option<u8> {
        <Self as BusM68k>::ack_irq(self, level)
    }

    /// Returns `true` when a deferred 68k → VDP DMA transfer is queued on [`MdVdp`].
    #[inline]
    pub const fn has_pending_vdp_dma(&self) -> bool {
        self.vdp.pending_68k_dma.is_some()
    }

    /// Returns the queued 68k → VDP DMA descriptor, if any.
    #[inline]
    pub const fn pending_vdp_dma(&self) -> Option<Pending68kDma> {
        self.vdp.pending_68k_dma
    }

    /// Returns `true` when 24-bit 68000 address `addr` lies in the Mega-CD Gate Array register
    /// window (`$A12000..=$A1203F`).
    #[inline]
    pub const fn is_mcd_gate_array_addr(addr: u32) -> bool {
        let a = addr & 0x00FF_FFFF;
        a >= MCD_GATE_ARRAY_START && a <= MCD_GATE_ARRAY_END
    }

    /// Returns `true` when 24-bit 68000 address `addr` lies in the lower 4 MiB ROM/Expansion
    /// overlay window (`$000000..=$3FFFFF`: Mega-CD BIOS / PRG-RAM / Word RAM or MD Cartridge).
    #[inline]
    pub const fn is_expansion_rom_addr(addr: u32) -> bool {
        (addr & 0x00FF_FFFF) <= 0x003F_FFFF
    }

    /// Translates a Z80 banked address (`0x8000..=0xFFFF`) into its 24-bit 68000 bus address.
    #[inline]
    pub const fn z80_banked_68k_addr(&self, zaddr: u16) -> u32 {
        (((self.z80_bank & 0x01FF) as u32) << 15) | ((zaddr & 0x7FFF) as u32)
    }

    /// Services Z80-local memory reads (`0x0000..=0x7FFF`: Z80 RAM & YM2612 status).
    /// Returns `None` for `0x8000..=0xFFFF` so wrapper buses (e.g. `sys-32x`) can route
    /// banked 68000 window reads through their own address decoder.
    #[inline]
    pub fn read_z80_local(&mut self, addr: u16) -> Option<u8> {
        match addr {
            0x0000..=0x3FFF => Some(self.z80_ram[usize::from(addr) & (MD_Z80_RAM_BYTES - 1)]),
            0x4000..=0x5FFF => {
                self.catch_up_audio();
                Some(self.audio.read_ym2612_status())
            }
            0x6000..=0x7FFF => Some(0xFF),
            0x8000..=0xFFFF => None,
        }
    }

    /// Services Z80-local memory writes (`0x0000..=0x7FFF`: Z80 RAM, YM2612, 9-bit bank, PSG).
    /// Returns `false` for `0x8000..=0xFFFF` so wrapper buses can route banked 68k writes.
    #[inline]
    pub fn write_z80_local(&mut self, addr: u16, val: u8) -> bool {
        match addr {
            0x0000..=0x3FFF => {
                self.z80_ram[usize::from(addr) & (MD_Z80_RAM_BYTES - 1)] = val;
                true
            }
            0x4000..=0x5FFF => {
                self.catch_up_audio();
                self.audio.write_ym2612((addr & 3) as u8, val);
                true
            }
            0x6000..=0x60FF => {
                self.write_z80_bank(val);
                true
            }
            0x7F11 | 0x7F13 | 0x7F15 | 0x7F17 => {
                self.catch_up_audio();
                self.audio.write_psg(val);
                true
            }
            0x6100..=0x7FFF => true,
            0x8000..=0xFFFF => false,
        }
    }

    /// Side-effect-free peek for Z80-local addresses (`0x0000..=0x7FFF`), returning `None`
    /// for the banked 68k window (`0x8000..=0xFFFF`).
    #[inline]
    pub fn peek_z80_local(&self, addr: u16) -> Option<u8> {
        match addr {
            0x0000..=0x3FFF => Some(self.z80_ram[usize::from(addr) & (MD_Z80_RAM_BYTES - 1)]),
            0x4000..=0x5FFF => Some(self.audio.read_ym2612_status()),
            0x6000..=0x7FFF => Some(0xFF),
            0x8000..=0xFFFF => None,
        }
    }

    /// Pumps any queued 68k → VDP DMA transfer using a caller-provided 16-bit source reader
    /// (allowing wrapper buses such as `sys-32x` to supply words from `0x840000..=0x9FFFFF`
    /// or `RV`-remapped `0x000000..=0x3FFFFF` with authentic 128 KiB wrap and stall timing).
    pub fn execute_pending_vdp_dma_with<F>(&mut self, mut read_src16: F)
    where
        F: FnMut(u32) -> u16,
    {
        let Some(dma) = self.vdp.pending_68k_dma.take() else {
            return;
        };
        let src_hi = dma.src_addr & 0x00FE_0000;
        let mut src_lo = dma.src_addr & 0x0001_FFFE;
        // Authentic Sega SVP hardware quirk: VDP 68k->VRAM DMA bursts reading from SVP DRAM /
        // cell windows (`0x300000..=0x3BFFFF`) lag by 1 word due to the SVP cartridge bus latch.
        let svp_dma_delay = self.cart.as_ref().is_some_and(|c| c.svp.is_some())
            && (0x30_0000..=0x3B_FFFF).contains(&dma.src_addr);

        for _ in 0..dma.length_words {
            let read_addr = if svp_dma_delay {
                src_hi | (src_lo.wrapping_sub(2) & 0x0001_FFFE)
            } else {
                src_hi | src_lo
            };
            let word = read_src16(read_addr);
            self.vdp.commit_data_word(word);
            src_lo = src_lo.wrapping_add(2) & 0x0001_FFFE;
        }

        self.vdp.finish_68k_dma(src_hi | src_lo);

        // Accurate slot bandwidth stall: ~18 master cycles/word in VBlank/display-off,
        // ~180 master cycles/word during active display.
        let per_word = if self.vdp.in_vblank || !self.vdp.display_enabled() {
            18u32
        } else {
            180u32
        };
        let stall = dma.length_words.saturating_mul(per_word).min(450_000);
        self.dma_stall_master_cycles = self.dma_stall_master_cycles.saturating_add(stall);
    }

    /// Pumps any queued 68k → VDP DMA transfer with authentic 128 KiB source wrap and
    /// accumulates accurate 68k bus-freeze master cycles.
    pub fn execute_pending_vdp_dma(&mut self) {
        let Some(dma) = self.vdp.pending_68k_dma.take() else {
            return;
        };
        let src_hi = dma.src_addr & 0x00FE_0000;
        let mut src_lo = dma.src_addr & 0x0001_FFFE;
        // Authentic Sega SVP hardware quirk: VDP 68k->VRAM DMA bursts reading from SVP DRAM /
        // cell windows (`0x300000..=0x3BFFFF`) lag by 1 word due to the SVP cartridge bus latch.
        let svp_dma_delay = self.cart.as_ref().is_some_and(|c| c.svp.is_some())
            && (0x30_0000..=0x3B_FFFF).contains(&dma.src_addr);

        for _ in 0..dma.length_words {
            let read_addr = if svp_dma_delay {
                src_hi | (src_lo.wrapping_sub(2) & 0x0001_FFFE)
            } else {
                src_hi | src_lo
            };
            let word = self.read_dma_source16(read_addr);
            self.vdp.commit_data_word(word);
            src_lo = src_lo.wrapping_add(2) & 0x0001_FFFE;
        }

        self.vdp.finish_68k_dma(src_hi | src_lo);

        // Accurate slot bandwidth stall: ~18 master cycles/word in VBlank/display-off,
        // ~180 master cycles/word during active display.
        let per_word = if self.vdp.in_vblank || !self.vdp.display_enabled() {
            18u32
        } else {
            180u32
        };
        let stall = dma.length_words.saturating_mul(per_word).min(450_000);
        self.dma_stall_master_cycles = self.dma_stall_master_cycles.saturating_add(stall);
    }

    /// Pumps any queued 68k → VDP DMA transfer, consulting `read_ext16(addr)` first (e.g.
    /// Mega-CD BIOS `$000000..=$01FFFF`, PRG-RAM `$020000..=$03FFFF`, Word RAM `$200000..=$23FFFF`,
    /// or 32X `$840000..=$9FFFFF`) and falling back automatically to `MdBus`'s 68k WRAM, Z80 RAM,
    /// and Cartridge ROM when `read_ext16` returns `None` (zero borrow conflicts).
    #[inline]
    pub fn execute_pending_vdp_dma_with_fallback<F>(&mut self, read_ext16: F)
    where
        F: FnMut(u32) -> Option<u16>,
    {
        self.execute_pending_vdp_dma_with_delay(false, read_ext16);
    }

    /// Pumps any queued 68k → VDP DMA transfer with optional `one_word_delay` (authentic 1-word
    /// pipeline lag for Mega-CD Word RAM `$200000..=$23FFFF` and SVP DRAM transfers), consulting
    /// `read_ext16(addr)` first and falling back to local 68k WRAM / Z80 RAM / Cartridge ROM when
    /// `read_ext16` returns `None`.
    pub fn execute_pending_vdp_dma_with_delay<F>(&mut self, one_word_delay: bool, mut read_ext16: F)
    where
        F: FnMut(u32) -> Option<u16>,
    {
        let Some(dma) = self.vdp.pending_68k_dma.take() else {
            return;
        };
        let src_hi = dma.src_addr & 0x00FE_0000;
        let mut src_lo = dma.src_addr & 0x0001_FFFE;
        let svp_dma_delay = self.cart.as_ref().is_some_and(|c| c.svp.is_some())
            && (0x30_0000..=0x3B_FFFF).contains(&dma.src_addr);
        let apply_delay = one_word_delay || svp_dma_delay;

        let cart = self.cart.as_ref();
        let wram = &self.wram;
        let z80_ram = &self.z80_ram;
        let vdp = &mut self.vdp;

        for _ in 0..dma.length_words {
            let read_addr = if apply_delay {
                src_hi | (src_lo.wrapping_sub(2) & 0x0001_FFFE)
            } else {
                src_hi | src_lo
            };
            let word = read_ext16(read_addr)
                .unwrap_or_else(|| Self::read_local_dma_source16(cart, wram, z80_ram, read_addr));
            vdp.commit_data_word(word);
            src_lo = src_lo.wrapping_add(2) & 0x0001_FFFE;
        }

        vdp.finish_68k_dma(src_hi | src_lo);

        let per_word = if vdp.in_vblank || !vdp.display_enabled() {
            18u32
        } else {
            180u32
        };
        let stall = dma.length_words.saturating_mul(per_word).min(450_000);
        self.dma_stall_master_cycles = self.dma_stall_master_cycles.saturating_add(stall);
    }

    #[inline]
    fn read_local_dma_source16(
        cart: Option<&MdCartridge>,
        wram: &[u8; MD_WRAM_BYTES],
        z80_ram: &[u8; MD_Z80_RAM_BYTES],
        addr: u32,
    ) -> u16 {
        let a = addr & 0x00FF_FFFE;
        match a {
            0x00_0000..=0x3F_FFFF => cart.map_or(0xFFFF, |c| c.read16(a)),
            0xE0_0000..=0xFF_FFFF => {
                let off = (a as usize) & (MD_WRAM_BYTES - 2);
                u16::from_be_bytes([wram[off], wram[off + 1]])
            }
            0xA0_0000..=0xA0_3FFF => {
                let b = z80_ram[(a as usize) & (MD_Z80_RAM_BYTES - 1)];
                u16::from_be_bytes([b, b])
            }
            _ => 0xFFFF,
        }
    }

    /// Side-effect-safe 16-bit read used as source for 68k→VDP DMA (cartridge ROM/RAM or 68k WRAM).
    #[inline]
    pub fn read_dma_source16(&self, addr: u32) -> u16 {
        Self::read_local_dma_source16(self.cart.as_ref(), &self.wram, &self.z80_ram, addr)
    }

    /// Applies an active 68k big-endian RAM cheat entry (`CheatKind::RamWrite`) directly into
    /// 68000 Work RAM (`region_id == 0`) or Z80 RAM (`region_id == 5`).
    pub fn apply_ram_cheat_entry(&mut self, entry: &CheatEntry) {
        let CheatKind::RamWrite {
            region_id,
            addr,
            value,
            width,
            compare,
        } = entry.kind
        else {
            return;
        };

        if region_id != 0 {
            return;
        }
        let off = (addr as usize) & (MD_WRAM_BYTES - 1);
        let matches_compare = match compare {
            None => true,
            Some(expected) => {
                let actual = match width {
                    CheatWidth::U8 => u32::from(self.wram[off]),
                    CheatWidth::U16 => {
                        let b1 = self.wram[(off + 1) & (MD_WRAM_BYTES - 1)];
                        u32::from(u16::from_be_bytes([self.wram[off], b1]))
                    }
                    CheatWidth::U32 => u32::from_be_bytes([
                        self.wram[off],
                        self.wram[(off + 1) & (MD_WRAM_BYTES - 1)],
                        self.wram[(off + 2) & (MD_WRAM_BYTES - 1)],
                        self.wram[(off + 3) & (MD_WRAM_BYTES - 1)],
                    ]),
                };
                actual == expected
            }
        };
        if !matches_compare {
            return;
        }
        match width {
            CheatWidth::U8 => {
                self.wram[off] = value as u8;
                self.dirty_pages.mark_addr_dirty(off as u32);
            }
            CheatWidth::U16 => {
                let [hi, lo] = (value as u16).to_be_bytes();
                let o1 = (off + 1) & (MD_WRAM_BYTES - 1);
                self.wram[off] = hi;
                self.wram[o1] = lo;
                self.dirty_pages.mark_addr_dirty(off as u32);
                self.dirty_pages.mark_addr_dirty(o1 as u32);
            }
            CheatWidth::U32 => {
                let bytes = value.to_be_bytes();
                for (i, &b) in bytes.iter().enumerate() {
                    let o = (off + i) & (MD_WRAM_BYTES - 1);
                    self.wram[o] = b;
                    self.dirty_pages.mark_addr_dirty(o as u32);
                }
            }
        }
    }

    /// Returns `true` when 24-bit 68000 address `addr` decodes to the Mega Drive VDP / PSG range.
    #[inline]
    pub const fn is_vdp_addr(addr: u32) -> bool {
        (addr & 0x00E7_00E0) == 0x00C0_0000
    }

    pub fn read_z80_space_from_68k(&mut self, addr: u32) -> u8 {
        if !self.m68k_owns_z80_bus() {
            return 0xFF;
        }
        let zaddr = (addr & 0xFFFF) as u16;
        match zaddr {
            0x0000..=0x3FFF => self.z80_ram[usize::from(zaddr) & (MD_Z80_RAM_BYTES - 1)],
            0x4000..=0x5FFF => {
                self.catch_up_audio();
                self.audio.read_ym2612_status()
            }
            _ => 0xFF,
        }
    }

    pub fn write_z80_space_from_68k(&mut self, addr: u32, val: u8) {
        if !self.m68k_owns_z80_bus() {
            return;
        }
        let zaddr = (addr & 0xFFFF) as u16;
        match zaddr {
            0x0000..=0x3FFF => {
                self.z80_ram[usize::from(zaddr) & (MD_Z80_RAM_BYTES - 1)] = val;
            }
            0x4000..=0x5FFF => {
                self.catch_up_audio();
                self.audio.write_ym2612((zaddr & 3) as u8, val);
            }
            0x6000..=0x60FF => {
                self.write_z80_bank(val);
            }
            0x7F11 | 0x7F13 | 0x7F15 | 0x7F17 => {
                self.catch_up_audio();
                self.audio.write_psg(val);
            }
            _ => {}
        }
    }

    pub fn read_io_ctrl16(&mut self, addr: u32) -> u16 {
        match addr {
            0xA1_0000..=0xA1_001F => {
                let reg_idx = ((addr >> 1) & 0x0F) as u8;
                let b = self.input.read_reg_with_expansion(
                    reg_idx,
                    self.effective_region,
                    self.expansion_attached,
                );
                u16::from_be_bytes([b, b])
            }
            0xA1_1100..=0xA1_11FF => {
                // Bit 8 = 0 when 68k owns Z80 bus (Z80 halted/bus granted), 1 otherwise.
                if self.m68k_owns_z80_bus() {
                    0x0000
                } else {
                    0x0100
                }
            }
            0xA1_1200..=0xA1_12FF => {
                if self.z80_reset {
                    0x0000
                } else {
                    0x0100
                }
            }
            0xA1_4000..=0xA1_4003 => {
                let off = (addr & 2) as usize;
                u16::from_be_bytes([self.tmss_latch[off], self.tmss_latch[off + 1]])
            }
            0xA1_5000..=0xA1_500F => self
                .cart
                .as_mut()
                .and_then(|c| c.svp.as_mut())
                .map_or(0x0000, |svp| svp.read_comm16(addr)),
            _ => 0xFFFF,
        }
    }

    pub fn write_io_ctrl8(&mut self, addr: u32, val: u8) {
        match addr {
            0xA1_0000..=0xA1_001F => {
                let reg_idx = ((addr >> 1) & 0x0F) as u8;
                self.input.write_reg(reg_idx, val);
            }
            0xA1_1100..=0xA1_11FF if (addr & 1) == 0 => {
                self.z80_busreq = (val & 0x01) != 0;
            }
            0xA1_1200..=0xA1_12FF if (addr & 1) == 0 => {
                let assert_reset = (val & 0x01) == 0;
                if assert_reset {
                    self.z80_reset = true;
                    self.z80_reset_strobe = true;
                    self.z80_bank = 0;
                    self.catch_up_audio();
                    self.audio.reset_ym2612();
                } else {
                    self.z80_reset = false;
                }
            }
            0xA1_30F1 => {
                if let Some(cart) = self.cart.as_mut() {
                    cart.write_sram_control(val);
                }
            }
            0xA1_30F3 | 0xA1_30F5 | 0xA1_30F7 | 0xA1_30F9 | 0xA1_30FB | 0xA1_30FD | 0xA1_30FF => {
                let slot = (((addr - 0xA1_30F1) >> 1) & 0x07) as usize;
                if let Some(cart) = self.cart.as_mut() {
                    cart.write_ssf2_bank(slot, val);
                }
            }
            0xA1_4000..=0xA1_4003 => {
                self.tmss_latch[(addr & 3) as usize] = val;
            }
            0xA1_5000..=0xA1_500F => {
                let w = u16::from_be_bytes([val, val]);
                if let Some(svp) = self.cart.as_mut().and_then(|c| c.svp.as_mut()) {
                    svp.write_comm16(addr & !1, w);
                }
            }
            _ => {}
        }
    }

    pub fn write_io_ctrl16(&mut self, addr: u32, val: u16) {
        match addr {
            0xA1_0000..=0xA1_001F => {
                let reg_idx = ((addr >> 1) & 0x0F) as u8;
                self.input.write_reg(reg_idx, val as u8);
            }
            0xA1_1100..=0xA1_11FF => {
                self.z80_busreq = (val & 0x0100) != 0;
            }
            0xA1_1200..=0xA1_12FF => {
                let assert_reset = (val & 0x0100) == 0;
                if assert_reset {
                    self.z80_reset = true;
                    self.z80_reset_strobe = true;
                    self.z80_bank = 0;
                    self.catch_up_audio();
                    self.audio.reset_ym2612();
                } else {
                    self.z80_reset = false;
                }
            }
            0xA1_30F0..=0xA1_30FF => {
                self.write_io_ctrl8(addr | 1, val as u8);
            }
            0xA1_4000..=0xA1_4003 => {
                let off = (addr & 2) as usize;
                let [hi, lo] = val.to_be_bytes();
                self.tmss_latch[off] = hi;
                self.tmss_latch[off + 1] = lo;
            }
            0xA1_5000..=0xA1_500F => {
                if let Some(svp) = self.cart.as_mut().and_then(|c| c.svp.as_mut()) {
                    svp.write_comm16(addr, val);
                }
            }
            _ => {}
        }
    }

    pub fn read_vdp16(&mut self, addr: u32) -> u16 {
        match addr & 0x1E {
            0x00 | 0x02 => self.vdp.read_data(),
            0x04 | 0x06 => self.vdp.read_control(),
            0x08 | 0x0A | 0x0C | 0x0E => self.vdp.read_hv_counter(),
            _ => 0xFFFF,
        }
    }

    pub fn write_vdp16(&mut self, addr: u32, val: u16) {
        self.write_vdp16_deferred_dma(addr, val);
        if self.vdp.pending_68k_dma.is_some() {
            self.execute_pending_vdp_dma();
        }
    }

    /// Writes a 16-bit word to the VDP / PSG range without immediately executing any triggered
    /// 68k → VDP DMA, leaving `self.vdp.pending_68k_dma` for wrapper buses (e.g. `sys-32x`) to
    /// pump via [`Self::execute_pending_vdp_dma_with`].
    pub fn write_vdp16_deferred_dma(&mut self, addr: u32, val: u16) {
        match addr & 0x1E {
            0x00 | 0x02 => {
                self.vdp.write_data(val);
            }
            0x04 | 0x06 => {
                self.vdp.write_control(val);
            }
            0x10 | 0x12 | 0x14 | 0x16 => {
                self.catch_up_audio();
                self.audio.write_psg(val as u8);
            }
            _ => {}
        }
    }

    /// Writes an 8-bit value to the VDP / PSG range (honoring MD odd-byte PSG strobing and VDP
    /// byte duplication) without immediately pumping any triggered 68k → VDP DMA.
    pub fn write_vdp8_deferred_dma(&mut self, addr: u32, val: u8) {
        let sub = addr & 0x1F;
        if matches!(sub, 0x11 | 0x13 | 0x15 | 0x17) {
            self.catch_up_audio();
            self.audio.write_psg(val);
        } else if !matches!(sub, 0x10 | 0x12 | 0x14 | 0x16) {
            let w = u16::from_be_bytes([val, val]);
            self.write_vdp16_deferred_dma(addr & !1, w);
        }
    }
}

impl BusM68k for MdBus {
    #[inline]
    fn read8(&mut self, addr: u32) -> u8 {
        let a = addr & 0x00FF_FFFF;
        let val = match a {
            0x00_0000..=0x3F_FFFF => self.cart.as_ref().map_or(0xFF, |c| c.read8(a)),
            0xE0_0000..=0xFF_FFFF => self.wram[(a as usize) & (MD_WRAM_BYTES - 1)],
            0xA0_0000..=0xA0_FFFF => self.read_z80_space_from_68k(a),
            0xA1_0000..=0xA1_5FFF => {
                let w = self.read_io_ctrl16(a & !1);
                if (a & 1) == 0 {
                    (w >> 8) as u8
                } else {
                    w as u8
                }
            }
            _ if Self::is_vdp_addr(a) => {
                let w = self.read_vdp16(a & !1);
                if (a & 1) == 0 {
                    (w >> 8) as u8
                } else {
                    w as u8
                }
            }
            _ => 0xFF,
        };
        if self.track_mem_access {
            self.step_mem_accesses.push((0, a, u32::from(val), false));
        }
        val
    }

    #[inline]
    fn read16(&mut self, addr: u32) -> u16 {
        let a = addr & 0x00FF_FFFE;
        let val = match a {
            0x00_0000..=0x3F_FFFF => self.cart.as_ref().map_or(0xFFFF, |c| c.read16(a)),
            0xE0_0000..=0xFF_FFFF => {
                let off = (a as usize) & (MD_WRAM_BYTES - 2);
                u16::from_be_bytes([self.wram[off], self.wram[off + 1]])
            }
            0xA0_0000..=0xA0_FFFF => {
                let b = self.read_z80_space_from_68k(a);
                u16::from_be_bytes([b, b])
            }
            0xA1_0000..=0xA1_5FFF => self.read_io_ctrl16(a),
            _ if Self::is_vdp_addr(a) => self.read_vdp16(a),
            _ => 0xFFFF,
        };
        if self.track_mem_access {
            self.step_mem_accesses.push((0, a, u32::from(val), false));
        }
        val
    }

    #[inline]
    fn write8(&mut self, addr: u32, val: u8) {
        let a = addr & 0x00FF_FFFF;
        if self.track_mem_access {
            self.step_mem_accesses.push((0, a, u32::from(val), true));
        }
        match a {
            0xE0_0000..=0xFF_FFFF => {
                let off = (a as usize) & (MD_WRAM_BYTES - 1);
                self.wram[off] = val;
                self.dirty_pages.mark_addr_dirty(off as u32);
            }
            0x00_0000..=0x3F_FFFF => {
                if let Some(cart) = self.cart.as_mut() {
                    cart.write8(a, val);
                }
            }
            0xA0_0000..=0xA0_FFFF => self.write_z80_space_from_68k(a, val),
            0xA1_0000..=0xA1_5FFF => self.write_io_ctrl8(a, val),
            _ if Self::is_vdp_addr(a) => {
                let sub = a & 0x1F;
                if matches!(sub, 0x11 | 0x13 | 0x15 | 0x17) {
                    self.catch_up_audio();
                    self.audio.write_psg(val);
                } else if matches!(sub, 0x10 | 0x12 | 0x14 | 0x16) {
                    // Even byte writes to PSG ($C00010/$12/$14/$16) do not strobe /LDS on MD.
                } else {
                    // 8-bit writes to VDP data/control ports duplicate byte into both halves.
                    let w = u16::from_be_bytes([val, val]);
                    self.write_vdp16(a & !1, w);
                }
            }
            _ => {}
        }
    }

    #[inline]
    fn write16(&mut self, addr: u32, val: u16) {
        let a = addr & 0x00FF_FFFE;
        if self.track_mem_access {
            self.step_mem_accesses.push((0, a, u32::from(val), true));
        }
        match a {
            0xE0_0000..=0xFF_FFFF => {
                let off = (a as usize) & (MD_WRAM_BYTES - 2);
                let [hi, lo] = val.to_be_bytes();
                self.wram[off] = hi;
                self.wram[off + 1] = lo;
                self.dirty_pages.mark_addr_dirty(off as u32);
            }
            0x00_0000..=0x3F_FFFF => {
                if let Some(cart) = self.cart.as_mut() {
                    cart.write16(a, val);
                }
            }
            0xA0_0000..=0xA0_FFFF => {
                // Hardware quirk: 16-bit write to Z80 space writes ONLY the high byte to `addr`.
                self.write_z80_space_from_68k(a, (val >> 8) as u8);
            }
            0xA1_0000..=0xA1_5FFF => self.write_io_ctrl16(a, val),
            _ if Self::is_vdp_addr(a) => self.write_vdp16(a, val),
            _ => {}
        }
    }

    fn peek8(&self, addr: u32) -> u8 {
        let a = addr & 0x00FF_FFFF;
        match a {
            0x00_0000..=0x3F_FFFF => self.cart.as_ref().map_or(0xFF, |c| c.read8(a)),
            0xE0_0000..=0xFF_FFFF => self.wram[(a as usize) & (MD_WRAM_BYTES - 1)],
            0xA0_0000..=0xA0_3FFF => self.z80_ram[(a as usize) & (MD_Z80_RAM_BYTES - 1)],
            0xA0_4000..=0xA0_5FFF => self.audio.read_ym2612_status(),
            0xA1_0000..=0xA1_001F => {
                let reg_idx = ((a >> 1) & 0x0F) as u8;
                self.input.read_reg_with_expansion(
                    reg_idx,
                    self.effective_region,
                    self.expansion_attached,
                )
            }
            0xA1_1100..=0xA1_11FF => {
                if (a & 1) == 0 {
                    u8::from(!self.m68k_owns_z80_bus())
                } else {
                    0x00
                }
            }
            0xA1_1200..=0xA1_12FF => {
                if (a & 1) == 0 {
                    u8::from(!self.z80_reset)
                } else {
                    0x00
                }
            }
            0xA1_5000..=0xA1_500F => {
                let w = self
                    .cart
                    .as_ref()
                    .and_then(|c| c.svp.as_ref())
                    .map_or(0x0000, |svp| svp.peek_comm16(a & !1));
                if (a & 1) == 0 {
                    (w >> 8) as u8
                } else {
                    w as u8
                }
            }
            _ if Self::is_vdp_addr(a) => {
                let w = match a & 0x1E {
                    0x00 | 0x02 => self.vdp.read_buffer,
                    0x04 | 0x06 => self.vdp.peek_control(),
                    0x08 | 0x0A | 0x0C | 0x0E => self.vdp.read_hv_counter(),
                    _ => 0xFFFF,
                };
                if (a & 1) == 0 {
                    (w >> 8) as u8
                } else {
                    w as u8
                }
            }
            _ => 0xFF,
        }
    }

    #[inline]
    fn irq_level(&self) -> u8 {
        if self.vdp.vint_irq_asserted() {
            6
        } else if self.vdp.hint_irq_asserted() {
            4
        } else if self.input.ext_irq_pending && self.vdp.ext_irq_enabled() {
            2
        } else {
            0
        }
    }

    #[inline]
    fn ack_irq(&mut self, level: u8) -> Option<u8> {
        match level {
            6 => {
                self.vdp.vint_pending = false;
                self.vdp.vint_flag = false;
            }
            4 => self.vdp.hint_pending = false,
            2 => self.input.ext_irq_pending = false,
            _ => {}
        }
        None // Standard Mega Drive autovectored interrupts (vectors 26, 28, 30)
    }

    /// Mega Drive hardware `TAS` quirk: bus-lock write-back is suppressed for memory `TAS <ea>`.
    #[inline]
    fn tas_allows_write(&self) -> bool {
        false
    }

    #[inline]
    fn should_yield(&self) -> bool {
        self.dma_stall_master_cycles > 0
    }

    #[inline]
    fn on_cycles(&mut self, cycles: u32) {
        let master = cycles.saturating_mul(MD_M68K_CLOCK_DIV);
        self.line_master_offset = self.line_master_offset.saturating_add(master);
        self.vdp.line_master_pos = self.line_master_offset.min(3419) as u16;
    }
}

/// Zero-cost mutable borrow view adapting [`MdBus`] to [`BusZ80`] for the Sound Sub-CPU.
pub struct Z80BusView<'a> {
    pub bus: &'a mut MdBus,
}

impl Z80BusView<'_> {
    #[inline]
    fn banked_68k_addr(&self, zaddr: u16) -> u32 {
        (u32::from(self.bus.z80_bank & 0x01FF) << 15) | u32::from(zaddr & 0x7FFF)
    }
}

impl BusZ80 for Z80BusView<'_> {
    #[inline]
    fn read_mem(&mut self, addr: u16) -> u8 {
        let val = match addr {
            0x0000..=0x3FFF => self.bus.z80_ram[usize::from(addr) & (MD_Z80_RAM_BYTES - 1)],
            0x4000..=0x5FFF => {
                self.bus.catch_up_audio();
                self.bus.audio.read_ym2612_status()
            }
            0x8000..=0xFFFF => {
                let m68k_addr = self.banked_68k_addr(addr);
                // Prevent Z80 from recursively accessing its own `$A00000..$A0FFFF` space.
                if (0xA0_0000..=0xA0_FFFF).contains(&m68k_addr) {
                    0xFF
                } else {
                    self.bus.read8(m68k_addr)
                }
            }
            _ => 0xFF,
        };
        if self.bus.track_mem_access {
            self.bus
                .step_mem_accesses
                .push((1, u32::from(addr), u32::from(val), false));
        }
        val
    }

    #[inline]
    fn write_mem(&mut self, addr: u16, val: u8) {
        if self.bus.track_mem_access {
            self.bus
                .step_mem_accesses
                .push((1, u32::from(addr), u32::from(val), true));
        }
        match addr {
            0x0000..=0x3FFF => {
                self.bus.z80_ram[usize::from(addr) & (MD_Z80_RAM_BYTES - 1)] = val;
            }
            0x4000..=0x5FFF => {
                self.bus.catch_up_audio();
                self.bus.audio.write_ym2612((addr & 3) as u8, val);
            }
            0x6000..=0x60FF => {
                self.bus.write_z80_bank(val);
            }
            0x7F11 | 0x7F13 | 0x7F15 | 0x7F17 => {
                self.bus.catch_up_audio();
                self.bus.audio.write_psg(val);
            }
            0x8000..=0xFFFF => {
                let m68k_addr = self.banked_68k_addr(addr);
                if !(0xA0_0000..=0xA0_FFFF).contains(&m68k_addr) {
                    self.bus.write8(m68k_addr, val);
                }
            }
            _ => {}
        }
    }

    fn peek_mem(&self, addr: u16) -> u8 {
        match addr {
            0x0000..=0x3FFF => self.bus.z80_ram[usize::from(addr) & (MD_Z80_RAM_BYTES - 1)],
            0x4000..=0x5FFF => self.bus.audio.read_ym2612_status(),
            0x8000..=0xFFFF => {
                let m68k_addr = self.banked_68k_addr(addr);
                if (0xA0_0000..=0xA0_FFFF).contains(&m68k_addr) {
                    0xFF
                } else {
                    self.bus.peek8(m68k_addr)
                }
            }
            _ => 0xFF,
        }
    }

    #[inline]
    fn read_io(&mut self, _port: u16) -> u8 {
        0xFF
    }

    #[inline]
    fn write_io(&mut self, _port: u16, _val: u8) {}
}

/// Side-effect-free immutable borrow view for Z80 disassembly in [`crate::debug`].
pub struct Z80PeekBus<'a> {
    pub bus: &'a MdBus,
}

impl BusZ80 for Z80PeekBus<'_> {
    fn read_mem(&mut self, addr: u16) -> u8 {
        self.peek_mem(addr)
    }

    fn write_mem(&mut self, _addr: u16, _val: u8) {}

    fn peek_mem(&self, addr: u16) -> u8 {
        match addr {
            0x0000..=0x3FFF => self.bus.z80_ram[usize::from(addr) & (MD_Z80_RAM_BYTES - 1)],
            0x4000..=0x5FFF => self.bus.audio.read_ym2612_status(),
            0x8000..=0xFFFF => {
                let m68k_addr =
                    (u32::from(self.bus.z80_bank & 0x01FF) << 15) | u32::from(addr & 0x7FFF);
                if (0xA0_0000..=0xA0_FFFF).contains(&m68k_addr) {
                    0xFF
                } else {
                    self.bus.peek8(m68k_addr)
                }
            }
            _ => 0xFF,
        }
    }

    fn read_io(&mut self, _port: u16) -> u8 {
        0xFF
    }

    fn write_io(&mut self, _port: u16, _val: u8) {}
}

// ============================================================================
// Zero-Overhead Expansion Bus Hooks (for `sys-mcd` Sega Mega-CD Reuse)
// ============================================================================

/// Zero-overhead static expansion-port hook for Mega Drive add-ons (such as Sega Mega-CD
/// `sys-mcd`), enabling monomorphized interception of `$000000..=$3FFFFF` (BIOS / PRG-RAM /
/// Word RAM overlay), `$400000..=$7FFFFF` (BRAM Cart / Cart Boot), `$A12000..=$A1203F`
/// (Gate Array registers), and 68k → VDP DMA sources without dynamic dispatch or overhead on
/// base `MdBus` / `wasmulator-md.wasm`.
pub trait MdExpansionBus {
    /// Returns `true` when 24-bit masked 68000 address `addr` is handled by the expansion unit.
    ///
    /// Default covers `$000000..=$3FFFFF` (BIOS/PRG-RAM/Word-RAM) and `$A12000..=$A1203F`
    /// (Mega-CD Gate Array registers). Override to also claim `$400000..=$7FFFFF` (BRAM Cart).
    #[inline]
    fn handles_m68k_addr(&self, addr: u32) -> bool {
        MdBus::is_expansion_rom_addr(addr) || MdBus::is_mcd_gate_array_addr(addr)
    }

    /// 8-bit 68000 read from an expansion-owned address.
    fn read_expansion8(&mut self, addr: u32) -> u8;

    /// 16-bit big-endian 68000 read from an expansion-owned address.
    fn read_expansion16(&mut self, addr: u32) -> u16;

    /// 8-bit 68000 write to an expansion-owned address.
    fn write_expansion8(&mut self, addr: u32, val: u8);

    /// 16-bit big-endian 68000 write to an expansion-owned address.
    fn write_expansion16(&mut self, addr: u32, val: u16);

    /// Side-effect-free 8-bit peek for debugger memory inspection & disassembly.
    fn peek_expansion8(&self, addr: u32) -> u8;

    /// Side-effect-safe 16-bit read used as a 68k → VDP DMA source (e.g. Mega-CD Word RAM
    /// `$200000..=$23FFFF`, PRG-RAM `$020000..=$03FFFF`, or BIOS `$000000..=$01FFFF`).
    /// Return `None` to fall back to `MdBus` (68k WRAM / Z80 RAM / Cartridge).
    #[inline]
    fn read_vdp_dma16(&self, _addr: u32) -> Option<u16> {
        None
    }

    /// Returns `true` when a 68k → VDP DMA starting at `src_addr` incurs a 1-word pipeline
    /// latency (authentic Mega-CD Word RAM `$200000..=$23FFFF` VDP DMA hardware quirk).
    #[inline]
    fn vdp_dma_one_word_delay(&self, _src_addr: u32) -> bool {
        false
    }

    /// Optional hook invoked right before `MdBus` catches up YM2612/PSG audio on an audio
    /// register write/read, allowing add-ons to latch current external stereo levels.
    #[inline]
    fn before_md_audio_catch_up(&mut self, _audio: &mut MdAudio) {}

    /// Optional callback invoked when the Main 68000 writes to Z80 Sound RAM (`$A00000..=$A03FFF`)
    /// so composite engines can track Z80 dirty pages for Rewind.
    #[inline]
    fn on_z80_ram_write(&mut self, _z80_offset: u16) {}

    /// Optional Main 68000 IRQ level override (default returns `md_level` unchanged).
    #[inline]
    fn override_m68k_irq_level(&self, md_level: u8) -> u8 {
        md_level
    }

    /// Optional Main 68000 IRQ acknowledge hook; return `Some(vec)` to supply a custom vector,
    /// or `None` to proceed with standard `MdBus::ack_irq`.
    #[inline]
    fn on_m68k_ack_irq(&mut self, _level: u8) -> Option<u8> {
        None
    }

    /// Optional early-yield signal for tight Main↔Sub CPU synchronization (e.g. Gate Array COMM).
    #[inline]
    fn should_yield_m68k(&self) -> bool {
        false
    }
}

/// Zero-overhead monomorphized [`BusM68k`] adapter pairing [`MdBus`] with an [`MdExpansionBus`].
pub struct MdExpandedBus<'a, E: MdExpansionBus> {
    pub md: &'a mut MdBus,
    pub exp: &'a mut E,
}

impl<'a, E: MdExpansionBus> MdExpandedBus<'a, E> {
    #[inline]
    pub fn new(md: &'a mut MdBus, exp: &'a mut E) -> Self {
        Self { md, exp }
    }

    #[inline]
    fn pump_pending_vdp_dma(&mut self) {
        if let Some(dma) = self.md.pending_vdp_dma() {
            let delay = self.exp.vdp_dma_one_word_delay(dma.src_addr);
            let exp = &*self.exp;
            self.md
                .execute_pending_vdp_dma_with_delay(delay, |src| exp.read_vdp_dma16(src));
        }
    }
}

impl<E: MdExpansionBus> BusM68k for MdExpandedBus<'_, E> {
    #[inline]
    fn read8(&mut self, addr: u32) -> u8 {
        let a = addr & 0x00FF_FFFF;
        if self.exp.handles_m68k_addr(a) {
            let val = self.exp.read_expansion8(a);
            if self.md.track_mem_access {
                self.md
                    .step_mem_accesses
                    .push((0, a, u32::from(val), false));
            }
            return val;
        }
        if (0xA0_4000..=0xA0_5FFF).contains(&a) {
            self.exp.before_md_audio_catch_up(&mut self.md.audio);
        }
        self.md.read_m68k_8(a)
    }

    #[inline]
    fn read16(&mut self, addr: u32) -> u16 {
        let a = addr & 0x00FF_FFFE;
        if self.exp.handles_m68k_addr(a) {
            let val = self.exp.read_expansion16(a);
            if self.md.track_mem_access {
                self.md
                    .step_mem_accesses
                    .push((0, a, u32::from(val), false));
            }
            return val;
        }
        if (0xA0_4000..=0xA0_5FFF).contains(&a) {
            self.exp.before_md_audio_catch_up(&mut self.md.audio);
        }
        self.md.read_m68k_16(a)
    }

    #[inline]
    fn write8(&mut self, addr: u32, val: u8) {
        let a = addr & 0x00FF_FFFF;
        if self.exp.handles_m68k_addr(a) {
            if self.md.track_mem_access {
                self.md.step_mem_accesses.push((0, a, u32::from(val), true));
            }
            self.exp.write_expansion8(a, val);
            return;
        }
        if MdBus::is_vdp_addr(a) {
            if self.md.track_mem_access {
                self.md.step_mem_accesses.push((0, a, u32::from(val), true));
            }
            self.exp.before_md_audio_catch_up(&mut self.md.audio);
            self.md.write_vdp8_deferred_dma(a, val);
            self.pump_pending_vdp_dma();
            return;
        }
        if (0xA0_0000..=0xA0_3FFF).contains(&a) && self.md.m68k_owns_z80_bus() {
            self.exp
                .on_z80_ram_write((a & ((MD_Z80_RAM_BYTES as u32) - 1)) as u16);
        } else if (0xA0_4000..=0xA0_7FFF).contains(&a) || (0xA1_1200..=0xA1_12FF).contains(&a) {
            self.exp.before_md_audio_catch_up(&mut self.md.audio);
        }
        self.md.write_m68k_8(a, val);
    }

    #[inline]
    fn write16(&mut self, addr: u32, val: u16) {
        let a = addr & 0x00FF_FFFE;
        if self.exp.handles_m68k_addr(a) {
            if self.md.track_mem_access {
                self.md.step_mem_accesses.push((0, a, u32::from(val), true));
            }
            self.exp.write_expansion16(a, val);
            return;
        }
        if MdBus::is_vdp_addr(a) {
            if self.md.track_mem_access {
                self.md.step_mem_accesses.push((0, a, u32::from(val), true));
            }
            self.exp.before_md_audio_catch_up(&mut self.md.audio);
            self.md.write_vdp16_deferred_dma(a, val);
            self.pump_pending_vdp_dma();
            return;
        }
        if (0xA0_0000..=0xA0_3FFF).contains(&a) && self.md.m68k_owns_z80_bus() {
            self.exp
                .on_z80_ram_write((a & ((MD_Z80_RAM_BYTES as u32) - 1)) as u16);
        } else if (0xA0_4000..=0xA0_7FFF).contains(&a) || (0xA1_1200..=0xA1_12FF).contains(&a) {
            self.exp.before_md_audio_catch_up(&mut self.md.audio);
        }
        self.md.write_m68k_16(a, val);
    }

    #[inline]
    fn peek8(&self, addr: u32) -> u8 {
        let a = addr & 0x00FF_FFFF;
        if self.exp.handles_m68k_addr(a) {
            self.exp.peek_expansion8(a)
        } else {
            self.md.peek_m68k_8(a)
        }
    }

    #[inline]
    fn irq_level(&self) -> u8 {
        self.exp.override_m68k_irq_level(self.md.m68k_irq_level())
    }

    #[inline]
    fn ack_irq(&mut self, level: u8) -> Option<u8> {
        if let Some(vec) = self.exp.on_m68k_ack_irq(level) {
            return Some(vec);
        }
        self.md.m68k_ack_irq(level)
    }

    /// Authentic Mega Drive / Mega-CD Main 68000 `TAS` bus-lock write-suppress quirk.
    #[inline]
    fn tas_allows_write(&self) -> bool {
        false
    }

    #[inline]
    fn should_yield(&self) -> bool {
        self.md.dma_stall_master_cycles > 0 || self.exp.should_yield_m68k()
    }

    #[inline]
    fn on_cycles(&mut self, cycles: u32) {
        <MdBus as BusM68k>::on_cycles(self.md, cycles);
    }
}

/// Side-effect-free immutable [`BusM68k`] view over [`MdBus`] + [`MdExpansionBus`] for disassembly.
pub struct MdExpandedPeekBus<'a, E: MdExpansionBus> {
    pub md: &'a MdBus,
    pub exp: &'a E,
}

impl<E: MdExpansionBus> BusM68k for MdExpandedPeekBus<'_, E> {
    #[inline]
    fn read8(&mut self, addr: u32) -> u8 {
        self.peek8(addr)
    }

    #[inline]
    fn read16(&mut self, addr: u32) -> u16 {
        let a = addr & 0x00FF_FFFE;
        u16::from_be_bytes([self.peek8(a), self.peek8(a.wrapping_add(1))])
    }

    #[inline]
    fn write8(&mut self, _addr: u32, _val: u8) {}

    #[inline]
    fn write16(&mut self, _addr: u32, _val: u16) {}

    #[inline]
    fn peek8(&self, addr: u32) -> u8 {
        let a = addr & 0x00FF_FFFF;
        if self.exp.handles_m68k_addr(a) {
            self.exp.peek_expansion8(a)
        } else {
            self.md.peek_m68k_8(a)
        }
    }
}

/// Zero-overhead [`BusZ80`] adapter routing Z80 banked `$8000..=$FFFF` reads/writes through
/// [`MdExpandedBus`] (reaching Mega-CD Word RAM, PRG-RAM, and BIOS seamlessly).
pub struct MdExpandedZ80BusView<'a, E: MdExpansionBus> {
    pub md: &'a mut MdBus,
    pub exp: &'a mut E,
}

impl<E: MdExpansionBus> BusZ80 for MdExpandedZ80BusView<'_, E> {
    #[inline]
    fn read_mem(&mut self, addr: u16) -> u8 {
        if (0x4000..=0x5FFF).contains(&addr) {
            self.exp.before_md_audio_catch_up(&mut self.md.audio);
        }
        let val = if let Some(local) = self.md.read_z80_local(addr) {
            local
        } else {
            let m68k_addr = self.md.z80_banked_68k_addr(addr);
            if (0xA0_0000..=0xA0_FFFF).contains(&m68k_addr) {
                0xFF
            } else {
                let mut view = MdExpandedBus::new(self.md, self.exp);
                view.read8(m68k_addr)
            }
        };
        if self.md.track_mem_access {
            self.md
                .step_mem_accesses
                .push((1, u32::from(addr), u32::from(val), false));
        }
        val
    }

    #[inline]
    fn write_mem(&mut self, addr: u16, val: u8) {
        if self.md.track_mem_access {
            self.md
                .step_mem_accesses
                .push((1, u32::from(addr), u32::from(val), true));
        }
        if addr <= 0x3FFF {
            self.exp
                .on_z80_ram_write(addr & ((MD_Z80_RAM_BYTES as u16) - 1));
        } else if (0x4000..=0x5FFF).contains(&addr)
            || matches!(addr, 0x7F11 | 0x7F13 | 0x7F15 | 0x7F17)
        {
            self.exp.before_md_audio_catch_up(&mut self.md.audio);
        }
        if !self.md.write_z80_local(addr, val) {
            let m68k_addr = self.md.z80_banked_68k_addr(addr);
            if !(0xA0_0000..=0xA0_FFFF).contains(&m68k_addr) {
                let mut view = MdExpandedBus::new(self.md, self.exp);
                view.write8(m68k_addr, val);
            }
        }
    }

    #[inline]
    fn peek_mem(&self, addr: u16) -> u8 {
        if let Some(local) = self.md.peek_z80_local(addr) {
            local
        } else {
            let m68k_addr = self.md.z80_banked_68k_addr(addr);
            if (0xA0_0000..=0xA0_FFFF).contains(&m68k_addr) {
                0xFF
            } else if self.exp.handles_m68k_addr(m68k_addr) {
                self.exp.peek_expansion8(m68k_addr)
            } else {
                self.md.peek_m68k_8(m68k_addr)
            }
        }
    }

    #[inline]
    fn read_io(&mut self, _port: u16) -> u8 {
        0xFF
    }

    #[inline]
    fn write_io(&mut self, _port: u16, _val: u8) {}
}

/// Side-effect-free immutable [`BusZ80`] view over [`MdBus`] + [`MdExpansionBus`] for disassembly.
pub struct MdExpandedZ80PeekBus<'a, E: MdExpansionBus> {
    pub md: &'a MdBus,
    pub exp: &'a E,
}

impl<E: MdExpansionBus> BusZ80 for MdExpandedZ80PeekBus<'_, E> {
    #[inline]
    fn read_mem(&mut self, addr: u16) -> u8 {
        self.peek_mem(addr)
    }

    #[inline]
    fn write_mem(&mut self, _addr: u16, _val: u8) {}

    #[inline]
    fn peek_mem(&self, addr: u16) -> u8 {
        if let Some(local) = self.md.peek_z80_local(addr) {
            local
        } else {
            let m68k_addr = self.md.z80_banked_68k_addr(addr);
            if (0xA0_0000..=0xA0_FFFF).contains(&m68k_addr) {
                0xFF
            } else if self.exp.handles_m68k_addr(m68k_addr) {
                self.exp.peek_expansion8(m68k_addr)
            } else {
                self.md.peek_m68k_8(m68k_addr)
            }
        }
    }

    #[inline]
    fn read_io(&mut self, _port: u16) -> u8 {
        0xFF
    }

    #[inline]
    fn write_io(&mut self, _port: u16, _val: u8) {}
}
