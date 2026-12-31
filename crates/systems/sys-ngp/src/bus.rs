// SPDX-License-Identifier: MIT
//! 24-bit Toshiba TLCS-900/H system bus (`NgpBus`) and shared 16-bit Zilog Z80A sound bus
//! (`Z80BusView` / `Z80PeekBus`) for SNK Neo Geo Pocket / Color:
//! - `$000000..=$0000FF`: TMP95C061 internal SFRs + NGP System I/O (`$50..$57` serial loopback,
//!   `$90..$97` RTC, `$A0/$A1` T6W28 direct, `$A2/$A3` Dual 8-bit PCM DACs, `$B0` 1P controls
//!   active-HIGH, `$B1` power/sub-battery, `$B8/$B9` sound/Z80 enable `0x55`/`0xAA`, `$BA` Z80
//!   NMI trigger, `$BC` TLCS↔Z80 command latch).
//! - `$004000..=$006FFF`: `12 KiB` Main RAM with 4 KiB `DirtyPageBitset` write-watch tracking.
//! - `$007000..=$007FFF`: `4 KiB` Shared Sound RAM (also mapped at Z80 `$0000..=$0FFF`).
//! - `$008000..=$00BFFF`: K1GE/K2GE PPU registers, Sprite RAM, Planes 1/2, Char RAM, Palettes.
//! - `$200000..=$3FFFFF` (`CS0`) & `$800000..=$9FFFFF` (`CS1`): Cartridge ROM + Flash FSM.
//! - `$FF0000..=$FFFFFF`: `64 KiB` BIOS ROM (Clean-Room HLE BIOS default or optional BYO `ngp-bios`).

use alloc::boxed::Box;
use alloc::vec::Vec;
use wasmulator_core_api::{BlockStorage, CoreError};
use wasmulator_cpu_tlcs900h::{Tlcs900hBus, ADDR_MASK};
use wasmulator_cpu_z80::BusZ80;
use wasmulator_runtime::DirtyPageBitset;

use crate::audio::NgpAudio;
use crate::flash::NgpCartridge;
use crate::hle_bios::{build_clean_room_hle_bios, ram_user_vector_for_irq, HLE_RETI_STUB_ADDR};
use crate::ppu::NgpPpu;
use crate::profile::{
    NgpBiosMode, NgpConfig, NgpEffectiveModel, NgpModel, NGP_MAIN_RAM_BYTES, NGP_Z80_RAM_BYTES,
};
use crate::rtc::NgpRtc;

/// Fixed size of the clean-room serial loopback FIFO used by `VECT_COM*` and `$50` (`SC0BUF`).
pub const COM_LOOPBACK_CAPACITY: usize = 256;

/// Complete SNK Neo Geo Pocket / Color system bus bridging TLCS-900/H, Z80A, K1GE/K2GE, T6W28 +
/// Dual DACs, Toshiba/AMD Flash Cartridge, RTC, and Clean-Room HLE / BYO BIOS.
pub struct NgpBus {
    pub config: NgpConfig,
    /// `12 KiB` Main Work RAM (`$004000..=$006FFF`), 4 KiB dirty-page tracked.
    pub main_ram: [u8; NGP_MAIN_RAM_BYTES],
    /// `4 KiB` Shared Sound RAM (`$007000..=$007FFF` on TLCS-900/H, `$0000..=$0FFF` on Z80A).
    pub z80_ram: [u8; NGP_Z80_RAM_BYTES],
    /// K1GE / K2GE `160 × 152` scanline PPU (`$008000..=$00BFFF`).
    pub ppu: NgpPpu,
    /// Toshiba T6W28 stereo PSG + Dual 8-bit PCM DACs + 48 kHz `DrcResampler`.
    pub audio: NgpAudio,
    /// Mounted cartridge (`CS0` + `CS1` Flash chips + sparse save overlay).
    pub cart: NgpCartridge,
    /// Optional writable Slot 1 persistent Flash storage backend.
    pub flash_storage: Option<Box<dyn BlockStorage>>,
    /// Deterministic calendar RTC (`$000090..=$000097`).
    pub rtc: NgpRtc,

    /// Clean-room 64 KiB HLE BIOS ROM image (`$FF0000..=$FFFFFF`).
    pub hle_bios: Vec<u8>,
    /// Optional local user-supplied BYO `ngp-bios` (`64 KiB`).
    pub byo_bios: Option<Vec<u8>>,

    /// Generic `$00..=$FF` I/O register latches for unallocated TMP95C061/system offsets.
    pub io_regs: [u8; 256],
    /// Latched 1P active-HIGH controller bits (`$0000B0`, bits `0..=6`).
    pub input_bits: u8,
    /// Latched raw value written to `$B8` (`0x55` = sound chip on, `0xAA` = off).
    pub sound_enable_latch: u8,
    /// Latched raw value written to `$B9` (`0x55` = Z80 running, `0xAA` = halted/reset).
    pub z80_enable_latch: u8,
    /// Whether the Zilog Z80A sound CPU is currently active (`$B9 == 0x55`).
    pub z80_enabled: bool,
    /// Pending Z80 hardware reset requested on `$B9` off->on or on->off transition.
    pub z80_reset_pending: bool,
    /// Pending Z80 NMI pulse triggered by TLCS-900/H write to `$0000BA`.
    pub z80_nmi_pending: bool,
    /// Pending TLCS-900/H `INT5` pulse triggered by Z80 write to `$C000`.
    pub z80_irq_to_tlcs: bool,
    /// Bidirectional 8-bit TLCS-900/H (`$BC`) ↔ Z80 (`$8000`) communication latch.
    pub comm_byte: u8,
    /// Pending Clean-Room HLE BIOS SWI trap (`0` = none, `1` = `SWI 1`, `2` = `$FFFE00` direct call).
    pub hle_trap_pending: u8,
    /// Watchdog reset request raised by `Tlcs900hBus::on_watchdog_reset`.
    pub watchdog_reset_pending: bool,
    /// Set by `VECT_SHUTDOWN` or power-off write to `$B3`.
    pub shutdown_requested: bool,
    /// Saved `VECT_CLOCKGEARSET` auto-speedup flag (`RC3`).
    pub clock_gear_speedup: u8,

    /// Clean-room local serial loopback ring buffer (`VECT_COM*` & `$50` `SC0BUF`).
    pub com_buf: [u8; COM_LOOPBACK_CAPACITY],
    pub com_head: u16,
    pub com_len: u16,

    /// 4 KiB write-watch bitset for `main_ram` (`3` pages -> 1 `u64` word) powering Rewind.
    pub dirty_pages: DirtyPageBitset,

    /// Debug-only memory access tracer (disabled in `run_frame` hot path).
    pub track_mem_access: bool,
    pub step_mem_accesses: Vec<(u8, u32, u32, bool)>,
}

impl NgpBus {
    /// Constructs a new [`NgpBus`] initialized with Clean-Room HLE BIOS and the given [`NgpConfig`].
    pub fn new(config: NgpConfig) -> Self {
        let eff = resolve_effective_model(config.model, false);
        Self {
            config,
            main_ram: [0; NGP_MAIN_RAM_BYTES],
            z80_ram: [0; NGP_Z80_RAM_BYTES],
            ppu: NgpPpu::new(eff, config.lcd_color_correction, config.mono_palette),
            audio: NgpAudio::new(),
            cart: NgpCartridge::empty(),
            flash_storage: None,
            rtc: NgpRtc::new(),
            hle_bios: build_clean_room_hle_bios(),
            byo_bios: None,
            io_regs: [0; 256],
            input_bits: 0,
            sound_enable_latch: 0xAA,
            z80_enable_latch: 0xAA,
            z80_enabled: false,
            z80_reset_pending: false,
            z80_nmi_pending: false,
            z80_irq_to_tlcs: false,
            comm_byte: 0,
            hle_trap_pending: 0,
            watchdog_reset_pending: false,
            shutdown_requested: false,
            clock_gear_speedup: 0,
            com_buf: [0; COM_LOOPBACK_CAPACITY],
            com_head: 0,
            com_len: 0,
            dirty_pages: DirtyPageBitset::for_byte_len(NGP_MAIN_RAM_BYTES),
            track_mem_access: false,
            step_mem_accesses: Vec::new(),
        }
    }

    /// Resolves the active hardware silicon model (`Mono` K1GE vs `Color` K2GE) from [`NgpConfig`]
    /// and the mounted cartridge header byte `$23` (`0x10` = Color).
    #[inline]
    pub const fn effective_model(&self) -> NgpEffectiveModel {
        resolve_effective_model(
            self.config.model,
            self.cart.is_loaded() && self.cart.header.is_color_cart(),
        )
    }

    /// Returns `true` when Clean-Room HLE BIOS is active (`bios_mode == Hle` or no BYO `ngp-bios` mounted).
    #[inline]
    pub const fn hle_active(&self) -> bool {
        match self.config.bios_mode {
            NgpBiosMode::Hle => true,
            NgpBiosMode::Auto | NgpBiosMode::Bios => self.byo_bios.is_none(),
        }
    }

    /// Returns the active 64 KiB BIOS ROM slice (`byo_bios` when mounted and enabled, else `hle_bios`).
    #[inline]
    pub fn active_bios_rom(&self) -> &[u8] {
        if !self.hle_active() {
            if let Some(ref byo) = self.byo_bios {
                return byo;
            }
        }
        &self.hle_bios
    }

    /// Resets RAM, PPU, Audio, Z80 latches, Flash FSM, and loopback serial FIFO.
    pub fn reset_hardware(&mut self, hard: bool) {
        let eff = self.effective_model();
        if hard {
            self.main_ram.fill(0);
            self.z80_ram.fill(0);
            self.rtc.reset();
        }
        self.ppu.lcd_color_correction = self.config.lcd_color_correction;
        self.ppu.mono_palette = self.config.mono_palette;
        self.ppu.reset(eff);
        self.audio.reset();
        self.cart.reset_fsm();
        self.io_regs.fill(0);
        self.sound_enable_latch = 0xAA;
        self.z80_enable_latch = 0xAA;
        self.z80_enabled = false;
        self.z80_reset_pending = true;
        self.z80_nmi_pending = false;
        self.z80_irq_to_tlcs = false;
        self.comm_byte = 0;
        self.hle_trap_pending = 0;
        self.watchdog_reset_pending = false;
        self.shutdown_requested = false;
        self.clock_gear_speedup = 0;
        self.com_loopback_clear();
        self.dirty_pages.mark_all_dirty();
    }

    #[inline]
    pub fn com_loopback_clear(&mut self) {
        self.com_head = 0;
        self.com_len = 0;
    }

    #[inline]
    pub const fn com_loopback_is_empty(&self) -> bool {
        self.com_len == 0
    }

    #[inline]
    pub fn com_loopback_push(&mut self, byte: u8) {
        if usize::from(self.com_len) < COM_LOOPBACK_CAPACITY {
            let tail =
                (usize::from(self.com_head) + usize::from(self.com_len)) % COM_LOOPBACK_CAPACITY;
            self.com_buf[tail] = byte;
            self.com_len += 1;
        }
    }

    #[inline]
    pub fn com_loopback_pop(&mut self) -> Option<u8> {
        if self.com_len == 0 {
            return None;
        }
        let b = self.com_buf[usize::from(self.com_head)];
        self.com_head = ((usize::from(self.com_head) + 1) % COM_LOOPBACK_CAPACITY) as u16;
        self.com_len -= 1;
        Some(b)
    }

    #[inline]
    pub const fn persistent_dirty(&self) -> bool {
        self.cart.is_dirty()
    }

    /// Mounts a writable Slot 1 persistent Flash storage backend and imports any existing sparse save.
    pub fn mount_flash_storage(
        &mut self,
        mut storage: Box<dyn BlockStorage>,
    ) -> Result<(), CoreError> {
        let existing = storage.read_all()?;
        if !existing.is_empty() {
            self.cart.import_sparse_flash(&existing)?;
        }
        self.flash_storage = Some(storage);
        Ok(())
    }

    /// Flushes dirty sparse Flash sectors to Slot 1 storage (auto-growing growable files).
    pub fn flush_persistent_storage(&mut self) -> Result<(), CoreError> {
        if let Some(store) = self.flash_storage.as_mut() {
            self.cart.flush_storage(store.as_mut())?;
        } else {
            self.cart.clear_dirty();
        }
        Ok(())
    }

    #[inline]
    fn record_mem_access(&mut self, cpu_id: u8, addr: u32, val: u8, is_write: bool) {
        if self.track_mem_access {
            self.step_mem_accesses
                .push((cpu_id, addr, u32::from(val), is_write));
        }
    }

    fn read_io_reg(&mut self, offset: u8) -> u8 {
        match offset {
            0x50 => self.com_loopback_pop().unwrap_or(self.io_regs[0x50]),
            0x90..=0x97 => self.rtc.read_reg(offset),
            0xA2 => self.audio.dac_left,
            0xA3 => self.audio.dac_right,
            0xB0 => self.input_bits & 0x7F,
            0xB1 => 0x02, // Power button not pressed (bit 0 = 0), Sub-battery OK (bit 1 = 1)
            0xB8 => self.sound_enable_latch,
            0xB9 => self.z80_enable_latch,
            0xBC => self.comm_byte,
            _ => self.io_regs[usize::from(offset)],
        }
    }

    fn peek_io_reg(&self, offset: u8) -> u8 {
        match offset {
            0x50 => {
                if self.com_len > 0 {
                    self.com_buf[usize::from(self.com_head)]
                } else {
                    self.io_regs[0x50]
                }
            }
            0x90..=0x97 => self.rtc.read_reg(offset),
            0xA2 => self.audio.dac_left,
            0xA3 => self.audio.dac_right,
            0xB0 => self.input_bits & 0x7F,
            0xB1 => 0x02,
            0xB8 => self.sound_enable_latch,
            0xB9 => self.z80_enable_latch,
            0xBC => self.comm_byte,
            _ => self.io_regs[usize::from(offset)],
        }
    }

    fn write_io_reg(&mut self, offset: u8, val: u8) {
        self.io_regs[usize::from(offset)] = val;
        match offset {
            0x50 => self.com_loopback_push(val),
            0x90..=0x97 => self.rtc.write_reg(offset, val),
            0xA0 => self.audio.write_t6w28_right(val),
            0xA1 => self.audio.write_t6w28_left(val),
            0xA2 => self.audio.write_dac_left(val),
            0xA3 => self.audio.write_dac_right(val),
            0xB3 => {
                if (val & 0x04) != 0 {
                    self.shutdown_requested = true;
                }
            }
            0xB8 => {
                self.sound_enable_latch = val;
                if val == 0x55 {
                    self.audio.sound_chip_enabled = true;
                } else if val == 0xAA {
                    self.audio.sound_chip_enabled = false;
                }
            }
            0xB9 => {
                self.z80_enable_latch = val;
                if val == 0x55 {
                    if !self.z80_enabled {
                        self.z80_enabled = true;
                        self.z80_reset_pending = true;
                    }
                } else if val == 0xAA {
                    self.z80_enabled = false;
                    self.z80_reset_pending = true;
                }
            }
            0xBA => {
                self.z80_nmi_pending = true;
            }
            0xBC => {
                self.comm_byte = val;
            }
            _ => {}
        }
    }
}

#[inline]
pub const fn resolve_effective_model(model: NgpModel, cart_is_color: bool) -> NgpEffectiveModel {
    match model {
        NgpModel::Mono => NgpEffectiveModel::Mono,
        NgpModel::Color => NgpEffectiveModel::Color,
        NgpModel::Auto => {
            if cart_is_color {
                NgpEffectiveModel::Color
            } else {
                NgpEffectiveModel::Mono
            }
        }
    }
}

impl Tlcs900hBus for NgpBus {
    #[inline]
    fn read8(&mut self, addr: u32) -> u8 {
        let a = addr & ADDR_MASK;
        let val = match a {
            0x0000_0000..=0x0000_00FF => self.read_io_reg(a as u8),
            0x0000_4000..=0x0000_6FFF => self.main_ram[(a - 0x0000_4000) as usize],
            0x0000_7000..=0x0000_7FFF => self.z80_ram[(a - 0x0000_7000) as usize],
            0x0000_8000..=0x0000_BFFF => self.ppu.read8((a - 0x0000_8000) as u16),
            0x0020_0000..=0x003F_FFFF => self.cart.read_cs0(a - 0x0020_0000),
            0x0080_0000..=0x009F_FFFF => self.cart.read_cs1(a - 0x0080_0000),
            0x00FF_0000..=0x00FF_FFFF => {
                let rom = self.active_bios_rom();
                rom.get((a - 0x00FF_0000) as usize).copied().unwrap_or(0xFF)
            }
            _ => 0xFF,
        };
        self.record_mem_access(0, a, val, false);
        val
    }

    #[inline]
    fn write8(&mut self, addr: u32, val: u8) {
        let a = addr & ADDR_MASK;
        self.record_mem_access(0, a, val, true);
        match a {
            0x0000_0000..=0x0000_00FF => self.write_io_reg(a as u8, val),
            0x0000_4000..=0x0000_6FFF => {
                let off = (a - 0x0000_4000) as usize;
                self.main_ram[off] = val;
                self.dirty_pages.mark_dirty(off >> 12);
            }
            0x0000_7000..=0x0000_7FFF => {
                self.z80_ram[(a - 0x0000_7000) as usize] = val;
            }
            0x0000_8000..=0x0000_BFFF => {
                self.ppu.write8((a - 0x0000_8000) as u16, val);
            }
            0x0020_0000..=0x003F_FFFF => {
                self.cart.write_cs0(a - 0x0020_0000, val);
            }
            0x0080_0000..=0x009F_FFFF => {
                self.cart.write_cs1(a - 0x0080_0000, val);
            }
            _ => {}
        }
    }

    fn peek8(&self, addr: u32) -> u8 {
        let a = addr & ADDR_MASK;
        match a {
            0x0000_0000..=0x0000_00FF => self.peek_io_reg(a as u8),
            0x0000_4000..=0x0000_6FFF => self.main_ram[(a - 0x0000_4000) as usize],
            0x0000_7000..=0x0000_7FFF => self.z80_ram[(a - 0x0000_7000) as usize],
            0x0000_8000..=0x0000_BFFF => self.ppu.read8((a - 0x0000_8000) as u16),
            0x0020_0000..=0x003F_FFFF => self.cart.peek_cs0(a - 0x0020_0000),
            0x0080_0000..=0x009F_FFFF => self.cart.peek_cs1(a - 0x0080_0000),
            0x00FF_0000..=0x00FF_FFFF => {
                let rom = self.active_bios_rom();
                rom.get((a - 0x00FF_0000) as usize).copied().unwrap_or(0xFF)
            }
            _ => 0xFF,
        }
    }

    #[inline]
    fn fetch_irq_vector(&mut self, vector: u8) -> u32 {
        if self.hle_active() {
            if let Some(ram_vec_addr) = ram_user_vector_for_irq(vector) {
                let target = self.read32(ram_vec_addr) & ADDR_MASK;
                if target != 0 {
                    return target;
                }
                return HLE_RETI_STUB_ADDR;
            }
        }
        let vec_addr = 0x00FF_FF00 | (u32::from(vector) << 2);
        self.read32(vec_addr) & ADDR_MASK
    }

    #[inline]
    fn on_swi(&mut self, swi_num: u8) -> Option<u32> {
        if self.hle_active() && (swi_num == 1 || swi_num == 2) {
            self.hle_trap_pending = swi_num;
            Some(24)
        } else {
            None
        }
    }

    #[inline]
    fn on_watchdog_reset(&mut self) {
        self.watchdog_reset_pending = true;
    }
}

/// Static-dispatch mutable Zilog Z80A sound bus view into [`NgpBus`].
pub struct Z80BusView<'a> {
    pub bus: &'a mut NgpBus,
}

impl BusZ80 for Z80BusView<'_> {
    #[inline]
    fn read_mem(&mut self, addr: u16) -> u8 {
        let val = match addr {
            0x0000..=0x0FFF => self.bus.z80_ram[usize::from(addr)],
            0x8000..=0xBFFF => self.bus.comm_byte,
            _ => 0xFF,
        };
        self.bus.record_mem_access(1, u32::from(addr), val, false);
        val
    }

    #[inline]
    fn write_mem(&mut self, addr: u16, val: u8) {
        self.bus.record_mem_access(1, u32::from(addr), val, true);
        match addr {
            0x0000..=0x0FFF => {
                self.bus.z80_ram[usize::from(addr)] = val;
            }
            0x4000..=0x7FFF => {
                if (addr & 0x0001) == 0 {
                    self.bus.audio.write_t6w28_right(val);
                } else {
                    self.bus.audio.write_t6w28_left(val);
                }
            }
            0x8000..=0xBFFF => {
                self.bus.comm_byte = val;
            }
            0xC000..=0xFFFF => {
                self.bus.z80_irq_to_tlcs = true;
            }
            _ => {}
        }
    }

    #[inline]
    fn peek_mem(&self, addr: u16) -> u8 {
        match addr {
            0x0000..=0x0FFF => self.bus.z80_ram[usize::from(addr)],
            0x8000..=0xBFFF => self.bus.comm_byte,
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

/// Side-effect-free Z80 bus view for [`wasmulator_cpu_z80::disassemble_at`].
pub struct Z80PeekBus<'a> {
    pub bus: &'a NgpBus,
}

impl BusZ80 for Z80PeekBus<'_> {
    #[inline]
    fn read_mem(&mut self, addr: u16) -> u8 {
        self.peek_mem(addr)
    }

    #[inline]
    fn write_mem(&mut self, _addr: u16, _val: u8) {}

    #[inline]
    fn peek_mem(&self, addr: u16) -> u8 {
        match addr {
            0x0000..=0x0FFF => self.bus.z80_ram[usize::from(addr)],
            0x8000..=0xBFFF => self.bus.comm_byte,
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
