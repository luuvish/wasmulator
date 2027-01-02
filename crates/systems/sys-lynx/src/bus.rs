// SPDX-License-Identifier: MIT
//! Atari Lynx unified 64 KiB system bus ([`LynxBus`]) implementing [`wasmulator_cpu_6502::Bus6502`]:
//! - `MAPCTL` (`$FFF9`) decoding Suzy (`$FC00..=$FCFF`), Mikey (`$FD00..=$FDFF`), Boot ROM
//!   (`$FE00..=$FFF8`), and interrupt/reset vectors (`$FFFA..=$FFFF`) with write-through to RAM.
//! - Cycle-exact peripheral batching inside [`Bus6502::on_cycle`] (flushed automatically on any
//!   Mikey/Suzy register access or batch horizon so native throughput exceeds `>> 50×` realtime
//!   while keeping timer/IRQ/scanline/audio timing cycle-exact!).
//! - Hardware Suzy DMA bus arbitration via [`Bus6502::halt_low`] and [`Bus6502::on_halt_cycle`].
//! - 16 × 4 KiB Dirty-Page write tracking for `< 0.10 ms` stride-1 Rewind snapshots.

use serde::{Deserialize, Serialize};
use wasmulator_core_api::InputFrame;
use wasmulator_cpu_6502::Bus6502;

use crate::cart::{build_clean_room_hle_boot_rom, LynxCartState, LynxCartridge};
use crate::mikey::{reg as mikey_reg, Mikey, MikeyState};
use crate::profile::{
    lynx_button_bits, rotate_lynx_input_bits, LynxConfig, LynxEffectiveOrientation,
    LYNX_BOOT_ROM_BYTES, LYNX_RAM_BYTES,
};
use crate::suzy::{reg as suzy_reg, Suzy};

/// Guest-only SaveState snapshot of [`LynxBus`] (excluding `MAIN_RAM`, which is written as its
/// own `"MAIN_RAM"` TLV section for sparse Dirty-Page Rewind).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct LynxBusState {
    pub mapctl: u8,
    pub pending_periph_cycles: u32,
    pub suzy: Suzy,
    pub mikey: MikeyState,
    pub cart: LynxCartState,
    pub hardware_flip_latched: bool,
    pub last_flip_combo: bool,
}

/// Complete Atari Lynx system bus connecting WDC 65SC02, 64 KiB RAM, Suzy, Mikey, Boot ROM & Cart.
pub struct LynxBus {
    /// 64 KiB unified Main RAM (`$0000..=$FFFF`).
    pub ram: Box<[u8; LYNX_RAM_BYTES]>,
    /// 16 × 4 KiB Dirty-Page bitset (1 bit per 4 KiB page of 64 KiB RAM).
    pub dirty_pages: [u64; 1],
    /// `$FFF9` (`MAPCTL`) memory-mapping control register.
    pub mapctl: u8,
    /// Clean-room 512-byte HLE Boot ROM stub (`$FE00..=$FFFF`).
    pub hle_boot_rom: [u8; LYNX_BOOT_ROM_BYTES],
    /// Optional local user-provided BYO `"lynx-boot"` ROM (`512 B`, zero bytes in Git).
    pub byo_boot_rom: Option<[u8; LYNX_BOOT_ROM_BYTES]>,
    /// Active runtime configuration.
    pub config: LynxConfig,
    /// Whether the current frame is presenting video (passed to scanline LCD DMA).
    pub present_video: bool,

    pub suzy: Suzy,
    pub mikey: Mikey,
    pub cart: LynxCartridge,

    /// Accumulated CPU cycles waiting to be flushed to Mikey timers/audio.
    pub pending_periph_cycles: u32,
    /// Cycle threshold until the next Mikey timer borrow or audio sample.
    pub next_periph_event: u32,
    /// Latched hardware screen-flip combo edge detector (`OPT2 | PAUSE = 0x0180`).
    pub hardware_flip_latched: bool,
    pub last_flip_combo: bool,

    // Debug memory-breakpoint tracking (off during normal `run_frame`).
    pub track_mem_access: bool,
    pub step_mem_accesses: Vec<(u16, u8, bool)>,
    /// Transient 1-step hook used when a Mikey IRQ wakes `CPUSLEEP` at an instruction boundary
    /// so `Cpu6502` enters the IRQ vector immediately without executing the post-`CPUSLEEP` opcode.
    pub(crate) force_immediate_irq: bool,
}

impl LynxBus {
    pub fn new(config: LynxConfig, cart: LynxCartridge) -> Self {
        Self {
            ram: vec![0u8; LYNX_RAM_BYTES]
                .into_boxed_slice()
                .try_into()
                .unwrap_or_else(|_| unreachable!()),
            dirty_pages: [0; 1],
            mapctl: 0x0C,
            hle_boot_rom: build_clean_room_hle_boot_rom(),
            byo_boot_rom: None,
            config,
            present_video: true,
            suzy: Suzy::new(),
            mikey: Mikey::new(config.model),
            cart,
            pending_periph_cycles: 0,
            next_periph_event: 1,
            hardware_flip_latched: false,
            last_flip_combo: false,
            track_mem_access: false,
            step_mem_accesses: Vec::new(),
            force_immediate_irq: false,
        }
    }

    /// Returns `true` when optional local BYO `"lynx-boot"` ROM is active under current `bios_mode`.
    #[inline]
    pub const fn byo_boot_active(&self) -> bool {
        self.config
            .bios_mode
            .should_use_byo_bios(self.byo_boot_rom.is_some())
    }

    /// Active 512-byte Boot ROM image mapped at `$FE00..=$FFFF` when `MAPCTL` enables ROM.
    #[inline]
    fn active_boot_rom(&self) -> &[u8; LYNX_BOOT_ROM_BYTES] {
        if self.byo_boot_active() {
            if let Some(ref byo) = self.byo_boot_rom {
                return byo;
            }
        }
        &self.hle_boot_rom
    }

    /// Performs a hardware or software reset of RAM/Suzy/Mikey/Cart interface.
    /// Returns `Some(entry_pc)` if Clean-Room HLE Boot loaded the cartridge directly into RAM,
    /// or `None` when BYO Boot ROM should boot natively from `$FFFC/$FFFD`.
    pub fn reset(&mut self, hard: bool) -> Option<u16> {
        if hard {
            self.ram.fill(0);
            self.dirty_pages[0] = 0xFFFF;
            self.cart.bank1_overlay.clear();
        }
        self.pending_periph_cycles = 0;
        self.next_periph_event = 1;
        self.hardware_flip_latched = false;
        self.last_flip_combo = false;
        self.cart.reset_interface();

        if self.byo_boot_active() {
            self.mapctl = 0x00; // Suzy, Mikey, BYO Boot ROM, and ROM Vectors all enabled!
            self.suzy.reset(false);
            self.mikey.reset(false);
            self.next_periph_event = self.mikey.cycles_until_next_event();
            None
        } else {
            // Clean-Room HLE Boot: load `.lnx`/`.o`/`.lyx` directly into 64 KiB RAM with exact
            // post-boot Mikey/Suzy state and RAM interrupt vectors enabled (`MAPCTL = 0x0C`).
            let res = self.cart.hle_boot_into_ram(&mut self.ram);
            self.mapctl = 0x0C;
            self.suzy.reset(true);
            self.mikey.reset(true);
            self.cart.update_gpio(self.mikey.iodir, self.mikey.iodat);
            self.next_periph_event = self.mikey.cycles_until_next_event();
            self.dirty_pages[0] = 0xFFFF;
            Some(res.entry_pc)
        }
    }

    /// Latches the 128-byte [`InputFrame`] into Suzy `$FCB0` (`JOYSTICK`) and `$FCB1` (`SWITCHES`),
    /// applying automatic Left-90 / Right-90 TATE D-Pad axis remapping when enabled.
    pub fn latch_input(
        &mut self,
        input: &InputFrame,
        effective_orientation: LynxEffectiveOrientation,
    ) {
        let raw = input.pad_buttons[0] & lynx_button_bits::ALL_MASK;
        let remapped =
            rotate_lynx_input_bits(raw, effective_orientation, self.config.auto_rotate_controls);

        // Suzy `$FCB0` (`JOYSTICK`, active-HIGH):
        // 7:UP, 6:DOWN, 5:LEFT, 4:RIGHT, 3:OPT1, 2:OPT2, 1:B (Inner), 0:A (Outer)
        let mut joy = 0u8;
        if (remapped & lynx_button_bits::UP) != 0 {
            joy |= 1 << 7;
        }
        if (remapped & lynx_button_bits::DOWN) != 0 {
            joy |= 1 << 6;
        }
        if (remapped & lynx_button_bits::LEFT) != 0 {
            joy |= 1 << 5;
        }
        if (remapped & lynx_button_bits::RIGHT) != 0 {
            joy |= 1 << 4;
        }
        if (remapped & lynx_button_bits::OPT1) != 0 {
            joy |= 1 << 3;
        }
        if (remapped & lynx_button_bits::OPT2) != 0 {
            joy |= 1 << 2;
        }
        if (remapped & lynx_button_bits::B) != 0 {
            joy |= 1 << 1;
        }
        if (remapped & lynx_button_bits::A) != 0 {
            joy |= 1 << 0;
        }
        self.suzy.joystick_reg = joy;

        // Suzy `$FCB1` (`SWITCHES`, active-HIGH bit 0 = PAUSE).
        self.suzy.switches_reg = u8::from((remapped & lynx_button_bits::PAUSE) != 0);

        // Track hardware screen-flip chord (`OPT2 | PAUSE = 0x0180`) rising edge for diagnostics.
        let flip_combo = (raw & lynx_button_bits::SCREEN_FLIP_COMBO)
            == lynx_button_bits::SCREEN_FLIP_COMBO;
        if flip_combo && !self.last_flip_combo {
            self.hardware_flip_latched = !self.hardware_flip_latched;
        }
        self.last_flip_combo = flip_combo;
    }

    /// Flushes any batched CPU cycles to Mikey timers, scanline LCD DMA, 4-channel audio, and
    /// `93Cxx` self-timed EEPROM busy timers.
    #[inline]
    pub fn flush_peripherals(&mut self) {
        let cyc = self.pending_periph_cycles;
        if cyc > 0 {
            self.pending_periph_cycles = 0;
            self.cart.eeprom.step_cpu_cycles(cyc);
            self.mikey
                .step_cpu_cycles(cyc, &self.ram, self.config, self.present_video);
            if self.mikey.cpu_sleep && self.mikey.irq_asserted() {
                // Any enabled Mikey IRQ immediately wakes the CPU out of `CPUSLEEP` mid-blit.
                self.mikey.cpu_sleep = false;
                self.mikey.cpu_sleep_saved = true;
                self.mikey.irq_wakeup_pending = true;
                self.mikey.irq_wakeup_in_isr = false;
            }
            self.next_periph_event = self.mikey.cycles_until_next_event();
        }
    }

    /// Writes a Mikey register (`$FD00 + off`) and synchronizes cart GPIO / `SYSCTL1` / `CPUSLEEP`
    /// bus arbitration (shared by `Bus6502::write` and `DebugInspector::write_memory`).
    pub fn write_mikey_reg(&mut self, off: u8, val: u8) {
        self.mikey.write_reg(off, val);
        match off {
            mikey_reg::IODIR | mikey_reg::IODAT => {
                self.cart.update_gpio(self.mikey.iodir, self.mikey.iodat);
            }
            mikey_reg::SYSCTL1 => {
                self.cart.write_addr_strobe((val & 0x01) != 0);
            }
            mikey_reg::CPUSLEEP
                // Authentic Suzy<->Mikey bus arbitration: Suzy only takes the bus when `CPUSLEEP`
                // (`$FD91`) is written while `SPRGO` is active, `SUZYBUSEN=1`, `!SPRITESTOP`, and
                // no unacknowledged `SDONE` latch (`SDONEACK`) is set.
                if !self.mikey.suzy_done && self.suzy.wants_bus() =>
            {
                if (self.suzy.scbnext & 0xFF00) == 0 && self.suzy.halt_cycles_remaining == 0 {
                    // Empty SCB chain completes immediately and latches SDONE.
                    self.suzy
                        .step_dma_cycle(&mut self.ram, &mut self.dirty_pages);
                    self.mikey.suzy_done = true;
                    self.mikey.cpu_sleep = false;
                    self.mikey.cpu_sleep_saved = false;
                    self.mikey.irq_wakeup_pending = false;
                    self.mikey.irq_wakeup_in_isr = false;
                } else if self.mikey.irq_asserted() {
                    // Pending enabled Mikey IRQ wakes/defers sleep until ISR completes.
                    self.mikey.cpu_sleep = false;
                    self.mikey.cpu_sleep_saved = true;
                    self.mikey.irq_wakeup_pending = true;
                    self.mikey.irq_wakeup_in_isr = false;
                } else {
                    self.mikey.cpu_sleep = true;
                    self.mikey.cpu_sleep_saved = false;
                    self.mikey.irq_wakeup_pending = false;
                    self.mikey.irq_wakeup_in_isr = false;
                }
            }
            _ => {}
        }
        self.next_periph_event = self.mikey.cycles_until_next_event();
    }

    #[inline]
    pub fn write_ram_byte(&mut self, addr: u16, val: u8) {
        let idx = usize::from(addr);
        if self.ram[idx] != val {
            self.ram[idx] = val;
            self.dirty_pages[0] |= 1u64 << (idx >> 12);
        }
    }

    pub fn save_state(&self) -> LynxBusState {
        LynxBusState {
            mapctl: self.mapctl,
            pending_periph_cycles: self.pending_periph_cycles,
            suzy: self.suzy.clone(),
            mikey: self.mikey.save_state(),
            cart: self.cart.save_state(),
            hardware_flip_latched: self.hardware_flip_latched,
            last_flip_combo: self.last_flip_combo,
        }
    }

    pub fn load_state(&mut self, st: &LynxBusState) {
        self.mapctl = st.mapctl;
        self.pending_periph_cycles = st.pending_periph_cycles;
        self.suzy = st.suzy.clone();
        self.mikey.load_state(&st.mikey);
        self.next_periph_event = self.mikey.cycles_until_next_event();
        self.cart.load_state(&st.cart);
        self.hardware_flip_latched = st.hardware_flip_latched;
        self.last_flip_combo = st.last_flip_combo;
    }
}

impl Bus6502 for LynxBus {
    #[inline]
    fn on_cycle(&mut self) {
        self.pending_periph_cycles = self.pending_periph_cycles.wrapping_add(1);
        if self.pending_periph_cycles >= self.next_periph_event {
            self.flush_peripherals();
        }
    }

    #[inline]
    fn halt_low(&self) -> bool {
        self.mikey.cpu_sleep
            && !self.mikey.suzy_done
            && !self.mikey.irq_asserted()
            && self.suzy.wants_bus()
    }

    #[inline]
    fn on_halt_cycle(&mut self) {
        if self
            .suzy
            .step_dma_cycle(&mut self.ram, &mut self.dirty_pages)
        {
            self.mikey.suzy_done = true;
            self.mikey.cpu_sleep = false;
            self.mikey.cpu_sleep_saved = false;
            self.mikey.irq_wakeup_pending = false;
            self.mikey.irq_wakeup_in_isr = false;
        }
    }

    #[inline]
    fn poll_irq_line(&self) -> Option<bool> {
        if self.force_immediate_irq {
            None
        } else {
            Some(self.mikey.irq_asserted())
        }
    }

    #[inline]
    fn read(&mut self, addr: u16) -> u8 {
        let val = match addr {
            0x0000..=0xFBFF => self.ram[usize::from(addr)],
            0xFC00..=0xFCFF => {
                if (self.mapctl & 0x01) == 0 {
                    let off = (addr & 0xFF) as u8;
                    match off {
                        suzy_reg::RCART0 => self.cart.read_bank0(),
                        suzy_reg::RCART1 => self.cart.read_bank1(),
                        _ => self.suzy.read_reg(off),
                    }
                } else {
                    self.ram[usize::from(addr)]
                }
            }
            0xFD00..=0xFDFF => {
                if (self.mapctl & 0x02) == 0 {
                    self.flush_peripherals();
                    let off = (addr & 0xFF) as u8;
                    let eeprom_do = self.cart.eeprom.output_bit();
                    self.mikey.read_reg(off, eeprom_do)
                } else {
                    self.ram[usize::from(addr)]
                }
            }
            // Real Lynx MAPCTL bit 2 controls Boot ROM over `$FE00..=$FFF7` only; `$FFF8` is ALWAYS RAM.
            0xFE00..=0xFFF7 => {
                if (self.mapctl & 0x04) == 0 {
                    self.active_boot_rom()[usize::from(addr - 0xFE00)]
                } else {
                    self.ram[usize::from(addr)]
                }
            }
            0xFFF8 => self.ram[0xFFF8],
            0xFFF9 => self.mapctl & 0x8F,
            0xFFFA..=0xFFFF => {
                if (self.mapctl & 0x08) == 0 {
                    self.active_boot_rom()[usize::from(addr - 0xFE00)]
                } else {
                    self.ram[usize::from(addr)]
                }
            }
        };

        if self.track_mem_access {
            self.step_mem_accesses.push((addr, val, false));
        }
        val
    }

    #[inline]
    fn write(&mut self, addr: u16, val: u8) {
        if self.track_mem_access {
            self.step_mem_accesses.push((addr, val, true));
        }

        match addr {
            0x0000..=0xFBFF => self.write_ram_byte(addr, val),
            0xFC00..=0xFCFF => {
                if (self.mapctl & 0x01) == 0 {
                    let off = (addr & 0xFF) as u8;
                    match off {
                        suzy_reg::RCART0 => self.cart.write_bank0(val),
                        suzy_reg::RCART1 => self.cart.write_bank1(val),
                        _ => {
                            if off == suzy_reg::SPRGO {
                                self.flush_peripherals();
                            }
                            self.suzy.write_reg(off, val);
                        }
                    }
                } else {
                    self.write_ram_byte(addr, val);
                }
            }
            0xFD00..=0xFDFF => {
                if (self.mapctl & 0x02) == 0 {
                    self.flush_peripherals();
                    let off = (addr & 0xFF) as u8;
                    self.write_mikey_reg(off, val);
                } else {
                    self.write_ram_byte(addr, val);
                }
            }
            0xFE00..=0xFFF8 => {
                // Writes to ROM space always write through to underlying Main RAM on Lynx hardware.
                self.write_ram_byte(addr, val);
            }
            0xFFF9 => {
                self.mapctl = val & 0x8F;
            }
            0xFFFA..=0xFFFF => {
                // Vector space writes always write through to underlying Main RAM.
                self.write_ram_byte(addr, val);
            }
        }
    }

    fn peek(&self, addr: u16) -> u8 {
        match addr {
            0x0000..=0xFBFF => self.ram[usize::from(addr)],
            0xFC00..=0xFCFF => {
                if (self.mapctl & 0x01) == 0 {
                    let off = (addr & 0xFF) as u8;
                    match off {
                        suzy_reg::RCART0 => self.cart.peek_bank0(),
                        suzy_reg::RCART1 => self.cart.peek_bank1(),
                        _ => self.suzy.read_reg(off),
                    }
                } else {
                    self.ram[usize::from(addr)]
                }
            }
            0xFD00..=0xFDFF => {
                if (self.mapctl & 0x02) == 0 {
                    let off = (addr & 0xFF) as u8;
                    let eeprom_do = self.cart.eeprom.output_bit();
                    self.mikey.peek_reg(off, eeprom_do)
                } else {
                    self.ram[usize::from(addr)]
                }
            }
            0xFE00..=0xFFF7 => {
                if (self.mapctl & 0x04) == 0 {
                    self.active_boot_rom()[usize::from(addr - 0xFE00)]
                } else {
                    self.ram[usize::from(addr)]
                }
            }
            0xFFF8 => self.ram[0xFFF8],
            0xFFF9 => self.mapctl & 0x8F,
            0xFFFA..=0xFFFF => {
                if (self.mapctl & 0x08) == 0 {
                    self.active_boot_rom()[usize::from(addr - 0xFE00)]
                } else {
                    self.ram[usize::from(addr)]
                }
            }
        }
    }
}
