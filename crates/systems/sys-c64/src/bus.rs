// SPDX-License-Identifier: MIT
//! Complete Commodore 64 MOS 6510 system bus (`C64Bus`), implementing [`Bus6502`]:
//! - `64 KiB` Main RAM with 4 KiB Dirty-Page write-watch bitset (`dirty_pages`).
//! - On-chip MOS 6510 `$00` (DDR) / `$01` (I/O port: `LORAM`/`HIRAM`/`CHAREN` + datasette).
//! - Full 32-state MOS 906114-01 PLA memory map (`RAM`, `BASIC`, `KERNAL`, `CHARGEN`, `I/O`,
//!   `ROML`, `ROMH`, Ultimax open-bus) and VIC-II 16 KiB bank + CharGen/Ultimax view.
//! - Cycle-exact `on_cycle()` advancing VIC-II (`6569`/`6567R8`), Dual CIA 6526 (`CIA1`/`CIA2`),
//!   SID (`6581`/`8580`), datasette `.tap`, and optional cycle-synced 1541 floppy drive.
//! - Authentic `rdy_low()` badline & sprite-DMA bus stalling and `take_nmi_hijack()` NMI latching.

use serde::{Deserialize, Serialize};
use wasmulator_core_api::{button_bits, pointer_flags, CoreError, InputFrame};
use wasmulator_cpu_6502::{flags as cpu_flags, Bus6502, Cpu6502};

use crate::audio::{C64Audio, C64AudioState};
use crate::cart::{C64Cartridge, CartridgeState};
use crate::cia::{evaluate_cia1_ports, reg as cia_reg, Cia6526};
use crate::hle_kernal::{
    build_hle_basic_rom, build_hle_kernal_rom, clear_screen, hle_chrout, hle_trap,
    increment_jiffy_clock, init_hle_kernal_state, set_carry, BASIC_ROM_BYTES, KERNAL_ROM_BYTES,
};
use crate::petscii_font::{build_clean_room_chargen, CHARGEN_BYTES};
use crate::profile::{
    C64Config, C64_RESTORE_MATRIX_COL, C64_RESTORE_MATRIX_ROW, C64_SYSTEM_FLAG_RESTORE_NMI,
};
use crate::storage::{DiskImage, Drive1541, Drive1541State, PrgImage, TapeDeck, TapeState};
use crate::vic2::{Vic2, Vic2State};

/// Capacitive floating retention duration (~350 ms @ 1 MHz) for MOS 6510 `$01` input bits 3/6/7.
const CPU_PORT_FLOAT_DECAY_CYCLES: u64 = 350_000;

/// 64 KiB Main RAM size (`65,536` bytes).
pub const C64_RAM_BYTES: usize = 65_536;
/// 1 KiB VIC-II Color RAM size (`1,024` nibbles at `$D800..=$DBFF`).
pub const C64_COLOR_RAM_BYTES: usize = 1024;

/// Decoded PLA memory mapping for a single 5-bit `(LORAM, HIRAM, CHAREN, GAME, EXROM)` mode.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct PlaMapping {
    pub ultimax: bool,
    pub roml_at_8000: bool,
    pub romh_at_a000: bool,
    pub basic_at_a000: bool,
    pub io_at_d000: bool,
    pub chargen_at_d000: bool,
    pub kernal_at_e000: bool,
    pub romh_at_e000: bool,
}

impl PlaMapping {
    /// Exact MOS 906114-01 PLA truth table for `(loram, hiram, charen, game, exrom)`.
    #[inline]
    pub const fn decode(loram: bool, hiram: bool, charen: bool, game: bool, exrom: bool) -> Self {
        let ultimax = exrom && !game;
        if ultimax {
            return Self {
                ultimax: true,
                roml_at_8000: true,
                romh_at_a000: false,
                basic_at_a000: false,
                io_at_d000: true,
                chargen_at_d000: false,
                kernal_at_e000: false,
                romh_at_e000: true,
            };
        }

        // Real MOS 906114-01 PLA P18: `/ROML` in non-Ultimax requires `!EXROM && LORAM && HIRAM`.
        // 16K modes 2 & 6 (`LORAM=0, HIRAM=1`) map RAM at `$8000..=$9FFF` and ROMH at `$A000..=$BFFF`.
        let roml_at_8000 = !exrom && loram && hiram;
        let romh_at_a000 = !exrom && !game && hiram;
        let basic_at_a000 = !romh_at_a000 && loram && hiram && game;
        let d000_not_ram = (loram || hiram) && (game || hiram);
        let io_at_d000 = d000_not_ram && charen;
        let chargen_at_d000 = d000_not_ram && !charen;
        let kernal_at_e000 = hiram;

        Self {
            ultimax: false,
            roml_at_8000,
            romh_at_a000,
            basic_at_a000,
            io_at_d000,
            chargen_at_d000,
            kernal_at_e000,
            romh_at_e000: false,
        }
    }
}

const fn build_pla_table() -> [PlaMapping; 32] {
    let mut table = [PlaMapping::decode(false, false, false, false, false); 32];
    let mut i = 0usize;
    while i < 32 {
        table[i] = PlaMapping::decode(
            (i & 0x01) != 0,
            (i & 0x02) != 0,
            (i & 0x04) != 0,
            (i & 0x08) != 0,
            (i & 0x10) != 0,
        );
        i += 1;
    }
    table
}

/// Precomputed 32-state MOS 906114-01 PLA lookup table indexed by `(exrom<<4)|(game<<3)|port[2:0]`.
const PLA_TABLE: [PlaMapping; 32] = build_pla_table();

/// Active HLE Kernal logical file / IEC channel state.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct HleKernalIoState {
    pub logical_file: u8,
    pub device: u8,
    pub secondary: u8,
    pub filename: Vec<u8>,
    pub status: u8,
    pub active_in_channel: u8,
    pub active_out_channel: u8,
    pub key_queue: Vec<u8>,
    pub prev_kbd_matrix: [u8; 8],
    pub iec_cmd_buf: Vec<u8>,
    pub iec_status_reply: Vec<u8>,
    pub iec_reply_pos: usize,
}

/// Serializable SaveState snapshot of [`C64Bus`] (64 KiB Main RAM is stored in the dedicated
/// `"MAIN_RAM"` TLV section for zero-copy 4 KiB Dirty-Page Rewind).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct C64BusState {
    pub cpu_port_ddr: u8,
    pub cpu_port_data: u8,
    pub cpu_port_float_bits: u8,
    pub cpu_port_float_decay: [u64; 3],
    pub color_ram: Vec<u8>,
    pub vic: Vic2State,
    pub cia1: Cia6526,
    pub cia2: Cia6526,
    pub audio: C64AudioState,
    pub cart: CartridgeState,
    pub drive1541: Drive1541State,
    pub tape: TapeState,
    pub hle_io: HleKernalIoState,
    pub nmi_prev_line: bool,
    pub nmi_edge_latched: bool,
    pub restore_pressed: bool,
    pub mouse_x_accum: u8,
    pub mouse_y_accum: u8,
    pub mouse_buttons: u8,
    pub port1_pot_x: u8,
    pub port1_pot_y: u8,
    pub port2_pot_x: u8,
    pub port2_pot_y: u8,
    pub kbd_matrix: [u8; 8],
    pub joy1_active_low: u8,
    pub joy2_active_low: u8,
    pub total_cycles: u64,
    pub pending_auto_boot_pc: Option<u16>,
    pub pending_byo_prg_inject: bool,
}

/// Complete Commodore 64 system bus implementing [`Bus6502`].
pub struct C64Bus {
    pub config: C64Config,

    // MOS 6510 on-chip `$00`/`$01` I/O port (+ capacitive floating bit latches for bits 3/6/7)
    pub cpu_port_ddr: u8,
    pub cpu_port_data: u8,
    pub cpu_port_float_bits: u8,
    pub cpu_port_float_decay: [u64; 3],

    // Memory & ROMs
    pub ram: Box<[u8; C64_RAM_BYTES]>,
    pub color_ram: [u8; C64_COLOR_RAM_BYTES],
    pub kernal_rom: Box<[u8; KERNAL_ROM_BYTES]>,
    pub basic_rom: Box<[u8; BASIC_ROM_BYTES]>,
    pub chargen_rom: Box<[u8; CHARGEN_BYTES]>,
    pub has_byo_kernal: bool,
    pub has_byo_basic: bool,
    pub has_byo_chargen: bool,

    // Core silicon chips
    pub vic: Vic2,
    pub cia1: Cia6526,
    pub cia2: Cia6526,
    pub audio: C64Audio,

    // Media & Peripherals
    pub cart: C64Cartridge,
    pub disk: DiskImage,
    pub drive1541: Drive1541,
    pub tape: TapeDeck,
    pub prg: Option<PrgImage>,
    pub hle_io: HleKernalIoState,

    // Interrupt & Input state
    pub nmi_prev_line: bool,
    pub nmi_edge_latched: bool,
    pub restore_pressed: bool,
    pub kbd_matrix: [u8; 8],
    pub joy1_active_low: u8,
    pub joy2_active_low: u8,
    pub mouse_x_accum: u8,
    pub mouse_y_accum: u8,
    pub mouse_buttons: u8,
    pub port1_pot_x: u8,
    pub port1_pot_y: u8,
    pub port2_pot_x: u8,
    pub port2_pot_y: u8,

    // Dirty-page write-watch bitset (16 × 4 KiB pages of Main RAM + bit 16 for chip/color state)
    pub dirty_pages: [u64; 2],
    pub total_cycles: u64,
    pub pending_auto_boot_pc: Option<u16>,
    pub pending_byo_prg_inject: bool,

    // 1541 CPU #1 execute breakpoints (checked only in `step_cycles`/`step_instruction`, zero `run_frame` cost)
    pub(crate) drive1541_bp_pcs: Vec<(u32, u16)>,
    pub(crate) drive1541_hit_bp: Option<u32>,
    pub(crate) check_drive1541_breakpoints: bool,

    // Lazy cycle-exact catch-up accumulators (flushed on MMIO access, event horizon, & API boundaries)
    cia_pending: u32,
    cia_limit: u32,
    sid_pending: u32,
}

impl C64Bus {
    pub fn new(config: C64Config) -> Self {
        let mut bus = Self {
            config,
            cpu_port_ddr: 0x2F,
            cpu_port_data: 0x37,
            cpu_port_float_bits: 0,
            cpu_port_float_decay: [0; 3],
            ram: vec![0u8; C64_RAM_BYTES]
                .into_boxed_slice()
                .try_into()
                .unwrap(),
            color_ram: [0x0E; C64_COLOR_RAM_BYTES],
            kernal_rom: Box::new(build_hle_kernal_rom()),
            basic_rom: Box::new(build_hle_basic_rom()),
            chargen_rom: Box::new(build_clean_room_chargen()),
            has_byo_kernal: false,
            has_byo_basic: false,
            has_byo_chargen: false,
            vic: Vic2::new(config.region),
            cia1: Cia6526::new(),
            cia2: Cia6526::new(),
            audio: C64Audio::new(config.region, config.sid_model, config.digi_boost),
            cart: C64Cartridge::empty(),
            disk: DiskImage::empty(),
            drive1541: Drive1541::new(),
            tape: TapeDeck::default(),
            prg: None,
            hle_io: HleKernalIoState::default(),
            nmi_prev_line: false,
            nmi_edge_latched: false,
            restore_pressed: false,
            kbd_matrix: [0u8; 8],
            joy1_active_low: 0xFF,
            joy2_active_low: 0xFF,
            mouse_x_accum: 0,
            mouse_y_accum: 0,
            mouse_buttons: 0,
            port1_pot_x: 0xFF,
            port1_pot_y: 0xFF,
            port2_pot_x: 0xFF,
            port2_pot_y: 0xFF,
            dirty_pages: [u64::MAX, u64::MAX],
            total_cycles: 0,
            pending_auto_boot_pc: None,
            pending_byo_prg_inject: false,
            drive1541_bp_pcs: Vec::new(),
            drive1541_hit_bp: None,
            check_drive1541_breakpoints: false,
            cia_pending: 0,
            cia_limit: 1,
            sid_pending: 0,
        };
        bus.drive1541.enabled = config.true_drive_1541;
        bus.rearm_cia_limit();
        bus
    }

    pub fn reset(&mut self, hard: bool) {
        self.cpu_port_ddr = 0x2F;
        self.cpu_port_data = 0x37;
        self.cpu_port_float_bits = 0;
        self.cpu_port_float_decay = [0; 3];
        if hard {
            // Deterministic authentic power-on RAM stripe pattern (MOS 6510 `$00`/`$01` live on-chip,
            // never overwriting underlying external DRAM seen by VIC Bank 0)
            for (idx, b) in self.ram.iter_mut().enumerate() {
                *b = if (idx & 0x40) != 0 { 0xFF } else { 0x00 };
            }
            self.color_ram.fill(0x0E);
            self.total_cycles = 0;
            self.tape.rewind();
        }
        self.vic.set_region(self.config.region);
        self.vic.reset();
        self.cia1.reset();
        self.cia2.reset();
        self.audio.set_region(self.config.region);
        self.audio
            .set_sid_config(self.config.sid_model, self.config.digi_boost);
        self.audio.reset();
        self.cart.reset();
        self.drive1541.enabled = self.config.true_drive_1541;
        self.drive1541.reset(&mut self.disk);
        self.hle_io = HleKernalIoState::default();
        self.hle_io.iec_status_reply = b"00, OK,00,00\r".to_vec();
        self.nmi_prev_line = false;
        self.nmi_edge_latched = false;
        self.restore_pressed = false;
        self.dirty_pages = [u64::MAX, u64::MAX];
        self.pending_auto_boot_pc = None;
        self.pending_byo_prg_inject = self.has_byo_kernal
            && !self.cart.mounted
            && (self.prg.is_some() || !self.tape.t64_entries.is_empty());
        self.drive1541_hit_bp = None;
        self.cia_pending = 0;
        self.sid_pending = 0;
        self.rearm_cia_limit();
    }

    /// Synchronizes `nmi_prev_line` with live `nmi_line()` (single coherent NMI line view).
    #[inline]
    pub(crate) fn update_nmi_edge(&mut self) {
        let nmi_now = self.nmi_line();
        if nmi_now && !self.nmi_prev_line {
            self.nmi_edge_latched = true;
        }
        self.nmi_prev_line = nmi_now;
    }

    /// Recomputes the CIA event horizon (`cia_limit >= 1`) so lazy CIA stepping wakes on the
    /// exact cycle any timer, TOD tick, IRQ pipeline, or NMI edge transition can occur.
    #[inline]
    pub(crate) fn rearm_cia_limit(&mut self) {
        let clock_hz = self.config.region.clock_hz();
        let tod_hz = self.config.region.tod_hz();
        let e1 = self.cia1.cycles_until_event(clock_hz, tod_hz);
        let e2 = self.cia2.cycles_until_event(clock_hz, tod_hz);
        self.cia_limit = e1.min(e2).max(1);
    }

    /// Catches up both CIA 6526 chips across any pending lazy cycles and updates NMI line state.
    #[cold]
    #[inline(never)]
    pub fn flush_cias(&mut self) {
        let n = self.cia_pending;
        if n > 0 {
            self.cia_pending = 0;
            let clock_hz = self.config.region.clock_hz();
            let tod_hz = self.config.region.tod_hz();
            self.cia1.step_cycles(n, clock_hz, tod_hz);
            self.cia2.step_cycles(n, clock_hz, tod_hz);
            self.update_nmi_edge();
            self.rearm_cia_limit();
        }
    }

    /// Catches up the SID audio synthesizer across any pending lazy cycles.
    #[inline]
    pub fn flush_sid(&mut self) {
        let n = self.sid_pending;
        if n > 0 {
            self.sid_pending = 0;
            self.audio.step_cycles(n);
        }
    }

    /// Flushes all pending lazy CIA and SID cycles (invoked before SaveState, audio flush,
    /// config changes, and public `Machine` step boundaries).
    #[inline]
    pub fn flush_all(&mut self) {
        if self.cia_pending > 0 {
            self.flush_cias();
        }
        if self.sid_pending > 0 {
            self.flush_sid();
        }
    }

    /// Updates MOS 6510 `$00` DDR and latches capacitive floating state on `1 -> 0` transitions
    /// of floating bits 3, 6, and 7 (without modifying external DRAM `$0000`).
    #[inline]
    fn write_cpu_port_ddr(&mut self, new_ddr: u8) {
        for (idx, bit) in [(0usize, 0x08u8), (1, 0x40u8), (2, 0x80u8)] {
            if (self.cpu_port_ddr & bit) != 0 && (new_ddr & bit) == 0 {
                if (self.cpu_port_data & bit) != 0 {
                    self.cpu_port_float_bits |= bit;
                    self.cpu_port_float_decay[idx] = self
                        .total_cycles
                        .saturating_add(CPU_PORT_FLOAT_DECAY_CYCLES);
                } else {
                    self.cpu_port_float_bits &= !bit;
                    self.cpu_port_float_decay[idx] = 0;
                }
            }
        }
        self.cpu_port_ddr = new_ddr;
    }

    /// Updates MOS 6510 `$01` output latch and refreshes capacitive retention for driven bits
    /// 3, 6, and 7 (without modifying external DRAM `$0001`).
    #[inline]
    fn write_cpu_port_data(&mut self, new_data: u8) {
        self.cpu_port_data = new_data;
        for (idx, bit) in [(0usize, 0x08u8), (1, 0x40u8), (2, 0x80u8)] {
            if (self.cpu_port_ddr & bit) != 0 {
                if (new_data & bit) != 0 {
                    self.cpu_port_float_bits |= bit;
                    self.cpu_port_float_decay[idx] = self
                        .total_cycles
                        .saturating_add(CPU_PORT_FLOAT_DECAY_CYCLES);
                } else {
                    self.cpu_port_float_bits &= !bit;
                    self.cpu_port_float_decay[idx] = 0;
                }
            }
        }
    }

    /// Computes effective MOS 6510 `$01` port pin state (accounting for external pull-ups,
    /// tape sense, and capacitive floating retention on input bits 3/6/7).
    #[inline]
    pub fn effective_cpu_port(&self) -> u8 {
        let mut ext = 0x17u8; // Bits 0..2 pull-ups (LORAM/HIRAM/CHAREN) + bit 4 tape sense high
        if self.tape.playing {
            ext &= !0x10; // Sense active-low when PLAY pressed
        }
        for (idx, bit) in [(0usize, 0x08u8), (1, 0x40u8), (2, 0x80u8)] {
            if (self.cpu_port_float_bits & bit) != 0
                && self.total_cycles < self.cpu_port_float_decay[idx]
            {
                ext |= bit;
            }
        }
        (self.cpu_port_data & self.cpu_port_ddr) | (ext & !self.cpu_port_ddr)
    }

    /// Decodes active MOS 906114-01 PLA memory mapping from `$01` and cartridge `EXROM`/`GAME`.
    #[inline]
    pub fn pla(&self) -> PlaMapping {
        let port_low3 = (self.cpu_port_data | !self.cpu_port_ddr) & 0x07;
        let idx = usize::from(port_low3)
            | (usize::from(self.cart.game) << 3)
            | (usize::from(self.cart.exrom) << 4);
        PLA_TABLE[idx]
    }

    /// Active 16 KiB VIC-II bank base address (`$0000`, `$4000`, `$8000`, or `$C000`) from CIA2 PA0..1.
    #[inline]
    pub fn vic_bank_base(&self) -> u16 {
        let bank = (!self.cia2.port_a_output()) & 0x03;
        u16::from(bank) << 14
    }

    /// VIC-II 14-bit memory read respecting CIA2 bank, CharGen ROM shadowing (`$1000`/`$9000`
    /// in non-Ultimax modes only), and Ultimax `ROMH` shadowing (`$3000..=$3FFF` in all banks).
    #[inline]
    pub fn vic_read(&self, addr14: u16) -> u8 {
        let a = addr14 & 0x3FFF;
        let ultimax = self.cart.exrom && !self.cart.game;
        if ultimax && a >= 0x3000 {
            // Ultimax mode maps cart ROMH into top 4 KiB of every VIC bank (`$1000..$1FFF` of ROMH)
            return self.cart.read_romh(0x1000 | (a & 0x0FFF));
        }
        let bank = (!self.cia2.port_a_output()) & 0x03;
        // Real PLA disables VIC CharGen shadowing in Ultimax mode (P15/P16 require !EXROM || GAME).
        if !ultimax && (bank == 0 || bank == 2) && (0x1000..0x2000).contains(&a) {
            return self.chargen_rom[usize::from(a & 0x0FFF)];
        }
        let phys = (usize::from(bank) << 14) | usize::from(a);
        self.ram[phys]
    }

    /// Computes live SID `POTX`/`POTY` via the C64 CD4066 analog switch controlled by CIA1 PA6/PA7:
    /// - `PA6=1, PA7=0` (`0x40`): Control Port 1 (1351 mouse / P1 paddles)
    /// - `PA6=0, PA7=1` (`0x80`): Control Port 2 (P2 paddles)
    /// - `PA6=1, PA7=1` (`0xC0`): Both ports connected in parallel (`min(p1, p2)`)
    /// - `PA6=0, PA7=0` (`0x00`): Neither port connected (open circuit `0xFF`)
    #[inline]
    pub(crate) fn effective_sid_pots(&self) -> (u8, u8) {
        match self.cia1.port_a_output() & 0xC0 {
            0x40 => (self.port1_pot_x, self.port1_pot_y),
            0x80 => (self.port2_pot_x, self.port2_pot_y),
            0xC0 => (
                self.port1_pot_x.min(self.port2_pot_x),
                self.port1_pot_y.min(self.port2_pot_y),
            ),
            _ => (0xFF, 0xFF),
        }
    }

    /// Computes live external CIA2 Port A lines (reflecting wire-AND IEC bus with 1541 drive).
    #[inline]
    fn cia2_ext_pa(&self) -> u8 {
        let pa_out = self.cia2.port_a_output();
        let c64_atn_low = (pa_out & 0x08) != 0;
        let c64_clk_low = (pa_out & 0x10) != 0;
        let c64_data_low = (pa_out & 0x20) != 0;
        let (drv_clk_low, drv_data_low) = self.drive1541.iec_outputs(c64_atn_low);
        let bus_clk_low = c64_clk_low || drv_clk_low;
        let bus_data_low = c64_data_low || drv_data_low;

        let mut ext = 0x3F;
        if !bus_clk_low {
            ext |= 0x40; // PA6 CLK IN: 1 = high/released, 0 = pulled low
        }
        if !bus_data_low {
            ext |= 0x80; // PA7 DATA IN: 1 = high/released, 0 = pulled low
        }
        ext
    }

    /// Returns true if any IRQ source (VIC-II or CIA1) is currently asserting `/IRQ`.
    #[inline]
    pub const fn irq_pending(&self) -> bool {
        self.vic.irq_out() || self.cia1.irq_out
    }

    /// Returns true if any NMI source (CIA2 or `RESTORE` key) is currently asserting `/NMI`.
    #[inline]
    pub const fn nmi_line(&self) -> bool {
        self.cia2.irq_out || self.restore_pressed
    }

    /// Consumes a latched rising NMI edge captured mid-instruction (for `Cpu6502`).
    #[inline]
    pub fn take_nmi_edge(&mut self) -> bool {
        let e = self.nmi_edge_latched;
        self.nmi_edge_latched = false;
        e
    }

    /// Applies one 128-byte [`InputFrame`] (8×8 CIA1 keyboard matrix, `RESTORE` NMI, 2P
    /// joysticks with `joy_swap`, analog paddles, and Commodore 1351 proportional mouse).
    pub fn apply_input(&mut self, input: &InputFrame) {
        self.kbd_matrix
            .copy_from_slice(&input.keyboard_matrix[0..8]);

        // RESTORE NMI: keyboard_matrix[8] bit 0 OR system_flags bit 0
        self.restore_pressed = input
            .matrix_key_pressed(C64_RESTORE_MATRIX_ROW, C64_RESTORE_MATRIX_COL)
            || (input.system_flags & C64_SYSTEM_FLAG_RESTORE_NMI) != 0;
        if self.cia_pending > 0 {
            self.flush_cias();
        } else {
            self.update_nmi_edge();
            self.rearm_cia_limit();
        }

        // 2P Digital Joysticks (active-low bits 0..4: Up, Down, Left, Right, Fire)
        let pad_to_joy = |buttons: u32| -> u8 {
            let mut active_low = 0xFFu8;
            if (buttons & button_bits::UP) != 0 {
                active_low &= !0x01;
            }
            if (buttons & button_bits::DOWN) != 0 {
                active_low &= !0x02;
            }
            if (buttons & button_bits::LEFT) != 0 {
                active_low &= !0x04;
            }
            if (buttons & button_bits::RIGHT) != 0 {
                active_low &= !0x08;
            }
            if (buttons & (button_bits::A | button_bits::B)) != 0 {
                active_low &= !0x10;
            }
            active_low
        };

        let p0 = pad_to_joy(input.pad_buttons[0]);
        let p1 = pad_to_joy(input.pad_buttons[1]);
        if self.config.joy_swap {
            // Swapped: host P0 -> Port 1, host P1 -> Port 2
            self.joy1_active_low = p0;
            self.joy2_active_low = p1;
        } else {
            // Default: host P0 -> Port 2 (primary for C64 games), host P1 -> Port 1
            self.joy2_active_low = p0;
            self.joy1_active_low = p1;
        }

        // Commodore 1351 Proportional Mouse (Control Port 1 -> SID POTX/POTY via CIA1 PA6/PA7 mux
        // + Port 1 buttons) or Analog Paddles (Port 1 from pad0 axes, Port 2 from pad1 axes)
        if self.config.mouse_1351 {
            let rel_active = (input.pointer_flags & pointer_flags::ACTIVE) != 0;
            if rel_active {
                let dx = input.pointer_x.clamp(-63, 63) as i8;
                let dy = input.pointer_y.clamp(-63, 63) as i8;
                self.mouse_x_accum = self.mouse_x_accum.wrapping_add(dx as u8) & 0x7F;
                // 1351 POTY increases upward (opposite of screen Y)
                self.mouse_y_accum = self.mouse_y_accum.wrapping_sub(dy as u8) & 0x7F;
            }
            self.mouse_buttons = input.pointer_buttons;
            // 1351 proportional range: 64..=191 (bit 0 cleared for clean noise-free reading)
            let pot_x = 0x40u8.wrapping_add(self.mouse_x_accum) & 0xFE;
            let pot_y = 0x40u8.wrapping_add(self.mouse_y_accum) & 0xFE;
            self.port1_pot_x = pot_x;
            self.port1_pot_y = pot_y;
            self.port2_pot_x = 0xFF;
            self.port2_pot_y = 0xFF;
            // 1351 Left button -> Port 1 Fire (bit 4); Right button -> Port 1 Up (bit 0)
            if (self.mouse_buttons & 0x01) != 0 {
                self.joy1_active_low &= !0x10;
            }
            if (self.mouse_buttons & 0x02) != 0 {
                self.joy1_active_low &= !0x01;
            }
        } else {
            // Analog paddles from pad0 (Port 1) and pad1 (Port 2): neutral 0 -> 0xFF open paddle
            let lx0 = input.axis(0, 0);
            let ly0 = input.axis(0, 1);
            if lx0 != 0 || ly0 != 0 {
                self.port1_pot_x = (((i32::from(lx0) + 32768) >> 8) & 0xFF) as u8;
                self.port1_pot_y = (((i32::from(ly0) + 32768) >> 8) & 0xFF) as u8;
            } else {
                self.port1_pot_x = 0xFF;
                self.port1_pot_y = 0xFF;
            }
            let lx1 = input.axis(1, 0);
            let ly1 = input.axis(1, 1);
            if lx1 != 0 || ly1 != 0 {
                self.port2_pot_x = (((i32::from(lx1) + 32768) >> 8) & 0xFF) as u8;
                self.port2_pot_y = (((i32::from(ly1) + 32768) >> 8) & 0xFF) as u8;
            } else {
                self.port2_pot_x = 0xFF;
                self.port2_pot_y = 0xFF;
            }
        }
        let (eff_px, eff_py) = self.effective_sid_pots();
        self.audio.sid.set_pot_x(eff_px);
        self.audio.sid.set_pot_y(eff_py);

        // Enqueue newly pressed keyboard characters into HLE Kernal keyboard buffer
        if !self.has_byo_kernal {
            self.enqueue_hle_keys();
        }
    }

    fn enqueue_hle_keys(&mut self) {
        // Minimal PETSCII decode table for CIA1 8x8 matrix (row 0..7, col 0..7)
        const MATRIX_ASCII: [[u8; 8]; 8] = [
            [0x14, 0x0D, 0x1D, 0x88, 0x85, 0x86, 0x87, 0x11], // Row 0
            [b'3', b'W', b'A', b'4', b'Z', b'S', b'E', 0x00], // Row 1
            *b"5RD6CFTX",                                     // Row 2
            *b"7YG8BHUV",                                     // Row 3
            *b"9IJ0MKON",                                     // Row 4
            *b"+PL-.:@,",                                     // Row 5
            [b'\\', b'*', b';', 0x13, 0x00, b'=', b'^', b'/'], // Row 6
            [b'1', b'_', 0x00, b'2', b' ', 0x00, b'Q', 0x03], // Row 7
        ];
        for (row, ascii_row) in MATRIX_ASCII.iter().enumerate() {
            let newly = self.kbd_matrix[row] & !self.hle_io.prev_kbd_matrix[row];
            if newly != 0 {
                for (col, &ch) in ascii_row.iter().enumerate() {
                    if (newly & (1u8 << col)) != 0 && ch != 0 && self.hle_io.key_queue.len() < 16 {
                        self.hle_io.key_queue.push(ch);
                    }
                }
            }
        }
        self.hle_io.prev_kbd_matrix = self.kbd_matrix;
    }

    #[inline]
    fn write_ram_byte(&mut self, addr: u16, val: u8) {
        self.ram[usize::from(addr)] = val;
        self.dirty_pages[0] |= 1u64 << (addr >> 12);
    }

    /// Reads an I/O register in `$D000..=$DFFF`.
    fn read_io(&mut self, addr: u16) -> u8 {
        match addr {
            0xD000..=0xD3FF => self.vic.read((addr & 0x3F) as u8),
            0xD400..=0xD7FF => {
                let reg = (addr & 0x1F) as u8;
                self.flush_sid();
                if reg == wasmulator_sound_sid::reg::POTX || reg == wasmulator_sound_sid::reg::POTY
                {
                    let (px, py) = self.effective_sid_pots();
                    self.audio.sid.set_pot_x(px);
                    self.audio.sid.set_pot_y(py);
                }
                // Live CPU read refreshes SID internal data-bus decay on `$19..=$1C` (`CH-14`)
                self.audio.sid.read_mut(reg)
            }
            0xD800..=0xDBFF => {
                (self.color_ram[usize::from(addr & 0x03FF)] & 0x0F)
                    | (self.vic.last_bus_byte & 0xF0)
            }
            0xDC00..=0xDCFF => {
                if self.cia_pending > 0 {
                    self.flush_cias();
                }
                let (ext_pa, ext_pb) = evaluate_cia1_ports(
                    self.cia1.port_a_output(),
                    self.cia1.port_b_output(),
                    self.joy2_active_low,
                    self.joy1_active_low,
                    &self.kbd_matrix,
                );
                let val = self.cia1.read((addr & 0x0F) as u8, ext_pa, ext_pb);
                self.rearm_cia_limit();
                val
            }
            0xDD00..=0xDDFF => {
                if self.cia_pending > 0 {
                    self.flush_cias();
                }
                let ext_pa = self.cia2_ext_pa();
                let val = self.cia2.read((addr & 0x0F) as u8, ext_pa, 0xFF);
                self.update_nmi_edge();
                self.rearm_cia_limit();
                val
            }
            0xDE00..=0xDEFF => self
                .cart
                .read_io1((addr & 0xFF) as u8)
                .unwrap_or(self.vic.last_bus_byte),
            0xDF00..=0xDFFF => self
                .cart
                .read_io2((addr & 0xFF) as u8)
                .unwrap_or(self.vic.last_bus_byte),
            _ => self.vic.last_bus_byte,
        }
    }

    /// Side-effect-free peek of `$D000..=$DFFF` I/O registers (shared by `Bus6502::peek` & `DebugInspector`).
    pub(crate) fn peek_io(&self, addr: u16) -> u8 {
        match addr {
            0xD000..=0xD3FF => self.vic.peek((addr & 0x3F) as u8),
            0xD400..=0xD7FF => {
                let reg = (addr & 0x1F) as u8;
                if reg == wasmulator_sound_sid::reg::POTX {
                    return self.effective_sid_pots().0;
                }
                if reg == wasmulator_sound_sid::reg::POTY {
                    return self.effective_sid_pots().1;
                }
                if self.sid_pending > 0 {
                    let mut sid = self.audio.sid.clone();
                    sid.step_cycles(self.sid_pending);
                    sid.read(reg)
                } else {
                    self.audio.sid.read(reg)
                }
            }
            0xD800..=0xDBFF => {
                (self.color_ram[usize::from(addr & 0x03FF)] & 0x0F)
                    | (self.vic.last_bus_byte & 0xF0)
            }
            0xDC00..=0xDCFF => {
                let cia1 = if self.cia_pending > 0 {
                    let mut c = self.cia1.clone();
                    c.step_cycles(
                        self.cia_pending,
                        self.config.region.clock_hz(),
                        self.config.region.tod_hz(),
                    );
                    c
                } else {
                    self.cia1.clone()
                };
                let (ext_pa, ext_pb) = evaluate_cia1_ports(
                    cia1.port_a_output(),
                    cia1.port_b_output(),
                    self.joy2_active_low,
                    self.joy1_active_low,
                    &self.kbd_matrix,
                );
                cia1.peek((addr & 0x0F) as u8, ext_pa, ext_pb)
            }
            0xDD00..=0xDDFF => {
                let ext_pa = self.cia2_ext_pa();
                if self.cia_pending > 0 {
                    let mut c = self.cia2.clone();
                    c.step_cycles(
                        self.cia_pending,
                        self.config.region.clock_hz(),
                        self.config.region.tod_hz(),
                    );
                    c.peek((addr & 0x0F) as u8, ext_pa, 0xFF)
                } else {
                    self.cia2.peek((addr & 0x0F) as u8, ext_pa, 0xFF)
                }
            }
            0xDE00..=0xDEFF => self
                .cart
                .read_io1((addr & 0xFF) as u8)
                .unwrap_or(self.vic.last_bus_byte),
            0xDF00..=0xDFFF => self
                .cart
                .read_io2((addr & 0xFF) as u8)
                .unwrap_or(self.vic.last_bus_byte),
            _ => self.vic.last_bus_byte,
        }
    }

    /// Writes an I/O register in `$D000..=$DFFF`.
    fn write_io(&mut self, addr: u16, val: u8) {
        self.dirty_pages[0] |= 1u64 << 16;
        match addr {
            0xD000..=0xD3FF => self.vic.write((addr & 0x3F) as u8, val),
            0xD400..=0xD7FF => {
                self.flush_sid();
                self.audio.sid.write((addr & 0x1F) as u8, val);
            }
            0xD800..=0xDBFF => self.color_ram[usize::from(addr & 0x03FF)] = val & 0x0F,
            0xDC00..=0xDCFF => {
                if self.cia_pending > 0 {
                    self.flush_cias();
                }
                self.cia1.write((addr & 0x0F) as u8, val);
                self.rearm_cia_limit();
            }
            0xDD00..=0xDDFF => {
                if self.cia_pending > 0 {
                    self.flush_cias();
                }
                self.cia2.write((addr & 0x0F) as u8, val);
                self.rearm_cia_limit();
            }
            0xDE00..=0xDEFF => self.cart.write_io1((addr & 0xFF) as u8, val),
            0xDF00..=0xDFFF => self.cart.write_io2((addr & 0xFF) as u8, val),
            _ => {}
        }
    }

    /// Injects a `.prg` binary directly into 64 KiB Main RAM and updates BASIC zero-page pointers.
    pub fn inject_prg_into_ram(&mut self, prg: &PrgImage) -> u16 {
        let start = prg.load_addr;
        for (i, &b) in prg.payload.iter().enumerate() {
            let addr = start.wrapping_add(i as u16);
            self.write_ram_byte(addr, b);
        }
        let end = start.wrapping_add(prg.payload.len() as u16);
        if start == 0x0801 {
            let e = end.to_le_bytes();
            self.write_ram_byte(0x2B, 0x01);
            self.write_ram_byte(0x2C, 0x08);
            self.write_ram_byte(0x2D, e[0]);
            self.write_ram_byte(0x2E, e[1]);
            self.write_ram_byte(0x2F, e[0]);
            self.write_ram_byte(0x30, e[1]);
            self.write_ram_byte(0x31, e[0]);
            self.write_ram_byte(0x32, e[1]);
        }
        prg.detect_basic_sys_entry().unwrap_or(start)
    }

    /// Intercepts clean-room HLE Kernal traps when `!self.has_byo_kernal` and Kernal is mapped in PLA.
    /// Returns `true` if a trap handled the call and redirected `cpu.pc` directly (no instruction step needed).
    pub fn maybe_handle_hle_trap(&mut self, cpu: &mut Cpu6502) -> bool {
        if self.has_byo_kernal || !(0xF000..=0xF05F).contains(&cpu.pc) {
            return false;
        }
        let pla = self.pla();
        if !pla.kernal_at_e000 {
            return false;
        }

        match cpu.pc {
            hle_trap::RESET_BOOT => {
                self.flush_all();
                init_hle_kernal_state(
                    &mut self.ram,
                    &mut self.color_ram,
                    &mut self.vic,
                    &mut self.cia1,
                    &mut self.cia2,
                    self.config.region,
                );
                self.rearm_cia_limit();
                self.dirty_pages = [u64::MAX, u64::MAX];

                // 1. Check cartridge CBM80 autostart signature at `$8004..=$8008`
                if pla.roml_at_8000 {
                    let sig = [
                        self.cart.read_roml(4),
                        self.cart.read_roml(5),
                        self.cart.read_roml(6),
                        self.cart.read_roml(7),
                        self.cart.read_roml(8),
                    ];
                    if sig == [0xC3, 0xC2, 0xCD, 0x38, 0x30] {
                        let lo = self.cart.read_roml(0);
                        let hi = self.cart.read_roml(1);
                        cpu.pc = u16::from_le_bytes([lo, hi]);
                        return true;
                    }
                }

                // 2. Check instant `.prg` auto-execution
                if let Some(prg) = self.prg.clone() {
                    let entry = self.inject_prg_into_ram(&prg);
                    cpu.pc = entry;
                    return true;
                }

                // 3. Check `.t64` selected/first entry auto-load
                if let Some(entry) = self
                    .tape
                    .t64_entries
                    .get(self.tape.t64_index)
                    .or_else(|| self.tape.t64_entries.first())
                    .cloned()
                {
                    let prg = PrgImage {
                        load_addr: entry.start_addr,
                        payload: entry.data,
                    };
                    let pc = self.inject_prg_into_ram(&prg);
                    cpu.pc = pc;
                    return true;
                }

                // 4. Check built-in clean-room smoke auto-boot PC (when no external user media mounted)
                if let Some(pc) = self.pending_auto_boot_pc.take() {
                    cpu.pc = pc;
                    return true;
                }

                // 5. Fall through to READY_IDLE loop with IRQs enabled
                cpu.set_flag(cpu_flags::I, false);
                cpu.pc = hle_trap::READY_IDLE;
                return true;
            }
            hle_trap::SCINIT => {
                clear_screen(&mut self.ram, &mut self.color_ram, 0x0E);
                self.dirty_pages[0] |= (1u64 << 0) | (1u64 << 16);
            }
            hle_trap::IOINIT => {
                self.cia_pending = 0;
                self.cia1.reset();
                self.cia2.reset();
                self.update_nmi_edge();
                self.rearm_cia_limit();
            }
            hle_trap::RAMTAS => {
                self.ram[0x0002..0x0100].fill(0);
                self.ram[0x0200..0x0400].fill(0);
                self.dirty_pages[0] |= 1u64 << 0;
            }
            hle_trap::RESTOR => {
                self.ram[0x0314] = 0x31;
                self.ram[0x0315] = 0xEA;
                self.ram[0x0316] = 0x66;
                self.ram[0x0317] = 0xFE;
                self.ram[0x0318] = 0x47;
                self.ram[0x0319] = 0xFE;
                self.dirty_pages[0] |= 1u64 << 0;
            }
            hle_trap::VECTOR => {
                // If C=1 copy vectors to (X/Y), if C=0 load from (X/Y)
                let ptr = u16::from_le_bytes([cpu.x, cpu.y]);
                if cpu.get_flag(cpu_flags::C) {
                    for i in 0..32u16 {
                        let b = self.ram[usize::from(0x0314 + i)];
                        self.write_ram_byte(ptr.wrapping_add(i), b);
                    }
                } else {
                    for i in 0..32u16 {
                        let b = self.ram[usize::from(ptr.wrapping_add(i))];
                        self.write_ram_byte(0x0314 + i, b);
                    }
                }
            }
            hle_trap::SETMSG => {
                self.write_ram_byte(0x9D, cpu.a);
            }
            hle_trap::MEMTOP => {
                if cpu.get_flag(cpu_flags::C) {
                    cpu.x = self.ram[0x0283];
                    cpu.y = self.ram[0x0284];
                } else {
                    self.write_ram_byte(0x0283, cpu.x);
                    self.write_ram_byte(0x0284, cpu.y);
                }
            }
            hle_trap::MEMBOT => {
                if cpu.get_flag(cpu_flags::C) {
                    cpu.x = self.ram[0x0281];
                    cpu.y = self.ram[0x0282];
                } else {
                    self.write_ram_byte(0x0281, cpu.x);
                    self.write_ram_byte(0x0282, cpu.y);
                }
            }
            hle_trap::READST => {
                cpu.a = self.hle_io.status;
            }
            hle_trap::SETLFS => {
                self.hle_io.logical_file = cpu.a;
                self.hle_io.device = cpu.x;
                self.hle_io.secondary = cpu.y;
                self.write_ram_byte(0xB8, cpu.a);
                self.write_ram_byte(0xBA, cpu.x);
                self.write_ram_byte(0xB9, cpu.y);
            }
            hle_trap::SETNAM => {
                let len = usize::from(cpu.a);
                let ptr = u16::from_le_bytes([cpu.x, cpu.y]);
                self.hle_io.filename.clear();
                for i in 0..len {
                    self.hle_io
                        .filename
                        .push(self.ram[usize::from(ptr.wrapping_add(i as u16))]);
                }
                self.write_ram_byte(0xB7, cpu.a);
                self.write_ram_byte(0xBB, cpu.x);
                self.write_ram_byte(0xBC, cpu.y);
            }
            hle_trap::OPEN => {
                self.hle_io.status = 0;
                if self.hle_io.device == 8
                    && self.hle_io.secondary == 15
                    && !self.hle_io.filename.is_empty()
                {
                    let cmd = String::from_utf8_lossy(&self.hle_io.filename).to_string();
                    self.execute_hle_dos_command(&cmd);
                }
                set_carry(cpu, false);
            }
            hle_trap::CLOSE | hle_trap::CLRCHN | hle_trap::CLALL => {
                self.hle_io.active_in_channel = 0;
                self.hle_io.active_out_channel = 0;
                self.hle_io.status = 0;
                set_carry(cpu, false);
            }
            hle_trap::CHKIN => {
                self.hle_io.active_in_channel = cpu.x;
                set_carry(cpu, false);
            }
            hle_trap::CHKOUT => {
                self.hle_io.active_out_channel = cpu.x;
                set_carry(cpu, false);
            }
            hle_trap::CHRIN => {
                if self.hle_io.active_in_channel == 15 {
                    if self.hle_io.iec_reply_pos < self.hle_io.iec_status_reply.len() {
                        cpu.a = self.hle_io.iec_status_reply[self.hle_io.iec_reply_pos];
                        self.hle_io.iec_reply_pos += 1;
                        if self.hle_io.iec_reply_pos >= self.hle_io.iec_status_reply.len() {
                            self.hle_io.status |= 0x40; // EOI
                        }
                    } else {
                        cpu.a = 0x0D;
                        self.hle_io.status |= 0x40;
                    }
                } else {
                    cpu.a = if self.hle_io.key_queue.is_empty() {
                        0x0D
                    } else {
                        self.hle_io.key_queue.remove(0)
                    };
                }
                set_carry(cpu, false);
            }
            hle_trap::CHROUT => {
                if self.hle_io.active_out_channel == 15 {
                    if cpu.a == 0x0D {
                        let cmd = String::from_utf8_lossy(&self.hle_io.iec_cmd_buf).to_string();
                        self.hle_io.iec_cmd_buf.clear();
                        self.execute_hle_dos_command(&cmd);
                    } else if self.hle_io.iec_cmd_buf.len() < 64 {
                        self.hle_io.iec_cmd_buf.push(cpu.a);
                    }
                } else {
                    hle_chrout(&mut self.ram, &mut self.color_ram, cpu.a);
                    self.dirty_pages[0] |= (1u64 << 0) | (1u64 << 16); // page 0 ($0400) + Color RAM
                }
                set_carry(cpu, false);
            }
            hle_trap::LOAD => {
                // A: 0 = LOAD, 1.. = VERIFY; X/Y = override load addr when secondary == 0
                let verify = cpu.a != 0;
                let override_addr = u16::from_le_bytes([cpu.x, cpu.y]);
                let name = String::from_utf8_lossy(&self.hle_io.filename).to_string();
                let loaded_bytes = if self.hle_io.device == 1 {
                    self.tape.find_t64_entry(&name).map(|e| {
                        let mut v = Vec::with_capacity(2 + e.data.len());
                        v.extend_from_slice(&e.start_addr.to_le_bytes());
                        v.extend_from_slice(&e.data);
                        v
                    })
                } else {
                    self.disk.load_file(&name)
                };

                if let Some(bytes) = loaded_bytes {
                    if bytes.len() >= 2 {
                        let file_addr = u16::from_le_bytes([bytes[0], bytes[1]]);
                        let dest = if self.hle_io.secondary == 0 {
                            override_addr
                        } else {
                            file_addr
                        };
                        let payload = &bytes[2..];
                        if !verify {
                            for (i, &b) in payload.iter().enumerate() {
                                self.write_ram_byte(dest.wrapping_add(i as u16), b);
                            }
                        }
                        let end = dest.wrapping_add(payload.len() as u16);
                        let e = end.to_le_bytes();
                        cpu.x = e[0];
                        cpu.y = e[1];
                        self.hle_io.status = 0x40; // EOI OK
                        set_carry(cpu, false);
                    } else {
                        cpu.a = 0x04; // File not found
                        self.hle_io.status = 0x02;
                        set_carry(cpu, true);
                    }
                } else {
                    cpu.a = 0x04; // File not found
                    self.hle_io.status = 0x02;
                    set_carry(cpu, true);
                }
            }
            hle_trap::SAVE => {
                // A = ZP pointer to 16-bit start address; X/Y = 16-bit end address (exclusive)
                let zp = usize::from(cpu.a);
                let start = u16::from_le_bytes([self.ram[zp], self.ram[(zp + 1) & 0xFF]]);
                let end = u16::from_le_bytes([cpu.x, cpu.y]);
                let len = end.wrapping_sub(start) as usize;
                let mut file_bytes = Vec::with_capacity(2 + len);
                file_bytes.extend_from_slice(&start.to_le_bytes());
                for i in 0..len {
                    file_bytes.push(self.ram[usize::from(start.wrapping_add(i as u16))]);
                }
                let name = String::from_utf8_lossy(&self.hle_io.filename).to_string();
                match self.disk.save_file(&name, &file_bytes) {
                    Ok(()) => {
                        self.hle_io.status = 0;
                        set_carry(cpu, false);
                    }
                    Err(_) => {
                        cpu.a = 0x05; // Device / write error
                        self.hle_io.status = 0x80;
                        set_carry(cpu, true);
                    }
                }
            }
            hle_trap::SETTIM => {
                self.write_ram_byte(0xA2, cpu.a);
                self.write_ram_byte(0xA1, cpu.x);
                self.write_ram_byte(0xA0, cpu.y);
            }
            hle_trap::RDTIM => {
                cpu.a = self.ram[0xA2];
                cpu.x = self.ram[0xA1];
                cpu.y = self.ram[0xA0];
            }
            hle_trap::UDTIM => {
                increment_jiffy_clock(&mut self.ram);
                self.dirty_pages[0] |= 1u64 << 0;
            }
            hle_trap::STOP => {
                // RUN/STOP is Row 7, Col 7 (`0x80`)
                let stop_down = (self.kbd_matrix[7] & 0x80) != 0;
                cpu.set_flag(cpu_flags::Z, stop_down);
            }
            hle_trap::GETIN => {
                cpu.a = if self.hle_io.key_queue.is_empty() {
                    0
                } else {
                    self.hle_io.key_queue.remove(0)
                };
                set_carry(cpu, false);
            }
            hle_trap::SCREEN => {
                cpu.x = 40;
                cpu.y = 25;
            }
            hle_trap::PLOT => {
                if cpu.get_flag(cpu_flags::C) {
                    cpu.x = self.ram[0xD6];
                    cpu.y = self.ram[0xD3];
                } else {
                    self.write_ram_byte(0xD6, cpu.x.min(24));
                    self.write_ram_byte(0xD3, cpu.y.min(39));
                }
            }
            hle_trap::IOBASE => {
                cpu.x = 0x00;
                cpu.y = 0xDC; // $DC00 CIA1
            }
            hle_trap::IRQ_DEFAULT => {
                increment_jiffy_clock(&mut self.ram);
                self.dirty_pages[0] |= 1u64 << 0;
                // Acknowledge CIA1 interrupt latch
                if self.cia_pending > 0 {
                    self.flush_cias();
                }
                let _ = self.cia1.read(cia_reg::ICR, 0xFF, 0xFF);
                self.rearm_cia_limit();
            }
            hle_trap::NMI_DEFAULT => {
                // Acknowledge CIA2 interrupt latch
                if self.cia_pending > 0 {
                    self.flush_cias();
                }
                let _ = self.cia2.read(cia_reg::ICR, 0xFF, 0xFF);
                self.update_nmi_edge();
                self.rearm_cia_limit();
            }
            _ => {}
        }
        // Let the `RTS` (`0x60`) byte at `cpu.pc` execute cleanly in `cpu.step_exact`!
        false
    }

    fn execute_hle_dos_command(&mut self, cmd: &str) {
        let trimmed = cmd.trim();
        let upper = trimmed.to_ascii_uppercase();
        if upper.starts_with("S:") || upper.starts_with("S0:") {
            let pat = trimmed.split_once(':').map_or("", |(_, p)| p);
            let n = self.disk.scratch_file(pat);
            self.hle_io.iec_status_reply = format!("01, FILES SCRATCHED,{n:02},00\r").into_bytes();
        } else {
            self.hle_io.iec_status_reply = b"00, OK,00,00\r".to_vec();
        }
        self.hle_io.iec_reply_pos = 0;
    }

    pub fn save_state(&self) -> C64BusState {
        let (cia1, cia2, nmi_prev_line, nmi_edge_latched) = if self.cia_pending > 0 {
            let mut c1 = self.cia1.clone();
            let mut c2 = self.cia2.clone();
            let clock_hz = self.config.region.clock_hz();
            let tod_hz = self.config.region.tod_hz();
            c1.step_cycles(self.cia_pending, clock_hz, tod_hz);
            c2.step_cycles(self.cia_pending, clock_hz, tod_hz);
            let nmi_now = c2.irq_out || self.restore_pressed;
            let edge = self.nmi_edge_latched || (nmi_now && !self.nmi_prev_line);
            (c1, c2, nmi_now, edge)
        } else {
            (
                self.cia1.clone(),
                self.cia2.clone(),
                self.nmi_prev_line,
                self.nmi_edge_latched,
            )
        };
        let audio_state = if self.sid_pending > 0 {
            let mut a = self.audio.clone();
            a.step_cycles(self.sid_pending);
            a.save_state()
        } else {
            self.audio.save_state()
        };
        C64BusState {
            cpu_port_ddr: self.cpu_port_ddr,
            cpu_port_data: self.cpu_port_data,
            cpu_port_float_bits: self.cpu_port_float_bits,
            cpu_port_float_decay: self.cpu_port_float_decay,
            color_ram: self.color_ram.to_vec(),
            vic: self.vic.save_state(),
            cia1,
            cia2,
            audio: audio_state,
            cart: self.cart.save_state(),
            drive1541: self.drive1541.save_state(),
            tape: self.tape.save_state(),
            hle_io: self.hle_io.clone(),
            nmi_prev_line,
            nmi_edge_latched,
            restore_pressed: self.restore_pressed,
            mouse_x_accum: self.mouse_x_accum,
            mouse_y_accum: self.mouse_y_accum,
            mouse_buttons: self.mouse_buttons,
            port1_pot_x: self.port1_pot_x,
            port1_pot_y: self.port1_pot_y,
            port2_pot_x: self.port2_pot_x,
            port2_pot_y: self.port2_pot_y,
            kbd_matrix: self.kbd_matrix,
            joy1_active_low: self.joy1_active_low,
            joy2_active_low: self.joy2_active_low,
            total_cycles: self.total_cycles,
            pending_auto_boot_pc: self.pending_auto_boot_pc,
            pending_byo_prg_inject: self.pending_byo_prg_inject,
        }
    }

    pub fn load_state(&mut self, s: &C64BusState) -> Result<(), CoreError> {
        if s.color_ram.len() != C64_COLOR_RAM_BYTES {
            return Err(CoreError::InvalidState(String::from(
                "invalid C64 Color RAM length in SaveState",
            )));
        }
        self.cpu_port_ddr = s.cpu_port_ddr;
        self.cpu_port_data = s.cpu_port_data;
        self.cpu_port_float_bits = s.cpu_port_float_bits;
        self.cpu_port_float_decay = s.cpu_port_float_decay;
        self.color_ram.copy_from_slice(&s.color_ram);
        self.vic.load_state(&s.vic);
        self.cia1 = s.cia1.clone();
        self.cia2 = s.cia2.clone();
        self.audio.load_state(&s.audio);
        self.cart.load_state(&s.cart);
        self.drive1541.load_state(&s.drive1541);
        self.tape.load_state(&s.tape);
        self.hle_io = s.hle_io.clone();
        self.nmi_prev_line = s.nmi_prev_line;
        self.nmi_edge_latched = s.nmi_edge_latched;
        self.restore_pressed = s.restore_pressed;
        self.mouse_x_accum = s.mouse_x_accum;
        self.mouse_y_accum = s.mouse_y_accum;
        self.mouse_buttons = s.mouse_buttons;
        self.port1_pot_x = s.port1_pot_x;
        self.port1_pot_y = s.port1_pot_y;
        self.port2_pot_x = s.port2_pot_x;
        self.port2_pot_y = s.port2_pot_y;
        self.kbd_matrix = s.kbd_matrix;
        self.joy1_active_low = s.joy1_active_low;
        self.joy2_active_low = s.joy2_active_low;
        self.total_cycles = s.total_cycles;
        self.pending_auto_boot_pc = s.pending_auto_boot_pc;
        self.pending_byo_prg_inject = s.pending_byo_prg_inject;
        self.drive1541_hit_bp = None;
        self.dirty_pages = [u64::MAX, u64::MAX];
        self.cia_pending = 0;
        self.sid_pending = 0;
        self.rearm_cia_limit();
        Ok(())
    }

    /// Steps optional active slow peripherals (`.tap` datasette and cycle-synced 1541 drive).
    #[cold]
    #[inline(never)]
    fn step_slow_peripherals(&mut self) {
        // Datasette `.tap` pulses -> CIA1 FLAG falling edge
        if self.tape.playing {
            let tape_motor_on = (self.effective_cpu_port() & 0x20) == 0;
            if self.tape.step_tap_cycle(tape_motor_on) {
                if self.cia_pending > 0 {
                    self.flush_cias();
                }
                self.cia1.pulse_flag();
                self.rearm_cia_limit();
            }
        }

        // Cycle-synced 1541 floppy drive
        if self.drive1541.enabled {
            let clock_hz = self.config.region.clock_hz();
            let pa_out = self.cia2.port_a_output();
            let c64_atn_low = (pa_out & 0x08) != 0;
            let c64_clk_low = (pa_out & 0x10) != 0;
            let c64_data_low = (pa_out & 0x20) != 0;
            let bp_slice: &[(u32, u16)] = if self.check_drive1541_breakpoints {
                &self.drive1541_bp_pcs
            } else {
                &[]
            };
            self.drive1541.step_for_c64_cycle(
                clock_hz,
                c64_atn_low,
                c64_clk_low,
                c64_data_low,
                &mut self.disk,
                bp_slice,
                &mut self.drive1541_hit_bp,
            );
        }
    }
}

impl Bus6502 for C64Bus {
    #[inline]
    fn on_cycle(&mut self) {
        self.total_cycles = self.total_cycles.wrapping_add(1);

        // 1. Step VIC-II (renders 8 px, updates badlines, sprite DMA, raster IRQ, BA & AEC lines)
        let bank = (!self.cia2.port_a_output()) & 0x03;
        let bank_base = usize::from(bank) << 14;
        let ultimax = self.cart.exrom && !self.cart.game;
        // Real PLA disables VIC CharGen shadowing in Ultimax mode (all banks read RAM at $1000-$1FFF).
        let shadow_chargen = !ultimax && (bank & 1) == 0;
        let ram = &self.ram;
        let chargen = &self.chargen_rom;
        let cart = &self.cart;
        let color_ram = &self.color_ram;
        self.vic.step_cycle(
            #[inline(always)]
            |addr14| {
                let a = usize::from(addr14 & 0x3FFF);
                if ultimax && a >= 0x3000 {
                    return cart.read_romh(0x1000 | ((a as u16) & 0x0FFF));
                }
                if shadow_chargen && (a & 0x3000) == 0x1000 {
                    return chargen[a & 0x0FFF];
                }
                ram[(bank_base | a) & 0xFFFF]
            },
            color_ram,
        );

        // 2. Lazy Event-Horizon Dual CIA 6526 catch-up (CIA1 -> IRQ, CIA2 -> NMI)
        self.cia_pending += 1;
        if self.cia_pending >= self.cia_limit {
            self.flush_cias();
        }

        // 3. Lazy Batch SID catch-up (flushed on $D400..$D7FF access and frame/step boundary)
        self.sid_pending += 1;

        // 4. Zero-overhead idle check for optional `.tap` datasette & cycle-synced 1541 drive
        if self.tape.playing || self.drive1541.enabled {
            self.step_slow_peripherals();
        }
    }

    #[inline]
    fn rdy_low(&self) -> bool {
        self.vic.ba_low
    }

    #[inline]
    fn aec_low(&self) -> bool {
        self.vic.aec_low
    }

    #[inline]
    fn poll_irq_line(&self) -> Option<bool> {
        Some(self.irq_pending())
    }

    #[inline]
    fn poll_nmi_line(&self) -> Option<bool> {
        Some(self.nmi_line())
    }

    #[inline]
    fn take_nmi_hijack(&mut self) -> bool {
        self.take_nmi_edge()
    }

    #[inline]
    fn read(&mut self, addr: u16) -> u8 {
        // Fast path for non-Ultimax low 32 KiB RAM (`$0002..=$7FFF`, covers ~85% of 6510 fetches)
        if (0x0002..0x8000).contains(&addr) && (!self.cart.exrom || self.cart.game) {
            return self.ram[usize::from(addr)];
        }
        match addr {
            0x0000 => self.cpu_port_ddr,
            0x0001 => self.effective_cpu_port(),
            0x0002..=0x0FFF => self.ram[usize::from(addr)],
            0x1000..=0x7FFF => self.vic.last_bus_byte,
            0x8000..=0x9FFF => {
                if self.pla().roml_at_8000 {
                    self.cart.read_roml(addr & 0x1FFF)
                } else {
                    self.ram[usize::from(addr)]
                }
            }
            0xA000..=0xBFFF => {
                let pla = self.pla();
                if pla.ultimax {
                    self.vic.last_bus_byte
                } else if pla.romh_at_a000 {
                    self.cart.read_romh(addr & 0x1FFF)
                } else if pla.basic_at_a000 {
                    self.basic_rom[usize::from(addr & 0x1FFF)]
                } else {
                    self.ram[usize::from(addr)]
                }
            }
            0xC000..=0xCFFF => {
                if self.cart.exrom && !self.cart.game {
                    self.vic.last_bus_byte
                } else {
                    self.ram[usize::from(addr)]
                }
            }
            0xD000..=0xDFFF => {
                let pla = self.pla();
                if pla.io_at_d000 {
                    self.read_io(addr)
                } else if pla.chargen_at_d000 {
                    self.chargen_rom[usize::from(addr & 0x0FFF)]
                } else {
                    self.ram[usize::from(addr)]
                }
            }
            0xE000..=0xFFFF => {
                let pla = self.pla();
                if pla.romh_at_e000 {
                    self.cart.read_romh(addr & 0x1FFF)
                } else if pla.kernal_at_e000 {
                    self.kernal_rom[usize::from(addr & 0x1FFF)]
                } else {
                    self.ram[usize::from(addr)]
                }
            }
        }
    }

    #[inline]
    fn write(&mut self, addr: u16, val: u8) {
        if (0x0002..0x8000).contains(&addr) && (!self.cart.exrom || self.cart.game) {
            self.write_ram_byte(addr, val);
            return;
        }
        match addr {
            0x0000 => {
                // MOS 6510 holds external R/W high on `$00`/`$01` writes (external DRAM untouched).
                self.write_cpu_port_ddr(val);
            }
            0x0001 => {
                self.write_cpu_port_data(val);
            }
            0x0002..=0x0FFF => self.write_ram_byte(addr, val),
            0x1000..=0x7FFF | 0xC000..=0xCFFF => {
                if !self.cart.exrom || self.cart.game {
                    self.write_ram_byte(addr, val);
                }
            }
            0x8000..=0x9FFF => {
                let pla = self.pla();
                if pla.ultimax {
                    // Real MOS 906114-01 PLA asserts `/ROML` on CPU writes ONLY in Ultimax mode.
                    self.cart.write_roml(addr & 0x1FFF, val);
                } else {
                    // Action Replay decodes its own 8 KiB Cart RAM at `$8000-$9FFF` when enabled.
                    if self.cart.is_action_replay_ram_writable() {
                        self.cart.write_roml(addr & 0x1FFF, val);
                    }
                    self.write_ram_byte(addr, val);
                }
            }
            0xA000..=0xBFFF => {
                let pla = self.pla();
                if !pla.ultimax {
                    // Real PLA never asserts `/ROMH` on writes in non-Ultimax modes; RAM write-through only.
                    self.write_ram_byte(addr, val);
                }
            }
            0xD000..=0xDFFF => {
                if self.pla().io_at_d000 {
                    self.write_io(addr, val);
                } else {
                    self.write_ram_byte(addr, val);
                }
            }
            0xE000..=0xFFFF => {
                let pla = self.pla();
                if pla.ultimax {
                    self.cart.write_romh(addr & 0x1FFF, val);
                } else {
                    self.write_ram_byte(addr, val);
                }
            }
        }
    }

    fn peek(&self, addr: u16) -> u8 {
        match addr {
            0x0000 => self.cpu_port_ddr,
            0x0001 => self.effective_cpu_port(),
            0x0002..=0x0FFF => self.ram[usize::from(addr)],
            0x1000..=0x7FFF | 0xC000..=0xCFFF => {
                if self.pla().ultimax {
                    self.vic.last_bus_byte
                } else {
                    self.ram[usize::from(addr)]
                }
            }
            0x8000..=0x9FFF => {
                if self.pla().roml_at_8000 {
                    self.cart.read_roml(addr & 0x1FFF)
                } else {
                    self.ram[usize::from(addr)]
                }
            }
            0xA000..=0xBFFF => {
                let pla = self.pla();
                if pla.ultimax {
                    self.vic.last_bus_byte
                } else if pla.romh_at_a000 {
                    self.cart.read_romh(addr & 0x1FFF)
                } else if pla.basic_at_a000 {
                    self.basic_rom[usize::from(addr & 0x1FFF)]
                } else {
                    self.ram[usize::from(addr)]
                }
            }
            0xD000..=0xDFFF => {
                let pla = self.pla();
                if pla.io_at_d000 {
                    self.peek_io(addr)
                } else if pla.chargen_at_d000 {
                    self.chargen_rom[usize::from(addr & 0x0FFF)]
                } else {
                    self.ram[usize::from(addr)]
                }
            }
            0xE000..=0xFFFF => {
                let pla = self.pla();
                if pla.romh_at_e000 {
                    self.cart.read_romh(addr & 0x1FFF)
                } else if pla.kernal_at_e000 {
                    self.kernal_rom[usize::from(addr & 0x1FFF)]
                } else {
                    self.ram[usize::from(addr)]
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pla_memory_map_decodes_basic_kernal_chargen_io_ram_and_ultimax() {
        // Default `$01 = $37` (LORAM=1, HIRAM=1, CHAREN=1), no cart (GAME=1, EXROM=1)
        let def = PlaMapping::decode(true, true, true, true, true);
        assert!(!def.ultimax);
        assert!(def.basic_at_a000);
        assert!(def.io_at_d000);
        assert!(!def.chargen_at_d000);
        assert!(def.kernal_at_e000);

        // `$01 = $33` (CHAREN=0): CharGen visible at `$D000`
        let cg = PlaMapping::decode(true, true, false, true, true);
        assert!(cg.chargen_at_d000 && !cg.io_at_d000);

        // `$01 = $35` (LORAM=1, HIRAM=0 -> wait: $35 is LORAM=1, HIRAM=0, CHAREN=1 -> RAM at $A000/$E000, I/O at $D000)
        let io_only = PlaMapping::decode(true, false, true, true, true);
        assert!(!io_only.basic_at_a000 && !io_only.kernal_at_e000 && io_only.io_at_d000);

        // `$01 = $30` (LORAM=0, HIRAM=0, CHAREN=0): full 64 KiB RAM
        let all_ram = PlaMapping::decode(false, false, false, true, true);
        assert!(
            !all_ram.basic_at_a000
                && !all_ram.io_at_d000
                && !all_ram.chargen_at_d000
                && !all_ram.kernal_at_e000
        );

        // Ultimax (EXROM=1, GAME=0): ROML at `$8000`, I/O at `$D000`, ROMH at `$E000`
        let ult = PlaMapping::decode(false, false, false, false, true);
        assert!(ult.ultimax && ult.roml_at_8000 && ult.io_at_d000 && ult.romh_at_e000);

        // C64-07: 16K cart modes 2 & 6 (LORAM=0, HIRAM=1, EXROM=0, GAME=0) map RAM at $8000 (NOT ROML!)
        let m2 = PlaMapping::decode(false, true, false, false, false);
        assert!(!m2.roml_at_8000 && m2.romh_at_a000 && m2.chargen_at_d000 && m2.kernal_at_e000);
        let m6 = PlaMapping::decode(false, true, true, false, false);
        assert!(!m6.roml_at_8000 && m6.romh_at_a000 && m6.io_at_d000 && m6.kernal_at_e000);
    }

    #[test]
    fn c64_07_08_13_16_21_bus_pla_ultimax_openbus_cpuport_and_sid_mux() {
        let mut bus = C64Bus::new(C64Config {
            mouse_1351: true,
            ..C64Config::default()
        });

        // C64-16: Writing `$00`/`$01` does NOT overwrite underlying DRAM `$0000`/`$0001`,
        // and DDR 1 -> 0 retains floating bits 3, 6, 7 capacitively until decay.
        bus.ram[0x0000] = 0xA5;
        bus.ram[0x0001] = 0x5A;
        bus.write(0x0000, 0xFF);
        bus.write(0x0001, 0xFF);
        assert_eq!(
            bus.ram[0x0000], 0xA5,
            "CPU write to $00 must not alter DRAM $0000"
        );
        assert_eq!(
            bus.ram[0x0001], 0x5A,
            "CPU write to $01 must not alter DRAM $0001"
        );
        bus.write(0x0000, 0x00); // DDR 1 -> 0: bits 3, 6, 7 float high capacitively
        let port_imm = bus.read(0x0001);
        assert_eq!(
            port_imm & 0xC8,
            0xC8,
            "bits 3/6/7 must retain high immediately after DDR 1->0"
        );
        bus.total_cycles = bus
            .total_cycles
            .wrapping_add(CPU_PORT_FLOAT_DECAY_CYCLES + 1);
        let port_decayed = bus.read(0x0001);
        assert_eq!(
            port_decayed & 0xC8,
            0x00,
            "floating bits 3/6/7 must decay to 0 after timeout"
        );
        bus.write(0x0000, 0x2F);
        bus.write(0x0001, 0x37);

        // C64-08: VIC-II CharGen shadowing disabled in Ultimax mode
        bus.ram[0x1234] = 0x7E;
        bus.chargen_rom[0x0234] = 0x11;
        bus.cia2.write(cia_reg::DDRA, 0x03);
        bus.cia2.write(cia_reg::PRA, 0x03); // Bank 0
        assert_eq!(
            bus.vic_read(0x1234),
            0x11,
            "non-Ultimax Bank 0 shadows CharGen at $1000"
        );
        bus.cart.mounted = true;
        bus.cart.exrom = true;
        bus.cart.game = false; // Ultimax
        assert_eq!(
            bus.vic_read(0x1234),
            0x7E,
            "Ultimax mode must disable VIC CharGen shadowing"
        );

        // C64-13: Unmapped $DE00/$DF00 returns VIC open bus `vic.last_bus_byte` (not hardcoded 0xFF)
        bus.cart.eject();
        bus.vic.last_bus_byte = 0x3C;
        assert_eq!(bus.read(0xDE00), 0x3C);
        assert_eq!(bus.read(0xDF00), 0x3C);
        assert_eq!(bus.peek(0xDE55), 0x3C);

        // C64-07: Non-Ultimax writes to $8000-$BFFF write RAM only, NOT EasyFlash flash
        let ef_crt = crate::smoke_rom::build_synthetic_easyflash_crt();
        bus.cart.load_crt(&ef_crt, None).unwrap();
        bus.write(0xDE02, 0x87); // 16K mode (non-Ultimax)
        bus.write(0xDE00, 2);
        bus.write(0x8555, 0xAA);
        bus.write(0x82AA, 0x55);
        bus.write(0x8555, 0xA0);
        bus.write(0x8010, 0x42);
        assert_eq!(
            bus.cart.read_roml(0x0010),
            0xFF,
            "16K mode writes must NOT program EasyFlash"
        );
        assert_eq!(
            bus.ram[0x8010], 0x42,
            "16K mode writes must still write through to RAM"
        );
        // In Ultimax mode (`$DE02 = $05`), EasyFlash flash programming succeeds!
        bus.write(0xDE02, 0x05);
        bus.write(0x8555, 0xAA);
        bus.write(0x82AA, 0x55);
        bus.write(0x8555, 0xA0);
        bus.write(0x8010, 0x42);
        assert_eq!(
            bus.cart.read_roml(0x0010),
            0x42,
            "Ultimax writes must program EasyFlash"
        );
        bus.cart.eject();

        // C64-21 + CH-14: SID POTX/POTY muxed via CIA1 PA6/PA7 + live CPU read uses sid.read_mut()
        bus.port1_pot_x = 0x62;
        bus.port1_pot_y = 0x84;
        bus.port2_pot_x = 0xFF;
        bus.port2_pot_y = 0xFF;
        bus.cia1.write(cia_reg::DDRA, 0xFF);
        bus.cia1.write(cia_reg::PRA, 0x40); // Select Port 1 (PA6=1, PA7=0)
        assert_eq!(bus.read(0xD419), 0x62);
        assert_eq!(bus.read(0xD41A), 0x84);
        // Live CPU read of POTY refreshed SID internal data bus to 0x84 (`CH-14`)!
        assert_eq!(
            bus.read(0xD400),
            0x84,
            "live read of $D41A must refresh SID data bus"
        );
        bus.cia1.write(cia_reg::PRA, 0x80); // Select Port 2 (PA6=0, PA7=1) -> open 0xFF
        assert_eq!(bus.peek(0xD419), 0xFF);
        assert_eq!(
            bus.read(0xD400),
            0x84,
            "peek must NOT mutate SID internal data bus"
        );
        assert_eq!(bus.read(0xD419), 0xFF);
        bus.cia1.write(cia_reg::PRA, 0x00); // Neither port -> open 0xFF
        assert_eq!(bus.read(0xD419), 0xFF);

        // C64-23: pending_auto_boot_pc round-trips through C64BusState
        bus.pending_auto_boot_pc = Some(0x1234);
        let st = bus.save_state();
        bus.pending_auto_boot_pc = None;
        bus.load_state(&st).unwrap();
        assert_eq!(bus.pending_auto_boot_pc, Some(0x1234));
    }
}
