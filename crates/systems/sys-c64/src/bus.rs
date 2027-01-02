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

        let roml_at_8000 = (!exrom && game && loram && hiram) || (!exrom && !game && hiram);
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
    pub kbd_matrix: [u8; 8],
    pub joy1_active_low: u8,
    pub joy2_active_low: u8,
    pub total_cycles: u64,
}

/// Complete Commodore 64 system bus implementing [`Bus6502`].
pub struct C64Bus {
    pub config: C64Config,

    // MOS 6510 on-chip `$00`/`$01` I/O port
    pub cpu_port_ddr: u8,
    pub cpu_port_data: u8,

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

    // Dirty-page write-watch bitset (16 × 4 KiB pages of Main RAM + bit 16 for chip/color state)
    pub dirty_pages: [u64; 2],
    pub total_cycles: u64,
    pub pending_auto_boot_pc: Option<u16>,
}

impl C64Bus {
    pub fn new(config: C64Config) -> Self {
        let mut bus = Self {
            config,
            cpu_port_ddr: 0x2F,
            cpu_port_data: 0x37,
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
            dirty_pages: [u64::MAX, u64::MAX],
            total_cycles: 0,
            pending_auto_boot_pc: None,
        };
        bus.drive1541.enabled = config.true_drive_1541;
        bus
    }

    pub fn reset(&mut self, hard: bool) {
        self.cpu_port_ddr = 0x2F;
        self.cpu_port_data = 0x37;
        if hard {
            // Deterministic authentic power-on RAM stripe pattern
            for (idx, b) in self.ram.iter_mut().enumerate() {
                *b = if (idx & 0x40) != 0 { 0xFF } else { 0x00 };
            }
            self.ram[0x0000] = 0x2F;
            self.ram[0x0001] = 0x37;
            self.color_ram.fill(0x0E);
            self.total_cycles = 0;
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
        self.drive1541.reset(&self.disk);
        self.hle_io = HleKernalIoState::default();
        self.hle_io.iec_status_reply = b"00, OK,00,00\r".to_vec();
        self.nmi_prev_line = false;
        self.nmi_edge_latched = false;
        self.restore_pressed = false;
        self.dirty_pages = [u64::MAX, u64::MAX];
        self.pending_auto_boot_pc = None;
    }

    /// Computes effective MOS 6510 `$01` port pin state (accounting for external pull-ups & tape sense).
    #[inline]
    pub fn effective_cpu_port(&self) -> u8 {
        let mut ext = 0x17u8; // Bits 0..2 pull-ups (LORAM/HIRAM/CHAREN) + bit 4 tape sense high
        if self.tape.playing {
            ext &= !0x10; // Sense active-low when PLAY pressed
        }
        (self.cpu_port_data & self.cpu_port_ddr) | (ext & !self.cpu_port_ddr)
    }

    /// Decodes active MOS 906114-01 PLA memory mapping from `$01` and cartridge `EXROM`/`GAME`.
    #[inline]
    pub fn pla(&self) -> PlaMapping {
        let port = self.effective_cpu_port();
        let loram = (port & 0x01) != 0;
        let hiram = (port & 0x02) != 0;
        let charen = (port & 0x04) != 0;
        PlaMapping::decode(loram, hiram, charen, self.cart.game, self.cart.exrom)
    }

    /// Active 16 KiB VIC-II bank base address (`$0000`, `$4000`, `$8000`, or `$C000`) from CIA2 PA0..1.
    #[inline]
    pub fn vic_bank_base(&self) -> u16 {
        let bank = (!self.cia2.port_a_output()) & 0x03;
        u16::from(bank) << 14
    }

    /// VIC-II 14-bit memory read respecting CIA2 bank, CharGen ROM shadowing (`$1000`/`$9000`),
    /// and Ultimax `ROMH` shadowing (`$3000..=$3FFF` in all banks).
    #[inline]
    pub fn vic_read(&self, addr14: u16) -> u8 {
        let a = addr14 & 0x3FFF;
        if self.cart.exrom && !self.cart.game && a >= 0x3000 {
            // Ultimax mode maps cart ROMH into top 4 KiB of every VIC bank (`$1000..$1FFF` of ROMH)
            return self.cart.read_romh(0x1000 | (a & 0x0FFF));
        }
        let bank = (!self.cia2.port_a_output()) & 0x03;
        if (bank == 0 || bank == 2) && (0x1000..0x2000).contains(&a) {
            return self.chargen_rom[usize::from(a & 0x0FFF)];
        }
        let phys = (usize::from(bank) << 14) | usize::from(a);
        self.ram[phys]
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

        // Commodore 1351 Proportional Mouse (SID POTX/POTY + Port 1 buttons) or Analog Paddles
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
            self.audio.sid.set_pot_x(pot_x);
            self.audio.sid.set_pot_y(pot_y);
            // 1351 Left button -> Port 1 Fire (bit 4); Right button -> Port 1 Up (bit 0)
            if (self.mouse_buttons & 0x01) != 0 {
                self.joy1_active_low &= !0x10;
            }
            if (self.mouse_buttons & 0x02) != 0 {
                self.joy1_active_low &= !0x01;
            }
        } else {
            // Analog paddles from pad0 axes LX/LY (neutral 0 -> 0xFF open paddle, deflected -> 0..255)
            let lx = input.axis(0, 0);
            let ly = input.axis(0, 1);
            if lx != 0 || ly != 0 {
                let px = (((i32::from(lx) + 32768) >> 8) & 0xFF) as u8;
                let py = (((i32::from(ly) + 32768) >> 8) & 0xFF) as u8;
                self.audio.sid.set_pot_x(px);
                self.audio.sid.set_pot_y(py);
            } else {
                self.audio.sid.set_pot_x(0xFF);
                self.audio.sid.set_pot_y(0xFF);
            }
        }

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
            0xD400..=0xD7FF => self.audio.sid.read((addr & 0x1F) as u8),
            0xD800..=0xDBFF => {
                (self.color_ram[usize::from(addr & 0x03FF)] & 0x0F)
                    | (self.vic.last_bus_byte & 0xF0)
            }
            0xDC00..=0xDCFF => {
                let (ext_pa, ext_pb) = evaluate_cia1_ports(
                    self.cia1.port_a_output(),
                    self.cia1.port_b_output(),
                    self.joy2_active_low,
                    self.joy1_active_low,
                    &self.kbd_matrix,
                );
                self.cia1.read((addr & 0x0F) as u8, ext_pa, ext_pb)
            }
            0xDD00..=0xDDFF => {
                let ext_pa = self.cia2_ext_pa();
                self.cia2.read((addr & 0x0F) as u8, ext_pa, 0xFF)
            }
            0xDE00..=0xDEFF => self.cart.read_io1((addr & 0xFF) as u8),
            0xDF00..=0xDFFF => self.cart.read_io2((addr & 0xFF) as u8),
            _ => 0xFF,
        }
    }

    /// Side-effect-free peek of `$D000..=$DFFF` I/O registers.
    fn peek_io(&self, addr: u16) -> u8 {
        match addr {
            0xD000..=0xD3FF => self.vic.peek((addr & 0x3F) as u8),
            0xD400..=0xD7FF => self.audio.sid.read((addr & 0x1F) as u8),
            0xD800..=0xDBFF => {
                (self.color_ram[usize::from(addr & 0x03FF)] & 0x0F)
                    | (self.vic.last_bus_byte & 0xF0)
            }
            0xDC00..=0xDCFF => {
                let (ext_pa, ext_pb) = evaluate_cia1_ports(
                    self.cia1.port_a_output(),
                    self.cia1.port_b_output(),
                    self.joy2_active_low,
                    self.joy1_active_low,
                    &self.kbd_matrix,
                );
                self.cia1.peek((addr & 0x0F) as u8, ext_pa, ext_pb)
            }
            0xDD00..=0xDDFF => self
                .cia2
                .peek((addr & 0x0F) as u8, self.cia2_ext_pa(), 0xFF),
            0xDE00..=0xDEFF => self.cart.read_io1((addr & 0xFF) as u8),
            0xDF00..=0xDFFF => self.cart.read_io2((addr & 0xFF) as u8),
            _ => 0xFF,
        }
    }

    /// Writes an I/O register in `$D000..=$DFFF`.
    fn write_io(&mut self, addr: u16, val: u8) {
        self.dirty_pages[0] |= 1u64 << 16;
        match addr {
            0xD000..=0xD3FF => self.vic.write((addr & 0x3F) as u8, val),
            0xD400..=0xD7FF => self.audio.sid.write((addr & 0x1F) as u8, val),
            0xD800..=0xDBFF => self.color_ram[usize::from(addr & 0x03FF)] = val & 0x0F,
            0xDC00..=0xDCFF => self.cia1.write((addr & 0x0F) as u8, val),
            0xDD00..=0xDDFF => self.cia2.write((addr & 0x0F) as u8, val),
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
                init_hle_kernal_state(
                    &mut self.ram,
                    &mut self.color_ram,
                    &mut self.vic,
                    &mut self.cia1,
                    &mut self.cia2,
                    self.config.region,
                );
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

                // 3. Check `.t64` first entry auto-load
                if let Some(entry) = self.tape.t64_entries.first().cloned() {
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
            }
            hle_trap::IOINIT => {
                self.cia1.reset();
                self.cia2.reset();
            }
            hle_trap::RAMTAS => {
                self.ram[0x0002..0x0100].fill(0);
                self.ram[0x0200..0x0400].fill(0);
            }
            hle_trap::RESTOR => {
                self.ram[0x0314] = 0x31;
                self.ram[0x0315] = 0xEA;
                self.ram[0x0318] = 0x47;
                self.ram[0x0319] = 0xFE;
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
                    self.dirty_pages[0] |= 1u64 << 0; // page 0 ($0400..$07FF)
                }
                set_carry(cpu, false);
            }
            hle_trap::LOAD => {
                // A: 0 = LOAD, 1.. = VERIFY; X/Y = override load addr when secondary == 0
                let verify = cpu.a != 0;
                let override_addr = u16::from_le_bytes([cpu.x, cpu.y]);
                let name = String::from_utf8_lossy(&self.hle_io.filename).to_string();
                let loaded_bytes = if self.hle_io.device == 1 {
                    self.tape.t64_entries.first().map(|e| {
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
                // Acknowledge CIA1 interrupt latch
                let _ = self.cia1.read(cia_reg::ICR, 0xFF, 0xFF);
            }
            hle_trap::NMI_DEFAULT => {
                // Acknowledge CIA2 interrupt latch
                let _ = self.cia2.read(cia_reg::ICR, 0xFF, 0xFF);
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
        C64BusState {
            cpu_port_ddr: self.cpu_port_ddr,
            cpu_port_data: self.cpu_port_data,
            color_ram: self.color_ram.to_vec(),
            vic: self.vic.save_state(),
            cia1: self.cia1.clone(),
            cia2: self.cia2.clone(),
            audio: self.audio.save_state(),
            cart: self.cart.save_state(),
            drive1541: self.drive1541.save_state(),
            tape: self.tape.save_state(),
            hle_io: self.hle_io.clone(),
            nmi_prev_line: self.nmi_prev_line,
            nmi_edge_latched: self.nmi_edge_latched,
            restore_pressed: self.restore_pressed,
            mouse_x_accum: self.mouse_x_accum,
            mouse_y_accum: self.mouse_y_accum,
            mouse_buttons: self.mouse_buttons,
            kbd_matrix: self.kbd_matrix,
            joy1_active_low: self.joy1_active_low,
            joy2_active_low: self.joy2_active_low,
            total_cycles: self.total_cycles,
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
        self.kbd_matrix = s.kbd_matrix;
        self.joy1_active_low = s.joy1_active_low;
        self.joy2_active_low = s.joy2_active_low;
        self.total_cycles = s.total_cycles;
        self.dirty_pages = [u64::MAX, u64::MAX];
        Ok(())
    }
}

impl Bus6502 for C64Bus {
    #[inline]
    fn on_cycle(&mut self) {
        self.total_cycles = self.total_cycles.wrapping_add(1);
        let clock_hz = self.config.region.clock_hz();
        let tod_hz = self.config.region.tod_hz();

        // 1. Step VIC-II (renders 8 px, updates badlines, sprite DMA, raster IRQ, BA line)
        let bank = (!self.cia2.port_a_output()) & 0x03;
        let ultimax = self.cart.exrom && !self.cart.game;
        let ram = &self.ram;
        let chargen = &self.chargen_rom;
        let cart = &self.cart;
        let color_ram = &self.color_ram;
        self.vic.step_cycle(
            |addr14| {
                let a = addr14 & 0x3FFF;
                if ultimax && a >= 0x3000 {
                    return cart.read_romh(0x1000 | (a & 0x0FFF));
                }
                if (bank == 0 || bank == 2) && (0x1000..0x2000).contains(&a) {
                    return chargen[usize::from(a & 0x0FFF)];
                }
                ram[(usize::from(bank) << 14) | usize::from(a)]
            },
            color_ram,
        );

        // 2. Step Dual CIA 6526 (CIA1 -> IRQ, CIA2 -> NMI)
        self.cia1.step_cycle(clock_hz, tod_hz);
        self.cia2.step_cycle(clock_hz, tod_hz);

        // 3. Step Datasette `.tap` pulses -> CIA1 FLAG falling edge
        let tape_motor_on = (self.effective_cpu_port() & 0x20) == 0;
        if self.tape.step_tap_cycle(tape_motor_on) {
            self.cia1.pulse_flag();
        }

        // 4. Step MOS 6581 / 8580 SID audio chip
        self.audio.step_cycle();

        // 5. Step cycle-synced 1541 floppy drive (when enabled)
        if self.drive1541.enabled {
            let pa_out = self.cia2.port_a_output();
            let c64_atn_low = (pa_out & 0x08) != 0;
            let c64_clk_low = (pa_out & 0x10) != 0;
            let c64_data_low = (pa_out & 0x20) != 0;
            self.drive1541.step_for_c64_cycle(
                clock_hz,
                c64_atn_low,
                c64_clk_low,
                c64_data_low,
                &self.disk,
            );
        }

        // 6. Track rising NMI edges mid-instruction for exact NMI hijacking & zero missed edges
        let nmi_now = self.nmi_line();
        if nmi_now && !self.nmi_prev_line {
            self.nmi_edge_latched = true;
        }
        self.nmi_prev_line = nmi_now;
    }

    #[inline]
    fn rdy_low(&self) -> bool {
        self.vic.ba_low
    }

    #[inline]
    fn take_nmi_hijack(&mut self) -> bool {
        self.take_nmi_edge()
    }

    #[inline]
    fn read(&mut self, addr: u16) -> u8 {
        match addr {
            0x0000 => self.cpu_port_ddr,
            0x0001 => self.effective_cpu_port(),
            0x0002..=0x0FFF => self.ram[usize::from(addr)],
            0x1000..=0x7FFF => {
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
            0xC000..=0xCFFF => {
                if self.pla().ultimax {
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
        match addr {
            0x0000 => {
                self.cpu_port_ddr = val;
                self.write_ram_byte(0x0000, val);
            }
            0x0001 => {
                self.cpu_port_data = val;
                self.write_ram_byte(0x0001, val);
            }
            0x0002..=0x0FFF => self.write_ram_byte(addr, val),
            0x1000..=0x7FFF | 0xC000..=0xCFFF => {
                if !self.pla().ultimax {
                    self.write_ram_byte(addr, val);
                }
            }
            0x8000..=0x9FFF => {
                let pla = self.pla();
                if pla.roml_at_8000 {
                    self.cart.write_roml(addr & 0x1FFF, val);
                }
                if !pla.ultimax {
                    self.write_ram_byte(addr, val);
                }
            }
            0xA000..=0xBFFF => {
                let pla = self.pla();
                if pla.romh_at_a000 {
                    self.cart.write_romh(addr & 0x1FFF, val);
                }
                if !pla.ultimax {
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
                if pla.romh_at_e000 {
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
    }
}
