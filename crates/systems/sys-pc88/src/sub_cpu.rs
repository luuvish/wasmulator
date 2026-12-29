// SPDX-License-Identifier: MIT
//! NEC PC-8801 Sub-CPU (FDD Unit) subsystem:
//! - Independent `CpuZ80` @ 4 MHz with `16 KiB` Sub-RAM (`$4000..=$7FFF`) and Sub-ROM (`$0000..=$3FFF`)
//! - Authentic cross-linked dual `i8255` PPI handshake (`$FC..=$FF` on both Main & Sub CPUs)
//! - NEC μPD765A FDC (`$FA` MSR, `$FB` Data, `$F4` drive/density, `$F8` motor/TC strobe) backed by
//!   `wasmulator-fdc-disk::Upd765` (writable `.d88`/`.d77`/`.dsk` Drives 1 & 2)
//! - Complete clean-room HLE Sub-CPU Disk BIOS protocol (`0x00..=0x17`) servicing the real `i8255`
//!   handshake directly over `Upd765` whenever optional BYO `pc88-disk` ROM is not mounted.

use serde::{Deserialize, Serialize};
use wasmulator_core_api::BlockStorage;
use wasmulator_cpu_z80::BusZ80;
use wasmulator_fdc_disk::{
    D88MediaType, Upd765, Upd765Error, Upd765MediaKind, Upd765Snapshot, UPD765_DEFAULT_CLOCK_HZ,
};

/// Sub-CPU RAM size (`16 KiB`, `$4000..=$7FFF`).
pub const SUB_RAM_SIZE: usize = 16_384;
/// Default Sub-RAM disk sector buffer address (`$5000`, offset `0x1000` inside `$4000..=$7FFF`).
pub const SUB_DISK_BUFFER_ADDR: u16 = 0x5000;
const SUB_DISK_BUFFER_OFFSET: usize = 0x1000;

/// Clean-room 2 KiB Sub-CPU Z80 ROM implementing standard documented PC-8801 Sub-ROM
/// FDC & PPI helper entry points so custom `0x0D` Sub-CPU RAM loaders run cleanly without
/// needing a proprietary BYO `pc88-disk` ROM:
/// - `$0000`: HLE idle loop & `0x0D` return sentinel (`DI; LD SP, $8000; IM 1; NOP; JR -3`)
/// - `$0010` (`RST $10`): PPI receive byte from Main CPU into `A`
/// - `$0018` (`RST $18`): PPI send byte `A` to Main CPU
/// - `$0020` (`RST $20`) / `$02A4`: FDC write command/param byte `A` (`$FA`/`$FB`)
/// - `$0038`: IM 1 FDC IRQ wake handler (`RETI`)
/// - `$004B`: PPI double-edge fast send 2 bytes from `(HL)` (`INC HL; INC HL`)
/// - `$0066`: NMI (`RETN`)
/// - `$00C1`: Return to Sub-ROM command loop (`JP $0000` -> re-enters HLE)
/// - `$015D` / `$0196`: FDC Recalibrate drive `C` (`0x07`) + Sense Interrupt Status (`$7F0D`)
/// - `$01AA`: FDC Seek drive `C` to track `D` (`0x0F`, `cyl = D >> 1`) + Sense Interrupt (`$7F0D`)
/// - `$0263`: FDC Read Result Phase bytes into `$7F0D..$7F13`
/// - `$029A`: FDC read data/result byte into `A` (`$FA`/`$FB`)
/// - `$040E`: Compute uPD765A `HD/US` byte `((D & 1) << 2) | (C & 3)` into `A`
const fn build_hle_sub_rom_stub() -> [u8; 2048] {
    let mut rom = [0xC9u8; 2048]; // Safe RET fill

    // $0000: DI; LD SP, $8000; IM 1; NOP; JR $0006
    let reset: [u8; 9] = [0xF3, 0x31, 0x00, 0x80, 0xED, 0x56, 0x00, 0x18, 0xFD];
    let mut i = 0;
    while i < reset.len() {
        rom[i] = reset[i];
        i += 1;
    }

    // $0010 (RST $10): JP $00D0 (PPI_RECV_BYTE)
    rom[0x0010] = 0xC3;
    rom[0x0011] = 0xD0;
    rom[0x0012] = 0x00;

    // $0018 (RST $18): JP $0080 (PPI_SEND_BYTE)
    rom[0x0018] = 0xC3;
    rom[0x0019] = 0x80;
    rom[0x001A] = 0x00;

    // $0020 (RST $20): JP $02A4 (FDC_WRITE)
    rom[0x0020] = 0xC3;
    rom[0x0021] = 0xA4;
    rom[0x0022] = 0x02;

    // $0038: IM 1 FDC IRQ wake handler -> RETI
    rom[0x0038] = 0xED;
    rom[0x0039] = 0x4D;

    // $004B: PPI_FAST_SEND_2B -> JP $0100
    rom[0x004B] = 0xC3;
    rom[0x004C] = 0x00;
    rom[0x004D] = 0x01;

    // $0066: NMI -> RETN
    rom[0x0066] = 0xED;
    rom[0x0067] = 0x45;

    // $0080: PPI_SEND_BYTE (A -> Main CPU via Sub Port B $FD, authentic ctrl=$91 handshake)
    let ppi_send: [u8; 33] = [
        0xF5, // PUSH AF
        0xDB, 0xFE, // IN A, ($FE)       ; wait Main.RFD (bit 1) == 1
        0xE6, 0x02, // AND $02
        0x28, 0xFA, // JR Z, $0081
        0xF1, // POP AF
        0xD3, 0xFD, // OUT ($FD), A      ; Sub Port B -> Main Port A ($FC)
        0xF5, // PUSH AF
        0x3E, 0x09, // LD A, $09         ; Sub.DAV = 1
        0xD3, 0xFF, // OUT ($FF), A
        0xDB, 0xFE, // IN A, ($FE)       ; wait Main.DAC (bit 2) == 1
        0xE6, 0x04, // AND $04
        0x28, 0xFA, // JR Z, $008F
        0x3E, 0x08, // LD A, $08         ; Sub.DAV = 0
        0xD3, 0xFF, // OUT ($FF), A
        0xDB, 0xFE, // IN A, ($FE)       ; wait Main.DAC (bit 2) == 0
        0xE6, 0x04, // AND $04
        0x20, 0xFA, // JR NZ, $0099
        0xF1, // POP AF
        0xC9, // RET
    ];
    i = 0;
    while i < ppi_send.len() {
        rom[0x0080 + i] = ppi_send[i];
        i += 1;
    }

    // $00C1: Sub-ROM Command Loop entry -> JP $0000 (triggers HLE re-entry)
    rom[0x00C1] = 0xC3;
    rom[0x00C2] = 0x00;
    rom[0x00C3] = 0x00;

    // $00D0: PPI_RECV_BYTE (returns byte from Main CPU in A via Sub Port A $FC)
    let ppi_recv: [u8; 33] = [
        0x3E, 0x0B, // LD A, $0B         ; Sub.RFD = 1
        0xD3, 0xFF, // OUT ($FF), A
        0xDB, 0xFE, // IN A, ($FE)       ; wait Main.DAV (bit 0) == 1
        0xE6, 0x01, // AND $01
        0x28, 0xFA, // JR Z, $00D4
        0x3E, 0x0A, // LD A, $0A         ; Sub.RFD = 0
        0xD3, 0xFF, // OUT ($FF), A
        0xDB, 0xFC, // IN A, ($FC)       ; Sub Port A <- Main Port B ($FD)
        0xF5, // PUSH AF
        0x3E, 0x0D, // LD A, $0D         ; Sub.DAC = 1
        0xD3, 0xFF, // OUT ($FF), A
        0xDB, 0xFE, // IN A, ($FE)       ; wait Main.DAV (bit 0) == 0
        0xE6, 0x01, // AND $01
        0x20, 0xFA, // JR NZ, $00E5
        0x3E, 0x0C, // LD A, $0C         ; Sub.DAC = 0
        0xD3, 0xFF, // OUT ($FF), A
        0xF1, // POP AF
        0xC9, // RET
    ];
    i = 0;
    while i < ppi_recv.len() {
        rom[0x00D0 + i] = ppi_recv[i];
        i += 1;
    }

    // $0100: PPI_FAST_SEND_2B (double-edge fast send 2 bytes from (HL), advancing HL by 2)
    let ppi_fast_send_2b: [u8; 35] = [
        0xDB, 0xFE, // IN A, ($FE)       ; wait Main.RFD (bit 1) == 1
        0xE6, 0x02, // AND $02
        0x28, 0xFA, // JR Z, $0100
        0x7E, // LD A, (HL)        ; byte 0
        0x23, // INC HL
        0xD3, 0xFD, // OUT ($FD), A      ; Sub Port B -> Main Port A ($FC)
        0x3E, 0x09, // LD A, $09         ; Sub.DAV = 1
        0xD3, 0xFF, // OUT ($FF), A
        0xDB, 0xFE, // IN A, ($FE)       ; wait Main.DAC (bit 2) == 1
        0xE6, 0x04, // AND $04
        0x28, 0xFA, // JR Z, $010E
        0x7E, // LD A, (HL)        ; byte 1
        0x23, // INC HL
        0xD3, 0xFD, // OUT ($FD), A      ; Sub Port B -> Main Port A ($FC)
        0x3E, 0x08, // LD A, $08         ; Sub.DAV = 0
        0xD3, 0xFF, // OUT ($FF), A
        0xDB, 0xFE, // IN A, ($FE)       ; wait Main.DAC (bit 2) == 0
        0xE6, 0x04, // AND $04
        0x20, 0xFA, // JR NZ, $011C
        0xC9, // RET
    ];
    i = 0;
    while i < ppi_fast_send_2b.len() {
        rom[0x0100 + i] = ppi_fast_send_2b[i];
        i += 1;
    }

    // $015D: FDC_RECALIBRATE alias -> JP $0196
    rom[0x015D] = 0xC3;
    rom[0x015E] = 0x96;
    rom[0x015F] = 0x01;

    // $0196: FDC_RECALIBRATE (drive = C & 3) -> JP $0300
    rom[0x0196] = 0xC3;
    rom[0x0197] = 0x00;
    rom[0x0198] = 0x03;

    // $01AA: FDC_SEEK (drive = C & 3, track = D -> cyl = D >> 1) -> JP $0330
    rom[0x01AA] = 0xC3;
    rom[0x01AB] = 0x30;
    rom[0x01AC] = 0x03;

    // $0263: FDC_READ_RESULT (reads result bytes into $7F0D..$7F13) -> JP $02D0
    rom[0x0263] = 0xC3;
    rom[0x0264] = 0xD0;
    rom[0x0265] = 0x02;

    // $029A: FDC_READ (reads byte from $FB when MSR & $C0 == $C0) -> JP $02C0
    rom[0x029A] = 0xC3;
    rom[0x029B] = 0xC0;
    rom[0x029C] = 0x02;

    // $02A4: FDC_WRITE (writes A to $FB when MSR & $C0 == $80; preserves AF, BC, DE, HL)
    let fdc_write: [u8; 13] = [
        0xF5, // PUSH AF
        0xDB, 0xFA, // IN A, ($FA)
        0xE6, 0xC0, // AND $C0
        0xFE, 0x80, // CP $80
        0x20, 0xF8, // JR NZ, $02A5
        0xF1, // POP AF
        0xD3, 0xFB, // OUT ($FB), A
        0xC9, // RET
    ];
    i = 0;
    while i < fdc_write.len() {
        rom[0x02A4 + i] = fdc_write[i];
        i += 1;
    }

    // $02C0: FDC_READ body
    let fdc_read: [u8; 11] = [
        0xDB, 0xFA, // IN A, ($FA)
        0xE6, 0xC0, // AND $C0
        0xFE, 0xC0, // CP $C0
        0x20, 0xF8, // JR NZ, $02C0
        0xDB, 0xFB, // IN A, ($FB)
        0xC9, // RET
    ];
    i = 0;
    while i < fdc_read.len() {
        rom[0x02C0 + i] = fdc_read[i];
        i += 1;
    }

    // $02D0: FDC_READ_RESULT body (stores result phase bytes at $7F0D..$7F13)
    let fdc_result: [u8; 30] = [
        0xE5, // PUSH HL
        0xC5, // PUSH BC
        0x21, 0x0D, 0x7F, // LD HL, $7F0D
        0x06, 0x07, // LD B, $07
        // $02D7 (loop):
        0xDB, 0xFA, // IN A, ($FA)
        0xE6, 0x10, // AND $10 (CB)
        0x28, 0x0E, // JR Z, $02EB (+14 -> POP BC)
        0xDB, 0xFA, // IN A, ($FA)
        0xE6, 0xC0, // AND $C0
        0xFE, 0xC0, // CP $C0
        0x20, 0xF2, // JR NZ, $02D7 (-14)
        0xDB, 0xFB, // IN A, ($FB)
        0x77, // LD (HL), A
        0x23, // INC HL
        0x10, 0xEC, // DJNZ $02D7 (-20)
        // $02EB (done):
        0xC1, // POP BC
        0xE1, // POP HL
        0xC9, // RET
    ];
    i = 0;
    while i < fdc_result.len() {
        rom[0x02D0 + i] = fdc_result[i];
        i += 1;
    }

    // $0300: FDC_RECALIBRATE body (drive = C & 3)
    let fdc_recal: [u8; 33] = [
        0x3E, 0x07, // LD A, $07 (Recalibrate)
        0xCD, 0xA4, 0x02, // CALL $02A4
        0x79, // LD A, C
        0xE6, 0x03, // AND $03
        0xCD, 0xA4, 0x02, // CALL $02A4
        0xFB, // EI
        0x76, // HALT
        0xF3, // DI
        0x3E, 0x08, // LD A, $08 (Sense Interrupt Status)
        0xCD, 0xA4, 0x02, // CALL $02A4
        0xCD, 0x9A, 0x02, // CALL $029A (ST0)
        0x32, 0x0D, 0x7F, // LD ($7F0D), A
        0xCD, 0x9A, 0x02, // CALL $029A (PCN)
        0x32, 0x0E, 0x7F, // LD ($7F0E), A
        0xB7, // OR A (CF = 0)
        0xC9, // RET
    ];
    i = 0;
    while i < fdc_recal.len() {
        rom[0x0300 + i] = fdc_recal[i];
        i += 1;
    }

    // $0330: FDC_SEEK body (drive = C & 3, track = D -> cyl = D >> 1)
    let fdc_seek: [u8; 39] = [
        0x3E, 0x0F, // LD A, $0F (Seek)
        0xCD, 0xA4, 0x02, // CALL $02A4
        0xCD, 0x0E, 0x04, // CALL $040E (HD/US)
        0xCD, 0xA4, 0x02, // CALL $02A4
        0x7A, // LD A, D
        0xCB, 0x3F, // SRL A (cyl = track >> 1)
        0xCD, 0xA4, 0x02, // CALL $02A4
        0xFB, // EI
        0x76, // HALT
        0xF3, // DI
        0x3E, 0x08, // LD A, $08 (Sense Interrupt Status)
        0xCD, 0xA4, 0x02, // CALL $02A4
        0xCD, 0x9A, 0x02, // CALL $029A (ST0)
        0x32, 0x0D, 0x7F, // LD ($7F0D), A
        0xCD, 0x9A, 0x02, // CALL $029A (PCN)
        0x32, 0x0E, 0x7F, // LD ($7F0E), A
        0xB7, // OR A (CF = 0)
        0xC9, // RET
    ];
    i = 0;
    while i < fdc_seek.len() {
        rom[0x0330 + i] = fdc_seek[i];
        i += 1;
    }

    // $040E: FDC_HD_US -> A = ((D & 1) << 2) | (C & 3), preserving BC, DE, HL
    let fdc_hd_us: [u8; 13] = [
        0x7A, // LD A, D
        0xE6, 0x01, // AND $01
        0x07, // RLCA
        0x07, // RLCA
        0xC5, // PUSH BC
        0x47, // LD B, A
        0x79, // LD A, C
        0xE6, 0x03, // AND $03
        0xB0, // OR B
        0xC1, // POP BC
        0xC9, // RET
    ];
    i = 0;
    while i < fdc_hd_us.len() {
        rom[0x040E + i] = fdc_hd_us[i];
        i += 1;
    }

    rom
}

const HLE_SUB_ROM_STUB: [u8; 2048] = build_hle_sub_rom_stub();

/// Port C handshake bit masks (output on bits `7..4`, mirrored as peer input on bits `3..0`).
pub mod ppi_bits {
    pub const OUT_DAV: u8 = 0x10;
    pub const OUT_RFD: u8 = 0x20;
    pub const OUT_DAC: u8 = 0x40;
    pub const OUT_ATN: u8 = 0x80;

    pub const IN_DAV: u8 = 0x01;
    pub const IN_RFD: u8 = 0x02;
    pub const IN_DAC: u8 = 0x04;
    pub const IN_ATN: u8 = 0x08;
}

/// One side of the cross-linked PC-8801 `i8255` PPI (`$FC` Port A, `$FD` Port B, `$FE` Port C, `$FF` Ctrl).
#[derive(Copy, Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Ppi8255Side {
    pub port_a_out: u8,
    pub port_b_out: u8,
    pub port_c_out: u8,
    pub ctrl: u8,
}

impl Default for Ppi8255Side {
    fn default() -> Self {
        Self::new()
    }
}

impl Ppi8255Side {
    pub const fn new() -> Self {
        Self {
            port_a_out: 0,
            port_b_out: 0,
            port_c_out: 0,
            // Authentic PC-8801 Mode 0 ($91): Port A ($FC) input, Port B ($FD) output,
            // Port C upper ($FE[7:4]) output, Port C lower ($FE[3:0]) input.
            ctrl: 0x91,
        }
    }

    /// Writes `val` to register `0..=3` (`$FC..=$FF`).
    #[inline]
    pub fn write_port(&mut self, reg: u8, val: u8) {
        match reg & 3 {
            0 => self.port_a_out = val,
            1 => self.port_b_out = val,
            2 => self.port_c_out = val,
            3 => {
                if (val & 0x80) != 0 {
                    // Mode Set Control Word
                    self.ctrl = val;
                    self.port_a_out = 0;
                    self.port_b_out = 0;
                    self.port_c_out = 0;
                } else {
                    // Bit Set/Reset (BSR) on Port C
                    let bit = (val >> 1) & 0x07;
                    if (val & 0x01) != 0 {
                        self.port_c_out |= 1u8 << bit;
                    } else {
                        self.port_c_out &= !(1u8 << bit);
                    }
                }
            }
            _ => {}
        }
    }

    /// Reads register `0..=3` (`$FC..=$FF`), observing `peer`'s cross-wired outputs.
    #[inline]
    pub const fn read_port(&self, reg: u8, peer: &Self) -> u8 {
        match reg & 3 {
            0 => {
                if (self.ctrl & 0x10) != 0 {
                    peer.port_b_out
                } else {
                    self.port_a_out
                }
            }
            1 => {
                // Main Port B reads Sub Port A; Sub Port B reads Main Port A
                if (self.ctrl & 0x02) != 0 {
                    peer.port_a_out
                } else {
                    self.port_b_out
                }
            }
            2 => {
                let hi = if (self.ctrl & 0x08) != 0 {
                    (peer.port_c_out & 0x0F) << 4
                } else {
                    self.port_c_out & 0xF0
                };
                let lo = if (self.ctrl & 0x01) != 0 {
                    (peer.port_c_out >> 4) & 0x0F
                } else {
                    self.port_c_out & 0x0F
                };
                hi | lo
            }
            _ => self.ctrl,
        }
    }
}

/// Cross-linked Main <-> Sub `i8255` PPI pair (`$FC..=$FF`).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct PpiLink {
    pub main: Ppi8255Side,
    pub sub: Ppi8255Side,
}

impl PpiLink {
    pub const fn new() -> Self {
        Self {
            main: Ppi8255Side::new(),
            sub: Ppi8255Side::new(),
        }
    }

    pub fn reset(&mut self) {
        self.main = Ppi8255Side::new();
        self.sub = Ppi8255Side::new();
    }

    #[inline]
    pub fn main_read(&self, reg: u8) -> u8 {
        self.main.read_port(reg, &self.sub)
    }

    #[inline]
    pub fn main_write(&mut self, reg: u8, val: u8) {
        self.main.write_port(reg, val);
    }

    #[inline]
    pub fn sub_read(&self, reg: u8) -> u8 {
        self.sub.read_port(reg, &self.main)
    }

    #[inline]
    pub fn sub_write(&mut self, reg: u8, val: u8) {
        self.sub.write_port(reg, val);
    }
}

/// HLE Sub-CPU PPI handshake phase.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
enum HlePpiPhase {
    #[default]
    WaitMainDavHigh,
    WaitMainDavLow,
    FastRecvWaitMainDavHigh,
    FastRecvWaitMainDavLow,
    SendWaitMainRfdHigh,
    SendWaitMainDacHigh,
    SendWaitMainDacLow,
    FastSendWaitMainRfdHigh,
    FastSendWaitMainDacHigh,
    FastSendWaitMainDacLow,
    Fast16WaitMainRfdHigh,
    Fast16WaitMainDacHigh,
    Fast16WaitMainDacLow,
}

/// Transfer protocol mode for queued HLE Sub -> Main responses.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
enum HleTxMode {
    #[default]
    Standard,
    /// Double-edge Fast Send (`0x12` / `0x15`): 2 bytes per DAV cycle (rising + falling edge).
    FastDoubleEdge,
    /// 16-bit 2-port Fast Send (`0x13`, Main `ctrl=$93`): 2 bytes via `$FC`+`$FD` per edge.
    Fast16Bit,
}

/// Active HLE Sub-CPU FDD command state.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
enum HleDiskCmd {
    #[default]
    Idle,
    /// Collecting fixed parameter bytes before executing `cmd`.
    RecvParams {
        cmd: u8,
        expected: u8,
        buf: [u8; 8],
        len: u8,
    },
    /// Receiving write payload bytes (`0x01`/`0x11` Write Data, `0x0A`/`0x0C` Write Mem, `0x16` Fast Write Mem).
    RecvPayload {
        cmd: u8,
        drive: u8,
        track: u8,
        sector: u8,
        sectors: u8,
        mem_addr: u16,
        expected_bytes: usize,
        received: usize,
        fast_double_edge: bool,
    },
}

/// Complete clean-room HLE Sub-CPU Disk BIOS protocol engine implementing NEC PC-8801 commands
/// `0x00`..=`0x17` directly over `PpiLink` and `Upd765`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct HleSubDiskBios {
    phase: HlePpiPhase,
    cmd: HleDiskCmd,
    /// Latches `Main.ATN` across the real PC-8801 sequence `ATN=1 -> Sub.RFD=1 -> ATN=0 -> DAV=1`.
    atn_latched: bool,
    /// Last command result status (`0x00` = OK, bit 0 = error).
    pub last_result_status: u8,
    /// Sub-RAM start address of last `0x02`/`0x0E` Read Data buffer (default `$5000`).
    pub buffer_addr: u16,
    /// Number of bytes currently buffered at `buffer_addr` in Sub-RAM from last Read Data.
    pub buffer_len: usize,
    /// Queued response bytes to transmit to Main CPU via Sub -> Main PPI handshake.
    tx_queue: Vec<u8>,
    tx_pos: usize,
    tx_mode: HleTxMode,
    /// Pending `0x0D` Execute Sub-CPU target address (activated once `DAV` falls).
    pending_exec_addr: Option<u16>,
    /// Start address queued for `Pc88Machine` to load into `sub_cpu.pc` on `0x0D` handoff.
    exec_start_addr: Option<u16>,
    /// `true` while custom Z80 code uploaded via `0x0A` + `0x0D` owns the real `sub_cpu`.
    pub custom_sub_exec: bool,
    /// Per-drive density/mode flags configured by `0x17`.
    pub drive_modes: [u8; 2],
    /// Fast-mode flag toggled by `0x17`.
    pub fast_mode: bool,
}

impl Default for HleSubDiskBios {
    fn default() -> Self {
        Self::new()
    }
}

impl HleSubDiskBios {
    pub fn new() -> Self {
        Self {
            phase: HlePpiPhase::WaitMainDavHigh,
            cmd: HleDiskCmd::Idle,
            atn_latched: false,
            last_result_status: 0,
            buffer_addr: SUB_DISK_BUFFER_ADDR,
            buffer_len: 0,
            tx_queue: Vec::new(),
            tx_pos: 0,
            tx_mode: HleTxMode::Standard,
            pending_exec_addr: None,
            exec_start_addr: None,
            custom_sub_exec: false,
            drive_modes: [0, 0],
            fast_mode: false,
        }
    }

    pub fn reset(&mut self, ppi: &mut PpiLink) {
        self.phase = HlePpiPhase::WaitMainDavHigh;
        self.cmd = HleDiskCmd::Idle;
        self.atn_latched = false;
        self.last_result_status = 0;
        self.buffer_addr = SUB_DISK_BUFFER_ADDR;
        self.buffer_len = 0;
        self.tx_queue.clear();
        self.tx_pos = 0;
        self.tx_mode = HleTxMode::Standard;
        self.pending_exec_addr = None;
        self.exec_start_addr = None;
        self.custom_sub_exec = false;
        self.drive_modes = [0, 0];
        self.fast_mode = false;
        // Signal Sub-CPU Ready-For-Data (`Sub.RFD = 1` -> Main sees `C1 = 1`)
        ppi.sub.port_c_out = ppi_bits::OUT_RFD;
    }

    /// Re-enters HLE command loop cleanly when a `0x0D` custom Sub-CPU routine returns to Sub-ROM.
    pub fn reenter_hle_from_custom_exec(&mut self, ppi: &mut PpiLink) {
        self.custom_sub_exec = false;
        self.pending_exec_addr = None;
        self.exec_start_addr = None;
        self.phase = HlePpiPhase::WaitMainDavHigh;
        self.cmd = HleDiskCmd::Idle;
        self.atn_latched = false;
        self.tx_queue.clear();
        self.tx_pos = 0;
        self.tx_mode = HleTxMode::Standard;
        ppi.sub.ctrl = 0x91;
        ppi.sub.port_c_out = ppi_bits::OUT_RFD;
    }

    /// Consumes a newly triggered `0x0D` Sub-CPU execution start address, if any.
    #[inline]
    pub fn take_exec_start_addr(&mut self) -> Option<u16> {
        self.exec_start_addr.take()
    }

    #[inline]
    fn abort_tx_for_atn(&mut self, ppi: &mut PpiLink) {
        self.tx_queue.clear();
        self.tx_pos = 0;
        self.tx_mode = HleTxMode::Standard;
        self.atn_latched = true;
        self.phase = HlePpiPhase::WaitMainDavHigh;
        ppi.sub.port_c_out = ppi_bits::OUT_RFD;
    }

    #[inline]
    fn finish_tx_to_idle(&mut self, ppi: &mut PpiLink) {
        self.tx_queue.clear();
        self.tx_pos = 0;
        self.tx_mode = HleTxMode::Standard;
        self.phase = HlePpiPhase::WaitMainDavHigh;
        ppi.sub.port_c_out = ppi_bits::OUT_RFD;
    }

    /// Advances the HLE Sub-CPU `i8255` PPI handshake state machine until steady state.
    pub fn poll_ppi(
        &mut self,
        ppi: &mut PpiLink,
        sub_ram: &mut [u8],
        fdc: &mut Upd765,
        dirty_sub_ram: &mut bool,
    ) {
        if self.custom_sub_exec {
            return;
        }
        for _ in 0..32 {
            let main_c = ppi.main.port_c_out;
            let main_dav = (main_c & ppi_bits::OUT_DAV) != 0;
            let main_rfd = (main_c & ppi_bits::OUT_RFD) != 0;
            let main_dac = (main_c & ppi_bits::OUT_DAC) != 0;
            let main_atn = (main_c & ppi_bits::OUT_ATN) != 0;

            match self.phase {
                HlePpiPhase::WaitMainDavHigh => {
                    // Latch ATN across the real hardware sequence: ATN=1 -> wait Sub.RFD=1 -> ATN=0 -> DAV=1
                    if main_atn {
                        self.atn_latched = true;
                    }
                    // Ensure Sub.RFD is asserted while waiting for Main -> Sub byte
                    ppi.sub.port_c_out = ppi_bits::OUT_RFD;
                    if main_dav {
                        // Authentic PC-8801 PPI ($91): Main sends via Port B ($FD -> main.port_b_out)
                        let byte = ppi.main.port_b_out;
                        let is_atn = main_atn || self.atn_latched;
                        self.atn_latched = false;
                        // Acknowledge byte: drop RFD, raise DAC
                        ppi.sub.port_c_out = ppi_bits::OUT_DAC;
                        self.phase = HlePpiPhase::WaitMainDavLow;
                        self.on_main_byte(byte, is_atn, sub_ram, fdc, dirty_sub_ram);
                    } else {
                        break;
                    }
                }
                HlePpiPhase::WaitMainDavLow => {
                    if !main_dav {
                        // Main dropped DAV; drop DAC. Check for 0x0D handoff, 0x16 fast recv, or TX queue.
                        if let Some(addr) = self.pending_exec_addr.take() {
                            ppi.sub.port_c_out = 0;
                            self.custom_sub_exec = true;
                            self.exec_start_addr = Some(addr);
                            self.phase = HlePpiPhase::WaitMainDavHigh;
                            break;
                        }
                        if matches!(
                            self.cmd,
                            HleDiskCmd::RecvPayload {
                                fast_double_edge: true,
                                ..
                            }
                        ) {
                            ppi.sub.port_c_out = ppi_bits::OUT_RFD;
                            self.phase = HlePpiPhase::FastRecvWaitMainDavHigh;
                        } else if self.tx_pos < self.tx_queue.len() {
                            ppi.sub.port_c_out = 0;
                            self.phase = match self.tx_mode {
                                HleTxMode::Standard => HlePpiPhase::SendWaitMainRfdHigh,
                                HleTxMode::FastDoubleEdge => HlePpiPhase::FastSendWaitMainRfdHigh,
                                HleTxMode::Fast16Bit => HlePpiPhase::Fast16WaitMainRfdHigh,
                            };
                        } else {
                            ppi.sub.port_c_out = ppi_bits::OUT_RFD;
                            self.phase = HlePpiPhase::WaitMainDavHigh;
                        }
                    } else {
                        break;
                    }
                }
                HlePpiPhase::FastRecvWaitMainDavHigh => {
                    if main_atn {
                        self.cmd = HleDiskCmd::Idle;
                        self.atn_latched = true;
                        self.phase = HlePpiPhase::WaitMainDavHigh;
                        ppi.sub.port_c_out = ppi_bits::OUT_RFD;
                        continue;
                    }
                    ppi.sub.port_c_out = ppi_bits::OUT_RFD;
                    if main_dav {
                        let b0 = ppi.main.port_b_out;
                        if let HleDiskCmd::RecvPayload {
                            mem_addr,
                            expected_bytes,
                            received,
                            ..
                        } = &mut self.cmd
                        {
                            if *received < *expected_bytes {
                                let dst = usize::from(mem_addr.wrapping_add(*received as u16));
                                if (0x4000..0x8000).contains(&dst) {
                                    sub_ram[dst - 0x4000] = b0;
                                    *dirty_sub_ram = true;
                                }
                                *received += 1;
                            }
                        }
                        ppi.sub.port_c_out = ppi_bits::OUT_DAC;
                        self.phase = HlePpiPhase::FastRecvWaitMainDavLow;
                    } else {
                        break;
                    }
                }
                HlePpiPhase::FastRecvWaitMainDavLow => {
                    if !main_dav {
                        let b1 = ppi.main.port_b_out;
                        let mut done = false;
                        if let HleDiskCmd::RecvPayload {
                            mem_addr,
                            expected_bytes,
                            received,
                            ..
                        } = &mut self.cmd
                        {
                            if *received < *expected_bytes {
                                let dst = usize::from(mem_addr.wrapping_add(*received as u16));
                                if (0x4000..0x8000).contains(&dst) {
                                    sub_ram[dst - 0x4000] = b1;
                                    *dirty_sub_ram = true;
                                }
                                *received += 1;
                            }
                            if *received >= *expected_bytes {
                                done = true;
                            }
                        } else {
                            done = true;
                        }
                        ppi.sub.port_c_out = ppi_bits::OUT_RFD;
                        if done {
                            self.last_result_status = 0x00;
                            self.cmd = HleDiskCmd::Idle;
                            self.phase = HlePpiPhase::WaitMainDavHigh;
                        } else {
                            self.phase = HlePpiPhase::FastRecvWaitMainDavHigh;
                        }
                    } else {
                        break;
                    }
                }
                HlePpiPhase::SendWaitMainRfdHigh => {
                    if main_atn {
                        self.abort_tx_for_atn(ppi);
                        continue;
                    }
                    if self.tx_pos >= self.tx_queue.len() {
                        self.finish_tx_to_idle(ppi);
                        continue;
                    }
                    if main_rfd && !main_dac {
                        let b = self.tx_queue[self.tx_pos];
                        self.tx_pos += 1;
                        // Authentic PC-8801 PPI ($91): Sub sends via Port B ($FD -> sub.port_b_out -> Main $FC)
                        ppi.sub.port_b_out = b;
                        ppi.sub.port_c_out = ppi_bits::OUT_DAV;
                        self.phase = HlePpiPhase::SendWaitMainDacHigh;
                    } else {
                        break;
                    }
                }
                HlePpiPhase::SendWaitMainDacHigh => {
                    if main_atn {
                        self.abort_tx_for_atn(ppi);
                        continue;
                    }
                    if main_dac {
                        ppi.sub.port_c_out = 0;
                        self.phase = HlePpiPhase::SendWaitMainDacLow;
                    } else {
                        break;
                    }
                }
                HlePpiPhase::SendWaitMainDacLow => {
                    if main_atn {
                        self.abort_tx_for_atn(ppi);
                        continue;
                    }
                    if !main_dac {
                        if self.tx_pos < self.tx_queue.len() {
                            self.phase = HlePpiPhase::SendWaitMainRfdHigh;
                        } else {
                            self.finish_tx_to_idle(ppi);
                        }
                    } else {
                        break;
                    }
                }
                HlePpiPhase::FastSendWaitMainRfdHigh => {
                    if main_atn {
                        self.abort_tx_for_atn(ppi);
                        continue;
                    }
                    if self.tx_pos >= self.tx_queue.len() {
                        self.finish_tx_to_idle(ppi);
                        continue;
                    }
                    if main_rfd && !main_dac {
                        // Rising edge of DAV carries byte 0 of pair
                        let b0 = self.tx_queue[self.tx_pos];
                        self.tx_pos += 1;
                        ppi.sub.port_b_out = b0;
                        ppi.sub.port_c_out = ppi_bits::OUT_DAV;
                        self.phase = HlePpiPhase::FastSendWaitMainDacHigh;
                    } else {
                        break;
                    }
                }
                HlePpiPhase::FastSendWaitMainDacHigh => {
                    if main_atn {
                        self.abort_tx_for_atn(ppi);
                        continue;
                    }
                    if main_dac {
                        // Falling edge of DAV carries byte 1 of pair
                        let b1 = if self.tx_pos < self.tx_queue.len() {
                            let b = self.tx_queue[self.tx_pos];
                            self.tx_pos += 1;
                            b
                        } else {
                            0
                        };
                        ppi.sub.port_b_out = b1;
                        ppi.sub.port_c_out = 0;
                        self.phase = HlePpiPhase::FastSendWaitMainDacLow;
                    } else {
                        break;
                    }
                }
                HlePpiPhase::FastSendWaitMainDacLow => {
                    if main_atn {
                        self.abort_tx_for_atn(ppi);
                        continue;
                    }
                    if !main_dac {
                        if self.tx_pos < self.tx_queue.len() {
                            self.phase = HlePpiPhase::FastSendWaitMainRfdHigh;
                        } else {
                            self.finish_tx_to_idle(ppi);
                        }
                    } else {
                        break;
                    }
                }
                HlePpiPhase::Fast16WaitMainRfdHigh => {
                    if main_atn {
                        self.abort_tx_for_atn(ppi);
                        continue;
                    }
                    if self.tx_pos >= self.tx_queue.len() {
                        self.finish_tx_to_idle(ppi);
                        continue;
                    }
                    if main_rfd && !main_dac {
                        // 2-port Fast Send (`0x13`, Main ctrl=$93): byte 0 -> Sub Port B (Main $FC),
                        // byte 1 -> Sub Port A (Main $FD)
                        let b0 = self.tx_queue[self.tx_pos];
                        self.tx_pos += 1;
                        let b1 = if self.tx_pos < self.tx_queue.len() {
                            let b = self.tx_queue[self.tx_pos];
                            self.tx_pos += 1;
                            b
                        } else {
                            0
                        };
                        ppi.sub.port_b_out = b0;
                        ppi.sub.port_a_out = b1;
                        ppi.sub.port_c_out = ppi_bits::OUT_DAV;
                        self.phase = HlePpiPhase::Fast16WaitMainDacHigh;
                    } else {
                        break;
                    }
                }
                HlePpiPhase::Fast16WaitMainDacHigh => {
                    if main_atn {
                        self.abort_tx_for_atn(ppi);
                        continue;
                    }
                    if main_dac {
                        // Double-edge 2-port Fast Send: next 2 bytes on DAV falling edge
                        let b2 = if self.tx_pos < self.tx_queue.len() {
                            let b = self.tx_queue[self.tx_pos];
                            self.tx_pos += 1;
                            b
                        } else {
                            0
                        };
                        let b3 = if self.tx_pos < self.tx_queue.len() {
                            let b = self.tx_queue[self.tx_pos];
                            self.tx_pos += 1;
                            b
                        } else {
                            0
                        };
                        ppi.sub.port_b_out = b2;
                        ppi.sub.port_a_out = b3;
                        ppi.sub.port_c_out = 0;
                        self.phase = HlePpiPhase::Fast16WaitMainDacLow;
                    } else {
                        break;
                    }
                }
                HlePpiPhase::Fast16WaitMainDacLow => {
                    if main_atn {
                        self.abort_tx_for_atn(ppi);
                        continue;
                    }
                    if !main_dac {
                        if self.tx_pos < self.tx_queue.len() {
                            self.phase = HlePpiPhase::Fast16WaitMainRfdHigh;
                        } else {
                            self.finish_tx_to_idle(ppi);
                        }
                    } else {
                        break;
                    }
                }
            }
        }
    }

    fn on_main_byte(
        &mut self,
        byte: u8,
        atn: bool,
        sub_ram: &mut [u8],
        fdc: &mut Upd765,
        dirty_sub_ram: &mut bool,
    ) {
        if atn || matches!(self.cmd, HleDiskCmd::Idle) {
            self.start_command(byte, sub_ram, fdc);
            return;
        }

        let current = core::mem::take(&mut self.cmd);
        match current {
            HleDiskCmd::Idle => {
                self.start_command(byte, sub_ram, fdc);
            }
            HleDiskCmd::RecvParams {
                cmd,
                expected,
                mut buf,
                mut len,
            } => {
                if usize::from(len) < buf.len() {
                    buf[usize::from(len)] = byte;
                    len += 1;
                }
                if len >= expected {
                    self.execute_command_with_params(
                        cmd,
                        &buf[..usize::from(len)],
                        sub_ram,
                        fdc,
                        dirty_sub_ram,
                    );
                } else {
                    self.cmd = HleDiskCmd::RecvParams {
                        cmd,
                        expected,
                        buf,
                        len,
                    };
                }
            }
            HleDiskCmd::RecvPayload {
                cmd,
                drive,
                track,
                sector,
                sectors,
                mem_addr,
                expected_bytes,
                mut received,
                fast_double_edge,
            } => {
                let dst = usize::from(mem_addr.wrapping_add(received as u16));
                if (0x4000..0x8000).contains(&dst) {
                    sub_ram[dst - 0x4000] = byte;
                    *dirty_sub_ram = true;
                }
                received += 1;
                if received >= expected_bytes {
                    if cmd == 0x01 || cmd == 0x11 {
                        let buf_off =
                            usize::from(mem_addr.saturating_sub(0x4000)).min(sub_ram.len());
                        let avail = sub_ram.len().saturating_sub(buf_off);
                        let len = expected_bytes.min(avail);
                        self.buffer_addr = mem_addr;
                        self.buffer_len = len;
                        self.last_result_status = Self::fdc_write_sectors(
                            fdc,
                            drive,
                            track,
                            sector,
                            sectors,
                            &sub_ram[buf_off..buf_off + len],
                        );
                    } else {
                        self.last_result_status = 0x00;
                    }
                    self.cmd = HleDiskCmd::Idle;
                } else {
                    self.cmd = HleDiskCmd::RecvPayload {
                        cmd,
                        drive,
                        track,
                        sector,
                        sectors,
                        mem_addr,
                        expected_bytes,
                        received,
                        fast_double_edge,
                    };
                }
            }
        }
    }

    fn queue_sub_memory(&mut self, sub_ram: &[u8], addr: u16, len: usize, mode: HleTxMode) {
        self.tx_queue.clear();
        self.tx_pos = 0;
        self.tx_mode = mode;
        let clamped = len.min(SUB_RAM_SIZE);
        for i in 0..clamped {
            let a = usize::from(addr.wrapping_add(i as u16));
            let b = if (0x4000..0x8000).contains(&a) {
                sub_ram[a - 0x4000]
            } else if a < HLE_SUB_ROM_STUB.len() {
                HLE_SUB_ROM_STUB[a]
            } else {
                0x00
            };
            self.tx_queue.push(b);
        }
    }

    fn start_command(&mut self, cmd: u8, sub_ram: &[u8], fdc: &mut Upd765) {
        self.tx_queue.clear();
        self.tx_pos = 0;
        self.tx_mode = HleTxMode::Standard;

        match cmd {
            // 0x00: Initialize FDC & recalibrate mounted drives
            0x00 => {
                self.last_result_status = Self::fdc_init(fdc);
                self.cmd = HleDiskCmd::Idle;
            }
            // 0x01: Write Data / 0x11: Fast Write (params: sectors, drive, track, sector)
            0x01 | 0x11 => {
                self.cmd = HleDiskCmd::RecvParams {
                    cmd,
                    expected: 4,
                    buf: [0; 8],
                    len: 0,
                };
            }
            // 0x02: Read Data into Sub-RAM $5000 (params: sectors, drive, track, sector)
            0x02 => {
                self.cmd = HleDiskCmd::RecvParams {
                    cmd,
                    expected: 4,
                    buf: [0; 8],
                    len: 0,
                };
            }
            // 0x03: Send Data (standard 1B/cycle handshake from Sub-RAM buffer_addr [$5000])
            0x03 => {
                self.queue_sub_memory(
                    sub_ram,
                    self.buffer_addr,
                    self.buffer_len,
                    HleTxMode::Standard,
                );
                self.cmd = HleDiskCmd::Idle;
            }
            // 0x04: Copy (params: sectors, src_drive, src_track, src_sector, dst_drive, dst_track, dst_sector)
            0x04 => {
                self.cmd = HleDiskCmd::RecvParams {
                    cmd,
                    expected: 7,
                    buf: [0; 8],
                    len: 0,
                };
            }
            // 0x05: Format Track (params: drive, track)
            0x05 => {
                self.cmd = HleDiskCmd::RecvParams {
                    cmd,
                    expected: 2,
                    buf: [0; 8],
                    len: 0,
                };
            }
            // 0x06: Send Result Status
            0x06 => {
                self.tx_queue.push(self.last_result_status);
                self.tx_pos = 0;
                self.cmd = HleDiskCmd::Idle;
            }
            // 0x07: Send Drive Status (0 params -> bits 7..4: drive 3..0 connected, bits 3..0: disk set)
            0x07 => {
                let mut st = 0x30u8; // Drives 0 & 1 connected
                if fdc.is_disk_mounted(0) {
                    st |= 0x01;
                }
                if fdc.is_disk_mounted(1) {
                    st |= 0x02;
                }
                self.tx_queue.push(st);
                self.tx_pos = 0;
                self.cmd = HleDiskCmd::Idle;
            }
            // 0x08: Test Memory
            0x08 => {
                self.last_result_status = 0x00;
                self.cmd = HleDiskCmd::Idle;
            }
            // 0x09: Send Memory (start..end: start_hi, start_lo, end_hi, end_lo)
            0x09 => {
                self.cmd = HleDiskCmd::RecvParams {
                    cmd,
                    expected: 4,
                    buf: [0; 8],
                    len: 0,
                };
            }
            // 0x0A: Write Memory (params: addr_hi, addr_lo, len_hi, len_lo)
            0x0A => {
                self.cmd = HleDiskCmd::RecvParams {
                    cmd,
                    expected: 4,
                    buf: [0; 8],
                    len: 0,
                };
            }
            // 0x0B: Send Memory (params: addr_hi, addr_lo, len_hi, len_lo, standard handshake)
            0x0B => {
                self.cmd = HleDiskCmd::RecvParams {
                    cmd,
                    expected: 4,
                    buf: [0; 8],
                    len: 0,
                };
            }
            // 0x0C: Write Sub-RAM Memory (params: addr_hi, addr_lo, len_hi, len_lo + payload)
            0x0C => {
                self.cmd = HleDiskCmd::RecvParams {
                    cmd,
                    expected: 4,
                    buf: [0; 8],
                    len: 0,
                };
            }
            // 0x0D: Execute Sub-CPU code at addr (params: addr_hi, addr_lo)
            0x0D => {
                self.cmd = HleDiskCmd::RecvParams {
                    cmd,
                    expected: 2,
                    buf: [0; 8],
                    len: 0,
                };
            }
            // 0x0E: Read Data to explicit Sub-RAM address (params: sectors, drive, track, sector, addr_hi, addr_lo)
            0x0E => {
                self.cmd = HleDiskCmd::RecvParams {
                    cmd,
                    expected: 6,
                    buf: [0; 8],
                    len: 0,
                };
            }
            // 0x12: Fast Send Data (0 params, 2B/cycle double-edge on DAV rising+falling from $5000)
            0x12 => {
                self.queue_sub_memory(
                    sub_ram,
                    self.buffer_addr,
                    self.buffer_len,
                    HleTxMode::FastDoubleEdge,
                );
                self.cmd = HleDiskCmd::Idle;
            }
            // 0x13: 16-bit 2-port Fast Send Data (0 params, Main PPI ctrl=$93, 2 ports $FC+$FD)
            0x13 => {
                self.queue_sub_memory(
                    sub_ram,
                    self.buffer_addr,
                    self.buffer_len,
                    HleTxMode::Fast16Bit,
                );
                self.cmd = HleDiskCmd::Idle;
            }
            // 0x14: Device Status (returns bitmask of mounted drives)
            0x14 => {
                let mut st = 0u8;
                if fdc.is_disk_mounted(0) {
                    st |= 0x01;
                }
                if fdc.is_disk_mounted(1) {
                    st |= 0x02;
                }
                self.tx_queue.push(st);
                self.tx_pos = 0;
                self.last_result_status = 0x00;
                self.cmd = HleDiskCmd::Idle;
            }
            // 0x15: Fast Send Memory (params: addr_hi, addr_lo, len_hi, len_lo, double-edge)
            0x15 | 0x16 => {
                self.cmd = HleDiskCmd::RecvParams {
                    cmd,
                    expected: 4,
                    buf: [0; 8],
                    len: 0,
                };
            }
            // 0x17: Mode Set / Fast Mode Toggle (param: mode)
            0x17 => {
                self.cmd = HleDiskCmd::RecvParams {
                    cmd,
                    expected: 1,
                    buf: [0; 8],
                    len: 0,
                };
            }
            _ => {
                // Unknown command: report non-fatal status
                self.last_result_status = 0x00;
                self.cmd = HleDiskCmd::Idle;
            }
        }
    }

    fn execute_command_with_params(
        &mut self,
        cmd: u8,
        params: &[u8],
        sub_ram: &mut [u8],
        fdc: &mut Upd765,
        dirty_sub_ram: &mut bool,
    ) {
        match cmd {
            0x01 | 0x11 => {
                let sectors = params[0].max(1);
                let drive = params[1] & 0x01;
                let track = params[2];
                let sector = params[3].max(1);
                let expected_bytes =
                    Self::total_bytes_for_sectors(fdc, usize::from(drive), track, sector, sectors)
                        .min(sub_ram.len().saturating_sub(SUB_DISK_BUFFER_OFFSET));
                self.cmd = HleDiskCmd::RecvPayload {
                    cmd,
                    drive,
                    track,
                    sector,
                    sectors,
                    mem_addr: SUB_DISK_BUFFER_ADDR,
                    expected_bytes,
                    received: 0,
                    fast_double_edge: false,
                };
            }
            0x02 => {
                let sectors = params[0].max(1);
                let drive = params[1] & 0x01;
                let track = params[2];
                let sector = params[3].max(1);
                let (status, bytes_read) = Self::fdc_read_sectors(
                    fdc,
                    drive,
                    track,
                    sector,
                    sectors,
                    &mut sub_ram[SUB_DISK_BUFFER_OFFSET..],
                );
                // Authentic PC-8801 Result Status: bit 0 = error, bit 6 = read buffer data ready,
                // bit 7 = I/O complete (0xC0 on successful read, 0x81 on error).
                self.last_result_status = if status == 0 {
                    0xC0
                } else {
                    0x80 | (status & 0x3F)
                };
                self.buffer_addr = SUB_DISK_BUFFER_ADDR;
                self.buffer_len = bytes_read;
                if bytes_read > 0 {
                    *dirty_sub_ram = true;
                }
                self.cmd = HleDiskCmd::Idle;
            }
            0x04 => {
                let sectors = params[0].max(1);
                let src_drv = params[1] & 0x01;
                let src_trk = params[2];
                let src_sec = params[3].max(1);
                let dst_drv = params[4] & 0x01;
                let dst_trk = params[5];
                let dst_sec = params[6].max(1);
                let (st_r, n) = Self::fdc_read_sectors(
                    fdc,
                    src_drv,
                    src_trk,
                    src_sec,
                    sectors,
                    &mut sub_ram[SUB_DISK_BUFFER_OFFSET..],
                );
                if st_r == 0 {
                    self.buffer_addr = SUB_DISK_BUFFER_ADDR;
                    self.buffer_len = n;
                    *dirty_sub_ram = true;
                    self.last_result_status = Self::fdc_write_sectors(
                        fdc,
                        dst_drv,
                        dst_trk,
                        dst_sec,
                        sectors,
                        &sub_ram[SUB_DISK_BUFFER_OFFSET..SUB_DISK_BUFFER_OFFSET + n],
                    );
                } else {
                    self.last_result_status = st_r;
                }
                self.cmd = HleDiskCmd::Idle;
            }
            0x05 => {
                let drive = params[0] & 0x01;
                let track = params[1];
                self.last_result_status = Self::fdc_format_track(fdc, drive, track);
                self.cmd = HleDiskCmd::Idle;
            }
            0x07 => {
                let drive = params[0] & 0x01;
                let st3 = Self::fdc_sense_drive_status(fdc, drive);
                self.tx_queue.push(st3);
                self.tx_pos = 0;
                self.last_result_status = 0x00;
                self.cmd = HleDiskCmd::Idle;
            }
            0x09 => {
                // Send Memory (start..end exclusive): params = start_hi, start_lo, end_hi, end_lo
                let start = u16::from_be_bytes([params[0], params[1]]);
                let end = u16::from_be_bytes([params[2], params[3]]);
                let len = usize::from(end.wrapping_sub(start));
                self.queue_sub_memory(sub_ram, start, len, HleTxMode::Standard);
                self.last_result_status = 0x00;
                self.cmd = HleDiskCmd::Idle;
            }
            0x0A | 0x0C => {
                let addr = u16::from_be_bytes([params[0], params[1]]);
                let len = usize::from(u16::from_be_bytes([params[2], params[3]]));
                if len == 0 {
                    self.cmd = HleDiskCmd::Idle;
                } else {
                    self.cmd = HleDiskCmd::RecvPayload {
                        cmd,
                        drive: 0,
                        track: 0,
                        sector: 0,
                        sectors: 0,
                        mem_addr: addr,
                        expected_bytes: len,
                        received: 0,
                        fast_double_edge: false,
                    };
                }
            }
            0x0B => {
                let addr = u16::from_be_bytes([params[0], params[1]]);
                let len = usize::from(u16::from_be_bytes([params[2], params[3]]));
                self.queue_sub_memory(sub_ram, addr, len, HleTxMode::Standard);
                self.last_result_status = 0x00;
                self.cmd = HleDiskCmd::Idle;
            }
            0x0D => {
                let addr = u16::from_be_bytes([params[0], params[1]]);
                self.pending_exec_addr = Some(addr);
                self.last_result_status = 0x00;
                self.cmd = HleDiskCmd::Idle;
            }
            0x0E => {
                // Read Data to explicit Sub-RAM address (6 params: sectors, drive, track, sector, addr_hi, addr_lo)
                let sectors = params[0].max(1);
                let drive = params[1] & 0x01;
                let track = params[2];
                let sector = params[3].max(1);
                let addr = u16::from_be_bytes([params[4], params[5]]);
                let buf_off = usize::from(addr.saturating_sub(0x4000)).min(sub_ram.len());
                let (status, bytes_read) = Self::fdc_read_sectors(
                    fdc,
                    drive,
                    track,
                    sector,
                    sectors,
                    &mut sub_ram[buf_off..],
                );
                self.last_result_status = if status == 0 {
                    0xC0
                } else {
                    0x80 | (status & 0x3F)
                };
                self.buffer_addr = addr;
                self.buffer_len = bytes_read;
                if bytes_read > 0 {
                    *dirty_sub_ram = true;
                }
                self.cmd = HleDiskCmd::Idle;
            }
            0x15 => {
                let addr = u16::from_be_bytes([params[0], params[1]]);
                let len = usize::from(u16::from_be_bytes([params[2], params[3]]));
                self.queue_sub_memory(sub_ram, addr, len, HleTxMode::FastDoubleEdge);
                self.last_result_status = 0x00;
                self.cmd = HleDiskCmd::Idle;
            }
            0x16 => {
                // Fast Write Memory (double-edge Main -> Sub, 2 bytes per DAV rising+falling cycle)
                let addr = u16::from_be_bytes([params[0], params[1]]);
                let len = usize::from(u16::from_be_bytes([params[2], params[3]]));
                if len == 0 {
                    self.last_result_status = 0x00;
                    self.cmd = HleDiskCmd::Idle;
                } else {
                    self.cmd = HleDiskCmd::RecvPayload {
                        cmd,
                        drive: 0,
                        track: 0,
                        sector: 0,
                        sectors: 0,
                        mem_addr: addr,
                        expected_bytes: len,
                        received: 0,
                        fast_double_edge: true,
                    };
                }
            }
            0x17 => {
                self.fast_mode = (params[0] & 0x01) != 0;
                self.drive_modes[0] = params[0];
                self.last_result_status = 0x00;
                self.cmd = HleDiskCmd::Idle;
            }
            _ => {
                self.cmd = HleDiskCmd::Idle;
            }
        }
    }

    // ---- Real NEC uPD765A FDC Command Helpers (Non-DMA Mode) ----

    /// Resolves actual `(c, h, r, n_code, sec_size, max_r_on_track)` for `(drive, track, sector)`
    /// by inspecting the mounted `.d88` track's real sector headers (supporting 256B/512B/1024B/19-sec
    /// mixed tracks) or falling back to raw geometry / 2D defaults.
    fn sector_params_for_track(
        fdc: &Upd765,
        drive: usize,
        track: u8,
        sector: u8,
    ) -> (u8, u8, u8, u8, usize, u8) {
        let cyl = track / 2;
        let head = track & 1;
        if let Some(d88) = fdc.d88_image(drive) {
            if let Some(trk) = d88.active_disk().track(usize::from(track)) {
                if !trk.sectors.is_empty() {
                    let max_r = trk.sectors.iter().map(|s| s.r).max().unwrap_or(16).max(1);
                    let matched = trk
                        .sectors
                        .iter()
                        .find(|s| s.c == cyl && s.h == head && s.r == sector)
                        .or_else(|| trk.sectors.iter().find(|s| s.r == sector))
                        .unwrap_or(&trk.sectors[0]);
                    let n_code = matched.n.min(6);
                    let sec_size = if !matched.data.is_empty() {
                        matched.data.len()
                    } else {
                        128usize << n_code
                    };
                    return (matched.c, matched.h, sector, n_code, sec_size, max_r);
                }
            }
        }
        let (n_code, sec_size, spt) = match fdc.media_kind(drive) {
            Some(Upd765MediaKind::D88(D88MediaType::TwoHd)) => (2, 512, 15),
            Some(Upd765MediaKind::Raw(geom)) => {
                let n = geom.sector_size_code();
                (n, usize::from(geom.sector_size), geom.sectors_per_track)
            }
            _ => (1, 256, 16), // Standard PC-8801 2D / 2DD (16 x 256B sectors/track)
        };
        (cyl, head, sector, n_code, sec_size, spt)
    }

    fn total_bytes_for_sectors(
        fdc: &Upd765,
        drive: usize,
        start_track: u8,
        start_sector: u8,
        sectors: u8,
    ) -> usize {
        let mut cur_track = start_track;
        let mut cur_sec = start_sector.max(1);
        let mut total = 0usize;
        for _ in 0..sectors {
            let (_, _, _, _, sec_size, spt) =
                Self::sector_params_for_track(fdc, drive, cur_track, cur_sec);
            total = total.saturating_add(sec_size);
            cur_sec += 1;
            if cur_sec > spt {
                cur_sec = 1;
                cur_track = cur_track.saturating_add(1);
            }
        }
        total
    }

    /// Configures `Upd765` into Non-DMA mode (`ND=1`) and recalibrates mounted drives.
    pub fn fdc_init(fdc: &mut Upd765) -> u8 {
        fdc.reset();
        fdc.set_motor_spinup_cycles(0);
        fdc.set_motors(0x03);
        // Specify: SRT=0xD, HUT=0xF, HLT=0x01, ND=1 (Non-DMA)
        fdc.write_data(0x03);
        fdc.write_data(0xDF);
        fdc.write_data(0x03);
        for drv in 0..2u8 {
            if fdc.is_disk_mounted(usize::from(drv)) {
                fdc.write_data(0x07); // Recalibrate
                fdc.write_data(drv);
                for _ in 0..200 {
                    fdc.step_cycles(4_000);
                    if fdc.irq_pending() {
                        break;
                    }
                }
                // Sense Interrupt Status
                fdc.write_data(0x08);
                let _ = fdc.read_data();
                let _ = fdc.read_data();
            }
        }
        0x00
    }

    pub(crate) fn fdc_ensure_non_dma(fdc: &mut Upd765) {
        fdc.set_motor_spinup_cycles(0);
        if !fdc.is_non_dma() {
            fdc.write_data(0x03);
            fdc.write_data(0xDF);
            fdc.write_data(0x03);
        }
    }

    fn fdc_seek(fdc: &mut Upd765, drive: u8, head: u8, cyl: u8) -> bool {
        fdc.set_motor(usize::from(drive), true);
        Self::fdc_ensure_non_dma(fdc);
        // Clear any stale phase if idle
        if (fdc.read_msr() & 0x10) != 0 {
            fdc.reset();
            fdc.set_motors(0x03);
            Self::fdc_ensure_non_dma(fdc);
        }
        fdc.write_data(0x0F); // Seek
        fdc.write_data(((head & 1) << 2) | (drive & 3));
        fdc.write_data(cyl);
        for _ in 0..400 {
            fdc.step_cycles(4_000);
            if fdc.irq_pending() {
                break;
            }
        }
        fdc.write_data(0x08); // Sense Interrupt Status
        let st0 = fdc.read_data();
        let _pcn = fdc.read_data();
        (st0 & 0xC0) == 0
    }

    /// Reads `sectors` logical sectors via real `Upd765` Non-DMA `Read Data (0x46)` commands
    /// into `dst[0..]`. Returns `(status_code, total_bytes_read)`.
    pub fn fdc_read_sectors(
        fdc: &mut Upd765,
        drive: u8,
        start_track: u8,
        start_sector: u8,
        sectors: u8,
        dst: &mut [u8],
    ) -> (u8, usize) {
        let drv_idx = usize::from(drive & 0x01);
        if !fdc.is_disk_mounted(drv_idx) {
            return (0x01, 0);
        }
        let mut cur_track = start_track;
        let mut cur_sec = start_sector.max(1);
        let mut out_pos = 0usize;

        for _ in 0..sectors {
            let (id_c, id_h, id_r, n_code, sec_size, spt) =
                Self::sector_params_for_track(fdc, drv_idx, cur_track, cur_sec);
            if out_pos + sec_size > dst.len() {
                break;
            }
            let cyl = cur_track / 2;
            let head = cur_track & 1;
            if !Self::fdc_seek(fdc, drive & 1, head, cyl) {
                return (0x01, out_pos);
            }

            // Issue uPD765A MFM Read Data (0x46) for single sector R..=R
            fdc.write_data(0x46);
            fdc.write_data((head << 2) | (drive & 1));
            fdc.write_data(id_c);
            fdc.write_data(id_h);
            fdc.write_data(id_r);
            fdc.write_data(n_code);
            fdc.write_data(id_r); // EOT = id_r
            fdc.write_data(0x1B); // GPL
            fdc.write_data(0xFF); // DTL

            let mut read_in_sec = 0usize;
            for _ in 0..20_000 {
                let msr = fdc.read_msr();
                // Non-DMA execution ready to read (RQM=0x80, DIO=0x40, EXM=0x20)
                if (msr & 0xE0) == 0xE0 {
                    let b = fdc.read_data();
                    if read_in_sec < sec_size {
                        dst[out_pos + read_in_sec] = b;
                        read_in_sec += 1;
                    }
                    if read_in_sec >= sec_size {
                        fdc.terminal_count();
                    }
                } else if (msr & 0xF0) == 0xD0 || (msr & 0x10) == 0 {
                    // Result phase reached (RQM=1, DIO=1, EXM=0, CB=1) or idle
                    break;
                } else {
                    fdc.step_cycles(64);
                }
            }

            let mut res = [0u8; 7];
            for slot in &mut res {
                if (fdc.read_msr() & 0xD0) == 0xD0 {
                    *slot = fdc.read_data();
                }
            }

            if (res[0] & 0xC0) != 0 || (res[1] & 0x7F) != 0 {
                return (0x01, out_pos);
            }

            out_pos += sec_size;
            cur_sec += 1;
            if cur_sec > spt {
                cur_sec = 1;
                cur_track = cur_track.saturating_add(1);
            }
        }

        (0x00, out_pos)
    }

    /// Writes `sectors` logical sectors from `src[0..]` via real `Upd765` Non-DMA `Write Data (0x45)`.
    pub fn fdc_write_sectors(
        fdc: &mut Upd765,
        drive: u8,
        start_track: u8,
        start_sector: u8,
        sectors: u8,
        src: &[u8],
    ) -> u8 {
        let drv_idx = usize::from(drive & 0x01);
        if !fdc.is_disk_mounted(drv_idx) {
            return 0x01;
        }
        if fdc.is_write_protected(drv_idx) {
            return 0x02;
        }
        let mut cur_track = start_track;
        let mut cur_sec = start_sector.max(1);
        let mut src_pos = 0usize;

        for _ in 0..sectors {
            let (id_c, id_h, id_r, n_code, sec_size, spt) =
                Self::sector_params_for_track(fdc, drv_idx, cur_track, cur_sec);
            if src_pos + sec_size > src.len() {
                break;
            }
            let cyl = cur_track / 2;
            let head = cur_track & 1;
            if !Self::fdc_seek(fdc, drive & 1, head, cyl) {
                return 0x01;
            }

            // Issue uPD765A MFM Write Data (0x45)
            fdc.write_data(0x45);
            fdc.write_data((head << 2) | (drive & 1));
            fdc.write_data(id_c);
            fdc.write_data(id_h);
            fdc.write_data(id_r);
            fdc.write_data(n_code);
            fdc.write_data(id_r);
            fdc.write_data(0x1B);
            fdc.write_data(0xFF);

            let mut written_in_sec = 0usize;
            for _ in 0..20_000 {
                let msr = fdc.read_msr();
                // Non-DMA execution ready to write (RQM=0x80, DIO=0, EXM=0x20)
                if (msr & 0xE0) == 0xA0 {
                    let b = src[src_pos + written_in_sec];
                    fdc.write_data(b);
                    written_in_sec += 1;
                    if written_in_sec >= sec_size {
                        fdc.terminal_count();
                    }
                } else if (msr & 0xF0) == 0xD0 || (msr & 0x10) == 0 {
                    break;
                } else {
                    fdc.step_cycles(64);
                }
            }

            let mut res = [0u8; 7];
            for slot in &mut res {
                if (fdc.read_msr() & 0xD0) == 0xD0 {
                    *slot = fdc.read_data();
                }
            }
            if (res[0] & 0xC0) != 0 || (res[1] & 0x7F) != 0 {
                return 0x01;
            }

            src_pos += sec_size;
            cur_sec += 1;
            if cur_sec > spt {
                cur_sec = 1;
                cur_track = cur_track.saturating_add(1);
            }
        }

        0x00
    }

    /// Formats logical track `track` on `drive` via real `Upd765` `Format Track (0x4D)`.
    pub fn fdc_format_track(fdc: &mut Upd765, drive: u8, track: u8) -> u8 {
        let drv_idx = usize::from(drive & 0x01);
        if !fdc.is_disk_mounted(drv_idx) {
            return 0x01;
        }
        if fdc.is_write_protected(drv_idx) {
            return 0x02;
        }
        let (_, _, _, n_code, _sec_size, spt) =
            Self::sector_params_for_track(fdc, drv_idx, track, 1);
        let cyl = track / 2;
        let head = track & 1;
        if !Self::fdc_seek(fdc, drive & 1, head, cyl) {
            return 0x01;
        }

        // Format Track (0x4D MFM)
        fdc.write_data(0x4D);
        fdc.write_data((head << 2) | (drive & 1));
        fdc.write_data(n_code);
        fdc.write_data(spt);
        fdc.write_data(0x54); // GPL3
        fdc.write_data(0xE5); // Filler byte

        let mut id_bytes = [0u8; 64 * 4];
        let count = usize::from(spt.min(64));
        for i in 0..count {
            id_bytes[i * 4] = cyl;
            id_bytes[i * 4 + 1] = head;
            id_bytes[i * 4 + 2] = (i as u8) + 1;
            id_bytes[i * 4 + 3] = n_code;
        }
        let total = count * 4;
        let mut sent = 0usize;
        for _ in 0..20_000 {
            let msr = fdc.read_msr();
            if (msr & 0xE0) == 0xA0 && sent < total {
                fdc.write_data(id_bytes[sent]);
                sent += 1;
            } else if (msr & 0xF0) == 0xD0 || (msr & 0x10) == 0 {
                break;
            } else {
                fdc.step_cycles(64);
            }
        }
        for _ in 0..7 {
            if (fdc.read_msr() & 0xD0) == 0xD0 {
                let _ = fdc.read_data();
            }
        }
        0x00
    }

    /// Queries authentic `ST3` via `Upd765` `Sense Drive Status (0x04)`.
    pub fn fdc_sense_drive_status(fdc: &mut Upd765, drive: u8) -> u8 {
        let d = drive & 0x01;
        fdc.set_motor(usize::from(d), true);
        if (fdc.read_msr() & 0x10) != 0 {
            fdc.reset();
            fdc.set_motors(0x03);
        }
        fdc.write_data(0x04);
        fdc.write_data(d);
        fdc.read_data()
    }
}

/// Serializable SaveState snapshot for the Sub-CPU FDC & PPI registers (excludes Sub-RAM & disk bytes).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Pc88FdcState {
    pub upd765: Upd765Snapshot,
    pub drive_ctrl_f4: u8,
    pub motor_ctrl_f8: u8,
    pub hle_disk: HleSubDiskBios,
}

/// Sub-CPU Memory & I/O Bus implementing [`BusZ80`].
pub struct SubCpuBus {
    pub ram: Vec<u8>,
    pub byo_rom: Option<Vec<u8>>,
    pub fdc: Upd765,
    pub ppi: PpiLink,
    pub hle_disk: HleSubDiskBios,
    pub drive_ctrl_f4: u8,
    pub motor_ctrl_f8: u8,
    pub dirty_ram_pages: u8,
    pub track_mem_access: bool,
    pub last_mem_access: Option<(u16, u8, bool)>,
}

impl Default for SubCpuBus {
    fn default() -> Self {
        Self::new()
    }
}

impl SubCpuBus {
    pub fn new() -> Self {
        let mut fdc = Upd765::with_config(UPD765_DEFAULT_CLOCK_HZ, 2);
        fdc.set_motor_spinup_cycles(0);
        let mut ppi = PpiLink::new();
        let mut hle_disk = HleSubDiskBios::new();
        hle_disk.reset(&mut ppi);
        Self {
            ram: vec![0u8; SUB_RAM_SIZE],
            byo_rom: None,
            fdc,
            ppi,
            hle_disk,
            drive_ctrl_f4: 0,
            motor_ctrl_f8: 0,
            dirty_ram_pages: 0,
            track_mem_access: false,
            last_mem_access: None,
        }
    }

    /// Returns `true` when using the built-in clean-room HLE Sub-CPU Disk BIOS (no BYO ROM).
    #[inline]
    pub const fn using_hle_disk_bios(&self) -> bool {
        self.byo_rom.is_none()
    }

    /// Returns `true` when the HLE Sub-CPU state machine currently owns the PPI/FDC
    /// (no BYO `pc88-disk` ROM AND not running uploaded `0x0D` custom Sub-CPU Z80 code).
    #[inline]
    pub const fn is_hle_active(&self) -> bool {
        self.byo_rom.is_none() && !self.hle_disk.custom_sub_exec
    }

    /// Returns the number of sub-disks mounted in `drive` (`0` if unmounted, `>= 1` if mounted).
    #[inline]
    pub fn disk_count(&self, drive: usize) -> usize {
        if let Some(cnt) = self.fdc.d88_disk_count(drive) {
            cnt
        } else if self.fdc.is_disk_mounted(drive) {
            1
        } else {
            0
        }
    }

    /// Returns the currently selected sub-disk index in `drive` (`0` if single-disk or unmounted).
    #[inline]
    pub fn current_disk(&self, drive: usize) -> usize {
        self.fdc
            .d88_image(drive)
            .map_or(0, |img| img.selected_disk_index())
    }

    /// Selects sub-disk `disk_index` inside a multi-disk `.d88` archive mounted on `drive`.
    pub fn select_disk(&mut self, drive: usize, disk_index: usize) -> Result<(), Upd765Error> {
        if self.fdc.d88_image(drive).is_some() {
            self.fdc.select_d88_disk(drive, disk_index)
        } else if self.fdc.is_disk_mounted(drive) && disk_index == 0 {
            Ok(())
        } else {
            Err(Upd765Error::NotD88Media(drive))
        }
    }

    /// Returns trimmed sub-disk titles for `drive` (falling back to `"Disk 1"`, `"Disk 2"`, ...).
    pub fn disk_names(&self, drive: usize) -> Vec<String> {
        if let Some(img) = self.fdc.d88_image(drive) {
            (0..img.disk_count())
                .map(|i| {
                    let raw = img.disk(i).map(|d| d.name_str().trim()).unwrap_or("");
                    if raw.is_empty() {
                        format!("Disk {}", i + 1)
                    } else {
                        raw.to_string()
                    }
                })
                .collect()
        } else if self.fdc.is_disk_mounted(drive) {
            vec![String::from("Disk 1")]
        } else {
            Vec::new()
        }
    }

    pub fn reset(&mut self, hard: bool) {
        if hard {
            self.ram.fill(0);
            self.dirty_ram_pages = 0x0F;
        }
        self.fdc.reset();
        self.fdc.set_motor_spinup_cycles(0);
        self.ppi.reset();
        self.drive_ctrl_f4 = 0;
        self.motor_ctrl_f8 = 0;
        self.last_mem_access = None;
        if self.using_hle_disk_bios() {
            self.hle_disk.reset(&mut self.ppi);
        }
    }

    /// Mounts optional BYO Sub-CPU Disk BIOS ROM (`pc88-disk`, typically 2 KiB or 8 KiB).
    pub fn mount_byo_disk_rom(&mut self, rom: Vec<u8>) {
        self.byo_rom = Some(rom);
    }

    /// Clears optional BYO Sub-CPU Disk BIOS ROM and restores clean-room HLE Disk BIOS.
    pub fn clear_byo_disk_rom(&mut self) {
        self.byo_rom = None;
        self.hle_disk.reset(&mut self.ppi);
    }

    /// Mounts a `.d88`/`.d77`/`.dsk` disk image into Drive 1 (`0`) or Drive 2 (`1`).
    pub fn mount_disk(
        &mut self,
        drive: usize,
        storage: Box<dyn BlockStorage>,
    ) -> Result<Upd765MediaKind, Upd765Error> {
        let kind = self.fdc.mount_disk(drive, storage)?;
        self.fdc.set_motor(drive, true);
        Ok(kind)
    }

    /// Ejects disk from Drive 1 (`0`) or Drive 2 (`1`), flushing dirty writes first.
    pub fn eject_disk(&mut self, drive: usize) -> Option<Box<dyn BlockStorage>> {
        let _ = self.fdc.flush_drive(drive);
        self.fdc.eject_disk(drive)
    }

    /// Services HLE Sub-CPU PPI handshake when HLE Disk BIOS is active.
    #[inline]
    pub fn service_hle_ppi(&mut self) {
        if self.is_hle_active() {
            let mut dirty = false;
            self.hle_disk
                .poll_ppi(&mut self.ppi, &mut self.ram, &mut self.fdc, &mut dirty);
            if dirty {
                self.dirty_ram_pages = 0x0F;
            }
        }
    }

    /// Exports complete bytes of Drive 1 (`0`) or Drive 2 (`1`) after flushing dirty writes.
    pub fn export_drive_bytes(&mut self, drive: usize) -> Vec<u8> {
        let _ = self.fdc.flush_drive(drive);
        if let Some(d88) = self.fdc.d88_image(drive) {
            return d88.to_bytes();
        }
        // Raw .dsk fallback: read back sectors via geometry if mounted
        if let Some(Upd765MediaKind::Raw(geom)) = self.fdc.media_kind(drive) {
            let total = geom.byte_len() as usize;
            let sec_size = usize::from(geom.sector_size);
            let mut out = vec![0u8; total];
            let mut tmp = vec![0u8; sec_size];
            let mut off = 0usize;
            for cyl in 0..geom.tracks {
                for head in 0..geom.sides {
                    let trk = cyl.saturating_mul(2).saturating_add(head);
                    for sec in 1..=geom.sectors_per_track {
                        let (st, n) = HleSubDiskBios::fdc_read_sectors(
                            &mut self.fdc,
                            drive as u8,
                            trk,
                            sec,
                            1,
                            &mut tmp,
                        );
                        if st == 0 && n > 0 && off + sec_size <= out.len() {
                            out[off..off + sec_size].copy_from_slice(&tmp[..sec_size]);
                        }
                        off += sec_size;
                    }
                }
            }
            return out;
        }
        Vec::new()
    }

    pub fn save_fdc_state(&self) -> Pc88FdcState {
        Pc88FdcState {
            upd765: self.fdc.save_snapshot(),
            drive_ctrl_f4: self.drive_ctrl_f4,
            motor_ctrl_f8: self.motor_ctrl_f8,
            hle_disk: self.hle_disk.clone(),
        }
    }

    pub fn load_fdc_state(
        &mut self,
        state: &Pc88FdcState,
    ) -> Result<(), wasmulator_core_api::CoreError> {
        self.fdc
            .load_snapshot(&state.upd765)
            .map_err(|e| wasmulator_core_api::CoreError::InvalidState(e.to_string()))?;
        self.drive_ctrl_f4 = state.drive_ctrl_f4;
        self.motor_ctrl_f8 = state.motor_ctrl_f8;
        self.hle_disk = state.hle_disk.clone();
        Ok(())
    }

    #[inline]
    fn read_sub_rom(&self, addr: u16) -> u8 {
        if let Some(rom) = self.byo_rom.as_ref() {
            if !rom.is_empty() {
                return rom[usize::from(addr) % rom.len()];
            }
        }
        let idx = usize::from(addr);
        if idx < HLE_SUB_ROM_STUB.len() {
            HLE_SUB_ROM_STUB[idx]
        } else {
            0xC9
        }
    }
}

impl BusZ80 for SubCpuBus {
    #[inline]
    fn read_mem(&mut self, addr: u16) -> u8 {
        let val = self.peek_mem(addr);
        if self.track_mem_access {
            self.last_mem_access = Some((addr, val, false));
        }
        val
    }

    #[inline]
    fn write_mem(&mut self, addr: u16, val: u8) {
        if addr >= 0x4000 {
            let off = usize::from(addr & 0x3FFF);
            self.ram[off] = val;
            self.dirty_ram_pages |= 1u8 << (off >> 12);
        }
        if self.track_mem_access {
            self.last_mem_access = Some((addr, val, true));
        }
    }

    #[inline]
    fn peek_mem(&self, addr: u16) -> u8 {
        if addr < 0x4000 {
            self.read_sub_rom(addr)
        } else {
            self.ram[usize::from(addr & 0x3FFF)]
        }
    }

    #[inline]
    fn read_io(&mut self, port: u16) -> u8 {
        match port as u8 {
            0xF8 => {
                // Reading $F8 pulses uPD765A Terminal Count (TC)
                self.fdc.terminal_count();
                0xFF
            }
            0xFA => self.fdc.read_msr(),
            0xFB => self.fdc.read_data(),
            0xFC..=0xFF => self.ppi.sub_read((port as u8) - 0xFC),
            _ => 0xFF,
        }
    }

    #[inline]
    fn write_io(&mut self, port: u16, val: u8) {
        match port as u8 {
            0xF4 => {
                self.drive_ctrl_f4 = val;
            }
            0xF8 => {
                self.motor_ctrl_f8 = val;
                self.fdc.set_motors(val & 0x03);
            }
            0xFB => {
                self.fdc.write_data(val);
            }
            0xFC..=0xFF => {
                self.ppi.sub_write((port as u8) - 0xFC, val);
            }
            _ => {}
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use wasmulator_core_api::MemoryBlockStorage;
    use wasmulator_fdc_disk::D88Image;

    /// Helper simulating Main CPU sending a single byte over the real PC-8801 `i8255` PPI handshake
    /// (`ctrl=$91`: send via Port B `$FD`, ATN latch via `$0F` -> wait RFD -> `$0E` -> `$FD` -> DAV `$09`).
    fn main_ppi_send(sub: &mut SubCpuBus, byte: u8, atn: bool) {
        if atn {
            sub.ppi.main_write(3, 0x0F); // ATN = 1
            sub.service_hle_ppi();
            assert_ne!(sub.ppi.main_read(2) & ppi_bits::IN_RFD, 0);
            sub.ppi.main_write(3, 0x0E); // ATN = 0 (must remain latched across ATN=0 -> DAV=1!)
            sub.service_hle_ppi();
        } else {
            sub.service_hle_ppi();
            assert_ne!(sub.ppi.main_read(2) & ppi_bits::IN_RFD, 0);
        }
        sub.ppi.main_write(1, byte); // Port B ($FD)
        sub.ppi.main_write(3, 0x09); // DAV = 1
        sub.service_hle_ppi();
        assert_ne!(sub.ppi.main_read(2) & ppi_bits::IN_DAC, 0);
        sub.ppi.main_write(3, 0x08); // DAV = 0
        sub.service_hle_ppi();
        assert_eq!(sub.ppi.main_read(2) & ppi_bits::IN_DAC, 0);
    }

    /// Helper simulating Main CPU receiving a single byte over the real PC-8801 `i8255` PPI handshake
    /// (`ctrl=$91`: receive via Port A `$FC`).
    fn main_ppi_recv(sub: &mut SubCpuBus) -> u8 {
        sub.ppi.main_write(3, 0x0B); // RFD = 1
        sub.service_hle_ppi();
        assert_ne!(sub.ppi.main_read(2) & ppi_bits::IN_DAV, 0);
        let b = sub.ppi.main_read(0); // Port A ($FC)
        sub.ppi.main_write(3, 0x0A); // RFD = 0
        sub.ppi.main_write(3, 0x0D); // DAC = 1
        sub.service_hle_ppi();
        assert_eq!(sub.ppi.main_read(2) & ppi_bits::IN_DAV, 0);
        sub.ppi.main_write(3, 0x0C); // DAC = 0
        sub.service_hle_ppi();
        b
    }

    #[test]
    fn hle_sub_cpu_ppi_read_write_and_dirty_flush() {
        let mut d88 = D88Image::new_blank(D88MediaType::TwoD, "UNIT-TEST");
        let mut sector_payload = vec![0u8; 256];
        sector_payload[0..4].copy_from_slice(&[0xC3, 0x00, 0xC0, 0x5A]);
        d88.write_sector_data(0, 0, 0, 1, 1, &sector_payload, false)
            .unwrap();
        let bytes = d88.to_bytes();

        let mut sub = SubCpuBus::new();
        sub.mount_disk(0, Box::new(MemoryBlockStorage::new_writable(bytes)))
            .expect("mount .d88");

        // 0x00 Init
        main_ppi_send(&mut sub, 0x00, true);
        // 0x02 Read Data (1 sector, drive 0, track 0, sector 1)
        main_ppi_send(&mut sub, 0x02, true);
        main_ppi_send(&mut sub, 1, false);
        main_ppi_send(&mut sub, 0, false);
        main_ppi_send(&mut sub, 0, false);
        main_ppi_send(&mut sub, 1, false);
        // 0x06 Send Result Status -> bit 0 == 0 (OK), bits 7..6 = I/O complete + read buffer ready
        main_ppi_send(&mut sub, 0x06, true);
        assert_eq!(main_ppi_recv(&mut sub) & 0x01, 0x00);

        // 0x03 Send Data -> receives 256 bytes matching sector 1
        main_ppi_send(&mut sub, 0x03, true);
        let mut received = Vec::with_capacity(256);
        for _ in 0..256 {
            received.push(main_ppi_recv(&mut sub));
        }
        assert_eq!(&received[0..4], &[0xC3, 0x00, 0xC0, 0x5A]);

        // 0x01 Write Data -> write 0xAB pattern to Track 0 Sector 2
        main_ppi_send(&mut sub, 0x01, true);
        main_ppi_send(&mut sub, 1, false);
        main_ppi_send(&mut sub, 0, false);
        main_ppi_send(&mut sub, 0, false);
        main_ppi_send(&mut sub, 2, false);
        for i in 0..256u16 {
            main_ppi_send(&mut sub, (i ^ 0xAB) as u8, false);
        }
        assert!(sub.fdc.is_drive_dirty(0));
        sub.fdc.flush().expect("flush dirty .d88");

        // Export and re-parse .d88 to confirm persisted write!
        let exported = sub.export_drive_bytes(0);
        let parsed = D88Image::parse(&exported).expect("re-parse exported .d88");
        let (_, sec2) = parsed.find_sector(0, 0, 0, 2, 1).expect("sector 2");
        assert_eq!(sec2.data[0], 0xAB);
        assert_eq!(sec2.data[1], 0xAA);
    }
}
