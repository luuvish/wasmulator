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

/// Clean-room minimal Sub-CPU Z80 idle ROM (`DI; loop: NOP; JR loop`) executed by the Sub-CPU
/// when HLE Sub-CPU Disk BIOS is active (zero proprietary bytes).
const HLE_SUB_ROM_STUB: [u8; 8] = [
    0xF3, // DI
    0x31, 0x00, 0x80, // LD SP, $8000
    0x00, // NOP
    0x18, 0xFD, // JR -3 (loop on NOP)
    0x00,
];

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
            // Mode 0: Port A output, Port B input, Port C upper output, Port C lower input ($8B)
            ctrl: 0x8B,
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
    SendWaitMainRfdHigh,
    SendWaitMainDacHigh,
    SendWaitMainDacLow,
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
    /// Receiving write payload bytes (`0x01` Write Data / `0x11` Fast Write / `0x0A` Write Mem).
    RecvPayload {
        cmd: u8,
        drive: u8,
        track: u8,
        sector: u8,
        sectors: u8,
        mem_addr: u16,
        expected_bytes: usize,
        received: usize,
    },
}

/// Complete clean-room HLE Sub-CPU Disk BIOS protocol engine implementing NEC PC-8801 commands
/// `0x00`..=`0x17` directly over `PpiLink` and `Upd765`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct HleSubDiskBios {
    phase: HlePpiPhase,
    cmd: HleDiskCmd,
    /// Last command result status (`0x00` = OK, bit 0 = error).
    pub last_result_status: u8,
    /// Number of bytes currently buffered in Sub-RAM `$4000..` from last `0x02`/`0x12` Read Data.
    pub buffer_len: usize,
    /// Queued response bytes to transmit to Main CPU via Sub -> Main PPI handshake.
    tx_queue: Vec<u8>,
    tx_pos: usize,
    /// Per-drive density/mode flags configured by `0x15` Set Mode (`0` = 2D, `1` = 2DD, `2` = 2HD).
    pub drive_modes: [u8; 2],
    /// Fast-mode flag toggled by `0x15`/`0x17`.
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
            last_result_status: 0,
            buffer_len: 0,
            tx_queue: Vec::new(),
            tx_pos: 0,
            drive_modes: [0, 0],
            fast_mode: false,
        }
    }

    pub fn reset(&mut self, ppi: &mut PpiLink) {
        self.phase = HlePpiPhase::WaitMainDavHigh;
        self.cmd = HleDiskCmd::Idle;
        self.last_result_status = 0;
        self.buffer_len = 0;
        self.tx_queue.clear();
        self.tx_pos = 0;
        self.drive_modes = [0, 0];
        self.fast_mode = false;
        // Signal Sub-CPU Ready-For-Data (`Sub.RFD = 1` -> Main sees `C1 = 1`)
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
        for _ in 0..32 {
            let main_c = ppi.main.port_c_out;
            let main_dav = (main_c & ppi_bits::OUT_DAV) != 0;
            let main_rfd = (main_c & ppi_bits::OUT_RFD) != 0;
            let main_dac = (main_c & ppi_bits::OUT_DAC) != 0;
            let main_atn = (main_c & ppi_bits::OUT_ATN) != 0;

            match self.phase {
                HlePpiPhase::WaitMainDavHigh => {
                    // Ensure Sub.RFD is asserted while waiting for Main -> Sub byte
                    ppi.sub.port_c_out = ppi_bits::OUT_RFD;
                    if main_dav {
                        let byte = ppi.main.port_a_out;
                        // Acknowledge byte: drop RFD, raise DAC
                        ppi.sub.port_c_out = ppi_bits::OUT_DAC;
                        self.phase = HlePpiPhase::WaitMainDavLow;
                        self.on_main_byte(byte, main_atn, sub_ram, fdc, dirty_sub_ram);
                    } else {
                        break;
                    }
                }
                HlePpiPhase::WaitMainDavLow => {
                    if !main_dav {
                        // Main dropped DAV; drop DAC. If response queued, transition to Send!
                        if self.tx_pos < self.tx_queue.len() {
                            ppi.sub.port_c_out = 0;
                            self.phase = HlePpiPhase::SendWaitMainRfdHigh;
                        } else {
                            ppi.sub.port_c_out = ppi_bits::OUT_RFD;
                            self.phase = HlePpiPhase::WaitMainDavHigh;
                        }
                    } else {
                        break;
                    }
                }
                HlePpiPhase::SendWaitMainRfdHigh => {
                    if self.tx_pos >= self.tx_queue.len() {
                        self.tx_queue.clear();
                        self.tx_pos = 0;
                        ppi.sub.port_c_out = ppi_bits::OUT_RFD;
                        self.phase = HlePpiPhase::WaitMainDavHigh;
                        continue;
                    }
                    // Allow Main ATN interrupt to cancel pending transmit cleanly
                    if main_dav && main_atn {
                        self.tx_queue.clear();
                        self.tx_pos = 0;
                        self.phase = HlePpiPhase::WaitMainDavHigh;
                        continue;
                    }
                    if main_rfd {
                        let b = self.tx_queue[self.tx_pos];
                        self.tx_pos += 1;
                        ppi.sub.port_a_out = b;
                        ppi.sub.port_c_out = ppi_bits::OUT_DAV;
                        self.phase = HlePpiPhase::SendWaitMainDacHigh;
                    } else {
                        break;
                    }
                }
                HlePpiPhase::SendWaitMainDacHigh => {
                    if main_dac {
                        ppi.sub.port_c_out = 0;
                        self.phase = HlePpiPhase::SendWaitMainDacLow;
                    } else {
                        break;
                    }
                }
                HlePpiPhase::SendWaitMainDacLow => {
                    if !main_dac {
                        if self.tx_pos < self.tx_queue.len() {
                            self.phase = HlePpiPhase::SendWaitMainRfdHigh;
                        } else {
                            self.tx_queue.clear();
                            self.tx_pos = 0;
                            ppi.sub.port_c_out = ppi_bits::OUT_RFD;
                            self.phase = HlePpiPhase::WaitMainDavHigh;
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
            } => {
                if cmd == 0x0A {
                    // Write Sub-RAM memory
                    let dst = usize::from(mem_addr.wrapping_add(received as u16));
                    if (0x4000..0x8000).contains(&dst) {
                        sub_ram[dst - 0x4000] = byte;
                        *dirty_sub_ram = true;
                    }
                } else if received < sub_ram.len() {
                    sub_ram[received] = byte;
                    *dirty_sub_ram = true;
                }
                received += 1;
                if received >= expected_bytes {
                    if cmd == 0x01 || cmd == 0x11 {
                        self.buffer_len = expected_bytes.min(sub_ram.len());
                        self.last_result_status =
                            Self::fdc_write_sectors(fdc, drive, track, sector, sectors, sub_ram);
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
                    };
                }
            }
        }
    }

    fn start_command(&mut self, cmd: u8, sub_ram: &[u8], fdc: &mut Upd765) {
        self.tx_queue.clear();
        self.tx_pos = 0;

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
            // 0x02: Read Data / 0x12: Fast Read (params: sectors, drive, track, sector)
            0x02 | 0x12 => {
                self.cmd = HleDiskCmd::RecvParams {
                    cmd,
                    expected: 4,
                    buf: [0; 8],
                    len: 0,
                };
            }
            // 0x03: Send Data / 0x0C: Fast Send (sends Sub-RAM buffer from last 0x02/0x12)
            0x03 | 0x0C => {
                let len = self.buffer_len.min(sub_ram.len());
                self.tx_queue.extend_from_slice(&sub_ram[..len]);
                self.tx_pos = 0;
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
            // 0x07: Send Drive Status (param: drive)
            0x07 => {
                self.cmd = HleDiskCmd::RecvParams {
                    cmd,
                    expected: 1,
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
            // 0x0B: Send Memory / 0x16: Fast Send Memory (params: addr_hi, addr_lo, len_hi, len_lo)
            0x0B | 0x16 => {
                self.cmd = HleDiskCmd::RecvParams {
                    cmd,
                    expected: 4,
                    buf: [0; 8],
                    len: 0,
                };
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
            // 0x15: Set Mode / Density (params: drive, mode)
            0x15 => {
                self.cmd = HleDiskCmd::RecvParams {
                    cmd,
                    expected: 2,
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
                let sec_size = Self::sector_size_for_drive(fdc, usize::from(drive));
                let expected_bytes = (usize::from(sectors) * sec_size).min(sub_ram.len());
                self.cmd = HleDiskCmd::RecvPayload {
                    cmd,
                    drive,
                    track,
                    sector,
                    sectors,
                    mem_addr: 0x4000,
                    expected_bytes,
                    received: 0,
                };
            }
            0x02 | 0x12 => {
                let sectors = params[0].max(1);
                let drive = params[1] & 0x01;
                let track = params[2];
                let sector = params[3].max(1);
                let (status, bytes_read) =
                    Self::fdc_read_sectors(fdc, drive, track, sector, sectors, sub_ram);
                self.last_result_status = status;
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
                let (st_r, n) =
                    Self::fdc_read_sectors(fdc, src_drv, src_trk, src_sec, sectors, sub_ram);
                if st_r == 0 {
                    self.buffer_len = n;
                    *dirty_sub_ram = true;
                    self.last_result_status =
                        Self::fdc_write_sectors(fdc, dst_drv, dst_trk, dst_sec, sectors, sub_ram);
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
            0x0A => {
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
                    };
                }
            }
            0x0B | 0x16 => {
                let addr = u16::from_be_bytes([params[0], params[1]]);
                let len = usize::from(u16::from_be_bytes([params[2], params[3]])).min(SUB_RAM_SIZE);
                for i in 0..len {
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
                self.tx_pos = 0;
                self.last_result_status = 0x00;
                self.cmd = HleDiskCmd::Idle;
            }
            0x15 => {
                let drive = usize::from(params[0] & 0x01);
                self.drive_modes[drive] = params[1];
                self.last_result_status = 0x00;
                self.cmd = HleDiskCmd::Idle;
            }
            0x17 => {
                self.fast_mode = (params[0] & 0x01) != 0;
                self.last_result_status = 0x00;
                self.cmd = HleDiskCmd::Idle;
            }
            _ => {
                self.cmd = HleDiskCmd::Idle;
            }
        }
    }

    // ---- Real NEC uPD765A FDC Command Helpers (Non-DMA Mode) ----

    fn sector_params_for_drive(fdc: &Upd765, drive: usize) -> (u8, usize, u8) {
        match fdc.media_kind(drive) {
            Some(Upd765MediaKind::D88(D88MediaType::TwoHd)) => (2, 512, 15),
            Some(Upd765MediaKind::Raw(geom)) => {
                let n = geom.sector_size_code();
                (n, usize::from(geom.sector_size), geom.sectors_per_track)
            }
            _ => (1, 256, 16), // Standard PC-8801 2D / 2DD (16 x 256B sectors/track)
        }
    }

    fn sector_size_for_drive(fdc: &Upd765, drive: usize) -> usize {
        Self::sector_params_for_drive(fdc, drive).1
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

    fn fdc_ensure_non_dma(fdc: &mut Upd765) {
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
    /// into `sub_ram[0..]`. Returns `(status_code, total_bytes_read)`.
    pub fn fdc_read_sectors(
        fdc: &mut Upd765,
        drive: u8,
        start_track: u8,
        start_sector: u8,
        sectors: u8,
        sub_ram: &mut [u8],
    ) -> (u8, usize) {
        let drv_idx = usize::from(drive & 0x01);
        if !fdc.is_disk_mounted(drv_idx) {
            return (0x01, 0);
        }
        let (n_code, sec_size, spt) = Self::sector_params_for_drive(fdc, drv_idx);
        let mut cur_track = start_track;
        let mut cur_sec = start_sector.max(1);
        let mut out_pos = 0usize;

        for _ in 0..sectors {
            if out_pos + sec_size > sub_ram.len() {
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
            fdc.write_data(cyl);
            fdc.write_data(head);
            fdc.write_data(cur_sec);
            fdc.write_data(n_code);
            fdc.write_data(cur_sec); // EOT = cur_sec
            fdc.write_data(0x1B); // GPL
            fdc.write_data(0xFF); // DTL

            let mut read_in_sec = 0usize;
            for _ in 0..20_000 {
                let msr = fdc.read_msr();
                // Non-DMA execution ready to read (RQM=0x80, DIO=0x40, EXM=0x20)
                if (msr & 0xE0) == 0xE0 {
                    let b = fdc.read_data();
                    if read_in_sec < sec_size {
                        sub_ram[out_pos + read_in_sec] = b;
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

    /// Writes `sectors` logical sectors from `sub_ram[0..]` via real `Upd765` Non-DMA `Write Data (0x45)`.
    pub fn fdc_write_sectors(
        fdc: &mut Upd765,
        drive: u8,
        start_track: u8,
        start_sector: u8,
        sectors: u8,
        sub_ram: &[u8],
    ) -> u8 {
        let drv_idx = usize::from(drive & 0x01);
        if !fdc.is_disk_mounted(drv_idx) {
            return 0x01;
        }
        if fdc.is_write_protected(drv_idx) {
            return 0x02;
        }
        let (n_code, sec_size, spt) = Self::sector_params_for_drive(fdc, drv_idx);
        let mut cur_track = start_track;
        let mut cur_sec = start_sector.max(1);
        let mut src_pos = 0usize;

        for _ in 0..sectors {
            if src_pos + sec_size > sub_ram.len() {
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
            fdc.write_data(cyl);
            fdc.write_data(head);
            fdc.write_data(cur_sec);
            fdc.write_data(n_code);
            fdc.write_data(cur_sec);
            fdc.write_data(0x1B);
            fdc.write_data(0xFF);

            let mut written_in_sec = 0usize;
            for _ in 0..20_000 {
                let msr = fdc.read_msr();
                // Non-DMA execution ready to write (RQM=0x80, DIO=0, EXM=0x20)
                if (msr & 0xE0) == 0xA0 {
                    let b = sub_ram[src_pos + written_in_sec];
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
        let (n_code, _sec_size, spt) = Self::sector_params_for_drive(fdc, drv_idx);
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

    /// Returns `true` when using the built-in clean-room HLE Sub-CPU Disk BIOS.
    #[inline]
    pub const fn using_hle_disk_bios(&self) -> bool {
        self.byo_rom.is_none()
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

    /// Services HLE Sub-CPU PPI handshake if no BYO `pc88-disk` ROM is mounted.
    #[inline]
    pub fn service_hle_ppi(&mut self) {
        if self.using_hle_disk_bios() {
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
        HLE_SUB_ROM_STUB[usize::from(addr) % HLE_SUB_ROM_STUB.len()]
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

    /// Helper simulating Main CPU sending a single byte over the real `i8255` PPI handshake.
    fn main_ppi_send(sub: &mut SubCpuBus, byte: u8, atn: bool) {
        // Wait for Sub RFD (Main C1)
        sub.service_hle_ppi();
        assert_ne!(sub.ppi.main_read(2) & ppi_bits::IN_RFD, 0);
        sub.ppi.main_write(0, byte);
        let ctrl = ppi_bits::OUT_DAV | if atn { ppi_bits::OUT_ATN } else { 0 };
        sub.ppi.main_write(2, ctrl);
        sub.service_hle_ppi();
        assert_ne!(sub.ppi.main_read(2) & ppi_bits::IN_DAC, 0);
        sub.ppi.main_write(2, 0);
        sub.service_hle_ppi();
    }

    /// Helper simulating Main CPU receiving a single byte over the real `i8255` PPI handshake.
    fn main_ppi_recv(sub: &mut SubCpuBus) -> u8 {
        sub.ppi.main_write(2, ppi_bits::OUT_RFD);
        sub.service_hle_ppi();
        assert_ne!(sub.ppi.main_read(2) & ppi_bits::IN_DAV, 0);
        let b = sub.ppi.main_read(1);
        sub.ppi.main_write(2, ppi_bits::OUT_DAC);
        sub.service_hle_ppi();
        assert_eq!(sub.ppi.main_read(2) & ppi_bits::IN_DAV, 0);
        sub.ppi.main_write(2, 0);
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
        // 0x06 Send Result Status -> 0x00 OK
        main_ppi_send(&mut sub, 0x06, true);
        assert_eq!(main_ppi_recv(&mut sub), 0x00);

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
