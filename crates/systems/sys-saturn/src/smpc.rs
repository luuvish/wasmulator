// SPDX-License-Identifier: MIT
//! Clean-room Sega Saturn SMPC (System Manager & Peripheral Control), RTC Calendar Clock
//! (default `1995..2000` epoch), Region Area Code, and 2P **6-Button Saturn Control Pad** /
//! **Saturn 3D Control Pad** (analog `LX/LY` + analog `LT/RT` triggers mapped from 128B
//! [`wasmulator_core_api::InputFrame`] with locked `#476` bitmask `0x00C0_0BFF`).

use serde::{Deserialize, Serialize};
use wasmulator_core_api::{button_bits, InputFrame};

use crate::profile::{SaturnClockSpeed, SaturnPadMode, SaturnRegion};

/// SMPC MMIO byte offsets relative to `0x0010_0000`.
pub mod smpc_reg {
    pub const IREG0: u32 = 0x01;
    pub const IREG1: u32 = 0x03;
    pub const IREG2: u32 = 0x05;
    pub const IREG3: u32 = 0x07;
    pub const IREG4: u32 = 0x09;
    pub const IREG5: u32 = 0x0B;
    pub const IREG6: u32 = 0x0D;
    pub const COMREG: u32 = 0x1F;
    pub const OREG0: u32 = 0x21;
    pub const OREG31: u32 = 0x5F;
    pub const SR: u32 = 0x61;
    pub const SF: u32 = 0x63;
    pub const PDR1: u32 = 0x75;
    pub const PDR2: u32 = 0x77;
    pub const DDR1: u32 = 0x79;
    pub const DDR2: u32 = 0x7B;
    pub const IOSEL: u32 = 0x7D;
    pub const EXLE: u32 = 0x7F;
}

/// SMPC command opcodes written to `COMREG` (`0x0010_001F`).
pub mod smpc_cmd {
    pub const MSHON: u8 = 0x00;
    pub const SSHON: u8 = 0x02;
    pub const SSHOFF: u8 = 0x03;
    pub const SNDON: u8 = 0x06;
    pub const SNDOFF: u8 = 0x07;
    pub const CDON: u8 = 0x08;
    pub const CDOFF: u8 = 0x09;
    pub const SYSRES: u8 = 0x0D;
    pub const CKCHG352: u8 = 0x0E;
    pub const CKCHG320: u8 = 0x0F;
    pub const INTBACK: u8 = 0x10;
    pub const SETTIME: u8 = 0x16;
    pub const SETSMEM: u8 = 0x17;
    pub const NMIREQ: u8 = 0x18;
    pub const RESENAB: u8 = 0x19;
    pub const RESDISA: u8 = 0x1A;
}

/// SMPC side-effect event dispatched to `SaturnMachine` after a `COMREG` write.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum SmpcEvent {
    SlaveOn,
    SlaveOff,
    SoundOn,
    SoundOff,
    CdOn,
    CdOff,
    SystemReset,
    ClockChange(SaturnClockSpeed),
    RequestNmi,
    RaiseSmpcIrq,
}

/// Decoded Sega Saturn controller state for one player port (supports both Standard 6-Button
/// Control Pad AND 3D Control Pad analog stick + analog L/R triggers).
#[derive(Copy, Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SaturnPadState {
    /// Active-low SMPC data byte 0: `[Right(7), Left(6), Down(5), Up(4), Start(3), A(2), C(1), B(0)]`.
    pub data0: u8,
    /// Active-low SMPC data byte 1: `[R(7), X(6), Y(5), Z(4), L(3), 1, 1, 1]`.
    pub data1: u8,
    /// 3D Control Pad analog X axis (`0x00` left .. `0x80` center .. `0xFF` right).
    pub analog_x: u8,
    /// 3D Control Pad analog Y axis (`0x00` up .. `0x80` center .. `0xFF` down).
    pub analog_y: u8,
    /// 3D Control Pad analog Right trigger (`0x00` released .. `0xFF` pressed).
    pub analog_r: u8,
    /// 3D Control Pad analog Left trigger (`0x00` released .. `0xFF` pressed).
    pub analog_l: u8,
}

impl Default for SaturnPadState {
    fn default() -> Self {
        Self {
            data0: 0xFF,
            data1: 0xFF,
            analog_x: 0x80,
            analog_y: 0x80,
            analog_r: 0x00,
            analog_l: 0x00,
        }
    }
}

/// Maps a signed 16-bit thumbstick axis (`-32768..=32767`, `0` = center) to Saturn `0x00..=0xFF`
/// (`0x80` = center).
#[inline]
pub fn map_stick_axis(axis: i16) -> u8 {
    (((i32::from(axis) + 32_768) >> 8).clamp(0, 255)) as u8
}

/// Maps a signed 16-bit trigger axis (`0..=32767`) plus digital shoulder button fallback into
/// Saturn 3D Pad `0x00..=0xFF` analog trigger intensity.
#[inline]
pub fn map_trigger_axis(axis: i16, digital_pressed: bool) -> u8 {
    let analog = if axis <= 0 {
        0u8
    } else {
        (((u32::from(axis as u16) * 255) + 16_383) / 32_767).min(255) as u8
    };
    if digital_pressed && analog == 0 {
        255
    } else {
        analog
    }
}

/// Decodes one controller port (`0` or `1`) from canonical 128-byte [`InputFrame`] using the
/// locked `#476` Saturn bitmask (`0x00C0_0BFF`) and 3D Pad axes `[LX, LY, _, _, LT, RT]`.
pub fn pad_state_from_input(input: &InputFrame, port: usize) -> SaturnPadState {
    let p = port.min(3);
    let b = input.pad_buttons[p];

    // Active-low data0: [Right(7), Left(6), Down(5), Up(4), Start(3), A(2), C(1), B(0)]
    let mut d0 = 0xFFu8;
    if (b & button_bits::RIGHT) != 0 {
        d0 &= !(1 << 7);
    }
    if (b & button_bits::LEFT) != 0 {
        d0 &= !(1 << 6);
    }
    if (b & button_bits::DOWN) != 0 {
        d0 &= !(1 << 5);
    }
    if (b & button_bits::UP) != 0 {
        d0 &= !(1 << 4);
    }
    if (b & button_bits::START) != 0 {
        d0 &= !(1 << 3);
    }
    if (b & button_bits::A) != 0 {
        d0 &= !(1 << 2);
    }
    if (b & button_bits::C_RIGHT) != 0 {
        d0 &= !(1 << 1);
    }
    if (b & button_bits::B) != 0 {
        d0 &= !(1 << 0);
    }

    // Active-low data1: [R(7), X(6), Y(5), Z(4), L(3), 1, 1, 1]
    let mut d1 = 0xFFu8;
    let r_digital = (b & button_bits::R) != 0;
    let l_digital = (b & button_bits::L) != 0;
    if r_digital {
        d1 &= !(1 << 7);
    }
    if (b & button_bits::X) != 0 {
        d1 &= !(1 << 6);
    }
    if (b & button_bits::Y) != 0 {
        d1 &= !(1 << 5);
    }
    if (b & button_bits::Z) != 0 {
        d1 &= !(1 << 4);
    }
    if l_digital {
        d1 &= !(1 << 3);
    }

    let axes = input.pad_axes[p];
    let analog_x = map_stick_axis(axes[0]);
    let analog_y = map_stick_axis(axes[1]);
    let analog_l = map_trigger_axis(axes[4], l_digital);
    let analog_r = map_trigger_axis(axes[5], r_digital);

    // Mirror hard analog trigger pulls onto digital L/R bits too for 3D Pad compatibility.
    if analog_r >= 0xC0 {
        d1 &= !(1 << 7);
    }
    if analog_l >= 0xC0 {
        d1 &= !(1 << 3);
    }

    SaturnPadState {
        data0: d0,
        data1: d1,
        analog_x,
        analog_y,
        analog_r,
        analog_l,
    }
}

/// Converts a binary integer `0..=99` to packed 2-digit BCD.
#[inline]
pub const fn to_bcd(val: u8) -> u8 {
    let v = val % 100;
    ((v / 10) << 4) | (v % 10)
}

/// Converts packed 2-digit BCD to binary integer `0..=99`.
#[inline]
pub const fn from_bcd(bcd: u8) -> u8 {
    ((bcd >> 4) & 0xF) * 10 + (bcd & 0xF)
}

/// Deterministic Saturn SMPC Real-Time Clock calendar (`1995..2000` default epoch: `1998-06-15 12:00:00`).
#[derive(Copy, Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SmpcRtc {
    pub year: u16,
    pub month: u8,
    pub day: u8,
    /// Day of week (`0 = Sunday .. 6 = Saturday`).
    pub dow: u8,
    pub hour: u8,
    pub minute: u8,
    pub second: u8,
    pub frame_accum: u8,
}

impl Default for SmpcRtc {
    fn default() -> Self {
        Self::new()
    }
}

impl SmpcRtc {
    /// Default Saturn era calendar epoch (`1998-06-15 12:00:00`, Monday, valid `1995..2000`!).
    pub const fn new() -> Self {
        Self {
            year: 1998,
            month: 6,
            day: 15,
            dow: 1,
            hour: 12,
            minute: 0,
            second: 0,
            frame_accum: 0,
        }
    }

    /// Advances the deterministic RTC by one video frame (`60` NTSC / `50` PAL frames per second).
    pub fn tick_frame(&mut self, is_pal: bool) {
        let fps = if is_pal { 50 } else { 60 };
        self.frame_accum += 1;
        if self.frame_accum < fps {
            return;
        }
        self.frame_accum = 0;
        self.second += 1;
        if self.second < 60 {
            return;
        }
        self.second = 0;
        self.minute += 1;
        if self.minute < 60 {
            return;
        }
        self.minute = 0;
        self.hour += 1;
        if self.hour < 24 {
            return;
        }
        self.hour = 0;
        self.dow = (self.dow + 1) % 7;
        let max_days = days_in_month(self.year, self.month);
        self.day += 1;
        if self.day <= max_days {
            return;
        }
        self.day = 1;
        self.month += 1;
        if self.month <= 12 {
            return;
        }
        self.month = 1;
        self.year = self.year.saturating_add(1).min(2099);
    }

    /// Encodes the 7 SMPC `OREG[1..=7]` RTC bytes in Saturn BCD format.
    pub fn encode_oreg_bytes(&self) -> [u8; 7] {
        let y_hi = to_bcd((self.year / 100) as u8);
        let y_lo = to_bcd((self.year % 100) as u8);
        let dow_mon = ((self.dow & 0xF) << 4) | (self.month & 0xF);
        [
            y_hi,
            y_lo,
            dow_mon,
            to_bcd(self.day),
            to_bcd(self.hour),
            to_bcd(self.minute),
            to_bcd(self.second),
        ]
    }

    /// Updates RTC calendar from `SETTIME` `IREG[0..=6]` BCD bytes.
    pub fn set_from_ireg(&mut self, ireg: &[u8; 7]) {
        let y = u16::from(from_bcd(ireg[0])) * 100 + u16::from(from_bcd(ireg[1]));
        self.year = y.clamp(1980, 2099);
        self.dow = (ireg[2] >> 4) % 7;
        self.month = (ireg[2] & 0xF).clamp(1, 12);
        let max_d = days_in_month(self.year, self.month);
        self.day = from_bcd(ireg[3]).clamp(1, max_d);
        self.hour = from_bcd(ireg[4]).min(23);
        self.minute = from_bcd(ireg[5]).min(59);
        self.second = from_bcd(ireg[6]).min(59);
        self.frame_accum = 0;
    }
}

const fn days_in_month(year: u16, month: u8) -> u8 {
    match month {
        1 | 3 | 5 | 7 | 8 | 10 | 12 => 31,
        4 | 6 | 9 | 11 => 30,
        2 => {
            if (year.is_multiple_of(4) && !year.is_multiple_of(100)) || year.is_multiple_of(400) {
                29
            } else {
                28
            }
        }
        _ => 30,
    }
}

/// Complete Sega Saturn SMPC peripheral controller.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Smpc {
    pub ireg: [u8; 7],
    pub oreg: [u8; 32],
    pub comreg: u8,
    /// Status Register (`SR`, `0x61`).
    pub sr: u8,
    /// Status Flag (`SF`, `0x63`, bit 0: `1` while command executing, `0` when ready).
    pub sf: bool,
    /// 4-byte battery-backed SMPC RAM (`SMEM`, preserved across resets, written via `SETSMEM`).
    pub smem: [u8; 4],
    /// Direct I/O port data/direction registers (`PDR1/2`, `DDR1/2`, `IOSEL`, `EXLE`).
    pub pdr1: u8,
    pub pdr2: u8,
    pub ddr1: u8,
    pub ddr2: u8,
    pub iosel: u8,
    pub exle: u8,
    /// Subsystem power/reset gates managed by SMPC commands.
    pub slave_on: bool,
    pub sound_on: bool,
    pub cd_on: bool,
    pub reset_enabled: bool,
    pub nmi_pending: bool,
    pub clock_speed: SaturnClockSpeed,
    /// Configured controller mode (`Standard6Btn` vs `Pad3D`).
    pub pad_mode: SaturnPadMode,
    /// Region code nibble returned in `OREG[9]` (`0x1` JP, `0x4` US, `0xC` EU).
    pub area_code: u8,
    /// Deterministic Saturn RTC calendar clock.
    pub rtc: SmpcRtc,
    /// Live 2-player controller snapshots decoded from 128B `InputFrame`.
    pub pads: [SaturnPadState; 2],
    /// `INTBACK` multi-phase peripheral continuation flag (waiting for `IREG0` bit 7 continue).
    pub intback_continue_pending: bool,
    /// Buffered peripheral packet bytes remaining for `INTBACK` continuation phases.
    pub intback_periph_buf: Vec<u8>,
    pub intback_periph_cursor: usize,
    /// Pending hardware events queued for `SaturnMachine` to apply.
    #[serde(skip)]
    pub pending_events: Vec<SmpcEvent>,
}

impl Default for Smpc {
    fn default() -> Self {
        Self::new(SaturnRegion::Auto, None, SaturnPadMode::Standard6Btn)
    }
}

impl Smpc {
    pub fn new(
        region: SaturnRegion,
        detected_region: Option<SaturnRegion>,
        pad_mode: SaturnPadMode,
    ) -> Self {
        Self {
            ireg: [0; 7],
            oreg: [0; 32],
            comreg: 0,
            sr: 0x00,
            sf: false,
            smem: [0x01, 0x02, 0x00, 0x00],
            pdr1: 0x7F,
            pdr2: 0x7F,
            ddr1: 0x00,
            ddr2: 0x00,
            iosel: 0x00,
            exle: 0x00,
            slave_on: false,
            sound_on: false,
            cd_on: true,
            reset_enabled: false,
            nmi_pending: false,
            clock_speed: SaturnClockSpeed::Clk352,
            pad_mode,
            area_code: region.smpc_area_code(detected_region),
            rtc: SmpcRtc::new(),
            pads: [SaturnPadState::default(); 2],
            intback_continue_pending: false,
            intback_periph_buf: Vec::new(),
            intback_periph_cursor: 0,
            pending_events: Vec::new(),
        }
    }

    /// Resets volatile SMPC state while preserving battery-backed `SMEM` and `RTC`.
    pub fn reset(&mut self, region: SaturnRegion, detected_region: Option<SaturnRegion>) {
        self.ireg = [0; 7];
        self.oreg = [0; 32];
        self.comreg = 0;
        self.sr = 0x00;
        self.sf = false;
        self.pdr1 = 0x7F;
        self.pdr2 = 0x7F;
        self.ddr1 = 0x00;
        self.ddr2 = 0x00;
        self.iosel = 0x00;
        self.exle = 0x00;
        self.slave_on = false;
        self.sound_on = false;
        self.cd_on = true;
        self.reset_enabled = false;
        self.nmi_pending = false;
        self.clock_speed = SaturnClockSpeed::Clk352;
        self.area_code = region.smpc_area_code(detected_region);
        self.intback_continue_pending = false;
        self.intback_periph_buf.clear();
        self.intback_periph_cursor = 0;
        self.pending_events.clear();
    }

    /// Updates 2-player Saturn pad states from the current 128-byte [`InputFrame`].
    pub fn update_input(&mut self, input: &InputFrame) {
        self.pads[0] = pad_state_from_input(input, 0);
        self.pads[1] = pad_state_from_input(input, 1);
    }

    /// Reads an 8-bit SMPC register at offset `addr & 0x7F`.
    pub fn read_u8(&self, addr: u32) -> u8 {
        match addr & 0x7F {
            smpc_reg::OREG0..=smpc_reg::OREG31 if (addr & 1) != 0 => {
                let idx = (((addr & 0x7F) - smpc_reg::OREG0) >> 1) as usize;
                self.oreg[idx.min(31)]
            }
            smpc_reg::SR => self.sr,
            smpc_reg::SF => u8::from(self.sf),
            smpc_reg::PDR1 => self.read_pdr(0, self.pdr1, self.ddr1),
            smpc_reg::PDR2 => self.read_pdr(1, self.pdr2, self.ddr2),
            smpc_reg::DDR1 => self.ddr1,
            smpc_reg::DDR2 => self.ddr2,
            smpc_reg::IOSEL => self.iosel,
            smpc_reg::EXLE => self.exle,
            _ => 0xFF,
        }
    }

    /// Writes an 8-bit SMPC register at offset `addr & 0x7F`.
    pub fn write_u8(&mut self, addr: u32, val: u8) {
        match addr & 0x7F {
            smpc_reg::IREG0..=smpc_reg::IREG6 if (addr & 1) != 0 => {
                let idx = (((addr & 0x7F) - smpc_reg::IREG0) >> 1) as usize;
                self.ireg[idx] = val;
                if idx == 0 && self.intback_continue_pending {
                    if (val & 0x40) != 0 {
                        // Break INTBACK peripheral sequence
                        self.intback_continue_pending = false;
                        self.intback_periph_buf.clear();
                        self.intback_periph_cursor = 0;
                        self.sr = 0x80;
                        self.sf = false;
                    } else {
                        // Continue INTBACK peripheral sequence (accepts alternating 0x80 and 0x00!)
                        self.emit_next_intback_periph_chunk();
                    }
                }
            }
            smpc_reg::COMREG => {
                self.comreg = val;
                self.execute_command(val);
            }
            smpc_reg::SF => {
                self.sf = (val & 1) != 0;
            }
            smpc_reg::PDR1 => self.pdr1 = val & 0x7F,
            smpc_reg::PDR2 => self.pdr2 = val & 0x7F,
            smpc_reg::DDR1 => self.ddr1 = val & 0x7F,
            smpc_reg::DDR2 => self.ddr2 = val & 0x7F,
            smpc_reg::IOSEL => self.iosel = val & 0x03,
            smpc_reg::EXLE => self.exle = val & 0x03,
            _ => {}
        }
    }

    /// Executes an SMPC command written to `COMREG`.
    fn execute_command(&mut self, cmd: u8) {
        self.intback_continue_pending = false;
        self.oreg[31] = cmd;

        match cmd {
            smpc_cmd::MSHON => {}
            smpc_cmd::SSHON => {
                self.slave_on = true;
                self.pending_events.push(SmpcEvent::SlaveOn);
            }
            smpc_cmd::SSHOFF => {
                self.slave_on = false;
                self.pending_events.push(SmpcEvent::SlaveOff);
            }
            smpc_cmd::SNDON => {
                self.sound_on = true;
                self.pending_events.push(SmpcEvent::SoundOn);
            }
            smpc_cmd::SNDOFF => {
                self.sound_on = false;
                self.pending_events.push(SmpcEvent::SoundOff);
            }
            smpc_cmd::CDON => {
                self.cd_on = true;
                self.pending_events.push(SmpcEvent::CdOn);
            }
            smpc_cmd::CDOFF => {
                self.cd_on = false;
                self.pending_events.push(SmpcEvent::CdOff);
            }
            smpc_cmd::SYSRES => {
                self.pending_events.push(SmpcEvent::SystemReset);
            }
            smpc_cmd::CKCHG352 => {
                self.clock_speed = SaturnClockSpeed::Clk352;
                self.slave_on = false;
                self.sound_on = false;
                self.pending_events
                    .push(SmpcEvent::ClockChange(SaturnClockSpeed::Clk352));
            }
            smpc_cmd::CKCHG320 => {
                self.clock_speed = SaturnClockSpeed::Clk320;
                self.slave_on = false;
                self.sound_on = false;
                self.pending_events
                    .push(SmpcEvent::ClockChange(SaturnClockSpeed::Clk320));
            }
            smpc_cmd::INTBACK => {
                self.handle_intback();
                return;
            }
            smpc_cmd::SETTIME => {
                self.rtc.set_from_ireg(&self.ireg);
            }
            smpc_cmd::SETSMEM => {
                self.smem.copy_from_slice(&self.ireg[0..4]);
            }
            smpc_cmd::NMIREQ => {
                self.nmi_pending = true;
                self.pending_events.push(SmpcEvent::RequestNmi);
            }
            smpc_cmd::RESENAB => {
                self.reset_enabled = true;
            }
            smpc_cmd::RESDISA => {
                self.reset_enabled = false;
            }
            _ => {}
        }

        // Complete command synchronously and clear SF busy flag so SH-2 poll loops succeed cleanly.
        self.sf = false;
    }

    /// Handles SMPC `INTBACK` (`0x10`): status + RTC + region + SMEM and/or 2P peripheral polling.
    fn handle_intback(&mut self) {
        let want_status = (self.ireg[0] & 0x01) != 0;
        let want_periph = (self.ireg[1] & 0x08) != 0;
        let _port_mode = self.ireg[1] & 0x30;

        self.intback_periph_buf.clear();
        self.intback_periph_cursor = 0;

        if want_periph {
            self.build_peripheral_packet();
        }

        if want_status {
            self.oreg.fill(0);
            // OREG0: Status byte: bit 7 = NMI/TIMSET=0, bit 6 = RESD (reset disabled)
            self.oreg[0] = if self.reset_enabled { 0x00 } else { 0x40 };
            // OREG1..7: RTC BCD calendar
            let rtc_bytes = self.rtc.encode_oreg_bytes();
            self.oreg[1..8].copy_from_slice(&rtc_bytes);
            // OREG8: Cartridge code (0x00)
            self.oreg[8] = 0x00;
            // OREG9: Area / Region code
            self.oreg[9] = self.area_code;
            // OREG10: System status (DOTSEL bit 6: 0=320, 1=352; MSHNMI=1; SYSRES=1; SNDRES=sound_on; CDRES=cd_on)
            let dotsel = if self.clock_speed == SaturnClockSpeed::Clk352 {
                0x40
            } else {
                0x00
            };
            self.oreg[10] = 0x34 | dotsel | u8::from(self.sound_on) | (u8::from(self.cd_on) << 1);
            // OREG11..14: 4-byte battery-backed SMEM
            self.oreg[11..15].copy_from_slice(&self.smem);
            self.oreg[31] = smpc_cmd::INTBACK;

            if want_periph && !self.intback_periph_buf.is_empty() {
                // SR = 0x60: status ready (bit 7 = 0), PDL = 1 (bit 6), PDE = 1 (bit 5: peripheral data follows)
                self.sr = 0x60;
                self.intback_continue_pending = true;
            } else {
                self.sr = 0x40;
                self.intback_continue_pending = false;
            }
            self.sf = false;
            self.pending_events.push(SmpcEvent::RaiseSmpcIrq);
        } else if want_periph {
            self.emit_next_intback_periph_chunk();
        } else {
            self.sr = 0x00;
            self.sf = false;
            self.pending_events.push(SmpcEvent::RaiseSmpcIrq);
        }
    }

    /// Serializes Port 1 & Port 2 Saturn peripheral packets (Standard 6-Button OR 3D Control Pad).
    fn build_peripheral_packet(&mut self) {
        self.intback_periph_buf.clear();
        for port in 0..2usize {
            // Port status byte: 0xF1 = direct connection, 1 device on port
            self.intback_periph_buf.push(0xF1);
            let pad = self.pads[port];
            match self.pad_mode {
                SaturnPadMode::Standard6Btn => {
                    // Peripheral ID 0x02 = Standard Saturn Digital 6-Button Pad (2 data bytes)
                    self.intback_periph_buf.push(0x02);
                    self.intback_periph_buf.push(pad.data0);
                    self.intback_periph_buf.push(pad.data1);
                }
                SaturnPadMode::Pad3D => {
                    // Peripheral ID 0x16 = Saturn 3D Control Pad Analog Mode (6 data bytes)
                    self.intback_periph_buf.push(0x16);
                    self.intback_periph_buf.push(pad.data0);
                    self.intback_periph_buf.push(pad.data1);
                    self.intback_periph_buf.push(pad.analog_x);
                    self.intback_periph_buf.push(pad.analog_y);
                    self.intback_periph_buf.push(pad.analog_r);
                    self.intback_periph_buf.push(pad.analog_l);
                }
            }
        }
    }

    /// Loads up to 32 bytes from `intback_periph_buf` into `OREG[0..32]` and raises SMPC IRQ.
    fn emit_next_intback_periph_chunk(&mut self) {
        self.oreg.fill(0xFF);
        let is_first = self.intback_periph_cursor == 0;
        let rem = self
            .intback_periph_buf
            .len()
            .saturating_sub(self.intback_periph_cursor);
        let take = rem.min(32);
        self.oreg[..take].copy_from_slice(
            &self.intback_periph_buf[self.intback_periph_cursor..self.intback_periph_cursor + take],
        );
        self.intback_periph_cursor += take;

        let more = self.intback_periph_cursor < self.intback_periph_buf.len();
        self.intback_continue_pending = more;
        // SR bit 7 = 1 (peripheral phase), bit 6 = PDL (1 on first chunk), bit 5 = PDE (more follows)
        self.sr = 0x80 | if is_first { 0x40 } else { 0x00 } | if more { 0x20 } else { 0x00 };
        self.sf = false;
        self.pending_events.push(SmpcEvent::RaiseSmpcIrq);
    }

    /// Evaluates direct-mode Saturn 6-button pad 4-phase TH/TR multiplexer on `PDR1`/`PDR2`.
    fn read_pdr(&self, port: usize, pdr_out: u8, ddr: u8) -> u8 {
        let pad = self.pads[port];
        // S1 = bit 6 (TH), S0 = bit 5 (TR)
        let sel = (pdr_out >> 5) & 0x03;
        let low_nibble = match sel {
            // S1=0, S0=0: [Z(3), Y(2), X(1), R(0)]
            0 => {
                let z = (pad.data1 >> 4) & 1;
                let y = (pad.data1 >> 5) & 1;
                let x = (pad.data1 >> 6) & 1;
                let r = (pad.data1 >> 7) & 1;
                (z << 3) | (y << 2) | (x << 1) | r
            }
            // S1=0, S0=1: [B(3), C(2), A(1), Start(0)]
            1 => {
                let b = pad.data0 & 1;
                let c = (pad.data0 >> 1) & 1;
                let a = (pad.data0 >> 2) & 1;
                let st = (pad.data0 >> 3) & 1;
                (b << 3) | (c << 2) | (a << 1) | st
            }
            // S1=1, S0=0: [Up(3), Down(2), Left(1), Right(0)]
            2 => {
                let u = (pad.data0 >> 4) & 1;
                let d = (pad.data0 >> 5) & 1;
                let l = (pad.data0 >> 6) & 1;
                let r = (pad.data0 >> 7) & 1;
                (u << 3) | (d << 2) | (l << 1) | r
            }
            // S1=1, S0=1: [L(3), 1, 0, 0] (ID signature for standard Saturn pad)
            _ => {
                let l = (pad.data1 >> 3) & 1;
                (l << 3) | 0x04
            }
        };
        let input_bits = 0x60 | (low_nibble & 0x0F);
        (pdr_out & ddr) | (input_bits & !ddr)
    }
}
