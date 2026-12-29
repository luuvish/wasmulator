// SPDX-License-Identifier: MIT
//! Clean-room HLE `sceCtrl` controller driver mapping `InputFrame` neutral buttons and 2-axis
//! analog stick (`lx`, `ly`) into PSP `SceCtrlData` ring buffers and edge latches.

use serde::{Deserialize, Serialize};
use wasmulator_core_api::{button_bits, InputFrame};

use crate::bus::PspMemory;
use crate::profile::PspConfig;

/// PSP `sceCtrl` hardware button bit masks (`SceCtrlData::buttons`).
pub mod psp_ctrl {
    pub const SELECT: u32 = 0x0000_0001;
    pub const START: u32 = 0x0000_0008;
    pub const UP: u32 = 0x0000_0010;
    pub const RIGHT: u32 = 0x0000_0020;
    pub const DOWN: u32 = 0x0000_0040;
    pub const LEFT: u32 = 0x0000_0080;
    pub const LTRIGGER: u32 = 0x0000_0100;
    pub const RTRIGGER: u32 = 0x0000_0200;
    pub const TRIANGLE: u32 = 0x0000_1000; // Neutral N
    pub const CIRCLE: u32 = 0x0000_2000; // Neutral E
    pub const CROSS: u32 = 0x0000_4000; // Neutral S
    pub const SQUARE: u32 = 0x0000_8000; // Neutral W
    pub const HOME: u32 = 0x0001_0000;
    pub const HOLD: u32 = 0x0002_0000;
}

/// Digital-only sampling mode (`PSP_CTRL_MODE_DIGITAL`).
pub const PSP_CTRL_MODE_DIGITAL: u32 = 0;
/// Digital + Analog stick sampling mode (`PSP_CTRL_MODE_ANALOG`).
pub const PSP_CTRL_MODE_ANALOG: u32 = 1;

/// Size of the `sceCtrl` sample history ring buffer (`64` samples).
pub const CTRL_BUFFER_LEN: usize = 64;

/// Single 16-byte `SceCtrlData` sample matching the PSP user-mode ABI.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CtrlSample {
    pub timestamp: u32,
    pub buttons: u32,
    pub lx: u8,
    pub ly: u8,
}

impl Default for CtrlSample {
    fn default() -> Self {
        Self {
            timestamp: 0,
            buttons: 0,
            lx: 128,
            ly: 128,
        }
    }
}

/// Edge-triggered button latch returned by `sceCtrlReadLatch` / `sceCtrlPeekLatch`.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct CtrlLatch {
    pub ui_make: u32,
    pub ui_break: u32,
    pub ui_press: u32,
    pub ui_release: u32,
}

/// Guest-serializable `sceCtrl` driver state.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CtrlState {
    pub sampling_cycle: u32,
    pub sampling_mode: u32,
    pub samples: Vec<CtrlSample>,
    pub write_idx: usize,
    pub latch: CtrlLatch,
    pub prev_buttons: u32,
    pub current: CtrlSample,
    /// VBlank counter of the most recent blocking `sceCtrlReadBuffer*` delivery.
    #[serde(default)]
    pub last_read_vcount: Option<u64>,
}

impl Default for CtrlState {
    fn default() -> Self {
        Self::new()
    }
}

impl CtrlState {
    pub fn new() -> Self {
        Self {
            sampling_cycle: 0,
            sampling_mode: PSP_CTRL_MODE_ANALOG,
            samples: vec![CtrlSample::default(); CTRL_BUFFER_LEN],
            write_idx: 0,
            latch: CtrlLatch::default(),
            prev_buttons: 0,
            current: CtrlSample::default(),
            last_read_vcount: None,
        }
    }

    pub fn reset(&mut self) {
        *self = Self::new();
    }

    /// Translates host [`InputFrame`] neutral buttons + 2-axis analog stick into a PSP
    /// [`CtrlSample`] and pushes it into the 64-entry history ring.
    pub fn update_from_input(&mut self, input: &InputFrame, timestamp_us: u32, config: &PspConfig) {
        let b = input.pad_buttons[0];
        let hold = (b & button_bits::HOLD) != 0;

        let mut psp_buttons = 0u32;
        if hold {
            psp_buttons |= psp_ctrl::HOLD;
        } else {
            if (b & button_bits::UP) != 0 {
                psp_buttons |= psp_ctrl::UP;
            }
            if (b & button_bits::DOWN) != 0 {
                psp_buttons |= psp_ctrl::DOWN;
            }
            if (b & button_bits::LEFT) != 0 {
                psp_buttons |= psp_ctrl::LEFT;
            }
            if (b & button_bits::RIGHT) != 0 {
                psp_buttons |= psp_ctrl::RIGHT;
            }
            // Neutral N/S/E/W -> Y/B/A/X matching apps/web/src/abi/input-frame.ts
            if (b & button_bits::Y) != 0 {
                psp_buttons |= psp_ctrl::TRIANGLE;
            }
            if (b & button_bits::A) != 0 {
                psp_buttons |= psp_ctrl::CIRCLE;
            }
            if (b & button_bits::B) != 0 {
                psp_buttons |= psp_ctrl::CROSS;
            }
            if (b & button_bits::X) != 0 {
                psp_buttons |= psp_ctrl::SQUARE;
            }
            if (b & button_bits::L) != 0 {
                psp_buttons |= psp_ctrl::LTRIGGER;
            }
            if (b & button_bits::R) != 0 {
                psp_buttons |= psp_ctrl::RTRIGGER;
            }
            if (b & button_bits::SELECT) != 0 {
                psp_buttons |= psp_ctrl::SELECT;
            }
            if (b & button_bits::START) != 0 {
                psp_buttons |= psp_ctrl::START;
            }
            if (b & button_bits::HOME) != 0 {
                psp_buttons |= psp_ctrl::HOME;
            }
        }

        let (lx, ly) = if hold || self.sampling_mode == PSP_CTRL_MODE_DIGITAL {
            (128u8, 128u8)
        } else {
            map_analog_axes(
                input.pad_axes[0][0],
                input.pad_axes[0][1],
                config.analog_deadzone_pct,
                config.analog_circularity_clamp,
            )
        };

        let sample = CtrlSample {
            timestamp: timestamp_us,
            buttons: psp_buttons,
            lx,
            ly,
        };

        let changed = psp_buttons ^ self.prev_buttons;
        self.latch.ui_make |= changed & psp_buttons;
        self.latch.ui_break |= changed & !psp_buttons;
        self.latch.ui_press |= psp_buttons;
        self.latch.ui_release |= !psp_buttons;
        self.prev_buttons = psp_buttons;
        self.current = sample;

        if self.samples.len() < CTRL_BUFFER_LEN {
            self.samples.resize(CTRL_BUFFER_LEN, CtrlSample::default());
        }
        self.samples[self.write_idx] = sample;
        self.write_idx = (self.write_idx + 1) % CTRL_BUFFER_LEN;
    }

    /// Reads up to `count` (`1..=64`) most recent samples (oldest to newest of the requested slice).
    pub fn read_samples(&self, count: usize, positive: bool) -> Vec<CtrlSample> {
        let n = count.clamp(1, CTRL_BUFFER_LEN);
        let mut out = Vec::with_capacity(n);
        let len = self.samples.len().max(1);
        for i in 0..n {
            let idx = (self.write_idx + len - n + i) % len;
            let mut s = self.samples[idx];
            if !positive {
                s.buttons = !s.buttons;
            }
            if self.sampling_mode == PSP_CTRL_MODE_DIGITAL {
                s.lx = 128;
                s.ly = 128;
            }
            out.push(s);
        }
        out
    }

    /// Writes up to `count` (`1..=64`) most recent `SceCtrlData` structs directly to guest RAM
    /// at `dst_addr` and returns the number of samples written.
    pub fn write_samples_to_mem(
        &self,
        dst_addr: u32,
        count: usize,
        positive: bool,
        mem: &mut PspMemory,
    ) -> usize {
        let samples = self.read_samples(count, positive);
        if dst_addr != 0 {
            for (i, s) in samples.iter().enumerate() {
                let base = dst_addr.wrapping_add((i * 16) as u32);
                mem.write32(base, s.timestamp);
                mem.write32(base.wrapping_add(4), s.buttons);
                mem.write8(base.wrapping_add(8), s.lx);
                mem.write8(base.wrapping_add(9), s.ly);
                for z in 10..16u32 {
                    mem.write8(base.wrapping_add(z), 0);
                }
            }
        }
        samples.len()
    }

    /// Returns the active latch, clearing edge accumulators when `clear == true`.
    pub fn read_latch(&mut self, clear: bool) -> CtrlLatch {
        let out = self.latch;
        if clear {
            self.latch = CtrlLatch::default();
        }
        out
    }
}

/// Maps signed 16-bit host analog axes `[-32768..32767]` to PSP 8-bit stick coordinates `0..=255`
/// centered at `128`, with configurable radial deadzone and unit-circle clamping.
pub fn map_analog_axes(raw_x: i16, raw_y: i16, deadzone_pct: u8, circular_clamp: bool) -> (u8, u8) {
    let mut nx = (f32::from(raw_x) / 32_767.0).clamp(-1.0, 1.0);
    let mut ny = (f32::from(raw_y) / 32_767.0).clamp(-1.0, 1.0);

    let dz = (f32::from(deadzone_pct.min(50))) / 100.0;
    let mag_sq = nx * nx + ny * ny;
    let mag = mag_sq.sqrt();
    if mag <= dz || mag <= 1e-6 {
        return (128, 128);
    }

    if circular_clamp && mag > 1.0 {
        nx /= mag;
        ny /= mag;
    }

    let lx = (128.0 + nx * 127.0).round().clamp(0.0, 255.0) as u8;
    let ly = (128.0 + ny * 127.0).round().clamp(0.0, 255.0) as u8;
    (lx, ly)
}
