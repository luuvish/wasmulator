// SPDX-License-Identifier: MIT
//! Clean-room OKI MSM6258 4-bit ADPCM voice synthesizer core for Sharp X68000 / X68030.
//!
//! Pure `#![no_std]`, `#![forbid(unsafe_code)]`, zero `dyn`, and zero heap allocations in
//! sample-generation hot loops:
//! - Exact 49-step OKI ADPCM step-size table (`16..=1552`, `floor(16 * (11/10)^i)`)
//! - 12-bit signed clamped accumulator (`-2048..=+2047`) with exact reset on Play and Stop
//! - LSB-nibble-first byte packing (bits `3..0` first, bits `7..4` second) per MSM6258 silicon
//! - Command / Status register (`$E92001`) and Data FIFO register (`$E92003`)
//! - Configurable master clocks (`4 MHz` / `8 MHz`) and dividers (`/1024`, `/768`, `/512`)
//!   producing `3.9` / `5.2` / `7.8` / `10.4` / `15.6 kHz`
//! - HD63450 DMAC Channel 3 request flag (`dma_request()`) & zero-cost generic callback stepping
//! - Clean stereo pan hook (`Both`, `Left`, `Right`, `Mute`) plus X68000 PPI Port C decoder

#[cfg(feature = "alloc")]
use alloc::vec::Vec;

use crate::opm::OPM_CLOCKS_PER_SAMPLE;
use crate::StateError;

/// Standard Sharp X68000 MSM6258 4 MHz clock source (`3.9 / 5.2 / 7.8 kHz`).
pub const MSM6258_CLOCK_4MHZ: u32 = 4_000_000;
/// Standard Sharp X68000 MSM6258 8 MHz clock source (`7.8 / 10.4 / 15.6 kHz`).
pub const MSM6258_CLOCK_8MHZ: u32 = 8_000_000;

/// Internal fixed-size ADPCM data FIFO depth in bytes (zero heap allocation).
pub const MSM6258_FIFO_CAPACITY: usize = 4;

/// Command register (`$E92001`) bit 0: Stop playback / recording and reset codec state.
pub const MSM6258_CMD_STOP: u8 = 0x01;
/// Command register (`$E92001`) bit 1: Start ADPCM playback and reset codec state.
pub const MSM6258_CMD_PLAY: u8 = 0x02;
/// Command register (`$E92001`) bit 2: Start ADPCM recording and reset codec state.
pub const MSM6258_CMD_RECORD: u8 = 0x04;

/// Status register (`$E92001` read) bit 7: `1` = Idle/Stopped, `0` = Active (Playing/Recording).
pub const MSM6258_STATUS_IDLE: u8 = 0x80;
/// Status register (`$E92001` read) bit 6: `1` = Data register ready (`FIFO` has space or data).
pub const MSM6258_STATUS_READY: u8 = 0x40;

/// Fixed binary snapshot size in bytes for [`Msm6258::to_bytes`] / [`Msm6258::from_bytes`].
pub const MSM6258_STATE_BYTES: usize = 36;

const STATE_MAGIC: [u8; 4] = *b"M625";
const STATE_VERSION: u8 = 1;

/// Official OKI MSM6258 49-step quantizer table: `floor(16.0 * (11.0 / 10.0)^i)` for `i = 0..=48`.
#[rustfmt::skip]
pub const MSM6258_STEP_SIZES: [i32; 49] = [
      16,   17,   19,   21,   23,   25,   28,   31,   34,   37,
      41,   45,   50,   55,   60,   66,   73,   80,   88,   97,
     107,  118,  130,  143,  157,  173,  190,  209,  230,  253,
     279,  307,  337,  371,  408,  449,  494,  544,  598,  658,
     724,  796,  876,  963, 1060, 1166, 1282, 1411, 1552,
];

/// OKI MSM6258 step-index delta table indexed by the 3-bit nibble magnitude (`nibble & 0x07`).
pub const MSM6258_INDEX_SHIFT: [i8; 8] = [-1, -1, -1, -1, 2, 4, 6, 8];

/// Decode a single 4-bit OKI MSM6258 ADPCM nibble against `(signal, step_index)`.
///
/// - Uses the exact hardware 3-bit shift-and-add delta decoder (`step>>3 + ...`).
/// - Clamps `signal` to 12-bit signed range (`-2048..=+2047`).
/// - Clamps `step_index` to `0..=48`.
/// - Returns the newly decoded 12-bit signed PCM sample (`-2048..=+2047`).
#[inline]
pub fn decode_nibble(nibble: u8, signal: &mut i32, step_index: &mut u8) -> i16 {
    let idx = usize::from((*step_index).min(48));
    let step = MSM6258_STEP_SIZES[idx];

    let mut delta = step >> 3;
    if (nibble & 0x01) != 0 {
        delta += step >> 2;
    }
    if (nibble & 0x02) != 0 {
        delta += step >> 1;
    }
    if (nibble & 0x04) != 0 {
        delta += step;
    }
    if (nibble & 0x08) != 0 {
        delta = -delta;
    }

    *signal = (*signal + delta).clamp(-2048, 2047);
    let next_idx = (i32::from(*step_index)
        + i32::from(MSM6258_INDEX_SHIFT[(nibble & 0x07) as usize]))
    .clamp(0, 48);
    *step_index = next_idx as u8;
    *signal as i16
}

/// Encode a single 12-bit signed PCM sample (`-2048..=+2047`) into a 4-bit OKI MSM6258 nibble.
///
/// Updates `(signal, step_index)` in lockstep with [`decode_nibble`] so encoder and decoder
/// stay bit-exact synchronized.
#[inline]
pub fn encode_nibble(sample_12bit: i16, signal: &mut i32, step_index: &mut u8) -> u8 {
    let target = i32::from(sample_12bit.clamp(-2048, 2047));
    let diff = target - *signal;
    let sign = if diff < 0 { 0x08u8 } else { 0x00u8 };
    let mut rem = diff.abs();
    let step = MSM6258_STEP_SIZES[usize::from((*step_index).min(48))];

    let mut mag = 0u8;
    if rem >= step {
        mag |= 0x04;
        rem -= step;
    }
    if rem >= (step >> 1) {
        mag |= 0x02;
        rem -= step >> 1;
    }
    if rem >= (step >> 2) {
        mag |= 0x01;
    }

    let nibble = sign | mag;
    let _ = decode_nibble(nibble, signal, step_index);
    nibble
}

/// Decode one MSM6258 ADPCM byte into two 12-bit signed samples (**LSB nibble first**).
#[inline]
pub fn decode_byte(byte: u8, signal: &mut i32, step_index: &mut u8) -> [i16; 2] {
    let s0 = decode_nibble(byte & 0x0F, signal, step_index);
    let s1 = decode_nibble((byte >> 4) & 0x0F, signal, step_index);
    [s0, s1]
}

/// Encode two 12-bit signed samples into one MSM6258 ADPCM byte (**LSB nibble first**).
#[inline]
pub fn encode_pair(s0: i16, s1: i16, signal: &mut i32, step_index: &mut u8) -> u8 {
    let lo = encode_nibble(s0, signal, step_index) & 0x0F;
    let hi = encode_nibble(s1, signal, step_index) & 0x0F;
    (hi << 4) | lo
}

/// Encode a slice of 12-bit signed PCM samples into a `Vec<u8>` of MSM6258 ADPCM bytes
/// (LSB nibble first; odd-length inputs pad the final high nibble with `0`).
#[cfg(feature = "alloc")]
pub fn encode_pcm12_vec(samples: &[i16]) -> Vec<u8> {
    let mut out = Vec::with_capacity(samples.len().div_ceil(2));
    let mut signal = 0i32;
    let mut step_index = 0u8;
    let mut i = 0;
    while i < samples.len() {
        let s0 = samples[i];
        let s1 = if i + 1 < samples.len() {
            samples[i + 1]
        } else {
            0
        };
        out.push(encode_pair(s0, s1, &mut signal, &mut step_index));
        i += 2;
    }
    out
}

/// Decode a slice of MSM6258 ADPCM bytes into a `Vec<i16>` of 12-bit signed PCM samples
/// (LSB nibble first, 2 samples per input byte).
#[cfg(feature = "alloc")]
pub fn decode_adpcm_vec(bytes: &[u8]) -> Vec<i16> {
    let mut out = Vec::with_capacity(bytes.len() * 2);
    let mut signal = 0i32;
    let mut step_index = 0u8;
    for &b in bytes {
        let [s0, s1] = decode_byte(b, &mut signal, &mut step_index);
        out.push(s0);
        out.push(s1);
    }
    out
}

/// Operational mode of the OKI MSM6258.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum Msm6258Mode {
    /// Stopped / standby.
    Idle = 0,
    /// Active 4-bit ADPCM playback.
    Play = 1,
    /// Active 4-bit ADPCM recording.
    Record = 2,
}

impl Msm6258Mode {
    #[inline]
    const fn to_u8(self) -> u8 {
        self as u8
    }

    #[inline]
    const fn from_u8(v: u8) -> Option<Self> {
        match v {
            0 => Some(Self::Idle),
            1 => Some(Self::Play),
            2 => Some(Self::Record),
            _ => None,
        }
    }
}

/// Standard Sharp X68000 MSM6258 master clock presets (`4 MHz` vs `8 MHz`).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum Msm6258Clock {
    /// `4.000 MHz` (`3.9 / 5.2 / 7.8 kHz`).
    Clk4Mhz,
    /// `8.000 MHz` (`7.8 / 10.4 / 15.6 kHz`).
    Clk8Mhz,
}

impl Msm6258Clock {
    #[inline]
    pub const fn hz(self) -> u32 {
        match self {
            Self::Clk4Mhz => MSM6258_CLOCK_4MHZ,
            Self::Clk8Mhz => MSM6258_CLOCK_8MHZ,
        }
    }
}

/// OKI MSM6258 sample clock divider (`1024`, `768`, or `512`).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum Msm6258Divider {
    /// Divide master clock by `1024` (`3.9 kHz` @ 4 MHz, `7.8 kHz` @ 8 MHz).
    Div1024 = 0,
    /// Divide master clock by `768` (`5.2 kHz` @ 4 MHz, `10.4 kHz` @ 8 MHz).
    Div768 = 1,
    /// Divide master clock by `512` (`7.8 kHz` @ 4 MHz, `15.6 kHz` @ 8 MHz).
    Div512 = 2,
}

impl Msm6258Divider {
    /// Return the integer clock division ratio (`1024`, `768`, or `512`).
    #[inline]
    pub const fn divisor(self) -> u32 {
        match self {
            Self::Div1024 => 1024,
            Self::Div768 => 768,
            Self::Div512 => 512,
        }
    }

    /// Decode divider from X68000 i8255 PPI Port C (`$E9A005`) bits `3..2` (`0..=3`).
    #[inline]
    pub const fn from_x68k_bits(bits: u8) -> Self {
        match bits & 0x03 {
            0 => Self::Div1024,
            1 => Self::Div768,
            _ => Self::Div512,
        }
    }

    #[inline]
    const fn to_u8(self) -> u8 {
        self as u8
    }

    #[inline]
    const fn from_u8(v: u8) -> Option<Self> {
        match v {
            0 => Some(Self::Div1024),
            1 => Some(Self::Div768),
            2 => Some(Self::Div512),
            _ => None,
        }
    }
}

/// Stereo output routing for the mono MSM6258 ADPCM DAC (controlled on X68000 via PPI Port C).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum AdpcmPan {
    /// Output on both Left and Right stereo channels.
    Both = 0,
    /// Output on Left stereo channel only.
    Left = 1,
    /// Output on Right stereo channel only.
    Right = 2,
    /// Output muted on both channels.
    Mute = 3,
}

impl AdpcmPan {
    /// Decode stereo pan from X68000 i8255 PPI Port C (`$E9A005`) bits `1..0`.
    ///
    /// On Sharp X68000 hardware, PPI Port C bits `1..0` are active-low mute controls:
    /// - `0b00`: Both Left + Right enabled
    /// - `0b01`: Right only (Left muted)
    /// - `0b10`: Left only (Right muted)
    /// - `0b11`: Both muted
    #[inline]
    pub const fn from_x68k_ppi_bits(bits: u8) -> Self {
        match bits & 0x03 {
            0 => Self::Both,
            1 => Self::Right,
            2 => Self::Left,
            _ => Self::Mute,
        }
    }

    #[inline]
    const fn to_u8(self) -> u8 {
        self as u8
    }

    #[inline]
    const fn from_u8(v: u8) -> Option<Self> {
        match v {
            0 => Some(Self::Both),
            1 => Some(Self::Left),
            2 => Some(Self::Right),
            3 => Some(Self::Mute),
            _ => None,
        }
    }
}

/// Complete deterministic SaveState snapshot of [`Msm6258`].
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Msm6258Snapshot {
    pub master_clock_hz: u32,
    pub divider: Msm6258Divider,
    pub pan: AdpcmPan,
    pub mode: Msm6258Mode,
    pub signal: i32,
    pub step_index: u8,
    pub current_byte: u8,
    pub byte_loaded: bool,
    pub nibble_high: bool,
    pub rec_latch: u8,
    pub adc_input: i16,
    pub fifo: [u8; MSM6258_FIFO_CAPACITY],
    pub fifo_head: u8,
    pub fifo_len: u8,
    pub dma_req: bool,
    pub clock_accum: u32,
    pub last_sample: i16,
}

/// Clean-room OKI MSM6258 4-bit ADPCM voice synthesizer.
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Msm6258 {
    master_clock_hz: u32,
    divider: Msm6258Divider,
    pan: AdpcmPan,
    mode: Msm6258Mode,

    /// 12-bit signed ADPCM accumulator (`-2048..=+2047`).
    signal: i32,
    /// Current index into [`MSM6258_STEP_SIZES`] (`0..=48`).
    step_index: u8,

    /// Active playback byte being shifted out LSB nibble first.
    current_byte: u8,
    /// True when `current_byte` holds remaining nibble(s) to decode.
    byte_loaded: bool,
    /// False = next nibble is low nibble (`3..0`); True = high nibble (`7..4`).
    nibble_high: bool,
    /// Temporary low-nibble latch while recording.
    rec_latch: u8,
    /// External 12-bit signed ADC input sample (`-2048..=+2047`) used in Record mode.
    adc_input: i16,

    /// Fixed-size 4-byte ring FIFO for `$E92003` data register / DMA buffering.
    fifo: [u8; MSM6258_FIFO_CAPACITY],
    fifo_head: u8,
    fifo_len: u8,

    /// Active DMA request flag (`/DRQ` wired to X68000 HD63450 DMAC Channel 3).
    dma_req: bool,
    /// Master clock remainder accumulator (`0..divider`).
    clock_accum: u32,
    /// Most recent 16-bit scaled output sample (`signal << 4`, `0` when Idle).
    last_sample: i16,
}

impl Default for Msm6258 {
    fn default() -> Self {
        Self::new()
    }
}

impl Msm6258 {
    /// Construct a new MSM6258 in X68000 power-on default state (`8 MHz / 512 = 15.625 kHz`, stereo Both).
    pub const fn new() -> Self {
        Self::with_clock_and_divider(MSM6258_CLOCK_8MHZ, Msm6258Divider::Div512)
    }

    /// Construct a new MSM6258 with an explicit master clock and sample divider.
    pub const fn with_clock_and_divider(master_clock_hz: u32, divider: Msm6258Divider) -> Self {
        let hz = if master_clock_hz == 0 {
            1
        } else {
            master_clock_hz
        };
        Self {
            master_clock_hz: hz,
            divider,
            pan: AdpcmPan::Both,
            mode: Msm6258Mode::Idle,
            signal: 0,
            step_index: 0,
            current_byte: 0,
            byte_loaded: false,
            nibble_high: false,
            rec_latch: 0,
            adc_input: 0,
            fifo: [0; MSM6258_FIFO_CAPACITY],
            fifo_head: 0,
            fifo_len: 0,
            dma_req: false,
            clock_accum: 0,
            last_sample: 0,
        }
    }

    /// Reset all registers, codec state, FIFO, and timers while preserving master clock & divider.
    pub fn reset(&mut self) {
        *self = Self::with_clock_and_divider(self.master_clock_hz, self.divider);
    }

    #[inline]
    fn reset_codec(&mut self) {
        self.signal = 0;
        self.step_index = 0;
        self.current_byte = 0;
        self.byte_loaded = false;
        self.nibble_high = false;
        self.rec_latch = 0;
        self.fifo = [0; MSM6258_FIFO_CAPACITY];
        self.fifo_head = 0;
        self.fifo_len = 0;
        self.clock_accum = 0;
        self.last_sample = 0;
    }

    /// Set master clock preset (`4 MHz` or `8 MHz`, e.g. from YM2151 `CT1`/`CT2` or system config).
    #[inline]
    pub fn set_clock(&mut self, clock: Msm6258Clock) {
        self.master_clock_hz = clock.hz();
    }

    /// Set an explicit master clock frequency in Hz.
    #[inline]
    pub fn set_master_clock_hz(&mut self, clock_hz: u32) {
        self.master_clock_hz = clock_hz.max(1);
    }

    /// Return the configured master clock frequency in Hz.
    #[inline]
    pub const fn master_clock_hz(&self) -> u32 {
        self.master_clock_hz
    }

    /// Set the internal sample clock divider (`/1024`, `/768`, or `/512`).
    #[inline]
    pub fn set_divider(&mut self, divider: Msm6258Divider) {
        self.divider = divider;
        if self.clock_accum >= divider.divisor() {
            self.clock_accum %= divider.divisor();
        }
    }

    /// Return the active sample clock divider.
    #[inline]
    pub const fn divider(&self) -> Msm6258Divider {
        self.divider
    }

    /// Return the effective ADPCM sample rate in Hz (`master_clock_hz / divider`).
    #[inline]
    pub fn sample_rate_hz(&self) -> f64 {
        f64::from(self.master_clock_hz) / f64::from(self.divider.divisor())
    }

    /// Set stereo output pan routing (`Both`, `Left`, `Right`, `Mute`).
    #[inline]
    pub fn set_pan(&mut self, pan: AdpcmPan) {
        self.pan = pan;
    }

    /// Return the active stereo output pan routing.
    #[inline]
    pub const fn pan(&self) -> AdpcmPan {
        self.pan
    }

    /// Configure both sample clock divider (bits `3..2`) and active-low stereo pan (bits `1..0`)
    /// from an X68000 i8255 PPI Port C (`$E9A005`) write.
    #[inline]
    pub fn set_x68k_ppi_port_c(&mut self, port_c: u8) {
        self.set_divider(Msm6258Divider::from_x68k_bits(port_c >> 2));
        self.pan = AdpcmPan::from_x68k_ppi_bits(port_c);
    }

    /// Set the external 12-bit signed ADC input sample (`-2048..=+2047`) used in Record mode.
    #[inline]
    pub fn set_adc_input(&mut self, sample_12bit: i16) {
        self.adc_input = sample_12bit.clamp(-2048, 2047);
    }

    /// Return current operational mode (`Idle`, `Play`, or `Record`).
    #[inline]
    pub const fn mode(&self) -> Msm6258Mode {
        self.mode
    }

    /// Return `true` when actively playing back ADPCM audio.
    #[inline]
    pub const fn is_playing(&self) -> bool {
        matches!(self.mode, Msm6258Mode::Play)
    }

    /// Return `true` when actively recording ADPCM audio.
    #[inline]
    pub const fn is_recording(&self) -> bool {
        matches!(self.mode, Msm6258Mode::Record)
    }

    /// Return `true` when idle/stopped.
    #[inline]
    pub const fn is_idle(&self) -> bool {
        matches!(self.mode, Msm6258Mode::Idle)
    }

    /// Inspect current 12-bit signed ADPCM accumulator (`-2048..=+2047`).
    #[inline]
    pub const fn signal(&self) -> i32 {
        self.signal
    }

    /// Inspect current 49-step quantizer index (`0..=48`).
    #[inline]
    pub const fn step_index(&self) -> u8 {
        self.step_index
    }

    /// Return the current number of buffered bytes in the internal data FIFO (`0..=4`).
    #[inline]
    pub const fn fifo_len(&self) -> usize {
        self.fifo_len as usize
    }

    /// Return `true` when the internal data FIFO is empty.
    #[inline]
    pub const fn fifo_is_empty(&self) -> bool {
        self.fifo_len == 0
    }

    /// Return `true` when the internal data FIFO is full.
    #[inline]
    pub const fn fifo_is_full(&self) -> bool {
        self.fifo_len as usize >= MSM6258_FIFO_CAPACITY
    }

    /// Return `true` when the MSM6258 is asserting `/DRQ` to X68000 HD63450 DMAC Channel 3.
    #[inline]
    pub const fn dma_request(&self) -> bool {
        self.dma_req
    }

    /// Write MSM6258 command register (X68000 `$E92001` write).
    ///
    /// - Bit 0 (`0x01`): Stop playback/recording and reset ADPCM accumulator + step index to `0`.
    /// - Bit 1 (`0x02`): Start playback, reset ADPCM accumulator + step index to `0`, and assert DMA request.
    /// - Bit 2 (`0x04`): Start recording and reset ADPCM accumulator + step index to `0`.
    pub fn write_command(&mut self, val: u8) {
        if (val & MSM6258_CMD_STOP) != 0 {
            self.mode = Msm6258Mode::Idle;
            self.reset_codec();
            self.dma_req = false;
        } else if (val & MSM6258_CMD_PLAY) != 0 {
            self.mode = Msm6258Mode::Play;
            self.reset_codec();
            self.dma_req = true;
        } else if (val & MSM6258_CMD_RECORD) != 0 {
            self.mode = Msm6258Mode::Record;
            self.reset_codec();
            self.dma_req = false;
        }
    }

    /// Read MSM6258 status register (X68000 `$E92001` read).
    ///
    /// - Bit 7 (`0x80`): `1` when Idle/Stopped, `0` when actively Playing or Recording.
    /// - Bit 6 (`0x40`): `1` when ready for data transfer (FIFO has room in Play/Idle, or has data in Record).
    #[inline]
    pub const fn read_status(&self) -> u8 {
        match self.mode {
            Msm6258Mode::Idle => MSM6258_STATUS_IDLE | MSM6258_STATUS_READY,
            Msm6258Mode::Play => {
                if (self.fifo_len as usize) < MSM6258_FIFO_CAPACITY {
                    MSM6258_STATUS_READY
                } else {
                    0
                }
            }
            Msm6258Mode::Record => {
                if self.fifo_len > 0 {
                    MSM6258_STATUS_READY
                } else {
                    0
                }
            }
        }
    }

    fn fifo_push(&mut self, byte: u8) -> bool {
        if (self.fifo_len as usize) >= MSM6258_FIFO_CAPACITY {
            return false;
        }
        let tail =
            (usize::from(self.fifo_head) + usize::from(self.fifo_len)) % MSM6258_FIFO_CAPACITY;
        self.fifo[tail] = byte;
        self.fifo_len += 1;
        true
    }

    fn fifo_pop(&mut self) -> Option<u8> {
        if self.fifo_len == 0 {
            return None;
        }
        let byte = self.fifo[usize::from(self.fifo_head)];
        self.fifo_head = ((usize::from(self.fifo_head) + 1) % MSM6258_FIFO_CAPACITY) as u8;
        self.fifo_len -= 1;
        Some(byte)
    }

    /// Write one 2-nibble ADPCM byte into the data register / FIFO (X68000 `$E92003` write).
    ///
    /// Returns `true` if accepted into the FIFO, or `false` if the FIFO was already full.
    pub fn write_data(&mut self, val: u8) -> bool {
        let pushed = self.fifo_push(val);
        if matches!(self.mode, Msm6258Mode::Play) && self.fifo_len > 0 {
            self.dma_req = false;
        }
        pushed
    }

    /// Read one 2-nibble encoded ADPCM byte from the data register / FIFO (X68000 `$E92003` read).
    pub fn read_data(&mut self) -> u8 {
        let byte = self.fifo_pop().unwrap_or(0);
        if matches!(self.mode, Msm6258Mode::Record) && self.fifo_len == 0 {
            self.dma_req = false;
        }
        byte
    }

    fn tick_adpcm_sample<F: FnMut() -> Option<u8>>(&mut self, dma_fetch: &mut F) {
        match self.mode {
            Msm6258Mode::Idle => {
                self.last_sample = 0;
                self.dma_req = false;
            }
            Msm6258Mode::Play => {
                if !self.byte_loaded {
                    if self.fifo_len == 0 {
                        if let Some(byte) = dma_fetch() {
                            let _ = self.fifo_push(byte);
                        }
                    }
                    if let Some(byte) = self.fifo_pop() {
                        self.current_byte = byte;
                        self.byte_loaded = true;
                        self.nibble_high = false;
                        self.dma_req = self.fifo_len == 0;
                    } else {
                        self.dma_req = true;
                        return;
                    }
                }

                let nibble = if !self.nibble_high {
                    self.nibble_high = true;
                    self.current_byte & 0x0F
                } else {
                    self.nibble_high = false;
                    self.byte_loaded = false;
                    if self.fifo_len == 0 {
                        self.dma_req = true;
                    }
                    (self.current_byte >> 4) & 0x0F
                };

                let decoded_12 = decode_nibble(nibble, &mut self.signal, &mut self.step_index);
                self.last_sample = decoded_12 << 4;
            }
            Msm6258Mode::Record => {
                let nibble = encode_nibble(self.adc_input, &mut self.signal, &mut self.step_index);
                if !self.nibble_high {
                    self.rec_latch = nibble & 0x0F;
                    self.nibble_high = true;
                } else {
                    let packed = self.rec_latch | ((nibble & 0x0F) << 4);
                    self.nibble_high = false;
                    let _ = self.fifo_push(packed);
                    self.dma_req = true;
                }
                self.last_sample = 0;
            }
        }
    }

    /// Advance by `master_cycles` of this chip's master clock (`4 MHz` or `8 MHz`), returning the
    /// number of ADPCM sample ticks executed.
    ///
    /// Uses any bytes already queued via [`Msm6258::write_data`] and updates [`Msm6258::dma_request`].
    pub fn step_cycles(&mut self, master_cycles: u32) -> u32 {
        self.step_cycles_with_dma(master_cycles, || None)
    }

    /// Advance by `master_cycles` of this chip's master clock, invoking zero-cost generic callback
    /// `dma_fetch` whenever Playback needs a new byte from HD63450 DMAC Channel 3.
    pub fn step_cycles_with_dma<F: FnMut() -> Option<u8>>(
        &mut self,
        master_cycles: u32,
        mut dma_fetch: F,
    ) -> u32 {
        if matches!(self.mode, Msm6258Mode::Idle) {
            self.last_sample = 0;
            self.dma_req = false;
            return 0;
        }
        let divisor = self.divider.divisor();
        let total = self.clock_accum.saturating_add(master_cycles);
        let ticks = total / divisor;
        self.clock_accum = total % divisor;
        for _ in 0..ticks {
            self.tick_adpcm_sample(&mut dma_fetch);
        }
        ticks
    }

    /// Advance by one YM2151 X68000 sample period (`1 / 62,500 s`, i.e., `64` cycles @ 4 MHz or
    /// `128` cycles @ 8 MHz) and return current stereo 16-bit `(left, right)`.
    #[inline]
    pub fn step_opm_sample(&mut self) -> (i16, i16) {
        self.step_opm_sample_with_dma(|| None)
    }

    /// Advance by one YM2151 X68000 sample period (`1 / 62,500 s`) with an inline DMA byte fetcher
    /// and return current stereo 16-bit `(left, right)`.
    #[inline]
    pub fn step_opm_sample_with_dma<F: FnMut() -> Option<u8>>(
        &mut self,
        dma_fetch: F,
    ) -> (i16, i16) {
        let cycles =
            (u64::from(self.master_clock_hz) * u64::from(OPM_CLOCKS_PER_SAMPLE) / 4_000_000) as u32;
        let _ = self.step_cycles_with_dma(cycles.max(1), dma_fetch);
        self.current_stereo_i16()
    }

    /// Advance by one YM2151 X68000 sample period and return normalized stereo `(f32, f32)`.
    #[inline]
    pub fn step_opm_sample_f32(&mut self) -> (f32, f32) {
        let (l, r) = self.step_opm_sample();
        (
            f32::from(l) * (1.0 / 32_768.0),
            f32::from(r) * (1.0 / 32_768.0),
        )
    }

    /// Return current mono 16-bit signed DAC sample (`12-bit signal << 4`; `0` when Idle).
    #[inline]
    pub const fn current_sample_i16(&self) -> i16 {
        if matches!(self.mode, Msm6258Mode::Play) {
            self.last_sample
        } else {
            0
        }
    }

    /// Return current stereo 16-bit signed sample after applying [`AdpcmPan`].
    #[inline]
    pub const fn current_stereo_i16(&self) -> (i16, i16) {
        let s = self.current_sample_i16();
        match self.pan {
            AdpcmPan::Both => (s, s),
            AdpcmPan::Left => (s, 0),
            AdpcmPan::Right => (0, s),
            AdpcmPan::Mute => (0, 0),
        }
    }

    /// Return current normalized stereo `(f32, f32)` in `[-1.0, 1.0]` after applying [`AdpcmPan`].
    #[inline]
    pub fn current_stereo_f32(&self) -> (f32, f32) {
        let (l, r) = self.current_stereo_i16();
        (
            f32::from(l) * (1.0 / 32_768.0),
            f32::from(r) * (1.0 / 32_768.0),
        )
    }

    /// Capture a structured deterministic [`Msm6258Snapshot`].
    pub fn save_snapshot(&self) -> Msm6258Snapshot {
        Msm6258Snapshot {
            master_clock_hz: self.master_clock_hz,
            divider: self.divider,
            pan: self.pan,
            mode: self.mode,
            signal: self.signal,
            step_index: self.step_index,
            current_byte: self.current_byte,
            byte_loaded: self.byte_loaded,
            nibble_high: self.nibble_high,
            rec_latch: self.rec_latch,
            adc_input: self.adc_input,
            fifo: self.fifo,
            fifo_head: self.fifo_head,
            fifo_len: self.fifo_len,
            dma_req: self.dma_req,
            clock_accum: self.clock_accum,
            last_sample: self.last_sample,
        }
    }

    /// Restore complete MSM6258 state bit-exactly from an [`Msm6258Snapshot`].
    pub fn load_snapshot(&mut self, snap: &Msm6258Snapshot) {
        self.master_clock_hz = snap.master_clock_hz.max(1);
        self.divider = snap.divider;
        self.pan = snap.pan;
        self.mode = snap.mode;
        self.signal = snap.signal.clamp(-2048, 2047);
        self.step_index = snap.step_index.min(48);
        self.current_byte = snap.current_byte;
        self.byte_loaded = snap.byte_loaded;
        self.nibble_high = snap.nibble_high;
        self.rec_latch = snap.rec_latch & 0x0F;
        self.adc_input = snap.adc_input.clamp(-2048, 2047);
        self.fifo = snap.fifo;
        self.fifo_head = snap.fifo_head % (MSM6258_FIFO_CAPACITY as u8);
        self.fifo_len = snap.fifo_len.min(MSM6258_FIFO_CAPACITY as u8);
        self.dma_req = snap.dma_req;
        self.clock_accum = snap.clock_accum % snap.divider.divisor();
        self.last_sample = snap.last_sample;
    }

    /// Serialize complete MSM6258 state to a deterministic fixed-size little-endian byte array.
    pub fn to_bytes(&self) -> [u8; MSM6258_STATE_BYTES] {
        let mut buf = [0u8; MSM6258_STATE_BYTES];
        buf[0..4].copy_from_slice(&STATE_MAGIC);
        buf[4] = STATE_VERSION;
        buf[5..9].copy_from_slice(&self.master_clock_hz.to_le_bytes());
        buf[9] = self.divider.to_u8();
        buf[10] = self.pan.to_u8();
        buf[11] = self.mode.to_u8();
        buf[12..16].copy_from_slice(&self.signal.to_le_bytes());
        buf[16] = self.step_index;
        buf[17] = self.current_byte;
        buf[18] = u8::from(self.byte_loaded);
        buf[19] = u8::from(self.nibble_high);
        buf[20] = self.rec_latch;
        buf[21..23].copy_from_slice(&self.adc_input.to_le_bytes());
        buf[23..27].copy_from_slice(&self.fifo);
        buf[27] = self.fifo_head;
        buf[28] = self.fifo_len;
        buf[29] = u8::from(self.dma_req);
        buf[30..34].copy_from_slice(&self.clock_accum.to_le_bytes());
        buf[34..36].copy_from_slice(&self.last_sample.to_le_bytes());
        buf
    }

    /// Deserialize complete MSM6258 state from a byte array produced by [`Msm6258::to_bytes`].
    pub fn from_bytes(bytes: &[u8; MSM6258_STATE_BYTES]) -> Result<Self, StateError> {
        if bytes[0..4] != STATE_MAGIC {
            return Err(StateError::InvalidMagic);
        }
        if bytes[4] != STATE_VERSION {
            return Err(StateError::UnsupportedVersion(bytes[4]));
        }

        let parse_bool = |v: u8, name: &'static str| -> Result<bool, StateError> {
            match v {
                0 => Ok(false),
                1 => Ok(true),
                _ => Err(StateError::CorruptField(name)),
            }
        };

        let master_clock_hz = u32::from_le_bytes([bytes[5], bytes[6], bytes[7], bytes[8]]);
        if master_clock_hz == 0 {
            return Err(StateError::CorruptField("master_clock_hz"));
        }
        let divider =
            Msm6258Divider::from_u8(bytes[9]).ok_or(StateError::CorruptField("divider"))?;
        let pan = AdpcmPan::from_u8(bytes[10]).ok_or(StateError::CorruptField("pan"))?;
        let mode = Msm6258Mode::from_u8(bytes[11]).ok_or(StateError::CorruptField("mode"))?;
        let signal = i32::from_le_bytes([bytes[12], bytes[13], bytes[14], bytes[15]]);
        if !(-2048..=2047).contains(&signal) {
            return Err(StateError::CorruptField("signal"));
        }
        let step_index = bytes[16];
        if step_index > 48 {
            return Err(StateError::CorruptField("step_index"));
        }
        let current_byte = bytes[17];
        let byte_loaded = parse_bool(bytes[18], "byte_loaded")?;
        let nibble_high = parse_bool(bytes[19], "nibble_high")?;
        let rec_latch = bytes[20];
        let adc_input = i16::from_le_bytes([bytes[21], bytes[22]]);
        let fifo = [bytes[23], bytes[24], bytes[25], bytes[26]];
        let fifo_head = bytes[27];
        if usize::from(fifo_head) >= MSM6258_FIFO_CAPACITY {
            return Err(StateError::CorruptField("fifo_head"));
        }
        let fifo_len = bytes[28];
        if usize::from(fifo_len) > MSM6258_FIFO_CAPACITY {
            return Err(StateError::CorruptField("fifo_len"));
        }
        let dma_req = parse_bool(bytes[29], "dma_req")?;
        let clock_accum = u32::from_le_bytes([bytes[30], bytes[31], bytes[32], bytes[33]]);
        let last_sample = i16::from_le_bytes([bytes[34], bytes[35]]);

        let mut chip = Self::with_clock_and_divider(master_clock_hz, divider);
        chip.load_snapshot(&Msm6258Snapshot {
            master_clock_hz,
            divider,
            pan,
            mode,
            signal,
            step_index,
            current_byte,
            byte_loaded,
            nibble_high,
            rec_latch,
            adc_input,
            fifo,
            fifo_head,
            fifo_len,
            dma_req,
            clock_accum,
            last_sample,
        });
        Ok(chip)
    }

    /// Deserialize complete MSM6258 state from a dynamically sized slice.
    pub fn from_slice(bytes: &[u8]) -> Result<Self, StateError> {
        let arr: &[u8; MSM6258_STATE_BYTES] =
            bytes.try_into().map_err(|_| StateError::InvalidLength {
                expected: MSM6258_STATE_BYTES,
                actual: bytes.len(),
            })?;
        Self::from_bytes(arr)
    }

    /// Serialize complete MSM6258 state into an owned `Vec<u8>`.
    #[cfg(feature = "alloc")]
    pub fn to_vec(&self) -> Vec<u8> {
        self.to_bytes().to_vec()
    }
}
