// SPDX-License-Identifier: MIT
//! Clean-room OKI MSM6295 4-channel 4-bit ADPCM voice synthesizer (`wasmulator-sound-okim6295`).
//!
//! Designed for Capcom CPS-1 (`sys-cps`) and other arcade platforms pairing an external
//! 256 KiB+ ADPCM sample ROM with the 4-channel MSM6295 voice LSI:
//! - Pure `#![no_std]`, `#![forbid(unsafe_code)]`, zero `dyn` dispatch, zero heap allocations
//!   in sample-generation hot loops, optional `serde` / `alloc` / `std` features.
//! - Exact 49-step Dialogic/OKI ADPCM decoder (`16..=1552`, `[-1, -1, -1, -1, 2, 4, 6, 8]`,
//!   12-bit signed clamped accumulator `-2048..=+2047`, **MSB nibble first**).
//! - 128-entry phrase address table at ROM offset `0x0000..=0x03FF` (24-bit big-endian
//!   `start` and inclusive `stop` masked to 18 bits `0x3FFFF`).
//! - Exact 2-byte command latch & stop protocol, `0xF0 | active_mask` status read, and
//!   standard 10-step OKI 4-bit attenuation table (`0.0 dB` down to `-24.0 dB`, `0x9..=0xF` muted).
//! - Hardware Pin 7 (`SS`) clock divider selection (`High` = `/132`, `Low` = `/165`) and
//!   configurable master clock (`1_000_000 Hz` on CPS-1 -> `7575.76 Hz` or `6060.61 Hz`).
//! - External ROM banking supporting both full 256 KiB window offsets and phrase-table-unbanked
//!   (`0x0000..=0x03FF` fixed, `0x0400..=0x3FFFF` banked) arcade board topologies.
//! - Zero-copy [`OkiRomRead`] trait and deterministic SaveState snapshots storing zero ROM bytes.

#![no_std]
#![forbid(unsafe_code)]

#[cfg(feature = "alloc")]
extern crate alloc;
#[cfg(feature = "std")]
extern crate std;

pub mod adpcm;

#[cfg(test)]
mod tests;

use core::fmt;

pub use adpcm::{
    decode_byte, decode_nibble, encode_nibble, encode_pair, OkiAdpcmState, OKIM6295_INDEX_SHIFT,
    OKIM6295_MAX_STEP_INDEX, OKIM6295_SIGNAL_MAX, OKIM6295_SIGNAL_MIN, OKIM6295_STEP_SIZES,
    OKIM6295_VOLUME_SCALE, OKIM6295_VOLUME_TABLE,
};

/// Number of simultaneous ADPCM playback channels on the OKI MSM6295.
pub const OKIM6295_CHANNEL_COUNT: usize = 4;

/// Number of entries in the phrase address table (`0..128`).
pub const OKIM6295_PHRASE_COUNT: usize = 128;

/// Byte stride of each phrase entry in the phrase address table (`8` bytes).
pub const OKIM6295_PHRASE_ENTRY_BYTES: u32 = 8;

/// Total size in bytes of the phrase address table (`0x0000..=0x03FF`, `1024` bytes).
pub const OKIM6295_PHRASE_TABLE_SIZE: u32 = 0x0400;

/// Native 18-bit addressable sample ROM window size (`256 KiB = 0x40000` bytes).
pub const OKIM6295_WINDOW_SIZE: u32 = 0x4_0000;

/// 18-bit OKI MSM6295 address bus mask (`0x3FFFF`).
pub const OKIM6295_ADDR_MASK: u32 = OKIM6295_WINDOW_SIZE - 1;

/// Upper 4 bits always set on [`OkiM6295::read_status`] (`0xF0`).
pub const OKIM6295_STATUS_UPPER_MASK: u8 = 0xF0;

/// Master clock divisor when Pin 7 (`SS`) is HIGH (`Vcc`, e.g. `1.056 MHz / 132 = 8.0 kHz`,
/// Capcom CPS-1 `1.000 MHz / 132 ≈ 7575.76 Hz`).
pub const OKIM6295_DIVISOR_PIN7_HIGH: u32 = 132;

/// Master clock divisor when Pin 7 (`SS`) is LOW (`GND`, e.g. `1.056 MHz / 165 = 6.4 kHz`,
/// `1.000 MHz / 165 ≈ 6060.61 Hz`).
pub const OKIM6295_DIVISOR_PIN7_LOW: u32 = 165;

/// Standard Capcom CPS-1 OKI MSM6295 master clock (`1.000 MHz`).
pub const OKIM6295_CPS1_CLOCK_HZ: u32 = 1_000_000;

/// OKI MSM6295 datasheet nominal master clock (`1.056 MHz` -> `8.0 kHz` / `6.4 kHz`).
pub const OKIM6295_NOMINAL_CLOCK_HZ: u32 = 1_056_000;

/// Fixed binary snapshot size in bytes for [`OkiM6295::to_bytes`] / [`OkiM6295::from_bytes`].
pub const OKIM6295_STATE_BYTES: usize = 120;

/// Full-scale sum across 4 channels at `0 dB` (`4 * 2048 * 32 = 262_144`).
const MIX_FULL_SCALE_Q5: f32 = 262_144.0;

const STATE_MAGIC: [u8; 4] = *b"OK62";
const STATE_VERSION: u8 = 1;
const VOICE_STATE_OFFSET: usize = 24;
const VOICE_STATE_STRIDE: usize = 24;

/// Error returned when decoding a binary snapshot via [`OkiM6295::from_bytes`] or
/// [`OkiM6295::from_slice`].
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum StateError {
    /// Input byte slice length did not match [`OKIM6295_STATE_BYTES`].
    InvalidLength { expected: usize, actual: usize },
    /// Snapshot header magic bytes did not match `b"OK62"`.
    InvalidMagic,
    /// Snapshot format version is unsupported.
    UnsupportedVersion(u8),
    /// A serialized enum discriminant or bounded field was out of range.
    CorruptField(&'static str),
}

impl fmt::Display for StateError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            Self::InvalidLength { expected, actual } => {
                write!(
                    f,
                    "invalid state byte length: expected {expected}, got {actual}"
                )
            }
            Self::InvalidMagic => f.write_str("invalid state magic header"),
            Self::UnsupportedVersion(v) => write!(f, "unsupported state format version {v}"),
            Self::CorruptField(field) => write!(f, "corrupt state field: {field}"),
        }
    }
}

#[cfg(feature = "std")]
impl std::error::Error for StateError {}

/// Zero-copy external ADPCM sample ROM reader trait (static monomorphization, zero `dyn`).
///
/// Implemented directly for `[u8]`, `&[u8]`, `[u8; N]`, `&[u8; N]`, `&mut R`, [`OkiRomSlice`],
/// [`EmptyOkiRom`], and (under `feature = "alloc"`) `Vec<u8>` / `&Vec<u8>`.
pub trait OkiRomRead {
    /// Read one byte from the external ADPCM sample ROM at physical byte address `addr`.
    fn read_byte(&mut self, addr: u32) -> u8;
}

impl OkiRomRead for [u8] {
    #[inline]
    fn read_byte(&mut self, addr: u32) -> u8 {
        self.get(addr as usize).copied().unwrap_or(0)
    }
}

impl OkiRomRead for &[u8] {
    #[inline]
    fn read_byte(&mut self, addr: u32) -> u8 {
        self.get(addr as usize).copied().unwrap_or(0)
    }
}

impl<const N: usize> OkiRomRead for [u8; N] {
    #[inline]
    fn read_byte(&mut self, addr: u32) -> u8 {
        self.get(addr as usize).copied().unwrap_or(0)
    }
}

impl<const N: usize> OkiRomRead for &[u8; N] {
    #[inline]
    fn read_byte(&mut self, addr: u32) -> u8 {
        self.get(addr as usize).copied().unwrap_or(0)
    }
}

impl<R: OkiRomRead + ?Sized> OkiRomRead for &mut R {
    #[inline]
    fn read_byte(&mut self, addr: u32) -> u8 {
        (**self).read_byte(addr)
    }
}

#[cfg(feature = "alloc")]
impl OkiRomRead for alloc::vec::Vec<u8> {
    #[inline]
    fn read_byte(&mut self, addr: u32) -> u8 {
        self.get(addr as usize).copied().unwrap_or(0)
    }
}

#[cfg(feature = "alloc")]
impl OkiRomRead for &alloc::vec::Vec<u8> {
    #[inline]
    fn read_byte(&mut self, addr: u32) -> u8 {
        self.get(addr as usize).copied().unwrap_or(0)
    }
}

/// Zero-copy borrowed byte-slice wrapper implementing [`OkiRomRead`].
#[derive(Copy, Clone, Debug, Default)]
pub struct OkiRomSlice<'a>(pub &'a [u8]);

impl<'a> OkiRomSlice<'a> {
    /// Wrap a ROM slice without copying.
    #[inline]
    pub const fn new(data: &'a [u8]) -> Self {
        Self(data)
    }

    /// Return the underlying byte slice.
    #[inline]
    pub const fn as_slice(&self) -> &'a [u8] {
        self.0
    }
}

impl OkiRomRead for OkiRomSlice<'_> {
    #[inline]
    fn read_byte(&mut self, addr: u32) -> u8 {
        self.0.get(addr as usize).copied().unwrap_or(0)
    }
}

/// Dummy empty sample ROM always returning `0x00` (useful for tests or silent placeholders).
#[derive(Copy, Clone, Debug, Default)]
pub struct EmptyOkiRom;

impl OkiRomRead for EmptyOkiRom {
    #[inline]
    fn read_byte(&mut self, _addr: u32) -> u8 {
        0
    }
}

/// OKI MSM6295 Pin 7 (`SS` — Sampling Frequency Select) logic level.
///
/// Matches the OKI MSM6295 silicon datasheet:
/// - [`OkiPin7::High`] (`SS = H` / `Vcc`): divides master clock by **`132`**
///   (`8.0 kHz` @ `1.056 MHz`, `7575.76 Hz` @ `1.000 MHz` — Capcom CPS-1 standard).
/// - [`OkiPin7::Low`] (`SS = L` / `GND`): divides master clock by **`165`**
///   (`6.4 kHz` @ `1.056 MHz`, `6060.61 Hz` @ `1.000 MHz`).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum OkiPin7 {
    /// Pin 7 tied LOW (`GND`): master clock divided by `165` (`6060.61 Hz` @ `1 MHz`).
    Low = 0,
    /// Pin 7 tied HIGH (`Vcc`): master clock divided by `132` (`7575.76 Hz` @ `1 MHz`, CPS-1 default).
    #[default]
    High = 1,
}

impl OkiPin7 {
    /// Return the integer master-clock divider (`132` for [`OkiPin7::High`], `165` for [`OkiPin7::Low`]).
    #[inline]
    pub const fn divisor(self) -> u32 {
        match self {
            Self::High => OKIM6295_DIVISOR_PIN7_HIGH,
            Self::Low => OKIM6295_DIVISOR_PIN7_LOW,
        }
    }

    #[inline]
    const fn to_u8(self) -> u8 {
        self as u8
    }

    #[inline]
    const fn from_u8(v: u8) -> Option<Self> {
        match v {
            0 => Some(Self::Low),
            1 => Some(Self::High),
            _ => None,
        }
    }
}

/// External ROM address banking mode applied to the MSM6295's 18-bit (`0x00000..=0x3FFFF`) bus.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum OkiBankMode {
    /// Apply `bank_base` to the full 256 KiB address space (`0x00000..=0x3FFFF`),
    /// including the phrase table (`0x0000..=0x03FF`).
    #[default]
    FullWindow = 0,
    /// Keep the phrase address table (`0x0000..=0x03FF`) unbanked at ROM `0x0000..=0x03FF`
    /// while applying `bank_base` to sample data addresses (`0x0400..=0x3FFFF`).
    PhraseTableUnbanked = 1,
}

impl OkiBankMode {
    #[inline]
    const fn to_u8(self) -> u8 {
        self as u8
    }

    #[inline]
    const fn from_u8(v: u8) -> Option<Self> {
        match v {
            0 => Some(Self::FullWindow),
            1 => Some(Self::PhraseTableUnbanked),
            _ => None,
        }
    }
}

/// Decoded 8-byte phrase table entry from ROM offset `phrase * 8`.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct PhraseEntry {
    /// 18-bit start byte address (`0x00000..=0x3FFFF`).
    pub start: u32,
    /// 18-bit inclusive stop byte address (`0x00000..=0x3FFFF`).
    pub stop: u32,
}

impl PhraseEntry {
    /// Construct a phrase entry masking `start` and `stop` to 18 bits (`0x3FFFF`).
    #[inline]
    pub const fn new(start: u32, stop: u32) -> Self {
        Self {
            start: start & OKIM6295_ADDR_MASK,
            stop: stop & OKIM6295_ADDR_MASK,
        }
    }

    /// Return `true` when the phrase defines a valid non-empty byte range (`start < stop`).
    ///
    /// Safely rejects empty `(0, 0)` entries and reversed/degenerate `start >= stop` ranges.
    #[inline]
    pub const fn is_valid(self) -> bool {
        self.start < self.stop
    }

    /// Return the inclusive byte length of the phrase (`0` if invalid).
    #[inline]
    pub const fn byte_len(self) -> u32 {
        if self.is_valid() {
            self.stop - self.start + 1
        } else {
            0
        }
    }

    /// Return the total number of 4-bit ADPCM nibbles/samples in the phrase (`0` if invalid).
    #[inline]
    pub const fn sample_count(self) -> u32 {
        self.byte_len().saturating_mul(2)
    }

    /// Decode an 8-byte big-endian phrase table entry (bytes `6..8` ignored).
    #[inline]
    pub const fn from_bytes(bytes: &[u8; 8]) -> Self {
        let start = ((bytes[0] as u32) << 16) | ((bytes[1] as u32) << 8) | (bytes[2] as u32);
        let stop = ((bytes[3] as u32) << 16) | ((bytes[4] as u32) << 8) | (bytes[5] as u32);
        Self::new(start, stop)
    }

    /// Encode this phrase entry into the 8-byte big-endian OKI MSM6295 phrase table format.
    #[inline]
    pub const fn to_bytes(self) -> [u8; 8] {
        let s = self.start & OKIM6295_ADDR_MASK;
        let e = self.stop & OKIM6295_ADDR_MASK;
        [
            ((s >> 16) & 0xFF) as u8,
            ((s >> 8) & 0xFF) as u8,
            (s & 0xFF) as u8,
            ((e >> 16) & 0xFF) as u8,
            ((e >> 8) & 0xFF) as u8,
            (e & 0xFF) as u8,
            0,
            0,
        ]
    }
}

/// Playback state of a single OKI MSM6295 ADPCM voice channel (`0..4`).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct OkiVoice {
    playing: bool,
    base_addr: u32,
    stop_addr: u32,
    sample_pos: u32,
    attenuation: u8,
    adpcm: OkiAdpcmState,
    last_sample_q5: i32,
}

impl OkiVoice {
    /// Construct a stopped, zeroed voice channel.
    #[inline]
    pub const fn new() -> Self {
        Self {
            playing: false,
            base_addr: 0,
            stop_addr: 0,
            sample_pos: 0,
            attenuation: 0,
            adpcm: OkiAdpcmState::new(),
            last_sample_q5: 0,
        }
    }

    /// Reset this voice to idle/stopped state.
    #[inline]
    pub fn stop(&mut self) {
        self.playing = false;
        self.base_addr = 0;
        self.stop_addr = 0;
        self.sample_pos = 0;
        self.attenuation = 0;
        self.adpcm.reset();
        self.last_sample_q5 = 0;
    }

    #[inline]
    fn start(&mut self, entry: PhraseEntry, attenuation: u8) {
        self.playing = true;
        self.base_addr = entry.start & OKIM6295_ADDR_MASK;
        self.stop_addr = entry.stop & OKIM6295_ADDR_MASK;
        self.sample_pos = 0;
        self.attenuation = attenuation & 0x0F;
        self.adpcm.reset();
        self.last_sample_q5 = 0;
    }

    /// Return `true` if this channel is currently playing a phrase.
    #[inline]
    pub const fn is_playing(&self) -> bool {
        self.playing
    }

    /// Return the 18-bit start byte address of the active phrase.
    #[inline]
    pub const fn base_addr(&self) -> u32 {
        self.base_addr
    }

    /// Return the 18-bit inclusive stop byte address of the active phrase.
    #[inline]
    pub const fn stop_addr(&self) -> u32 {
        self.stop_addr
    }

    /// Return the current nibble index within the active phrase (`0..total_nibbles`).
    #[inline]
    pub const fn sample_pos(&self) -> u32 {
        self.sample_pos
    }

    /// Return the total number of 4-bit nibbles in the active phrase (`0` when stopped).
    #[inline]
    pub const fn total_nibbles(&self) -> u32 {
        if self.playing && self.base_addr < self.stop_addr {
            (self.stop_addr - self.base_addr + 1) * 2
        } else {
            0
        }
    }

    /// Return the current 18-bit OKI byte address being fetched (`base_addr + sample_pos / 2`).
    #[inline]
    pub const fn current_addr(&self) -> u32 {
        self.base_addr.wrapping_add(self.sample_pos >> 1) & OKIM6295_ADDR_MASK
    }

    /// Return the 4-bit attenuation code (`0x0` = `0 dB` .. `0x8` = `-24 dB`, `0x9..=0xF` = muted).
    #[inline]
    pub const fn attenuation(&self) -> u8 {
        self.attenuation
    }

    /// Return the Q5 linear volume gain weight (`0..=32`) for the channel's attenuation.
    #[inline]
    pub const fn volume_gain(&self) -> i32 {
        OKIM6295_VOLUME_TABLE[(self.attenuation & 0x0F) as usize]
    }

    /// Return the current 12-bit signed ADPCM accumulator (`-2048..=+2047`).
    #[inline]
    pub const fn signal(&self) -> i32 {
        self.adpcm.signal
    }

    /// Return the current 49-step quantizer index (`0..=48`).
    #[inline]
    pub const fn step_index(&self) -> u8 {
        self.adpcm.step_index
    }

    /// Return the most recently emitted attenuated 12-bit sample (`[-2048, +2047]`).
    #[inline]
    pub const fn last_sample_12bit(&self) -> i16 {
        (self.last_sample_q5 / OKIM6295_VOLUME_SCALE) as i16
    }

    #[inline]
    fn step_nibble<R: OkiRomRead + ?Sized>(&mut self, phys_addr: u32, rom: &mut R) -> i32 {
        if !self.playing {
            self.last_sample_q5 = 0;
            return 0;
        }
        let total = self.total_nibbles();
        if self.sample_pos >= total {
            self.playing = false;
            self.last_sample_q5 = 0;
            return 0;
        }

        let byte = rom.read_byte(phys_addr);
        // OKI MSM6295 hardware decodes the high nibble (D7..D4) first, then low nibble (D3..D0).
        let nibble = if (self.sample_pos & 1) == 0 {
            (byte >> 4) & 0x0F
        } else {
            byte & 0x0F
        };

        let decoded = self.adpcm.decode_nibble(nibble);
        let gain = OKIM6295_VOLUME_TABLE[usize::from(self.attenuation & 0x0F)];
        let sample_q5 = i32::from(decoded) * gain;
        self.last_sample_q5 = sample_q5;

        self.sample_pos += 1;
        if self.sample_pos >= total {
            self.playing = false;
        }
        sample_q5
    }

    #[inline]
    fn sanitize(&mut self) {
        self.base_addr &= OKIM6295_ADDR_MASK;
        self.stop_addr &= OKIM6295_ADDR_MASK;
        self.attenuation &= 0x0F;
        self.adpcm.signal = self
            .adpcm
            .signal
            .clamp(OKIM6295_SIGNAL_MIN, OKIM6295_SIGNAL_MAX);
        self.adpcm.step_index = self.adpcm.step_index.min(OKIM6295_MAX_STEP_INDEX);
        self.last_sample_q5 = self.last_sample_q5.clamp(
            OKIM6295_SIGNAL_MIN * OKIM6295_VOLUME_SCALE,
            OKIM6295_SIGNAL_MAX * OKIM6295_VOLUME_SCALE,
        );
        if self.playing {
            let total = self.total_nibbles();
            if total == 0 || self.sample_pos >= total {
                self.playing = false;
                self.sample_pos = 0;
            }
        }
    }
}

/// Complete deterministic SaveState snapshot of [`OkiM6295`] (zero ROM bytes stored).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct OkiM6295Snapshot {
    pub clock_hz: u32,
    pub pin7: OkiPin7,
    pub bank_mode: OkiBankMode,
    pub bank_base: u32,
    pub pending_phrase: Option<u8>,
    pub clock_accum: u32,
    pub last_sample_q5: i32,
    pub voices: [OkiVoice; OKIM6295_CHANNEL_COUNT],
}

/// Clean-room OKI MSM6295 4-channel 4-bit ADPCM voice synthesizer.
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct OkiM6295 {
    clock_hz: u32,
    pin7: OkiPin7,
    bank_mode: OkiBankMode,
    bank_base: u32,
    pending_phrase: Option<u8>,
    clock_accum: u32,
    last_sample_q5: i32,
    voices: [OkiVoice; OKIM6295_CHANNEL_COUNT],
}

impl Default for OkiM6295 {
    fn default() -> Self {
        Self::new_cps1()
    }
}

impl OkiM6295 {
    /// Construct a new OKI MSM6295 with master clock `clock_hz` and Pin 7 HIGH (`/132`).
    pub const fn new(clock_hz: u32) -> Self {
        Self::with_pin7(clock_hz, OkiPin7::High)
    }

    /// Construct a new OKI MSM6295 with explicit master clock `clock_hz` and Pin 7 divider state.
    pub const fn with_pin7(clock_hz: u32, pin7: OkiPin7) -> Self {
        let hz = if clock_hz == 0 { 1 } else { clock_hz };
        Self {
            clock_hz: hz,
            pin7,
            bank_mode: OkiBankMode::FullWindow,
            bank_base: 0,
            pending_phrase: None,
            clock_accum: 0,
            last_sample_q5: 0,
            voices: [OkiVoice::new(); OKIM6295_CHANNEL_COUNT],
        }
    }

    /// Construct a new OKI MSM6295 configured for Capcom CPS-1 (`1.000 MHz`, Pin 7 HIGH = `/132` -> `7575.76 Hz`).
    pub const fn new_cps1() -> Self {
        Self::with_pin7(OKIM6295_CPS1_CLOCK_HZ, OkiPin7::High)
    }

    /// Reset all 4 channels, pending command latch, bank base (`0`), clock remainder, and output
    /// latch while preserving hardware wiring (`clock_hz`, `pin7`, `bank_mode`).
    pub fn reset(&mut self) {
        self.bank_base = 0;
        self.pending_phrase = None;
        self.clock_accum = 0;
        self.last_sample_q5 = 0;
        for voice in &mut self.voices {
            voice.stop();
        }
    }

    /// Return the configured master input clock frequency in Hz.
    #[inline]
    pub const fn clock_hz(&self) -> u32 {
        self.clock_hz
    }

    /// Set the master input clock frequency in Hz (clamped to `>= 1`).
    #[inline]
    pub fn set_clock_hz(&mut self, clock_hz: u32) {
        self.clock_hz = clock_hz.max(1);
    }

    /// Return the current Pin 7 (`SS`) sampling frequency select state.
    #[inline]
    pub const fn pin7(&self) -> OkiPin7 {
        self.pin7
    }

    /// Select the Pin 7 (`SS`) clock divider ([`OkiPin7::High`] = `/132`, [`OkiPin7::Low`] = `/165`).
    #[inline]
    pub fn set_pin7(&mut self, pin7: OkiPin7) {
        self.pin7 = pin7;
        let div = pin7.divisor();
        if self.clock_accum >= div {
            self.clock_accum %= div;
        }
    }

    /// Return master clock cycles per ADPCM output sample (`132` for Pin 7 High, `165` for Pin 7 Low).
    #[inline]
    pub const fn clocks_per_sample(&self) -> u32 {
        self.pin7.divisor()
    }

    /// Return the effective ADPCM sample rate in Hz (`clock_hz / clocks_per_sample`).
    #[inline]
    pub fn sample_rate_hz(&self) -> f64 {
        f64::from(self.clock_hz) / f64::from(self.clocks_per_sample())
    }

    /// Return the current external ROM bank byte offset.
    #[inline]
    pub const fn bank_base(&self) -> u32 {
        self.bank_base
    }

    /// Set an explicit external ROM bank byte offset.
    ///
    /// Applied to all addresses in [`OkiBankMode::FullWindow`] or to addresses `>= 0x0400` in
    /// [`OkiBankMode::PhraseTableUnbanked`].
    #[inline]
    pub fn set_bank_base(&mut self, bank_offset: u32) {
        self.bank_base = bank_offset;
    }

    /// Select a 256 KiB ROM bank by index (`bank_base = bank * 0x40000`).
    #[inline]
    pub fn set_bank(&mut self, bank: u32) {
        self.bank_base = bank.wrapping_mul(OKIM6295_WINDOW_SIZE);
    }

    /// Return the active external ROM banking mode.
    #[inline]
    pub const fn bank_mode(&self) -> OkiBankMode {
        self.bank_mode
    }

    /// Configure external ROM banking mode ([`OkiBankMode::FullWindow`] vs
    /// [`OkiBankMode::PhraseTableUnbanked`]).
    #[inline]
    pub fn set_bank_mode(&mut self, mode: OkiBankMode) {
        self.bank_mode = mode;
    }

    /// Translate an internal 18-bit OKI ROM address (`0x00000..=0x3FFFF`) into a physical ROM
    /// byte offset using the active [`OkiBankMode`] and `bank_base`.
    #[inline]
    pub const fn translate_addr(&self, oki_addr: u32) -> u32 {
        let masked = oki_addr & OKIM6295_ADDR_MASK;
        match self.bank_mode {
            OkiBankMode::FullWindow => self.bank_base.wrapping_add(masked),
            OkiBankMode::PhraseTableUnbanked => {
                if masked < OKIM6295_PHRASE_TABLE_SIZE {
                    masked
                } else {
                    self.bank_base.wrapping_add(masked)
                }
            }
        }
    }

    /// Return the latched phrase index (`0..=127`) when waiting for command byte 2, or `None`.
    #[inline]
    pub const fn pending_phrase(&self) -> Option<u8> {
        self.pending_phrase
    }

    /// Return the 4-bit active channel bitmask (`bit 0` = ch0 .. `bit 3` = ch3).
    #[inline]
    pub const fn active_mask(&self) -> u8 {
        let mut mask = 0u8;
        if self.voices[0].playing {
            mask |= 0x01;
        }
        if self.voices[1].playing {
            mask |= 0x02;
        }
        if self.voices[2].playing {
            mask |= 0x04;
        }
        if self.voices[3].playing {
            mask |= 0x08;
        }
        mask
    }

    /// Read the OKI MSM6295 status register (`0xF0 | active_channel_mask`).
    ///
    /// Bits `0..=3` indicate active playback on channels `0..=3`; upper bits `4..=7` read as `1`.
    #[inline]
    pub const fn read_status(&self) -> u8 {
        OKIM6295_STATUS_UPPER_MASK | self.active_mask()
    }

    /// Inspect a single voice channel (`0..4`).
    #[inline]
    pub const fn voice(&self, ch: usize) -> Option<&OkiVoice> {
        if ch < OKIM6295_CHANNEL_COUNT {
            Some(&self.voices[ch])
        } else {
            None
        }
    }

    /// Inspect all 4 voice channels.
    #[inline]
    pub const fn voices(&self) -> &[OkiVoice; OKIM6295_CHANNEL_COUNT] {
        &self.voices
    }

    /// Return the current master-clock remainder accumulator (`0..clocks_per_sample`).
    #[inline]
    pub const fn clock_accum(&self) -> u32 {
        self.clock_accum
    }

    /// Read and decode phrase entry `phrase` (`0..=127`) from ROM through the active banking map.
    pub fn read_phrase<R: OkiRomRead + ?Sized>(&self, phrase: u8, rom: &mut R) -> PhraseEntry {
        let base = u32::from(phrase & 0x7F) * OKIM6295_PHRASE_ENTRY_BYTES;
        let mut raw = [0u8; 8];
        for (i, slot) in raw.iter_mut().enumerate().take(6) {
            let phys = self.translate_addr(base + (i as u32));
            *slot = rom.read_byte(phys);
        }
        PhraseEntry::from_bytes(&raw)
    }

    /// Write a byte to the OKI MSM6295 command register.
    ///
    /// Implements the hardware 2-byte command protocol:
    /// - **When no phrase is pending**:
    ///   - Bit 7 = `1`: latches phrase index `val & 0x7F` (`0..=127`) for the next command byte.
    ///   - Bit 7 = `0`: stops channels selected in bits `6..=3` (`bit 3` = ch0 .. `bit 6` = ch3).
    /// - **When a phrase is pending**:
    ///   - Clears the pending phrase latch.
    ///   - Starts any **currently idle** channels selected in bits `7..=4` (`bit 4` = ch0 ..
    ///     `bit 7` = ch3) with attenuation `val & 0x0F`, looking up the phrase start/stop range
    ///     from ROM and safely ignoring empty (`0, 0`) or invalid (`start >= stop`) entries.
    ///   - Already-playing channels ignore new start requests until stopped or finished.
    pub fn write_command<R: OkiRomRead + ?Sized>(&mut self, val: u8, rom: &mut R) {
        if let Some(phrase) = self.pending_phrase.take() {
            let chan_mask = (val >> 4) & 0x0F;
            if chan_mask == 0 {
                return;
            }
            let attenuation = val & 0x0F;
            let entry = self.read_phrase(phrase, rom);
            if !entry.is_valid() {
                return;
            }
            for ch in 0..OKIM6295_CHANNEL_COUNT {
                if (chan_mask & (1 << ch)) != 0 && !self.voices[ch].playing {
                    self.voices[ch].start(entry, attenuation);
                }
            }
        } else if (val & 0x80) != 0 {
            self.pending_phrase = Some(val & 0x7F);
        } else {
            let stop_mask = (val >> 3) & 0x0F;
            for ch in 0..OKIM6295_CHANNEL_COUNT {
                if (stop_mask & (1 << ch)) != 0 {
                    self.voices[ch].stop();
                }
            }
        }
    }

    #[inline]
    fn step_sample_q5<R: OkiRomRead + ?Sized>(&mut self, rom: &mut R) -> i32 {
        let bank_mode = self.bank_mode;
        let bank_base = self.bank_base;
        let mut sum_q5 = 0i32;

        for voice in &mut self.voices {
            if voice.playing {
                let oki_addr = voice.current_addr();
                let phys_addr = match bank_mode {
                    OkiBankMode::FullWindow => bank_base.wrapping_add(oki_addr),
                    OkiBankMode::PhraseTableUnbanked => {
                        if oki_addr < OKIM6295_PHRASE_TABLE_SIZE {
                            oki_addr
                        } else {
                            bank_base.wrapping_add(oki_addr)
                        }
                    }
                };
                sum_q5 += voice.step_nibble(phys_addr, rom);
            } else {
                voice.last_sample_q5 = 0;
            }
        }

        self.last_sample_q5 = sum_q5;
        sum_q5
    }

    /// Advance all 4 ADPCM channels by one internal sample and return the mixed mono `f32`
    /// output normalized to `[-1.0, 1.0]`.
    ///
    /// Zero heap allocations and zero dynamic dispatch in the hot loop.
    #[inline]
    pub fn step_sample<R: OkiRomRead + ?Sized>(&mut self, rom: &mut R) -> f32 {
        let sum_q5 = self.step_sample_q5(rom);
        ((sum_q5 as f32) * (1.0 / MIX_FULL_SCALE_Q5)).clamp(-1.0, 1.0)
    }

    /// Advance all 4 ADPCM channels by one internal sample and return the deterministic signed
    /// 16-bit mono PCM sample (`[-32768, +32752]`, full 4-voice headroom without clipping).
    #[inline]
    pub fn step_sample_i16<R: OkiRomRead + ?Sized>(&mut self, rom: &mut R) -> i16 {
        let sum_q5 = self.step_sample_q5(rom);
        (sum_q5 / 8).clamp(-32_768, 32_767) as i16
    }

    /// Fill `out` with consecutive mono `f32` samples in `[-1.0, 1.0]` with zero allocations.
    pub fn step_samples<R: OkiRomRead + ?Sized>(&mut self, out: &mut [f32], rom: &mut R) {
        for slot in out.iter_mut() {
            *slot = self.step_sample(rom);
        }
    }

    /// Fill `out` with consecutive mono `i16` samples with zero allocations.
    pub fn step_samples_i16<R: OkiRomRead + ?Sized>(&mut self, out: &mut [i16], rom: &mut R) {
        for slot in out.iter_mut() {
            *slot = self.step_sample_i16(rom);
        }
    }

    /// Advance by `master_cycles` of `clock_hz`, invoking `on_sample` for each generated mono
    /// `f32` sample (`1` sample per `132` or `165` master cycles). Returns the number of samples
    /// emitted.
    pub fn step_cycles<R: OkiRomRead + ?Sized, F: FnMut(f32)>(
        &mut self,
        master_cycles: u32,
        rom: &mut R,
        mut on_sample: F,
    ) -> u32 {
        let step = u64::from(self.clocks_per_sample());
        let total = u64::from(self.clock_accum) + u64::from(master_cycles);
        let samples = (total / step) as u32;
        self.clock_accum = (total % step) as u32;
        for _ in 0..samples {
            on_sample(self.step_sample(rom));
        }
        samples
    }

    /// Advance by `master_cycles` of `clock_hz`, invoking `on_sample` for each generated mono
    /// `i16` sample. Returns the number of samples emitted.
    pub fn step_cycles_i16<R: OkiRomRead + ?Sized, F: FnMut(i16)>(
        &mut self,
        master_cycles: u32,
        rom: &mut R,
        mut on_sample: F,
    ) -> u32 {
        let step = u64::from(self.clocks_per_sample());
        let total = u64::from(self.clock_accum) + u64::from(master_cycles);
        let samples = (total / step) as u32;
        self.clock_accum = (total % step) as u32;
        for _ in 0..samples {
            on_sample(self.step_sample_i16(rom));
        }
        samples
    }

    /// Advance by `master_cycles` of `clock_hz`, updating the internal DAC sample-and-hold latch
    /// ([`OkiM6295::current_sample_f32`] / [`OkiM6295::current_sample_i16`]) without a callback.
    /// Returns the number of internal samples stepped.
    pub fn step_cycles_hold<R: OkiRomRead + ?Sized>(
        &mut self,
        master_cycles: u32,
        rom: &mut R,
    ) -> u32 {
        let step = u64::from(self.clocks_per_sample());
        let total = u64::from(self.clock_accum) + u64::from(master_cycles);
        let samples = (total / step) as u32;
        self.clock_accum = (total % step) as u32;
        for _ in 0..samples {
            let _ = self.step_sample_q5(rom);
        }
        samples
    }

    /// Return the most recently emitted mono `f32` sample in `[-1.0, 1.0]` without advancing clocks.
    #[inline]
    pub fn current_sample_f32(&self) -> f32 {
        ((self.last_sample_q5 as f32) * (1.0 / MIX_FULL_SCALE_Q5)).clamp(-1.0, 1.0)
    }

    /// Return the most recently emitted mono `i16` sample without advancing clocks.
    #[inline]
    pub const fn current_sample_i16(&self) -> i16 {
        let scaled = self.last_sample_q5 / 8;
        if scaled < -32_768 {
            -32_768
        } else if scaled > 32_767 {
            32_767
        } else {
            scaled as i16
        }
    }

    /// Capture a deterministic SaveState snapshot containing zero ROM bytes.
    #[inline]
    pub const fn save_snapshot(&self) -> OkiM6295Snapshot {
        OkiM6295Snapshot {
            clock_hz: self.clock_hz,
            pin7: self.pin7,
            bank_mode: self.bank_mode,
            bank_base: self.bank_base,
            pending_phrase: self.pending_phrase,
            clock_accum: self.clock_accum,
            last_sample_q5: self.last_sample_q5,
            voices: self.voices,
        }
    }

    /// Restore complete chip state bit-exactly from an [`OkiM6295Snapshot`].
    pub fn load_snapshot(&mut self, snap: &OkiM6295Snapshot) {
        self.clock_hz = snap.clock_hz.max(1);
        self.pin7 = snap.pin7;
        self.bank_mode = snap.bank_mode;
        self.bank_base = snap.bank_base;
        self.pending_phrase = snap.pending_phrase.map(|p| p & 0x7F);
        self.clock_accum = snap.clock_accum % snap.pin7.divisor();
        let max_q5 = (OKIM6295_CHANNEL_COUNT as i32) * OKIM6295_SIGNAL_MAX * OKIM6295_VOLUME_SCALE;
        let min_q5 = (OKIM6295_CHANNEL_COUNT as i32) * OKIM6295_SIGNAL_MIN * OKIM6295_VOLUME_SCALE;
        self.last_sample_q5 = snap.last_sample_q5.clamp(min_q5, max_q5);
        self.voices = snap.voices;
        for voice in &mut self.voices {
            voice.sanitize();
        }
    }

    /// Serialize complete chip state into a deterministic 120-byte little-endian binary blob
    /// (zero ROM bytes included).
    pub fn to_bytes(&self) -> [u8; OKIM6295_STATE_BYTES] {
        let mut buf = [0u8; OKIM6295_STATE_BYTES];
        buf[0..4].copy_from_slice(&STATE_MAGIC);
        buf[4] = STATE_VERSION;
        buf[5] = self.pin7.to_u8();
        buf[6] = self.bank_mode.to_u8();
        buf[7] = self.pending_phrase.map_or(0xFF, |p| p & 0x7F);
        buf[8..12].copy_from_slice(&self.clock_hz.to_le_bytes());
        buf[12..16].copy_from_slice(&self.bank_base.to_le_bytes());
        buf[16..20].copy_from_slice(&self.clock_accum.to_le_bytes());
        buf[20..24].copy_from_slice(&self.last_sample_q5.to_le_bytes());

        for (i, voice) in self.voices.iter().enumerate() {
            let off = VOICE_STATE_OFFSET + i * VOICE_STATE_STRIDE;
            buf[off] = u8::from(voice.playing);
            buf[off + 1] = voice.attenuation & 0x0F;
            buf[off + 2] = voice.adpcm.step_index;
            buf[off + 3] = 0;
            buf[off + 4..off + 8].copy_from_slice(&voice.base_addr.to_le_bytes());
            buf[off + 8..off + 12].copy_from_slice(&voice.stop_addr.to_le_bytes());
            buf[off + 12..off + 16].copy_from_slice(&voice.sample_pos.to_le_bytes());
            buf[off + 16..off + 20].copy_from_slice(&voice.adpcm.signal.to_le_bytes());
            buf[off + 20..off + 24].copy_from_slice(&voice.last_sample_q5.to_le_bytes());
        }

        buf
    }

    /// Deserialize complete chip state from a 120-byte snapshot produced by [`OkiM6295::to_bytes`].
    pub fn from_bytes(bytes: &[u8; OKIM6295_STATE_BYTES]) -> Result<Self, StateError> {
        if bytes[0..4] != STATE_MAGIC {
            return Err(StateError::InvalidMagic);
        }
        if bytes[4] != STATE_VERSION {
            return Err(StateError::UnsupportedVersion(bytes[4]));
        }

        let pin7 = OkiPin7::from_u8(bytes[5]).ok_or(StateError::CorruptField("pin7"))?;
        let bank_mode =
            OkiBankMode::from_u8(bytes[6]).ok_or(StateError::CorruptField("bank_mode"))?;
        let pending_phrase = match bytes[7] {
            0xFF => None,
            p if p < 0x80 => Some(p),
            _ => return Err(StateError::CorruptField("pending_phrase")),
        };

        let clock_hz = u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]);
        if clock_hz == 0 {
            return Err(StateError::CorruptField("clock_hz"));
        }
        let bank_base = u32::from_le_bytes([bytes[12], bytes[13], bytes[14], bytes[15]]);
        let clock_accum = u32::from_le_bytes([bytes[16], bytes[17], bytes[18], bytes[19]]);
        if clock_accum >= pin7.divisor() {
            return Err(StateError::CorruptField("clock_accum"));
        }
        let last_sample_q5 = i32::from_le_bytes([bytes[20], bytes[21], bytes[22], bytes[23]]);

        let mut voices = [OkiVoice::new(); OKIM6295_CHANNEL_COUNT];
        for (i, voice) in voices.iter_mut().enumerate() {
            let off = VOICE_STATE_OFFSET + i * VOICE_STATE_STRIDE;
            let playing = match bytes[off] {
                0 => false,
                1 => true,
                _ => return Err(StateError::CorruptField("voice.playing")),
            };
            let attenuation = bytes[off + 1];
            if attenuation > 0x0F {
                return Err(StateError::CorruptField("voice.attenuation"));
            }
            let step_index = bytes[off + 2];
            if step_index > OKIM6295_MAX_STEP_INDEX {
                return Err(StateError::CorruptField("voice.step_index"));
            }
            let base_addr = u32::from_le_bytes([
                bytes[off + 4],
                bytes[off + 5],
                bytes[off + 6],
                bytes[off + 7],
            ]);
            let stop_addr = u32::from_le_bytes([
                bytes[off + 8],
                bytes[off + 9],
                bytes[off + 10],
                bytes[off + 11],
            ]);
            if base_addr > OKIM6295_ADDR_MASK || stop_addr > OKIM6295_ADDR_MASK {
                return Err(StateError::CorruptField("voice.addr"));
            }
            let sample_pos = u32::from_le_bytes([
                bytes[off + 12],
                bytes[off + 13],
                bytes[off + 14],
                bytes[off + 15],
            ]);
            let signal = i32::from_le_bytes([
                bytes[off + 16],
                bytes[off + 17],
                bytes[off + 18],
                bytes[off + 19],
            ]);
            if !(OKIM6295_SIGNAL_MIN..=OKIM6295_SIGNAL_MAX).contains(&signal) {
                return Err(StateError::CorruptField("voice.signal"));
            }
            let voice_last_q5 = i32::from_le_bytes([
                bytes[off + 20],
                bytes[off + 21],
                bytes[off + 22],
                bytes[off + 23],
            ]);

            if playing {
                if base_addr >= stop_addr {
                    return Err(StateError::CorruptField("voice.range"));
                }
                let total = (stop_addr - base_addr + 1) * 2;
                if sample_pos >= total {
                    return Err(StateError::CorruptField("voice.sample_pos"));
                }
            }

            *voice = OkiVoice {
                playing,
                base_addr,
                stop_addr,
                sample_pos,
                attenuation,
                adpcm: OkiAdpcmState { signal, step_index },
                last_sample_q5: voice_last_q5,
            };
        }

        let mut chip = Self::with_pin7(clock_hz, pin7);
        chip.load_snapshot(&OkiM6295Snapshot {
            clock_hz,
            pin7,
            bank_mode,
            bank_base,
            pending_phrase,
            clock_accum,
            last_sample_q5,
            voices,
        });
        Ok(chip)
    }

    /// Deserialize complete chip state from a dynamically sized byte slice.
    pub fn from_slice(bytes: &[u8]) -> Result<Self, StateError> {
        let arr: &[u8; OKIM6295_STATE_BYTES] =
            bytes.try_into().map_err(|_| StateError::InvalidLength {
                expected: OKIM6295_STATE_BYTES,
                actual: bytes.len(),
            })?;
        Self::from_bytes(arr)
    }
}
