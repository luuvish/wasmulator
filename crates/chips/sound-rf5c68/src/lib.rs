// SPDX-License-Identifier: MIT
//! Clean-room Ricoh RF5C68 / RF5C164 8-channel 8-bit sign-magnitude PCM synthesizer
//! (`wasmulator-sound-rf5c68`).
//!
//! Shared Tier 1 silicon crate targeting:
//! - **Fujitsu FM Towns (`sys-fmtowns`)**: [`Rf5c68Variant::Rf5c68`] @ `8.0 MHz` (`20,833.33 Hz`)
//!   or `10.0 MHz` (`26,041.67 Hz`)
//! - **Sega Mega-CD / Sega CD (`sys-mcd`)**: [`Rf5c68Variant::Rf5c164`] @ `12.5 MHz` (`32,552.08 Hz`)
//!
//! Architecture per the public Ricoh RF5C68 / RF5C164 datasheets:
//! - Pure `#![no_std]` (`extern crate alloc`), `#![forbid(unsafe_code)]`, zero `dyn`, and zero
//!   heap allocations in sample-generation hot loops.
//! - `64 KiB` (`65,536` bytes) Wave RAM accessed via `16 × 4 KiB` host-banked windows (`$1000..=$1FFF`)
//!   as well as direct flat 64 KiB slice/DMA helpers for Mega-CD CDC transfers.
//! - 8 independent PCM channels, each with:
//!   - 8-bit envelope volume (`ENV`, `$00`)
//!   - 8-bit independent stereo panning (`PAN`, `$01`: bits `7..=4` = Right `0..=15`, bits `3..=0` = Left `0..=15`)
//!   - 16-bit fixed-point `5.11` frequency step (`FDL`/`FDH`, `$02`/`$03`, `0x0800` = `1.0` byte/sample)
//!   - 16-bit Wave RAM loop start address (`LSL`/`LSH`, `$04`/`$05`)
//!   - 8-bit Wave RAM start page (`ST`, `$06`: byte address `ST << 8`)
//!   - 27-bit fixed-point `16.11` address counter readable via `$10..=$1F`
//! - Control register (`CTRL`, `$07`): bit 7 global sound enable, bit 6 mode (`0` selects 4 KiB
//!   Wave RAM bank `0..=15` in bits `3..=0`; `1` selects channel `0..=7` in bits `2..=0`), preserving
//!   the unselected latch.
//! - Active-low channel enable mask (`ON/OFF`, `$08`: bit `i == 0` turns channel `i` ON; `1` turns it OFF).
//! - 8-bit sign-magnitude Wave RAM decoding (`bit 7 = 1` positive `+0..=+126`, `bit 7 = 0` negative
//!   `-0..-127`) with `$FF` loop-stop sentinel handling (reloads `LS`; if `wave_ram[LS] == 0xFF`,
//!   parks silently for one-shot playback).
//! - Exact `/384` chip-clock stepping and 128-bit overflow-free integer Bresenham external-clock
//!   stepping returning `(i16, i16)`, `(i32, i32)`, or `(f32, f32)` stereo samples.
//! - Deterministic `serde` SaveState support including the full `64 KiB` Wave RAM.

#![no_std]
#![forbid(unsafe_code)]

extern crate alloc;
#[cfg(feature = "std")]
extern crate std;

mod serde_helpers;

#[cfg(test)]
mod tests;

use alloc::boxed::Box;
use alloc::vec;
use alloc::vec::Vec;
use core::fmt;

#[cfg(feature = "serde")]
use serde::{Deserialize, Serialize};

/// Number of simultaneous PCM voice channels on the Ricoh RF5C68 / RF5C164 (`8`).
pub const RF5C68_CHANNEL_COUNT: usize = 8;

/// Total Wave RAM capacity in bytes (`64 KiB = 65,536` bytes).
pub const RF5C68_WAVE_RAM_SIZE: usize = 64 * 1024;

/// 16-bit Wave RAM byte address mask (`0xFFFF`).
pub const RF5C68_WAVE_RAM_MASK: usize = RF5C68_WAVE_RAM_SIZE - 1;

/// Size of one host-mapped Wave RAM bank window (`4 KiB = 4,096` bytes).
pub const RF5C68_BANK_SIZE: usize = 4 * 1024;

/// 12-bit offset mask within a 4 KiB Wave RAM bank (`0x0FFF`).
pub const RF5C68_BANK_MASK: usize = RF5C68_BANK_SIZE - 1;

/// Total number of 4 KiB Wave RAM banks (`16`).
pub const RF5C68_BANK_COUNT: usize = RF5C68_WAVE_RAM_SIZE / RF5C68_BANK_SIZE;

/// Exact master clock divider per internal stereo PCM sample (`384`).
pub const RF5C68_CLOCKS_PER_SAMPLE: u32 = 384;

/// Standard Fujitsu FM Towns RF5C68 master clock (`8.000 MHz` -> `20,833.33... Hz`).
pub const RF5C68_FMTOWNS_CLOCK_8MHZ: u32 = 8_000_000;

/// High-clock RF5C68 / RF5C68A master clock (`10.000 MHz` -> `26,041.66... Hz`).
pub const RF5C68_FMTOWNS_CLOCK_10MHZ: u32 = 10_000_000;

/// Sega Mega-CD / Sega CD RF5C164 master clock (`12.500 MHz` -> `32,552.083... Hz`).
pub const RF5C164_MCD_CLOCK_HZ: u32 = 12_500_000;

/// Number of fractional bits in each channel's 27-bit `16.11` fixed-point Wave RAM address counter.
pub const RF5C68_ADDR_FRAC_BITS: u32 = 11;

/// Bitmask for each channel's 27-bit `16.11` fixed-point Wave RAM address counter (`0x07FF_FFFF`).
pub const RF5C68_ADDR_MASK: u32 = (1 << (16 + RF5C68_ADDR_FRAC_BITS)) - 1;

/// Unity 16-bit frequency step (`0x0800` = `1.0` Wave RAM byte per internal output sample).
pub const RF5C68_FD_UNITY: u16 = 1 << RF5C68_ADDR_FRAC_BITS;

/// Wave RAM `$FF` loop-stop sentinel byte.
pub const RF5C68_LOOP_SENTINEL: u8 = 0xFF;

/// Bus address offset (`A12 = 1`) where the 4 KiB banked Wave RAM window begins (`0x1000..=0x1FFF`).
pub const RF5C68_BUS_WAVE_OFFSET: u16 = 0x1000;

/// 13-bit external chip address bus mask (`A12..A0 = 0x1FFF`).
pub const RF5C68_BUS_ADDR_MASK: u16 = 0x1FFF;

/// Canonical Ricoh RF5C68 / RF5C164 register offsets (`A12 = 0`) and control bits.
pub mod reg {
    /// Channel 8-bit envelope / volume (`0x00..=0xFF`, write-only).
    pub const ENV: u8 = 0x00;
    /// Channel 8-bit stereo panning (`bits 7..4` = Right `0..=15`, `bits 3..0` = Left `0..=15`, write-only).
    pub const PAN: u8 = 0x01;
    /// Channel 16-bit frequency step low byte (`FD[7:0]`, write-only).
    pub const FDL: u8 = 0x02;
    /// Channel 16-bit frequency step high byte (`FD[15:8]`, write-only).
    pub const FDH: u8 = 0x03;
    /// Channel 16-bit loop start address low byte (`LS[7:0]`, write-only).
    pub const LSL: u8 = 0x04;
    /// Channel 16-bit loop start address high byte (`LS[15:8]`, write-only).
    pub const LSH: u8 = 0x05;
    /// Channel 8-bit start page address (`ST[15:8]`, byte address `ST << 8`, write-only).
    pub const ST: u8 = 0x06;
    /// Control register (`bit 7` = sound enable, `bit 6` = mode [`0` = Wave bank, `1` = Channel select], write-only).
    pub const CTRL: u8 = 0x07;
    /// Active-low channel enable mask (`bit i == 0` -> channel `i` ON, `bit i == 1` -> channel `i` OFF, write-only).
    pub const ON_OFF: u8 = 0x08;

    /// Base offset for read-only current channel Wave RAM address registers (`$10..=$1F`).
    pub const CH_ADDR_BASE: u8 = 0x10;
    /// Last read-only current channel Wave RAM address register (`$1F`).
    pub const CH_ADDR_END: u8 = 0x1F;

    /// `CTRL` bit 7 (`0x80`): global PCM sound playback enable (`1` = running, `0` = halted/muted).
    pub const CTRL_ENABLE: u8 = 0x80;
    /// `CTRL` bit 6 (`0x40`): `1` selects channel `0..=7` (`bits 2..0`), `0` selects 4 KiB Wave RAM bank `0..=15` (`bits 3..0`).
    pub const CTRL_CHANNEL_SELECT: u8 = 0x40;

    /// Return the read-only low-byte address register offset (`$10 + 2*ch`) for channel `ch` (`0..8`).
    #[inline]
    pub const fn ch_addr_lo(ch: usize) -> u8 {
        CH_ADDR_BASE + (((ch & 0x07) as u8) << 1)
    }

    /// Return the read-only high-byte address register offset (`$11 + 2*ch`) for channel `ch` (`0..8`).
    #[inline]
    pub const fn ch_addr_hi(ch: usize) -> u8 {
        CH_ADDR_BASE + (((ch & 0x07) as u8) << 1) + 1
    }
}

/// Decode an 8-bit Ricoh RF5C68 / RF5C164 sign-magnitude PCM byte into a signed value (`-127..=+127`).
///
/// Format per the Ricoh RF5C68 / RF5C164 datasheet:
/// - Bit 7 (`0x80`): sign bit (`1` = positive `+magnitude`, `0` = negative `-magnitude`).
/// - Bits `6..=0` (`0x7F`): 7-bit unsigned magnitude (`0..=127`).
/// - Both `0x00` (`-0`) and `0x80` (`+0`) decode cleanly to `0`.
///
/// During Wave RAM playback, `0xFF` is intercepted as [`RF5C68_LOOP_SENTINEL`] before decoding;
/// use [`decode_wave_byte`] when you need sentinel detection alongside decoding.
#[inline]
pub const fn decode_sign_magnitude(byte: u8) -> i8 {
    let mag = (byte & 0x7F) as i8;
    if (byte & 0x80) != 0 {
        mag
    } else {
        -mag
    }
}

/// Decode a Wave RAM byte, returning `None` for [`RF5C68_LOOP_SENTINEL`] (`0xFF`) or
/// `Some(sample)` in `-127..=+126` for PCM data bytes.
#[inline]
pub const fn decode_wave_byte(byte: u8) -> Option<i8> {
    if byte == RF5C68_LOOP_SENTINEL {
        None
    } else {
        Some(decode_sign_magnitude(byte))
    }
}

/// Encode a signed 8-bit PCM sample into Ricoh RF5C68 / RF5C164 sign-magnitude format.
///
/// Clamps `+127` to `+126` (`0xFE`) and `-128` to `-127` (`0x7F`) so [`RF5C68_LOOP_SENTINEL`]
/// (`0xFF`) is never emitted.
#[inline]
pub const fn encode_sign_magnitude(sample: i8) -> u8 {
    if sample > 0 {
        let mag = if sample == 127 { 126 } else { sample as u8 };
        0x80 | mag
    } else if sample < 0 {
        if sample == i8::MIN {
            0x7F
        } else {
            (-sample) as u8
        }
    } else {
        0x80
    }
}

/// Hardware silicon variant of the Ricoh RF5C68 PCM sound source family.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub enum Rf5c68Variant {
    /// Ricoh RF5C68 / RF5C68A (Fujitsu FM Towns @ `8.0 MHz` / `10.0 MHz`).
    #[default]
    Rf5c68,
    /// Ricoh RF5C164 / Sega `315-5476A` (Sega Mega-CD / Sega CD @ `12.5 MHz`).
    Rf5c164,
}

impl Rf5c68Variant {
    /// Default nominal master clock frequency in Hz for this silicon variant.
    #[inline]
    pub const fn default_clock_hz(self) -> u32 {
        match self {
            Self::Rf5c68 => RF5C68_FMTOWNS_CLOCK_8MHZ,
            Self::Rf5c164 => RF5C164_MCD_CLOCK_HZ,
        }
    }

    /// Exact master clocks per internal stereo sample (`384`).
    #[inline]
    pub const fn clocks_per_sample(self) -> u32 {
        RF5C68_CLOCKS_PER_SAMPLE
    }
}

/// State of a single Ricoh RF5C68 / RF5C164 PCM voice channel (`0..8`).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct Rf5c68Channel {
    /// Channel playback enable (`true` when the corresponding bit in `ON/OFF` `$08` is `0`).
    pub enabled: bool,
    /// 8-bit envelope / volume (`ENV`, `$00`, `0..=255`).
    pub env: u8,
    /// 8-bit stereo panning (`PAN`, `$01`: high nibble `7..=4` = Right `0..=15`, low nibble `3..=0` = Left `0..=15`).
    pub pan: u8,
    /// 16-bit fixed-point `5.11` frequency step (`FDH:FDL`, `$03:$02`; `0x0800` = `1.0` byte/sample).
    pub fd: u16,
    /// 16-bit Wave RAM loop start byte address (`LSH:LSL`, `$05:$04`).
    pub loop_start: u16,
    /// 8-bit Wave RAM start page (`ST`, `$06`; byte address `start << 8`).
    pub start: u8,
    /// 27-bit fixed-point `16.11` Wave RAM pointer (`addr >> 11` = current 16-bit byte address).
    pub addr: u32,
    /// Most recently emitted left-channel signed contribution (`±((mag * env * pan_l) >> 5)`).
    pub last_left: i32,
    /// Most recently emitted right-channel signed contribution (`±((mag * env * pan_r) >> 5)`).
    pub last_right: i32,
}

impl Rf5c68Channel {
    /// Construct a zeroed, disabled channel.
    #[inline]
    pub const fn new() -> Self {
        Self {
            enabled: false,
            env: 0,
            pan: 0,
            fd: 0,
            loop_start: 0,
            start: 0,
            addr: 0,
            last_left: 0,
            last_right: 0,
        }
    }

    /// Reset all channel registers and playback state to power-on defaults.
    #[inline]
    pub fn reset(&mut self) {
        *self = Self::new();
    }

    /// Return `true` if this channel is enabled via the active-low `ON/OFF` register (`$08`).
    #[inline]
    pub const fn is_enabled(&self) -> bool {
        self.enabled
    }

    /// Return the 4-bit Left pan level (`PAN & 0x0F`, `0..=15`).
    #[inline]
    pub const fn pan_left(&self) -> u8 {
        self.pan & 0x0F
    }

    /// Return the 4-bit Right pan level (`(PAN >> 4) & 0x0F`, `0..=15`).
    #[inline]
    pub const fn pan_right(&self) -> u8 {
        (self.pan >> 4) & 0x0F
    }

    /// Return the 16-bit Wave RAM start byte address (`(start as u16) << 8`).
    #[inline]
    pub const fn start_addr(&self) -> u16 {
        (self.start as u16) << 8
    }

    /// Return the integer 16-bit Wave RAM byte address currently pointed to (`(addr >> 11) & 0xFFFF`).
    #[inline]
    pub const fn current_addr(&self) -> u16 {
        ((self.addr >> RF5C68_ADDR_FRAC_BITS) & 0xFFFF) as u16
    }

    /// Return the 11-bit sub-sample fractional address remainder (`addr & 0x7FF`).
    #[inline]
    pub const fn current_addr_frac(&self) -> u16 {
        (self.addr & ((1 << RF5C68_ADDR_FRAC_BITS) - 1)) as u16
    }

    #[inline]
    const fn start_addr_fixed(&self) -> u32 {
        (self.start as u32) << (8 + RF5C68_ADDR_FRAC_BITS)
    }
}

/// Heap-allocated fixed-size 64 KiB Wave RAM wrapper with zero stack temporaries and
/// compact `serde` byte-buffer serialization.
#[derive(PartialEq, Eq)]
struct WaveRam(Box<[u8; RF5C68_WAVE_RAM_SIZE]>);

impl WaveRam {
    fn new_zeroed() -> Self {
        let v = vec![0u8; RF5C68_WAVE_RAM_SIZE];
        let boxed: Box<[u8; RF5C68_WAVE_RAM_SIZE]> = match v.into_boxed_slice().try_into() {
            Ok(b) => b,
            Err(_) => unreachable!("allocated exact RF5C68_WAVE_RAM_SIZE bytes"),
        };
        Self(boxed)
    }

    fn from_slice_padded(src: &[u8]) -> Self {
        let mut ram = Self::new_zeroed();
        let copy_len = src.len().min(RF5C68_WAVE_RAM_SIZE);
        ram.0[..copy_len].copy_from_slice(&src[..copy_len]);
        ram
    }
}

impl Default for WaveRam {
    fn default() -> Self {
        Self::new_zeroed()
    }
}

impl Clone for WaveRam {
    fn clone(&self) -> Self {
        Self::from_slice_padded(self.0.as_slice())
    }
}

impl fmt::Debug for WaveRam {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "WaveRam({} bytes)", RF5C68_WAVE_RAM_SIZE)
    }
}

#[cfg(feature = "serde")]
impl Serialize for WaveRam {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.serialize_bytes(self.0.as_slice())
    }
}

#[cfg(feature = "serde")]
impl<'de> Deserialize<'de> for WaveRam {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let bytes = serde_helpers::byte_vec::deserialize(deserializer)?;
        if bytes.len() != RF5C68_WAVE_RAM_SIZE {
            return Err(serde::de::Error::invalid_length(
                bytes.len(),
                &"65536 bytes of RF5C68 Wave RAM",
            ));
        }
        let boxed: Box<[u8; RF5C68_WAVE_RAM_SIZE]> = match bytes.into_boxed_slice().try_into() {
            Ok(b) => b,
            Err(_) => unreachable!("validated exact RF5C68_WAVE_RAM_SIZE bytes"),
        };
        Ok(Self(boxed))
    }
}

/// Complete deterministic SaveState snapshot of [`Rf5c68`] including the `64 KiB` Wave RAM.
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct Rf5c68Snapshot {
    pub variant: Rf5c68Variant,
    pub clock_hz: u32,
    pub dac_10bit: bool,
    pub ctrl: u8,
    pub sound_enabled: bool,
    pub selected_channel: u8,
    pub wave_bank: u8,
    pub channel_on_off: u8,
    pub channels: [Rf5c68Channel; RF5C68_CHANNEL_COUNT],
    pub clock_accum: u32,
    pub bresenham_accum: u64,
    pub total_samples: u64,
    pub last_stereo_i32: (i32, i32),
    /// Per-channel latched loop/end/bank-wrap event mask (bits `0..=7`), drained via
    /// [`Rf5c68::take_loop_event_mask`].
    #[cfg_attr(feature = "serde", serde(default))]
    pub loop_event_mask: u8,
    /// Per-channel one-shot `$FF` stop-parked mask preventing repeated IRQ storms while parked.
    #[cfg_attr(feature = "serde", serde(default))]
    pub loop_parked_mask: u8,
    /// Full `64 KiB` (`65,536` bytes) Wave RAM contents.
    #[cfg_attr(feature = "serde", serde(with = "crate::serde_helpers::byte_vec"))]
    pub wave_ram: Vec<u8>,
}

/// Clean-room Ricoh RF5C68 / RF5C164 8-channel 8-bit sign-magnitude PCM synthesizer.
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct Rf5c68 {
    variant: Rf5c68Variant,
    clock_hz: u32,
    /// Optional 10-bit parallel DAC truncation mode (symmetric toward zero) for RF5C68 hardware modeling.
    dac_10bit: bool,
    /// Last written value of `CTRL` (`$07`).
    ctrl: u8,
    /// Global sound playback enable (`CTRL` bit 7).
    sound_enabled: bool,
    /// Active channel latch (`0..=7`), updated when writing `CTRL` with bit 6 == `1`.
    selected_channel: u8,
    /// Active 4 KiB Wave RAM bank latch (`0..=15`), updated when writing `CTRL` with bit 6 == `0`.
    wave_bank: u8,
    /// Active-low channel enable mask (`$08`: `1` = OFF, `0` = ON; resets to `0xFF`).
    channel_on_off: u8,
    /// 8 independent PCM voice channels.
    channels: [Rf5c68Channel; RF5C68_CHANNEL_COUNT],
    /// Master-clock remainder accumulator (`0..384`) used by [`Self::step_cycles_i16`] / [`Self::step_cycles_i32`].
    clock_accum: u32,
    /// Exact integer Bresenham accumulator used by [`Self::step_external_cycles_i16`] / [`Self::step_host_sample_i16`].
    bresenham_accum: u64,
    /// Total internal stereo samples generated since construction or [`Self::reset`].
    total_samples: u64,
    /// Most recently generated unclipped stereo `(left, right)` sample.
    last_stereo_i32: (i32, i32),
    /// Per-channel latched loop/end/4 KiB bank-wrap event mask (bit `i` = channel `i`).
    #[cfg_attr(feature = "serde", serde(default))]
    loop_event_mask: u8,
    /// Per-channel one-shot `$FF` stop-parked latch so parked channels emit one edge event.
    #[cfg_attr(feature = "serde", serde(default))]
    loop_parked_mask: u8,
    /// `64 KiB` (`65,536` bytes) Wave RAM.
    wave_ram: WaveRam,
}

impl Default for Rf5c68 {
    fn default() -> Self {
        Self::new_fmtowns_8mhz()
    }
}

impl Rf5c68 {
    /// Construct a new Ricoh RF5C68 / RF5C164 chip of `variant` clocked at `clock_hz`.
    ///
    /// Typical hardware master clocks:
    /// - FM Towns (`Rf5c68Variant::Rf5c68`): `8_000_000` Hz (`20,833.33 Hz`) or `10_000_000` Hz (`26,041.67 Hz`)
    /// - Mega-CD (`Rf5c68Variant::Rf5c164`): `12_500_000` Hz (`32,552.08 Hz`)
    pub fn new(variant: Rf5c68Variant, clock_hz: u32) -> Self {
        Self {
            variant,
            clock_hz: clock_hz.max(1),
            dac_10bit: false,
            ctrl: 0,
            sound_enabled: false,
            selected_channel: 0,
            wave_bank: 0,
            channel_on_off: 0xFF,
            channels: [Rf5c68Channel::new(); RF5C68_CHANNEL_COUNT],
            clock_accum: 0,
            bresenham_accum: 0,
            total_samples: 0,
            last_stereo_i32: (0, 0),
            loop_event_mask: 0,
            loop_parked_mask: 0,
            wave_ram: WaveRam::new_zeroed(),
        }
    }

    /// Construct a new chip using `variant`'s nominal hardware clock (`8 MHz` for `Rf5c68`, `12.5 MHz` for `Rf5c164`).
    pub fn with_variant(variant: Rf5c68Variant) -> Self {
        Self::new(variant, variant.default_clock_hz())
    }

    /// Construct an RF5C68 configured for Fujitsu FM Towns @ `8.0 MHz` (`20,833.33 Hz`).
    pub fn new_fmtowns_8mhz() -> Self {
        Self::new(Rf5c68Variant::Rf5c68, RF5C68_FMTOWNS_CLOCK_8MHZ)
    }

    /// Construct an RF5C68 configured for FM Towns / RF5C68A @ `10.0 MHz` (`26,041.67 Hz`).
    pub fn new_fmtowns_10mhz() -> Self {
        Self::new(Rf5c68Variant::Rf5c68, RF5C68_FMTOWNS_CLOCK_10MHZ)
    }

    /// Construct an RF5C164 configured for Sega Mega-CD / Sega CD @ `12.5 MHz` (`32,552.08 Hz`).
    pub fn new_mcd() -> Self {
        Self::new(Rf5c68Variant::Rf5c164, RF5C164_MCD_CLOCK_HZ)
    }

    /// Full power-on reset: clears all registers, channels, accumulators, and fills the `64 KiB`
    /// Wave RAM with `0x00` while preserving `variant`, `clock_hz`, and `dac_10bit`.
    pub fn reset(&mut self) {
        self.soft_reset();
        self.wave_ram.0.fill(0);
    }

    /// Warm reset: resets all registers, channels (`ON/OFF = 0xFF`), and clock accumulators while
    /// preserving the contents of `64 KiB` Wave RAM.
    pub fn soft_reset(&mut self) {
        self.ctrl = 0;
        self.sound_enabled = false;
        self.selected_channel = 0;
        self.wave_bank = 0;
        self.channel_on_off = 0xFF;
        for ch in &mut self.channels {
            ch.reset();
        }
        self.clock_accum = 0;
        self.bresenham_accum = 0;
        self.total_samples = 0;
        self.last_stereo_i32 = (0, 0);
        self.loop_event_mask = 0;
        self.loop_parked_mask = 0;
    }

    /// Return the configured silicon variant ([`Rf5c68Variant::Rf5c68`] or [`Rf5c68Variant::Rf5c164`]).
    #[inline]
    pub const fn variant(&self) -> Rf5c68Variant {
        self.variant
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

    /// Return the exact master clocks per internal stereo sample (`384`).
    #[inline]
    pub const fn clocks_per_sample(&self) -> u32 {
        RF5C68_CLOCKS_PER_SAMPLE
    }

    /// Return the native internal stereo sample rate in Hz (`clock_hz / 384`).
    #[inline]
    pub fn sample_rate_hz(&self) -> f64 {
        f64::from(self.clock_hz) / f64::from(RF5C68_CLOCKS_PER_SAMPLE)
    }

    /// Return whether optional RF5C68 10-bit parallel DAC output quantization is enabled.
    #[inline]
    pub const fn dac_10bit(&self) -> bool {
        self.dac_10bit
    }

    /// Enable or disable optional 10-bit symmetric DAC quantization on 16-bit outputs.
    #[inline]
    pub fn set_dac_10bit(&mut self, enabled: bool) {
        self.dac_10bit = enabled;
    }

    /// Return `true` when global sound playback is enabled (`CTRL` bit 7 == `1`).
    #[inline]
    pub const fn sound_enabled(&self) -> bool {
        self.sound_enabled
    }

    /// Return the last written raw `CTRL` (`$07`) register byte.
    #[inline]
    pub const fn ctrl_reg(&self) -> u8 {
        self.ctrl
    }

    /// Return the currently selected channel index (`0..=7`) for register writes `$00..=$06`.
    #[inline]
    pub const fn selected_channel(&self) -> u8 {
        self.selected_channel
    }

    /// Return the currently selected 4 KiB Wave RAM bank index (`0..=15`) for window accesses.
    #[inline]
    pub const fn current_wave_bank(&self) -> u8 {
        self.wave_bank
    }

    /// Directly set the 4 KiB Wave RAM bank index (`0..=15`) without altering `sound_enabled` or `selected_channel`.
    #[inline]
    pub fn set_wave_bank(&mut self, bank: u8) {
        self.wave_bank = bank & 0x0F;
    }

    /// Return the raw hardware active-low `ON/OFF` (`$08`) mask (`bit i == 0` -> ch `i` ON).
    #[inline]
    pub const fn channel_on_off_reg(&self) -> u8 {
        self.channel_on_off
    }

    /// Return an active-high bitmask of enabled channels (`bit i == 1` -> ch `i` ON).
    #[inline]
    pub const fn active_channel_mask(&self) -> u8 {
        !self.channel_on_off
    }

    /// Inspect a single channel (`0..8`), returning `None` if `ch >= 8`.
    #[inline]
    pub const fn channel(&self, ch: usize) -> Option<&Rf5c68Channel> {
        if ch < RF5C68_CHANNEL_COUNT {
            Some(&self.channels[ch])
        } else {
            None
        }
    }

    /// Inspect all 8 PCM channels.
    #[inline]
    pub const fn channels(&self) -> &[Rf5c68Channel; RF5C68_CHANNEL_COUNT] {
        &self.channels
    }

    /// Return the master-clock remainder accumulator (`0..384`).
    #[inline]
    pub const fn clock_accum(&self) -> u32 {
        self.clock_accum
    }

    /// Return the exact integer Bresenham external-clock remainder accumulator.
    #[inline]
    pub const fn bresenham_accum(&self) -> u64 {
        self.bresenham_accum
    }

    /// Reset the external-clock Bresenham accumulator to `0` (useful when changing host clock rate).
    #[inline]
    pub fn reset_bresenham(&mut self) {
        self.bresenham_accum = 0;
    }

    /// Return the total number of internal stereo samples generated.
    #[inline]
    pub const fn total_samples(&self) -> u64 {
        self.total_samples
    }

    /// Return and clear the per-channel loop/end/4 KiB bank-wrap event mask (`bit i = ch i`).
    ///
    /// A channel's bit is set whenever playback triggers a `$FF` loop/stop sentinel (emitted
    /// once on transition into a one-shot `$FF` park and re-armed on streaming refill or
    /// `ON/OFF` toggle) or when advancing `addr` by `FD` crosses a 4 KiB Wave RAM bank
    /// boundary (including `0xFFFF -> 0x0000` wrap). Used by Fujitsu FM Towns PCM IRQ
    /// (`$04EB`/`$04EC` -> `$04E9` bit 1 -> `IRQ13`).
    #[inline]
    pub fn take_loop_event_mask(&mut self) -> u8 {
        let mask = self.loop_event_mask;
        self.loop_event_mask = 0;
        mask
    }

    /// Inspect the pending per-channel loop/end/4 KiB bank-wrap event mask without clearing it.
    #[inline]
    pub const fn peek_loop_event_mask(&self) -> u8 {
        self.loop_event_mask
    }

    // -------------------------------------------------------------------------
    // Register I/O ($00..=$08 write, $10..=$1F read) & Unified 13-bit Bus
    // -------------------------------------------------------------------------

    /// Write a Ricoh RF5C68 / RF5C164 control register (`$00..=$08`).
    ///
    /// - `$00` (`ENV`): 8-bit envelope volume for `selected_channel`
    /// - `$01` (`PAN`): stereo panning (`7..=4` Right, `3..=0` Left) for `selected_channel`
    /// - `$02` (`FDL`): frequency step low byte for `selected_channel`
    /// - `$03` (`FDH`): frequency step high byte for `selected_channel`
    /// - `$04` (`LSL`): loop start address low byte for `selected_channel`
    /// - `$05` (`LSH`): loop start address high byte for `selected_channel`
    /// - `$06` (`ST`): start page high byte (`addr = ST << 8`) for `selected_channel`
    /// - `$07` (`CTRL`): bit 7 sound enable; bit 6 = `1` selects channel `bits 2..0`,
    ///   bit 6 = `0` selects 4 KiB Wave RAM bank `bits 3..0` (preserving the other latch)
    /// - `$08` (`ON/OFF`): active-low channel enable mask (`0` = ON, `1` = OFF); channels
    ///   transitioning OFF -> ON load their 27-bit pointer from `ST << 19`
    pub fn write_reg(&mut self, reg: u8, val: u8) {
        let ch = usize::from(self.selected_channel & 0x07);
        match reg {
            reg::ENV => {
                self.channels[ch].env = val;
            }
            reg::PAN => {
                self.channels[ch].pan = val;
            }
            reg::FDL => {
                self.channels[ch].fd = (self.channels[ch].fd & 0xFF00) | u16::from(val);
            }
            reg::FDH => {
                self.channels[ch].fd = (self.channels[ch].fd & 0x00FF) | (u16::from(val) << 8);
            }
            reg::LSL => {
                self.channels[ch].loop_start =
                    (self.channels[ch].loop_start & 0xFF00) | u16::from(val);
            }
            reg::LSH => {
                self.channels[ch].loop_start =
                    (self.channels[ch].loop_start & 0x00FF) | (u16::from(val) << 8);
            }
            reg::ST => {
                let c = &mut self.channels[ch];
                c.start = val;
                if !c.enabled {
                    c.addr = c.start_addr_fixed();
                }
            }
            reg::CTRL => {
                self.ctrl = val;
                self.sound_enabled = (val & reg::CTRL_ENABLE) != 0;
                if (val & reg::CTRL_CHANNEL_SELECT) != 0 {
                    self.selected_channel = val & 0x07;
                } else {
                    self.wave_bank = val & 0x0F;
                }
            }
            reg::ON_OFF => {
                self.channel_on_off = val;
                for i in 0..RF5C68_CHANNEL_COUNT {
                    let now_enabled = (val & (1 << i)) == 0;
                    let c = &mut self.channels[i];
                    if now_enabled && !c.enabled {
                        // OFF -> ON key-on: load start page (ST << 8) with 0 fractional bits.
                        c.addr = c.start_addr_fixed();
                        self.loop_parked_mask &= !(1u8 << i);
                    } else if !now_enabled {
                        c.last_left = 0;
                        c.last_right = 0;
                        c.addr = c.start_addr_fixed();
                        self.loop_parked_mask &= !(1u8 << i);
                    }
                    c.enabled = now_enabled;
                }
            }
            _ => {}
        }
    }

    /// Read a Ricoh RF5C68 / RF5C164 register (`$10..=$1F` current channel Wave RAM address).
    ///
    /// - `$10 + 2*ch`: low byte `(addr >> 11) & 0xFF` of channel `ch` (`0..8`)
    /// - `$11 + 2*ch`: high byte `(addr >> 19) & 0xFF` of channel `ch` (`0..8`)
    /// - All write-only or unmapped register offsets return `0xFF`.
    #[inline]
    pub const fn read_reg(&self, reg: u8) -> u8 {
        if reg >= reg::CH_ADDR_BASE && reg <= reg::CH_ADDR_END {
            let ch = ((reg - reg::CH_ADDR_BASE) >> 1) as usize;
            let addr16 = self.channels[ch].current_addr();
            if (reg & 1) == 0 {
                (addr16 & 0xFF) as u8
            } else {
                ((addr16 >> 8) & 0xFF) as u8
            }
        } else {
            0xFF
        }
    }

    /// Read from the unified 13-bit Ricoh chip address bus (`0x0000..=0x1FFF`).
    ///
    /// - `0x0000..=0x0FFF` (`A12 = 0`): registers (`$10..=$1F` channel address readback; others `0xFF`)
    /// - `0x1000..=0x1FFF` (`A12 = 1`): currently selected 4 KiB Wave RAM bank window
    #[inline]
    pub fn read_bus(&self, addr: u16) -> u8 {
        let masked = addr & RF5C68_BUS_ADDR_MASK;
        if (masked & RF5C68_BUS_WAVE_OFFSET) != 0 {
            self.read_wave_window(masked)
        } else if masked <= u16::from(reg::CH_ADDR_END) {
            self.read_reg(masked as u8)
        } else {
            0xFF
        }
    }

    /// Write to the unified 13-bit Ricoh chip address bus (`0x0000..=0x1FFF`).
    ///
    /// - `0x0000..=0x0FFF` (`A12 = 0`): control registers (`$00..=$08`)
    /// - `0x1000..=0x1FFF` (`A12 = 1`): currently selected 4 KiB Wave RAM bank window
    #[inline]
    pub fn write_bus(&mut self, addr: u16, val: u8) {
        let masked = addr & RF5C68_BUS_ADDR_MASK;
        if (masked & RF5C68_BUS_WAVE_OFFSET) != 0 {
            self.write_wave_window(masked, val);
        } else if masked <= u16::from(reg::ON_OFF) {
            self.write_reg(masked as u8, val);
        }
    }

    // -------------------------------------------------------------------------
    // Wave RAM Access (4 KiB Banked Window + Flat 64 KiB & Mega-CD CDC DMA)
    // -------------------------------------------------------------------------

    /// Read one byte from the currently selected 4 KiB Wave RAM bank window (`offset & 0x0FFF`).
    #[inline]
    pub fn read_wave_window(&self, offset: u16) -> u8 {
        let addr =
            (usize::from(self.wave_bank & 0x0F) << 12) | (usize::from(offset) & RF5C68_BANK_MASK);
        self.wave_ram.0[addr]
    }

    /// Write one byte into the currently selected 4 KiB Wave RAM bank window (`offset & 0x0FFF`).
    #[inline]
    pub fn write_wave_window(&mut self, offset: u16, val: u8) {
        let addr =
            (usize::from(self.wave_bank & 0x0F) << 12) | (usize::from(offset) & RF5C68_BANK_MASK);
        self.wave_ram.0[addr] = val;
    }

    /// Bulk-write `data` into the currently selected 4 KiB Wave RAM bank starting at `offset & 0x0FFF`,
    /// wrapping within the 4 KiB bank window (matches Mega-CD CDC DMA targeting a PCM bank).
    pub fn write_wave_window_slice(&mut self, offset: u16, data: &[u8]) {
        let bank_base = usize::from(self.wave_bank & 0x0F) << 12;
        let bank_slice = &mut self.wave_ram.0[bank_base..bank_base + RF5C68_BANK_SIZE];
        let mut pos = usize::from(offset) & RF5C68_BANK_MASK;
        let mut remaining = data;
        while !remaining.is_empty() {
            let chunk = remaining.len().min(RF5C68_BANK_SIZE - pos);
            bank_slice[pos..pos + chunk].copy_from_slice(&remaining[..chunk]);
            remaining = &remaining[chunk..];
            pos = (pos + chunk) & RF5C68_BANK_MASK;
        }
    }

    /// Return a read-only 4 KiB slice for the specified Wave RAM `bank` (`0..=15`).
    #[inline]
    pub fn wave_bank_slice(&self, bank: u8) -> &[u8] {
        let base = usize::from(bank & 0x0F) << 12;
        &self.wave_ram.0[base..base + RF5C68_BANK_SIZE]
    }

    /// Return a mutable 4 KiB slice for the specified Wave RAM `bank` (`0..=15`).
    #[inline]
    pub fn wave_bank_slice_mut(&mut self, bank: u8) -> &mut [u8] {
        let base = usize::from(bank & 0x0F) << 12;
        &mut self.wave_ram.0[base..base + RF5C68_BANK_SIZE]
    }

    /// Direct read-only view of the entire flat `64 KiB` Wave RAM.
    #[inline]
    pub fn wave_ram(&self) -> &[u8; RF5C68_WAVE_RAM_SIZE] {
        &self.wave_ram.0
    }

    /// Direct mutable view of the entire flat `64 KiB` Wave RAM (for DMA or bulk initialization).
    #[inline]
    pub fn wave_ram_mut(&mut self) -> &mut [u8; RF5C68_WAVE_RAM_SIZE] {
        &mut self.wave_ram.0
    }

    /// Direct flat read from 16-bit Wave RAM byte address `addr` (`0x0000..=0xFFFF`).
    #[inline]
    pub fn read_wave_ram(&self, addr: u16) -> u8 {
        self.wave_ram.0[usize::from(addr)]
    }

    /// Direct flat write to 16-bit Wave RAM byte address `addr` (`0x0000..=0xFFFF`).
    #[inline]
    pub fn write_wave_ram(&mut self, addr: u16, val: u8) {
        self.wave_ram.0[usize::from(addr)] = val;
    }

    /// Bulk-write `data` into flat `64 KiB` Wave RAM starting at `start_addr`, wrapping at `0xFFFF -> 0x0000`.
    pub fn write_wave_ram_slice(&mut self, start_addr: u16, data: &[u8]) {
        let mut pos = usize::from(start_addr);
        let mut remaining = data;
        while !remaining.is_empty() {
            let chunk = remaining.len().min(RF5C68_WAVE_RAM_SIZE - pos);
            self.wave_ram.0[pos..pos + chunk].copy_from_slice(&remaining[..chunk]);
            remaining = &remaining[chunk..];
            pos = (pos + chunk) & RF5C68_WAVE_RAM_MASK;
        }
    }

    /// Bulk-read from flat `64 KiB` Wave RAM starting at `start_addr` into `dst`, wrapping at `0xFFFF -> 0x0000`.
    pub fn read_wave_ram_slice(&self, start_addr: u16, dst: &mut [u8]) {
        let mut pos = usize::from(start_addr);
        let mut remaining = dst;
        while !remaining.is_empty() {
            let chunk = remaining.len().min(RF5C68_WAVE_RAM_SIZE - pos);
            remaining[..chunk].copy_from_slice(&self.wave_ram.0[pos..pos + chunk]);
            remaining = &mut remaining[chunk..];
            pos = (pos + chunk) & RF5C68_WAVE_RAM_MASK;
        }
    }

    // -------------------------------------------------------------------------
    // Sample Generation & Cycle-Accurate / Bresenham Stepping (Zero Allocation)
    // -------------------------------------------------------------------------

    #[inline]
    const fn quantize_i16(&self, sample_i32: i32) -> i16 {
        let clamped = if sample_i32 < -32_768 {
            -32_768
        } else if sample_i32 > 32_767 {
            32_767
        } else {
            sample_i32
        };
        if self.dac_10bit {
            ((clamped / 64) * 64) as i16
        } else {
            clamped as i16
        }
    }

    /// Advance all 8 PCM channels by one internal sample (`384` master clocks) and return
    /// the unclipped signed 32-bit stereo mix `(left, right)`.
    ///
    /// - Zero heap allocations and zero dynamic dispatch in the hot loop.
    /// - Each active channel contributes `±((magnitude * env * pan_nibble) >> 5)`.
    /// - Maximum 8-channel range is `[-121_440, +120_480]`.
    #[inline]
    pub fn step_sample_i32(&mut self) -> (i32, i32) {
        self.total_samples = self.total_samples.wrapping_add(1);
        if !self.sound_enabled {
            self.last_stereo_i32 = (0, 0);
            return (0, 0);
        }

        let ram = &self.wave_ram.0;
        let mut acc_l = 0i32;
        let mut acc_r = 0i32;

        for (ch_idx, ch) in self.channels.iter_mut().enumerate() {
            if !ch.enabled {
                ch.last_left = 0;
                ch.last_right = 0;
                continue;
            }

            let bit = 1u8 << ch_idx;
            let byte_addr = ((ch.addr >> RF5C68_ADDR_FRAC_BITS) & 0xFFFF) as usize;
            let mut data = ram[byte_addr];

            if data == RF5C68_LOOP_SENTINEL {
                if (self.loop_parked_mask & bit) == 0 {
                    self.loop_event_mask |= bit;
                }
                // Reload 16-bit loop start address (clearing 11 fractional bits) and re-fetch.
                ch.addr = u32::from(ch.loop_start) << RF5C68_ADDR_FRAC_BITS;
                data = ram[usize::from(ch.loop_start)];
                if data == RF5C68_LOOP_SENTINEL {
                    // Loop target is also `$FF`: one-shot stop (park at loop_start emitting silence).
                    self.loop_parked_mask |= bit;
                    ch.last_left = 0;
                    ch.last_right = 0;
                    continue;
                }
                self.loop_parked_mask &= !bit;
            } else {
                self.loop_parked_mask &= !bit;
            }

            let active_byte_addr = ((ch.addr >> RF5C68_ADDR_FRAC_BITS) & 0xFFFF) as usize;
            // Advance 27-bit fixed-point `16.11` Wave RAM pointer by 16-bit `FD`.
            ch.addr = ch.addr.wrapping_add(u32::from(ch.fd)) & RF5C68_ADDR_MASK;
            let next_byte_addr = ((ch.addr >> RF5C68_ADDR_FRAC_BITS) & 0xFFFF) as usize;
            if (active_byte_addr >> 12) != (next_byte_addr >> 12) {
                self.loop_event_mask |= bit;
            }

            // Sign-magnitude multiply-shift (unsigned magnitude shifted >> 5 before applying sign,
            // preserving exact ±0 symmetry with zero negative-value DC offset).
            let mag = i32::from(data & 0x7F);
            let env = i32::from(ch.env);
            let pan_l = i32::from(ch.pan & 0x0F);
            let pan_r = i32::from((ch.pan >> 4) & 0x0F);
            let scaled = mag * env;
            let lv = (scaled * pan_l) >> 5;
            let rv = (scaled * pan_r) >> 5;

            let (sl, sr) = if (data & 0x80) != 0 {
                (lv, rv)
            } else {
                (-lv, -rv)
            };

            ch.last_left = sl;
            ch.last_right = sr;
            acc_l += sl;
            acc_r += sr;
        }

        self.last_stereo_i32 = (acc_l, acc_r);
        (acc_l, acc_r)
    }

    /// Advance all 8 PCM channels by one internal sample (`384` master clocks) and return
    /// the clamped signed 16-bit stereo sample `(left, right)`.
    #[inline]
    pub fn step_sample_i16(&mut self) -> (i16, i16) {
        let (l, r) = self.step_sample_i32();
        (self.quantize_i16(l), self.quantize_i16(r))
    }

    /// Alias for [`Self::step_sample_i16`], returning clamped signed 16-bit stereo `(left, right)`.
    #[inline]
    pub fn step_sample(&mut self) -> (i16, i16) {
        self.step_sample_i16()
    }

    /// Advance all 8 PCM channels by one internal sample and return normalized stereo `(f32, f32)`
    /// in `[-1.0, 1.0]`.
    #[inline]
    pub fn step_sample_f32(&mut self) -> (f32, f32) {
        let (l, r) = self.step_sample_i16();
        (
            (f32::from(l) * (1.0 / 32_768.0)).clamp(-1.0, 1.0),
            (f32::from(r) * (1.0 / 32_768.0)).clamp(-1.0, 1.0),
        )
    }

    /// Return the most recently emitted unclipped `(i32, i32)` stereo sample without advancing clocks.
    #[inline]
    pub const fn current_sample_i32(&self) -> (i32, i32) {
        self.last_stereo_i32
    }

    /// Return the most recently emitted clamped `(i16, i16)` stereo sample without advancing clocks.
    #[inline]
    pub const fn current_sample_i16(&self) -> (i16, i16) {
        (
            self.quantize_i16(self.last_stereo_i32.0),
            self.quantize_i16(self.last_stereo_i32.1),
        )
    }

    /// Return the most recently emitted normalized `(f32, f32)` stereo sample without advancing clocks.
    #[inline]
    pub fn current_sample_f32(&self) -> (f32, f32) {
        let (l, r) = self.current_sample_i16();
        (
            (f32::from(l) * (1.0 / 32_768.0)).clamp(-1.0, 1.0),
            (f32::from(r) * (1.0 / 32_768.0)).clamp(-1.0, 1.0),
        )
    }

    /// Fill `out` with consecutive clamped `(i16, i16)` stereo samples (zero allocations).
    pub fn step_samples_i16(&mut self, out: &mut [(i16, i16)]) {
        for slot in out.iter_mut() {
            *slot = self.step_sample_i16();
        }
    }

    /// Fill `out` with consecutive unclipped `(i32, i32)` stereo samples (zero allocations).
    pub fn step_samples_i32(&mut self, out: &mut [(i32, i32)]) {
        for slot in out.iter_mut() {
            *slot = self.step_sample_i32();
        }
    }

    /// Fill `out` with interleaved `[L0, R0, L1, R1, ...]` clamped `i16` stereo samples.
    pub fn step_samples_interleaved_i16(&mut self, out: &mut [i16]) {
        for pair in out.chunks_exact_mut(2) {
            let (l, r) = self.step_sample_i16();
            pair[0] = l;
            pair[1] = r;
        }
    }

    /// Fill `out` with interleaved `[L0, R0, L1, R1, ...]` normalized `f32` stereo samples.
    pub fn step_samples_interleaved_f32(&mut self, out: &mut [f32]) {
        for pair in out.chunks_exact_mut(2) {
            let (l, r) = self.step_sample_f32();
            pair[0] = l;
            pair[1] = r;
        }
    }

    /// Advance by `master_cycles` of `clock_hz`, invoking `on_sample` for each generated `(i16, i16)`
    /// stereo sample (`1` sample per `384` master cycles). Returns the number of samples emitted.
    pub fn step_cycles_i16<F: FnMut(i16, i16)>(
        &mut self,
        master_cycles: u32,
        mut on_sample: F,
    ) -> u32 {
        let div = u64::from(RF5C68_CLOCKS_PER_SAMPLE);
        let total = u64::from(self.clock_accum) + u64::from(master_cycles);
        let samples = (total / div) as u32;
        self.clock_accum = (total % div) as u32;
        for _ in 0..samples {
            let (l, r) = self.step_sample_i16();
            on_sample(l, r);
        }
        samples
    }

    /// Advance by `master_cycles` of `clock_hz`, invoking `on_sample` for each generated `(i32, i32)`
    /// unclipped stereo sample (`1` sample per `384` master cycles). Returns the number of samples emitted.
    pub fn step_cycles_i32<F: FnMut(i32, i32)>(
        &mut self,
        master_cycles: u32,
        mut on_sample: F,
    ) -> u32 {
        let div = u64::from(RF5C68_CLOCKS_PER_SAMPLE);
        let total = u64::from(self.clock_accum) + u64::from(master_cycles);
        let samples = (total / div) as u32;
        self.clock_accum = (total % div) as u32;
        for _ in 0..samples {
            let (l, r) = self.step_sample_i32();
            on_sample(l, r);
        }
        samples
    }

    /// Advance by `master_cycles` of `clock_hz`, invoking `on_sample` for each generated `(f32, f32)`
    /// normalized stereo sample. Returns the number of samples emitted.
    pub fn step_cycles_f32<F: FnMut(f32, f32)>(
        &mut self,
        master_cycles: u32,
        mut on_sample: F,
    ) -> u32 {
        let div = u64::from(RF5C68_CLOCKS_PER_SAMPLE);
        let total = u64::from(self.clock_accum) + u64::from(master_cycles);
        let samples = (total / div) as u32;
        self.clock_accum = (total % div) as u32;
        for _ in 0..samples {
            let (l, r) = self.step_sample_f32();
            on_sample(l, r);
        }
        samples
    }

    /// Advance by `master_cycles` of `clock_hz`, updating the internal DAC sample-and-hold latch
    /// without invoking a callback. Returns the number of internal samples stepped.
    pub fn step_cycles_hold(&mut self, master_cycles: u32) -> u32 {
        let div = u64::from(RF5C68_CLOCKS_PER_SAMPLE);
        let total = u64::from(self.clock_accum) + u64::from(master_cycles);
        let samples = (total / div) as u32;
        self.clock_accum = (total % div) as u32;
        for _ in 0..samples {
            let _ = self.step_sample_i32();
        }
        samples
    }

    /// Advance by `ext_cycles` ticks of an external clock at `ext_clock_hz` using exact 128-bit
    /// integer Bresenham arithmetic (zero floating-point drift), invoking `on_sample` for each
    /// generated `(i16, i16)` native sample. Returns the number of native samples emitted.
    pub fn step_external_cycles_i16<F: FnMut(i16, i16)>(
        &mut self,
        ext_cycles: u32,
        ext_clock_hz: u32,
        mut on_sample: F,
    ) -> u32 {
        let denom = u128::from(ext_clock_hz.max(1)) * u128::from(RF5C68_CLOCKS_PER_SAMPLE);
        let total =
            u128::from(self.bresenham_accum) + u128::from(ext_cycles) * u128::from(self.clock_hz);
        let samples = (total / denom) as u32;
        self.bresenham_accum = (total % denom) as u64;
        for _ in 0..samples {
            let (l, r) = self.step_sample_i16();
            on_sample(l, r);
        }
        samples
    }

    /// Advance by `ext_cycles` ticks of an external clock at `ext_clock_hz` using exact integer
    /// Bresenham arithmetic, invoking `on_sample` for each generated `(i32, i32)` unclipped native
    /// sample. Returns the number of native samples emitted.
    pub fn step_external_cycles_i32<F: FnMut(i32, i32)>(
        &mut self,
        ext_cycles: u32,
        ext_clock_hz: u32,
        mut on_sample: F,
    ) -> u32 {
        let denom = u128::from(ext_clock_hz.max(1)) * u128::from(RF5C68_CLOCKS_PER_SAMPLE);
        let total =
            u128::from(self.bresenham_accum) + u128::from(ext_cycles) * u128::from(self.clock_hz);
        let samples = (total / denom) as u32;
        self.bresenham_accum = (total % denom) as u64;
        for _ in 0..samples {
            let (l, r) = self.step_sample_i32();
            on_sample(l, r);
        }
        samples
    }

    /// Advance by `ext_cycles` ticks of an external clock at `ext_clock_hz` using exact integer
    /// Bresenham arithmetic, updating the latched DAC output without a callback.
    pub fn step_external_cycles_hold(&mut self, ext_cycles: u32, ext_clock_hz: u32) -> u32 {
        let denom = u128::from(ext_clock_hz.max(1)) * u128::from(RF5C68_CLOCKS_PER_SAMPLE);
        let total =
            u128::from(self.bresenham_accum) + u128::from(ext_cycles) * u128::from(self.clock_hz);
        let samples = (total / denom) as u32;
        self.bresenham_accum = (total % denom) as u64;
        for _ in 0..samples {
            let _ = self.step_sample_i32();
        }
        samples
    }

    /// Advance by one host audio frame at `host_rate_hz` (e.g. `48_000 Hz` or a YM2612 mixer rate)
    /// using exact integer Bresenham stepping, returning the `(i32, i32)` stereo output.
    ///
    /// - When `0` internal samples elapse on this host tick, returns the held DAC output (ZOH).
    /// - When `1` internal sample elapses, steps once and returns it.
    /// - When `N > 1` internal samples elapse (`host_rate_hz < native_rate`), averages all `N` samples.
    #[inline]
    pub fn step_host_sample_i32(&mut self, host_rate_hz: u32) -> (i32, i32) {
        let denom = u128::from(host_rate_hz.max(1)) * u128::from(RF5C68_CLOCKS_PER_SAMPLE);
        let total = u128::from(self.bresenham_accum) + u128::from(self.clock_hz);
        let samples = (total / denom) as u32;
        self.bresenham_accum = (total % denom) as u64;
        match samples {
            0 => self.last_stereo_i32,
            1 => self.step_sample_i32(),
            n => {
                let mut sum_l = 0i64;
                let mut sum_r = 0i64;
                for _ in 0..n {
                    let (l, r) = self.step_sample_i32();
                    sum_l += i64::from(l);
                    sum_r += i64::from(r);
                }
                ((sum_l / i64::from(n)) as i32, (sum_r / i64::from(n)) as i32)
            }
        }
    }

    /// Advance by one host audio frame at `host_rate_hz` using exact integer Bresenham stepping,
    /// returning the clamped `(i16, i16)` stereo output.
    #[inline]
    pub fn step_host_sample_i16(&mut self, host_rate_hz: u32) -> (i16, i16) {
        let (l, r) = self.step_host_sample_i32(host_rate_hz);
        (self.quantize_i16(l), self.quantize_i16(r))
    }

    /// Advance by one host audio frame at `host_rate_hz` using exact integer Bresenham stepping,
    /// returning normalized `(f32, f32)` stereo output in `[-1.0, 1.0]`.
    #[inline]
    pub fn step_host_sample_f32(&mut self, host_rate_hz: u32) -> (f32, f32) {
        let (l, r) = self.step_host_sample_i16(host_rate_hz);
        (
            (f32::from(l) * (1.0 / 32_768.0)).clamp(-1.0, 1.0),
            (f32::from(r) * (1.0 / 32_768.0)).clamp(-1.0, 1.0),
        )
    }

    // -------------------------------------------------------------------------
    // Deterministic SaveState Snapshots (including 64 KiB Wave RAM)
    // -------------------------------------------------------------------------

    /// Enforce internal state invariants after restoring from an untrusted or external SaveState.
    pub fn sanitize(&mut self) {
        self.clock_hz = self.clock_hz.max(1);
        self.selected_channel &= 0x07;
        self.wave_bank &= 0x0F;
        self.clock_accum %= RF5C68_CLOCKS_PER_SAMPLE;
        for (i, ch) in self.channels.iter_mut().enumerate() {
            ch.addr &= RF5C68_ADDR_MASK;
            ch.enabled = (self.channel_on_off & (1 << i)) == 0;
        }
    }

    /// Capture a complete deterministic [`Rf5c68Snapshot`] (including all `64 KiB` of Wave RAM).
    pub fn save_snapshot(&self) -> Rf5c68Snapshot {
        Rf5c68Snapshot {
            variant: self.variant,
            clock_hz: self.clock_hz,
            dac_10bit: self.dac_10bit,
            ctrl: self.ctrl,
            sound_enabled: self.sound_enabled,
            selected_channel: self.selected_channel,
            wave_bank: self.wave_bank,
            channel_on_off: self.channel_on_off,
            channels: self.channels,
            clock_accum: self.clock_accum,
            bresenham_accum: self.bresenham_accum,
            total_samples: self.total_samples,
            last_stereo_i32: self.last_stereo_i32,
            loop_event_mask: self.loop_event_mask,
            loop_parked_mask: self.loop_parked_mask,
            wave_ram: self.wave_ram.0.to_vec(),
        }
    }

    /// Restore complete chip state bit-exactly from an [`Rf5c68Snapshot`].
    pub fn load_snapshot(&mut self, snap: &Rf5c68Snapshot) {
        self.variant = snap.variant;
        self.clock_hz = snap.clock_hz.max(1);
        self.dac_10bit = snap.dac_10bit;
        self.ctrl = snap.ctrl;
        self.sound_enabled = snap.sound_enabled;
        self.selected_channel = snap.selected_channel & 0x07;
        self.wave_bank = snap.wave_bank & 0x0F;
        self.channel_on_off = snap.channel_on_off;
        self.channels = snap.channels;
        self.clock_accum = snap.clock_accum % RF5C68_CLOCKS_PER_SAMPLE;
        self.bresenham_accum = snap.bresenham_accum;
        self.total_samples = snap.total_samples;
        self.last_stereo_i32 = snap.last_stereo_i32;
        self.loop_event_mask = snap.loop_event_mask;
        self.loop_parked_mask = snap.loop_parked_mask;

        self.wave_ram.0.fill(0);
        let copy_len = snap.wave_ram.len().min(RF5C68_WAVE_RAM_SIZE);
        self.wave_ram.0[..copy_len].copy_from_slice(&snap.wave_ram[..copy_len]);

        self.sanitize();
    }
}
