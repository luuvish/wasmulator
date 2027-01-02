// SPDX-License-Identifier: MIT
//! Clean-room MOS 6581 and MOS 8580 Sound Interface Device (SID) synthesizer core
//! (`wasmulator-sound-sid`).
//!
//! Tier 1 shared audio silicon crate targeting the Commodore 64 (`sys-c64`):
//! - Pure `#![no_std]` (`extern crate alloc`), `#![forbid(unsafe_code)]`, zero `dyn`, and zero
//!   heap allocations in sample-generation hot loops.
//! - Bit-exact fixed-point integer DSP guaranteeing 2D cross-target determinism across native CLI
//!   and `wasm32-unknown-unknown`.
//! - Supports both silicon revisions via [`SidModel`]:
//!   - [`SidModel::Mos6581`]: original NMOS chip with warm nonlinear S-curve analog filter
//!     distortion, strong NMOS combined-waveform pull-down curves, shorter write-only bus decay,
//!     and intrinsic master-volume DC-offset 4-bit digi-sample playback.
//!   - [`SidModel::Mos8580`]: HMOS-II revision with cleaner linear resonant filter response,
//!     brighter combined-waveform curves, longer bus decay, and optional `digi_boost` hardware
//!     mod emulation for 6581-style 4-bit volume-register digi playback.
//! - 3 independent voices (`$00..=$14`): 16-bit frequency, 12-bit PWM, Triangle / Sawtooth /
//!   Pulse / 23-bit maximal-length LFSR Noise (taps 22 & 17), clean-room combined waveforms,
//!   hard sync, ring modulation, `TEST` phase reset & LFSR unlock, combined-waveform noise LFSR
//!   lockup, and authentic 15-bit LFSR ADSR rate counter + exponential decay/release breakpoints
//!   (`0xFF/0x5D/0x36/0x1A/0x0E/0x06/0x00`).
//! - Clean-room analog-modeled multimode State-Variable Filter (`$15..=$18`): 11-bit cutoff `FC`,
//!   4-bit resonance `RES`, per-voice & external routing (`FILT1..3`, `FILTEX`), simultaneous
//!   `LP`/`BP`/`HP` mode mixing, `3OFF`, and 4-bit master volume `VOL`.
//! - Read-only registers & bus decay (`$19..=$1F`): `POTX`, `POTY` (Commodore 1351 mouse &
//!   paddles), live Voice 3 `OSC3` & `ENV3`, and decaying write-only data bus latch on
//!   `$00..=$18` and `$1D..=$1F`.
//! - Exact PAL (`985,248 Hz`) and NTSC (`1,022,727 Hz`) cycle stepping, zero-allocation
//!   boxcar-averaged Bresenham host-rate decimation, and deterministic `serde` SaveState
//!   ([`SidSnapshot`]).

#![no_std]
#![forbid(unsafe_code)]

extern crate alloc;
#[cfg(feature = "std")]
extern crate std;

mod filter;
mod voice;

#[cfg(test)]
mod tests;

#[cfg(feature = "serde")]
use serde::{Deserialize, Serialize};

pub use filter::{
    cutoff_hz_for_model, SidFilter, SidFilterSnapshot, CUTOFF_HZ_6581, CUTOFF_HZ_8580,
};
pub use voice::{
    EnvelopeState, SidVoice, SidVoiceSnapshot, ADSR_EXPONENTIAL_PERIODS,
    ADSR_EXPONENTIAL_THRESHOLDS, ADSR_RATE_LFSR_RESET, ADSR_RATE_LFSR_TARGETS, ADSR_RATE_PERIODS,
    SID_NOISE_LFSR_MASK, SID_NOISE_LFSR_SEED, SID_PHASE_MASK, SID_PHASE_MSB_MASK,
    SID_PHASE_NOISE_CLK_MASK, SID_WAVE_DECAY_6581, SID_WAVE_DECAY_8580,
};

/// Standard PAL Commodore 64 (6569 VIC-II) Φ2 clock frequency in Hz (`985,248 Hz`).
pub const SID_PAL_CLOCK_HZ: u32 = 985_248;

/// Standard NTSC Commodore 64 (6567R8 VIC-II) Φ2 clock frequency in Hz (`1,022,727 Hz`).
pub const SID_NTSC_CLOCK_HZ: u32 = 1_022_727;

/// Number of independent synthesizer voices on the SID (`3`).
pub const SID_VOICE_COUNT: usize = 3;

/// Number of address-decoded register slots in the SID window (`32`, `$00..=$1F`).
pub const SID_REG_COUNT: usize = 32;

/// Write-only data bus decay duration on MOS 6581 in Φ2 clock cycles (`8,192` cycles ≈ 8.3 ms).
pub const SID_BUS_DECAY_6581: u32 = 0x2000;

/// Write-only data bus decay duration on MOS 8580 in Φ2 clock cycles (`663,552` cycles ≈ 673 ms).
pub const SID_BUS_DECAY_8580: u32 = 0xA2000;

/// Upper bound for `host_bresenham_accum` enforced by [`Sid::sanitize`].
const MAX_HOST_BRESENHAM_ACCUM: u64 = 1_000_000;

/// Hard per-call cycle cap in [`Sid::step_host_sample_i16`] preventing runaway bursts on malformed state.
const MAX_HOST_SAMPLE_CYCLES: u32 = 1_048_576;

/// Intrinsic MOS 6581 mixer DC offset entering the 4-bit master volume stage, responsible for
/// authentic `$D418` 4-bit digi-sample playback.
const MIXER_DC_OFFSET_6581: i32 = 16_384;

/// Optional MOS 8580 `EXT IN` resistor-mod DC offset (`digi_boost == true`) restoring loud
/// 4-bit `$D418` digi-sample playback on 8580 silicon.
const DIGI_BOOST_8580_OFFSET: i32 = 16_384;

/// Fractional bits for the hardware AC-coupling output DC-blocking high-pass filter (`~9.6 Hz`).
const DC_BLOCKER_SHIFT: u32 = 14;
const DC_BLOCKER_DIV: i64 = 1 << DC_BLOCKER_SHIFT;

/// Canonical MOS 6581 / MOS 8580 register offsets (`$00..=$1C`) and control bitfields.
pub mod reg {
    // Voice 1 registers (`$00..=$06`)
    pub const V1_FREQ_LO: u8 = 0x00;
    pub const V1_FREQ_HI: u8 = 0x01;
    pub const V1_PW_LO: u8 = 0x02;
    pub const V1_PW_HI: u8 = 0x03;
    pub const V1_CTRL: u8 = 0x04;
    pub const V1_AD: u8 = 0x05;
    pub const V1_SR: u8 = 0x06;

    // Voice 2 registers (`$07..=$0D`)
    pub const V2_FREQ_LO: u8 = 0x07;
    pub const V2_FREQ_HI: u8 = 0x08;
    pub const V2_PW_LO: u8 = 0x09;
    pub const V2_PW_HI: u8 = 0x0A;
    pub const V2_CTRL: u8 = 0x0B;
    pub const V2_AD: u8 = 0x0C;
    pub const V2_SR: u8 = 0x0D;

    // Voice 3 registers (`$0E..=$14`)
    pub const V3_FREQ_LO: u8 = 0x0E;
    pub const V3_FREQ_HI: u8 = 0x0F;
    pub const V3_PW_LO: u8 = 0x10;
    pub const V3_PW_HI: u8 = 0x11;
    pub const V3_CTRL: u8 = 0x12;
    pub const V3_AD: u8 = 0x13;
    pub const V3_SR: u8 = 0x14;

    // Filter & master volume registers (`$15..=$18`)
    /// Filter cutoff low 3 bits (`bits 2..=0`, write-only).
    pub const FC_LO: u8 = 0x15;
    /// Filter cutoff high 8 bits (`bits 7..=0`, write-only).
    pub const FC_HI: u8 = 0x16;
    /// Filter resonance (`bits 7..=4`) and routing (`FILTEX|FILT3|FILT2|FILT1`, write-only).
    pub const RES_FILT: u8 = 0x17;
    /// Filter mode (`3OFF|HP|BP|LP`, `bits 7..=4`) and master volume (`VOL`, `bits 3..=0`).
    pub const MODE_VOL: u8 = 0x18;

    // Read-only registers (`$19..=$1C`)
    /// Potentiometer / 1351 mouse X A/D value (read-only).
    pub const POTX: u8 = 0x19;
    /// Potentiometer / 1351 mouse Y A/D value (read-only).
    pub const POTY: u8 = 0x1A;
    /// Voice 3 live oscillator upper 8 bits (read-only).
    pub const OSC3: u8 = 0x1B;
    /// Voice 3 live ADSR envelope level (read-only).
    pub const ENV3: u8 = 0x1C;

    // Voice control register bits (`CTRL`)
    /// Bit 0 (`0x01`): Envelope gate (`0 -> 1` Attack, `1 -> 0` Release).
    pub const CTRL_GATE: u8 = 0x01;
    /// Bit 1 (`0x02`): Hard sync to modulating voice (`V1<-V3`, `V2<-V1`, `V3<-V2`).
    pub const CTRL_SYNC: u8 = 0x02;
    /// Bit 2 (`0x04`): Ring modulation (XOR triangle MSB with modulating voice MSB).
    pub const CTRL_RING: u8 = 0x04;
    /// Bit 3 (`0x08`): Test bit (resets/holds phase at 0, forces pulse high, unlocks LFSR).
    pub const CTRL_TEST: u8 = 0x08;
    /// Bit 4 (`0x10`): Triangle waveform enable.
    pub const CTRL_TRI: u8 = 0x10;
    /// Bit 5 (`0x20`): Sawtooth waveform enable.
    pub const CTRL_SAW: u8 = 0x20;
    /// Bit 6 (`0x40`): Variable-width Pulse waveform enable.
    pub const CTRL_PULSE: u8 = 0x40;
    /// Bit 7 (`0x80`): 23-bit LFSR Noise waveform enable.
    pub const CTRL_NOISE: u8 = 0x80;

    // Filter routing bits (`RES_FILT`, `$17`)
    /// Bit 0 (`0x01`): Route Voice 1 through filter.
    pub const FILT1: u8 = 0x01;
    /// Bit 1 (`0x02`): Route Voice 2 through filter.
    pub const FILT2: u8 = 0x02;
    /// Bit 2 (`0x04`): Route Voice 3 through filter.
    pub const FILT3: u8 = 0x04;
    /// Bit 3 (`0x08`): Route external audio input (`EXT IN`) through filter.
    pub const FILTEX: u8 = 0x08;

    // Filter mode & voice-3 mute bits (`MODE_VOL`, `$18`)
    /// Bit 4 (`0x10`): Enable Low-Pass filter output.
    pub const FILTER_LP: u8 = 0x10;
    /// Bit 5 (`0x20`): Enable Band-Pass filter output.
    pub const FILTER_BP: u8 = 0x20;
    /// Bit 6 (`0x40`): Enable High-Pass filter output.
    pub const FILTER_HP: u8 = 0x40;
    /// Bit 7 (`0x80`): Disconnect Voice 3 from direct (unfiltered) audio mix.
    pub const VOICE3_OFF: u8 = 0x80;

    /// Compute register offset `voice * 7 + field` for `voice` in `0..3` and `field` in `0..7`.
    #[inline]
    pub const fn voice_reg(voice: usize, field: u8) -> u8 {
        ((voice % 3) as u8) * 7 + (field % 7)
    }
}

/// Hardware silicon revision of the MOS Sound Interface Device (SID).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub enum SidModel {
    /// Original NMOS MOS 6581 (1982): nonlinear warm analog filter S-curve, stronger NMOS
    /// combined-waveform pull-down, intrinsic `$D418` DC-offset digi playback, shorter bus decay.
    #[default]
    Mos6581,
    /// Revised HMOS-II MOS 8580 (1987, C64C): cleaner linear filter cutoff & tighter resonance,
    /// brighter combined waveforms, negligible stock `$D418` DC click (optional `digi_boost`),
    /// longer bus decay.
    Mos8580,
}

impl SidModel {
    /// Write-only data bus decay time in Φ2 clock cycles for this silicon revision.
    #[inline]
    pub const fn bus_decay_cycles(self) -> u32 {
        match self {
            Self::Mos6581 => SID_BUS_DECAY_6581,
            Self::Mos8580 => SID_BUS_DECAY_8580,
        }
    }
}

/// Complete deterministic SaveState snapshot of [`Sid`].
///
/// Captures all voice phases, 23-bit noise LFSRs, ADSR rate/exponential counters & states,
/// multimode SVF integrator states, output AC-coupling state, write-only bus decay latch,
/// Bresenham/decimation accumulators, and chip model configuration.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct SidSnapshot {
    pub model: SidModel,
    pub digi_boost: bool,
    pub clock_hz: u32,
    pub voices: [SidVoiceSnapshot; SID_VOICE_COUNT],
    pub filter: SidFilterSnapshot,
    pub pot_x: u8,
    pub pot_y: u8,
    pub ext_in: i16,
    pub bus_value: u8,
    pub bus_decay_counter: u32,
    pub dc_blocker_q14: i64,
    pub last_sample_i32: i32,
    pub bresenham_accum: u64,
    pub decim_sum: i64,
    pub decim_count: u32,
    pub host_bresenham_accum: u64,
    pub total_cycles: u64,
}

/// Clean-room MOS 6581 / MOS 8580 Sound Interface Device (SID) chip state.
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct Sid {
    model: SidModel,
    /// Optional 8580 hardware resistor mod injecting DC bias on `EXT IN` for loud 4-bit digis.
    digi_boost: bool,
    /// Φ2 master clock frequency in Hz (`985_248` PAL or `1_022_727` NTSC).
    clock_hz: u32,
    /// Three independent oscillator + ADSR voices (`0..3`).
    voices: [SidVoice; SID_VOICE_COUNT],
    /// Analog-modeled multimode State-Variable Filter & master volume (`$15..=$18`).
    filter: SidFilter,
    /// Latched potentiometer / 1351 mouse X value (`$19`, read-only).
    pot_x: u8,
    /// Latched potentiometer / 1351 mouse Y value (`$1A`, read-only).
    pot_y: u8,
    /// External audio input sample fed into `EXT IN` (pin 26).
    ext_in: i16,
    /// Decaying write-only data bus latch returned on reads of `$00..=$18` and `$1D..=$1F`.
    bus_value: u8,
    /// Remaining Φ2 cycles before `bus_value` decays to `0x00`.
    bus_decay_counter: u32,
    /// Output AC-coupling high-pass capacitor state (`~9.6 Hz` at PAL) in Q14 fixed-point.
    dc_blocker_q14: i64,
    /// Latest unclipped signed 32-bit mono audio sample produced by [`Self::step_cycle`].
    last_sample_i32: i32,
    /// Cycle-driven Bresenham remainder accumulator for [`Self::step_cycles_to_rate_i16`].
    bresenham_accum: u64,
    /// Boxcar decimation sample sum for [`Self::step_cycles_to_rate_i16`].
    decim_sum: i64,
    /// Boxcar decimation sample count for [`Self::step_cycles_to_rate_i16`].
    decim_count: u32,
    /// Host-pull Bresenham remainder accumulator for [`Self::step_host_sample_i16`].
    host_bresenham_accum: u64,
    /// Total Φ2 clock cycles elapsed since construction or [`Self::reset`].
    total_cycles: u64,
}

impl Default for Sid {
    fn default() -> Self {
        Self::new_6581_pal()
    }
}

impl Sid {
    /// Construct a new SID instance with `model` clocked at `clock_hz`.
    pub const fn new(model: SidModel, clock_hz: u32) -> Self {
        let clk = if clock_hz == 0 { 1 } else { clock_hz };
        Self {
            model,
            digi_boost: false,
            clock_hz: clk,
            voices: [SidVoice::new(); SID_VOICE_COUNT],
            filter: SidFilter::new(model, clk),
            pot_x: 0xFF,
            pot_y: 0xFF,
            ext_in: 0,
            bus_value: 0,
            bus_decay_counter: 0,
            dc_blocker_q14: 0,
            last_sample_i32: 0,
            bresenham_accum: 0,
            decim_sum: 0,
            decim_count: 0,
            host_bresenham_accum: 0,
            total_cycles: 0,
        }
    }

    /// Construct a PAL (`985,248 Hz`) SID of the given `model`.
    #[inline]
    pub const fn new_pal(model: SidModel) -> Self {
        Self::new(model, SID_PAL_CLOCK_HZ)
    }

    /// Construct an NTSC (`1,022,727 Hz`) SID of the given `model`.
    #[inline]
    pub const fn new_ntsc(model: SidModel) -> Self {
        Self::new(model, SID_NTSC_CLOCK_HZ)
    }

    /// Construct a PAL MOS 6581 SID (`985,248 Hz`).
    #[inline]
    pub const fn new_6581_pal() -> Self {
        Self::new_pal(SidModel::Mos6581)
    }

    /// Construct an NTSC MOS 6581 SID (`1,022,727 Hz`).
    #[inline]
    pub const fn new_6581_ntsc() -> Self {
        Self::new_ntsc(SidModel::Mos6581)
    }

    /// Construct a PAL MOS 8580 SID (`985,248 Hz`).
    #[inline]
    pub const fn new_8580_pal() -> Self {
        Self::new_pal(SidModel::Mos8580)
    }

    /// Construct an NTSC MOS 8580 SID (`1,022,727 Hz`).
    #[inline]
    pub const fn new_8580_ntsc() -> Self {
        Self::new_ntsc(SidModel::Mos8580)
    }

    /// Builder helper enabling or disabling optional MOS 8580 `digi_boost` sample playback.
    #[inline]
    pub const fn with_digi_boost(mut self, enabled: bool) -> Self {
        self.digi_boost = enabled;
        self
    }

    /// Full power-on reset preserving `model`, `clock_hz`, and `digi_boost`.
    pub fn reset(&mut self) {
        for v in &mut self.voices {
            v.reset();
        }
        self.filter.reset(self.model, self.clock_hz);
        self.pot_x = 0xFF;
        self.pot_y = 0xFF;
        self.ext_in = 0;
        self.bus_value = 0;
        self.bus_decay_counter = 0;
        self.dc_blocker_q14 = 0;
        self.last_sample_i32 = 0;
        self.bresenham_accum = 0;
        self.decim_sum = 0;
        self.decim_count = 0;
        self.host_bresenham_accum = 0;
        self.total_cycles = 0;
    }

    // -------------------------------------------------------------------------
    // Configuration & Inspection Getters / Setters
    // -------------------------------------------------------------------------

    /// Active silicon revision ([`SidModel::Mos6581`] or [`SidModel::Mos8580`]).
    #[inline]
    pub const fn model(&self) -> SidModel {
        self.model
    }

    /// Switch silicon revision and immediately recompute filter cutoff coefficients.
    #[inline]
    pub fn set_model(&mut self, model: SidModel) {
        self.model = model;
        self.filter.update_coefficients(self.model, self.clock_hz);
    }

    /// Return whether optional MOS 8580 `digi_boost` is enabled.
    #[inline]
    pub const fn digi_boost(&self) -> bool {
        self.digi_boost
    }

    /// Enable or disable optional MOS 8580 `digi_boost` (`EXT IN` DC bias for 4-bit digis).
    #[inline]
    pub fn set_digi_boost(&mut self, enabled: bool) {
        self.digi_boost = enabled;
    }

    /// Configured Φ2 clock frequency in Hz.
    #[inline]
    pub const fn clock_hz(&self) -> u32 {
        self.clock_hz
    }

    /// Set Φ2 clock frequency in Hz (clamped `>= 1`) and recompute filter coefficients.
    #[inline]
    pub fn set_clock_hz(&mut self, clock_hz: u32) {
        self.clock_hz = clock_hz.max(1);
        self.filter.update_coefficients(self.model, self.clock_hz);
    }

    /// Set the read-only `$19` (`POTX`) value (for Commodore 1351 proportional mouse & paddles).
    #[inline]
    pub fn set_pot_x(&mut self, val: u8) {
        self.pot_x = val;
    }

    /// Read the currently configured `$19` (`POTX`) value.
    #[inline]
    pub const fn pot_x(&self) -> u8 {
        self.pot_x
    }

    /// Set the read-only `$1A` (`POTY`) value (for Commodore 1351 proportional mouse & paddles).
    #[inline]
    pub fn set_pot_y(&mut self, val: u8) {
        self.pot_y = val;
    }

    /// Read the currently configured `$1A` (`POTY`) value.
    #[inline]
    pub const fn pot_y(&self) -> u8 {
        self.pot_y
    }

    /// Set external audio input (`EXT IN`, pin 26) sample (`-32768..=+32767`).
    #[inline]
    pub fn set_ext_in(&mut self, sample: i16) {
        self.ext_in = sample;
    }

    /// Current external audio input (`EXT IN`) sample.
    #[inline]
    pub const fn ext_in(&self) -> i16 {
        self.ext_in
    }

    /// Live Voice 3 oscillator upper 8 bits (`$1B`, `OSC3`), honoring MOS 8580's 1-cycle
    /// waveform output pipeline delay relative to MOS 6581.
    #[inline]
    pub const fn osc3(&self) -> u8 {
        match self.model {
            SidModel::Mos6581 => self.voices[2].osc_upper8(),
            SidModel::Mos8580 => self.voices[2].prev_osc_upper8(),
        }
    }

    /// Live Voice 3 envelope counter (`$1C`, `ENV3`).
    #[inline]
    pub const fn env3(&self) -> u8 {
        self.voices[2].env_counter()
    }

    /// Current write-only data bus decay latch byte.
    #[inline]
    pub const fn bus_value(&self) -> u8 {
        self.bus_value
    }

    /// Remaining Φ2 clock cycles before [`Self::bus_value`] decays to `0x00`.
    #[inline]
    pub const fn bus_decay_counter(&self) -> u32 {
        self.bus_decay_counter
    }

    /// Total Φ2 cycles stepped since construction or [`Self::reset`].
    #[inline]
    pub const fn total_cycles(&self) -> u64 {
        self.total_cycles
    }

    /// Borrow voice `index` (`0..3`) for inspection / TUI scope display.
    #[inline]
    pub const fn voice(&self, index: usize) -> Option<&SidVoice> {
        if index < SID_VOICE_COUNT {
            Some(&self.voices[index])
        } else {
            None
        }
    }

    /// Borrow all 3 voices (`[Voice 1, Voice 2, Voice 3]`).
    #[inline]
    pub const fn voices(&self) -> &[SidVoice; SID_VOICE_COUNT] {
        &self.voices
    }

    /// Borrow the multimode State-Variable Filter state.
    #[inline]
    pub const fn filter(&self) -> &SidFilter {
        &self.filter
    }

    // -------------------------------------------------------------------------
    // Memory-Mapped Register Bus (`$D400..=$D41F`, 5-bit address `addr & 0x1F`)
    // -------------------------------------------------------------------------

    /// Side-effect-free read / peek of a SID register (`addr & 0x1F`).
    ///
    /// - `$19` (`POTX`): configured X potentiometer / 1351 mouse register
    /// - `$1A` (`POTY`): configured Y potentiometer / 1351 mouse register
    /// - `$1B` (`OSC3`): live upper 8 bits of Voice 3's 12-bit waveform output (1-cycle delayed on 8580)
    /// - `$1C` (`ENV3`): live 8-bit ADSR envelope level of Voice 3
    /// - `$00..=$18` (write-only) and `$1D..=$1F` (unmapped): decaying last bus byte
    ///
    /// For live CPU bus reads with authentic internal data-bus refresh on `$19..=$1C`, use
    /// [`Sid::read_mut`].
    #[inline]
    pub const fn read(&self, addr: u8) -> u8 {
        match addr & 0x1F {
            reg::POTX => self.pot_x,
            reg::POTY => self.pot_y,
            reg::OSC3 => self.osc3(),
            reg::ENV3 => self.voices[2].env_counter(),
            _ => self.bus_value,
        }
    }

    /// Live CPU read of a SID register (`addr & 0x1F`) with authentic data-bus decay refresh.
    ///
    /// Reading `$19..=$1C` (`POTX`/`POTY`/`OSC3`/`ENV3`) drives the returned byte onto the
    /// internal SID data bus, refreshing `bus_value` and `bus_decay_counter`. Reading write-only
    /// (`$00..=$18`) or unmapped (`$1D..=$1F`) registers returns the currently decaying
    /// `bus_value` without refreshing the decay counter.
    #[inline]
    pub fn read_mut(&mut self, addr: u8) -> u8 {
        let offset = addr & 0x1F;
        match offset {
            reg::POTX | reg::POTY | reg::OSC3 | reg::ENV3 => {
                let val = self.read(offset);
                self.bus_value = val;
                self.bus_decay_counter = self.model.bus_decay_cycles();
                val
            }
            _ => self.bus_value,
        }
    }

    /// Write a SID register (`addr & 0x1F`).
    ///
    /// Every write refreshes the internal data bus decay latch (`bus_value` and
    /// `bus_decay_counter`), including writes to read-only (`$19..=$1C`) and unmapped
    /// (`$1D..=$1F`) addresses.
    pub fn write(&mut self, addr: u8, val: u8) {
        self.bus_value = val;
        self.bus_decay_counter = self.model.bus_decay_cycles();

        let offset = addr & 0x1F;
        match offset {
            0x00..=0x14 => {
                let voice_idx = usize::from(offset / 7);
                let field = offset % 7;
                let model = self.model;
                let voice = &mut self.voices[voice_idx];
                match field {
                    0 => voice.write_freq_lo(val),
                    1 => voice.write_freq_hi(val),
                    2 => voice.write_pw_lo(val),
                    3 => voice.write_pw_hi(val),
                    4 => voice.write_control(val, model),
                    5 => voice.write_ad(val),
                    6 => voice.write_sr(val),
                    _ => unreachable!("offset % 7 is strictly 0..=6"),
                }
            }
            reg::FC_LO => self.filter.write_fc_lo(val, self.model, self.clock_hz),
            reg::FC_HI => self.filter.write_fc_hi(val, self.model, self.clock_hz),
            reg::RES_FILT => self.filter.write_res_filt(val),
            reg::MODE_VOL => self.filter.write_mode_vol(val),
            _ => {
                // `$19..=$1F` are read-only / unmapped; bus decay latch already updated above.
            }
        }
    }

    // -------------------------------------------------------------------------
    // Exact Cycle-by-Cycle Stepping & Audio Output
    // -------------------------------------------------------------------------

    #[inline]
    const fn clamp_i16(sample: i32) -> i16 {
        if sample < i16::MIN as i32 {
            i16::MIN
        } else if sample > i16::MAX as i32 {
            i16::MAX
        } else {
            sample as i16
        }
    }

    #[inline]
    fn i16_to_f32(sample: i16) -> f32 {
        (f32::from(sample) * (1.0 / 32_768.0)).clamp(-1.0, 1.0)
    }

    /// Advance the entire SID (3 voices, hard sync, noise LFSRs, ADSRs, multimode SVF,
    /// master volume, AC-coupling capacitor, and bus decay latch) by **one exact Φ2 clock cycle**.
    ///
    /// Zero heap allocations and zero dynamic dispatch.
    #[inline]
    pub fn step_cycle(&mut self) {
        self.total_cycles = self.total_cycles.wrapping_add(1);

        // 1. Decay the write-only data bus latch.
        if self.bus_decay_counter > 0 {
            self.bus_decay_counter -= 1;
            if self.bus_decay_counter == 0 {
                self.bus_value = 0;
            }
        }

        // 2. Step all 3 oscillators simultaneously and capture phase MSB rising edges.
        let msb_rise_0 = self.voices[0].step_oscillator();
        let msb_rise_1 = self.voices[1].step_oscillator();
        let msb_rise_2 = self.voices[2].step_oscillator();

        // 3. Apply cyclic hard sync (`V1 <- V3`, `V2 <- V1`, `V3 <- V2`).
        self.voices[0].apply_hard_sync(msb_rise_2);
        self.voices[1].apply_hard_sync(msb_rise_0);
        self.voices[2].apply_hard_sync(msb_rise_1);

        // 4. Step all 3 ADSR envelope generators.
        self.voices[0].step_envelope();
        self.voices[1].step_envelope();
        self.voices[2].step_envelope();

        // 5. Evaluate waveforms (including ring mod from modulating voice) and envelope scaling.
        let phase_0 = self.voices[0].phase();
        let phase_1 = self.voices[1].phase();
        let phase_2 = self.voices[2].phase();
        let v0 = self.voices[0].evaluate_output(phase_2, self.model);
        let v1 = self.voices[1].evaluate_output(phase_0, self.model);
        let v2 = self.voices[2].evaluate_output(phase_1, self.model);

        // 6. Route voices and external input into filtered vs unfiltered mixer buses.
        let res_filt = self.filter.res_filt();
        let mode_vol = self.filter.mode_vol();

        let mut filtered_in: i32 = 0;
        let mut unfiltered_in: i32 = 0;

        if (res_filt & reg::FILT1) != 0 {
            filtered_in += v0;
        } else {
            unfiltered_in += v0;
        }

        if (res_filt & reg::FILT2) != 0 {
            filtered_in += v1;
        } else {
            unfiltered_in += v1;
        }

        if (res_filt & reg::FILT3) != 0 {
            filtered_in += v2;
        } else if (mode_vol & reg::VOICE3_OFF) == 0 {
            // `3OFF` disconnects Voice 3 from the direct unfiltered path only.
            unfiltered_in += v2;
        }

        let ext_bias = if matches!(self.model, SidModel::Mos8580) && self.digi_boost {
            DIGI_BOOST_8580_OFFSET
        } else {
            0
        };
        let ext_total = i32::from(self.ext_in) + ext_bias;
        if (res_filt & reg::FILTEX) != 0 {
            filtered_in += ext_total;
        } else {
            unfiltered_in += ext_total;
        }

        // 7. Step analog-modeled multimode State-Variable Filter.
        let filter_out = self.filter.step_cycle(filtered_in, self.model);

        // 8. Sum unfiltered + filtered + model mixer DC bias (6581 digi-click offset).
        let model_dc_offset = match self.model {
            SidModel::Mos6581 => MIXER_DC_OFFSET_6581,
            SidModel::Mos8580 => 0,
        };
        let mixer_in = unfiltered_in + filter_out + model_dc_offset;

        // 9. Apply 4-bit master volume DAC (`VOL`, 0..=15).
        let vol = i64::from(mode_vol & 0x0F);
        let raw_scaled = ((i64::from(mixer_in) * vol * 5) >> 8) as i32;

        // 10. Apply ~9.6 Hz hardware AC-coupling output DC-blocking high-pass filter.
        let x_q14 = i64::from(raw_scaled) << DC_BLOCKER_SHIFT;
        let y_q14 = x_q14 - self.dc_blocker_q14;
        self.dc_blocker_q14 += y_q14 / DC_BLOCKER_DIV;
        self.last_sample_i32 = (y_q14 / DC_BLOCKER_DIV) as i32;
    }

    /// Model-specialized register-resident batch stepper advancing `cycles` exact Φ2 cycles
    /// and accumulating `sum` of each cycle's `last_sample_i32`.
    #[inline]
    fn step_batch_sum<const IS_6581: bool>(&mut self, cycles: u32) -> i64 {
        if cycles == 0 {
            return 0;
        }

        // Advance cycle counter & bus decay latch in O(1) (neither affects audio synthesis).
        self.total_cycles = self.total_cycles.wrapping_add(u64::from(cycles));
        if self.bus_decay_counter > 0 {
            if cycles >= self.bus_decay_counter {
                self.bus_decay_counter = 0;
                self.bus_value = 0;
            } else {
                self.bus_decay_counter -= cycles;
            }
        }

        let model = if IS_6581 {
            SidModel::Mos6581
        } else {
            SidModel::Mos8580
        };
        let res_filt = self.filter.res_filt();
        let mode_vol = self.filter.mode_vol();
        let filt1 = (res_filt & reg::FILT1) != 0;
        let filt2 = (res_filt & reg::FILT2) != 0;
        let filt3 = (res_filt & reg::FILT3) != 0;
        let v3_direct = !filt3 && (mode_vol & reg::VOICE3_OFF) == 0;

        let ext_bias = if !IS_6581 && self.digi_boost {
            DIGI_BOOST_8580_OFFSET
        } else {
            0
        };
        let ext_total = i32::from(self.ext_in) + ext_bias;
        let ext_filtered = if (res_filt & reg::FILTEX) != 0 {
            ext_total
        } else {
            0
        };
        let ext_unfiltered = if (res_filt & reg::FILTEX) == 0 {
            ext_total
        } else {
            0
        };
        let model_dc_offset = if IS_6581 { MIXER_DC_OFFSET_6581 } else { 0 };
        let base_unfiltered = ext_unfiltered + model_dc_offset;
        let vol = i64::from(mode_vol & 0x0F);

        let damp = self.filter.damping_q12::<IS_6581>();
        let w0_base = i64::from(self.filter.w0_q20());
        let (mut vlp, mut vbp, mut vhp) = self.filter.states();
        let mut dc_blocker_q14 = self.dc_blocker_q14;
        let mut last_sample = self.last_sample_i32;

        let [v0, v1, v2] = &mut self.voices;
        let any_sync = v0.sync() || v1.sync() || v2.sync();
        let mut t0 = v0.current_rate_target();
        let mut t1 = v1.current_rate_target();
        let mut t2 = v2.current_rate_target();

        let mut sum = 0i64;
        for _ in 0..cycles {
            let msb0 = v0.step_oscillator();
            let msb1 = v1.step_oscillator();
            let msb2 = v2.step_oscillator();
            if any_sync {
                v0.apply_hard_sync(msb2);
                v1.apply_hard_sync(msb0);
                v2.apply_hard_sync(msb1);
            }

            v0.step_envelope_with_target(&mut t0);
            v1.step_envelope_with_target(&mut t1);
            v2.step_envelope_with_target(&mut t2);

            let p0 = v0.phase();
            let p1 = v1.phase();
            let p2 = v2.phase();
            let o0 = v0.evaluate_output(p2, model);
            let o1 = v1.evaluate_output(p0, model);
            let o2 = v2.evaluate_output(p1, model);

            let mut filtered_in = ext_filtered;
            let mut unfiltered_in = base_unfiltered;
            if filt1 {
                filtered_in += o0;
            } else {
                unfiltered_in += o0;
            }
            if filt2 {
                filtered_in += o1;
            } else {
                unfiltered_in += o1;
            }
            if filt3 {
                filtered_in += o2;
            } else if v3_direct {
                unfiltered_in += o2;
            }

            let filter_out = SidFilter::step_regs::<IS_6581>(
                filtered_in,
                damp,
                w0_base,
                mode_vol,
                &mut vlp,
                &mut vbp,
                &mut vhp,
            );

            let mixer_in = unfiltered_in + filter_out;
            let raw_scaled = ((i64::from(mixer_in) * vol * 5) >> 8) as i32;
            let x_q14 = i64::from(raw_scaled) << DC_BLOCKER_SHIFT;
            let y_q14 = x_q14 - dc_blocker_q14;
            let dy = y_q14 / DC_BLOCKER_DIV;
            dc_blocker_q14 += dy;
            last_sample = dy as i32;
            sum += i64::from(last_sample);
        }

        self.filter.set_states(vlp, vbp, vhp);
        self.dc_blocker_q14 = dc_blocker_q14;
        self.last_sample_i32 = last_sample;
        sum
    }

    /// Model-specialized Bresenham boxcar-decimating batch loop delegating each sample interval
    /// to [`Self::step_batch_sum`] so the hot loop stays compact and free of register spills.
    fn step_cycles_to_rate_i16_inner<const IS_6581: bool, F: FnMut(i16)>(
        &mut self,
        cycles: u32,
        output_rate_hz: u32,
        mut on_sample: F,
    ) -> u32 {
        if cycles == 0 {
            return 0;
        }
        let clk = u64::from(self.clock_hz.max(1));
        let rate = u64::from(output_rate_hz.max(1));
        let mut emitted = 0u32;

        if rate > clk {
            for _ in 0..cycles {
                let s = self.step_batch_sum::<IS_6581>(1);
                self.decim_sum += s;
                self.decim_count = self.decim_count.wrapping_add(1);
                self.bresenham_accum = self.bresenham_accum.wrapping_add(rate);
                if self.bresenham_accum >= clk {
                    let avg = if self.decim_count > 0 {
                        (self.decim_sum / i64::from(self.decim_count)) as i32
                    } else {
                        self.last_sample_i32
                    };
                    let sample = Self::clamp_i16(avg);
                    self.decim_sum = 0;
                    self.decim_count = 0;
                    while self.bresenham_accum >= clk {
                        self.bresenham_accum -= clk;
                        on_sample(sample);
                        emitted = emitted.wrapping_add(1);
                    }
                }
            }
            return emitted;
        }

        let mut remaining = cycles;
        while remaining > 0 {
            let steps_to_emit = if self.bresenham_accum >= clk {
                1u32
            } else {
                let need = clk - self.bresenham_accum;
                need.div_ceil(rate) as u32
            };
            let chunk = remaining.min(steps_to_emit.max(1));
            let chunk_sum = self.step_batch_sum::<IS_6581>(chunk);
            self.decim_sum += chunk_sum;
            self.decim_count = self.decim_count.wrapping_add(chunk);
            self.bresenham_accum = self.bresenham_accum.wrapping_add(u64::from(chunk) * rate);
            remaining -= chunk;

            if self.bresenham_accum >= clk {
                let avg = match self.decim_count {
                    0 => self.last_sample_i32,
                    10 => (self.decim_sum / 10) as i32,
                    11 => (self.decim_sum / 11) as i32,
                    20 => (self.decim_sum / 20) as i32,
                    21 => (self.decim_sum / 21) as i32,
                    c => (self.decim_sum / i64::from(c)) as i32,
                };
                let sample = Self::clamp_i16(avg);
                self.decim_sum = 0;
                self.decim_count = 0;
                while self.bresenham_accum >= clk {
                    self.bresenham_accum -= clk;
                    on_sample(sample);
                    emitted = emitted.wrapping_add(1);
                }
            }
        }

        emitted
    }

    /// Advance the SID by `cycles` exact Φ2 clock cycles.
    #[inline]
    pub fn step_cycles(&mut self, cycles: u32) {
        if cycles == 1 {
            self.step_cycle();
            return;
        }
        match self.model {
            SidModel::Mos6581 => {
                let _ = self.step_batch_sum::<true>(cycles);
            }
            SidModel::Mos8580 => {
                let _ = self.step_batch_sum::<false>(cycles);
            }
        }
    }

    /// Latest unclipped signed 32-bit mono audio sample without advancing clocks.
    #[inline]
    pub const fn sample_i32(&self) -> i32 {
        self.last_sample_i32
    }

    /// Latest clamped signed 16-bit mono audio sample without advancing clocks.
    #[inline]
    pub const fn sample_i16(&self) -> i16 {
        Self::clamp_i16(self.last_sample_i32)
    }

    /// Latest normalized `f32` mono audio sample in `[-1.0, 1.0]` without advancing clocks.
    #[inline]
    pub fn sample_f32(&self) -> f32 {
        Self::i16_to_f32(self.sample_i16())
    }

    /// Advance by one Φ2 cycle and return the resulting clamped `i16` sample.
    #[inline]
    pub fn step_cycle_i16(&mut self) -> i16 {
        self.step_cycle();
        self.sample_i16()
    }

    /// Advance by one Φ2 cycle and return the resulting normalized `f32` sample.
    #[inline]
    pub fn step_cycle_f32(&mut self) -> f32 {
        self.step_cycle();
        self.sample_f32()
    }

    /// Advance by `cycles_per_sample` Φ2 cycles (clamped `>= 1`) and return the boxcar-averaged
    /// clamped `i16` sample across those cycles (anti-aliased fixed-divisor decimation).
    #[inline]
    pub fn step_decimated_i16(&mut self, cycles_per_sample: u32) -> i16 {
        let count = cycles_per_sample.max(1);
        let sum = match self.model {
            SidModel::Mos6581 => self.step_batch_sum::<true>(count),
            SidModel::Mos8580 => self.step_batch_sum::<false>(count),
        };
        Self::clamp_i16((sum / i64::from(count)) as i32)
    }

    /// Advance by `cycles_per_sample` Φ2 cycles (clamped `>= 1`) and return the boxcar-averaged
    /// normalized `f32` sample in `[-1.0, 1.0]`.
    #[inline]
    pub fn step_decimated_f32(&mut self, cycles_per_sample: u32) -> f32 {
        Self::i16_to_f32(self.step_decimated_i16(cycles_per_sample))
    }

    /// Advance by `cycles` exact Φ2 cycles, invoking `on_sample` with each boxcar-averaged `i16`
    /// output sample generated at `output_rate_hz` using exact integer Bresenham arithmetic.
    ///
    /// Designed for `sys-c64`'s CPU/VIC cycle loop feeding `wasmulator-runtime`'s `DrcResampler`:
    /// - Zero floating-point drift and zero heap allocations.
    /// - Boxcar-averages all internal Φ2 cycles between consecutive output ticks for clean
    ///   first-order anti-aliasing.
    /// - Splitting `cycles` across arbitrary chunk boundaries or SaveState snapshots yields
    ///   bit-identical output.
    ///
    /// Returns the number of output samples emitted.
    pub fn step_cycles_to_rate_i16<F: FnMut(i16)>(
        &mut self,
        cycles: u32,
        output_rate_hz: u32,
        on_sample: F,
    ) -> u32 {
        match self.model {
            SidModel::Mos6581 => {
                self.step_cycles_to_rate_i16_inner::<true, _>(cycles, output_rate_hz, on_sample)
            }
            SidModel::Mos8580 => {
                self.step_cycles_to_rate_i16_inner::<false, _>(cycles, output_rate_hz, on_sample)
            }
        }
    }

    /// Advance by `cycles` exact Φ2 cycles, invoking `on_sample` with each boxcar-averaged
    /// normalized `f32` sample generated at `output_rate_hz`. Returns emitted sample count.
    pub fn step_cycles_to_rate_f32<F: FnMut(f32)>(
        &mut self,
        cycles: u32,
        output_rate_hz: u32,
        mut on_sample: F,
    ) -> u32 {
        self.step_cycles_to_rate_i16(cycles, output_rate_hz, |s| {
            on_sample(Self::i16_to_f32(s));
        })
    }

    /// Pull one boxcar-averaged `i16` sample at `host_rate_hz` (e.g. `48_000 Hz`) by stepping
    /// the exact Bresenham number of Φ2 cycles (`20` or `21` for PAL @ 48 kHz).
    #[inline]
    pub fn step_host_sample_i16(&mut self, host_rate_hz: u32) -> i16 {
        let rate = u64::from(host_rate_hz.max(1));
        let total = self
            .host_bresenham_accum
            .saturating_add(u64::from(self.clock_hz));
        let cycles = (total / rate).min(u64::from(MAX_HOST_SAMPLE_CYCLES)) as u32;
        self.host_bresenham_accum = total % rate;

        if cycles == 0 {
            return self.sample_i16();
        }
        let sum = match self.model {
            SidModel::Mos6581 => self.step_batch_sum::<true>(cycles),
            SidModel::Mos8580 => self.step_batch_sum::<false>(cycles),
        };
        let avg = match cycles {
            20 => (sum / 20) as i32,
            21 => (sum / 21) as i32,
            c => (sum / i64::from(c)) as i32,
        };
        Self::clamp_i16(avg)
    }

    /// Pull one boxcar-averaged normalized `f32` sample at `host_rate_hz`.
    #[inline]
    pub fn step_host_sample_f32(&mut self, host_rate_hz: u32) -> f32 {
        Self::i16_to_f32(self.step_host_sample_i16(host_rate_hz))
    }

    /// Fill `out` with consecutive boxcar-averaged `i16` mono samples at `host_rate_hz`.
    pub fn fill_host_samples_i16(&mut self, host_rate_hz: u32, out: &mut [i16]) {
        for slot in out.iter_mut() {
            *slot = self.step_host_sample_i16(host_rate_hz);
        }
    }

    /// Fill `out` with consecutive boxcar-averaged normalized `f32` mono samples at `host_rate_hz`.
    pub fn fill_host_samples_f32(&mut self, host_rate_hz: u32, out: &mut [f32]) {
        for slot in out.iter_mut() {
            *slot = self.step_host_sample_f32(host_rate_hz);
        }
    }

    // -------------------------------------------------------------------------
    // Deterministic SaveState Snapshots
    // -------------------------------------------------------------------------

    /// Enforce all internal state invariants after loading an external or untrusted snapshot.
    pub fn sanitize(&mut self) {
        self.clock_hz = self.clock_hz.max(1);
        for voice in &mut self.voices {
            voice.sanitize();
        }
        self.filter.sanitize(self.model, self.clock_hz);
        if self.bus_decay_counter == 0 {
            self.bus_value = 0;
        }
        let max_dc = i64::from(i16::MAX) << (DC_BLOCKER_SHIFT + 4);
        self.dc_blocker_q14 = self.dc_blocker_q14.clamp(-max_dc, max_dc);
        self.bresenham_accum %= u64::from(self.clock_hz);
        self.host_bresenham_accum = self.host_bresenham_accum.min(MAX_HOST_BRESENHAM_ACCUM);
    }

    /// Capture a complete deterministic [`SidSnapshot`].
    pub fn save_snapshot(&self) -> SidSnapshot {
        SidSnapshot {
            model: self.model,
            digi_boost: self.digi_boost,
            clock_hz: self.clock_hz,
            voices: [
                self.voices[0].save_snapshot(),
                self.voices[1].save_snapshot(),
                self.voices[2].save_snapshot(),
            ],
            filter: self.filter.save_snapshot(),
            pot_x: self.pot_x,
            pot_y: self.pot_y,
            ext_in: self.ext_in,
            bus_value: self.bus_value,
            bus_decay_counter: self.bus_decay_counter,
            dc_blocker_q14: self.dc_blocker_q14,
            last_sample_i32: self.last_sample_i32,
            bresenham_accum: self.bresenham_accum,
            decim_sum: self.decim_sum,
            decim_count: self.decim_count,
            host_bresenham_accum: self.host_bresenham_accum,
            total_cycles: self.total_cycles,
        }
    }

    /// Restore complete chip state bit-exactly from a [`SidSnapshot`].
    pub fn load_snapshot(&mut self, snap: &SidSnapshot) {
        self.model = snap.model;
        self.digi_boost = snap.digi_boost;
        self.clock_hz = snap.clock_hz.max(1);
        for (voice, v_snap) in self.voices.iter_mut().zip(snap.voices.iter()) {
            voice.load_snapshot(v_snap);
        }
        self.filter
            .load_snapshot(&snap.filter, self.model, self.clock_hz);
        self.pot_x = snap.pot_x;
        self.pot_y = snap.pot_y;
        self.ext_in = snap.ext_in;
        self.bus_value = snap.bus_value;
        self.bus_decay_counter = snap.bus_decay_counter;
        self.dc_blocker_q14 = snap.dc_blocker_q14;
        self.last_sample_i32 = snap.last_sample_i32;
        self.bresenham_accum = snap.bresenham_accum;
        self.decim_sum = snap.decim_sum;
        self.decim_count = snap.decim_count;
        self.host_bresenham_accum = snap.host_bresenham_accum;
        self.total_cycles = snap.total_cycles;
        self.sanitize();
    }
}
