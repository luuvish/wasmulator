// SPDX-License-Identifier: MIT
//! Clean-room Sony SPC700 audio CPU, 64 KiB ARAM, and 8-channel S-DSP crate for wasmulator.
//!
//! Designed for zero dynamic dispatch and zero heap allocation in hot loops:
//! - [`Spc700`] executes all 256 Sony SPC700 opcodes over any static generic [`BusSpc700`]
//!   (enabling both standalone `SingleStepTests/spc700` verification and cycle-accurate
//!   SNES APU execution).
//! - [`SDsp`] implements the 8-channel 32 kHz S-DSP (BRR decoding with filters 0..=3,
//!   512-entry Gaussian interpolation, pitch modulation, LFSR noise, ADSR/GAIN envelopes,
//!   and 8-tap FIR ARAM echo with `ECEN` protection).
//! - [`SnesApu`] unifies [`Spc700`], [`SDsp`], 64 KiB ARAM, three S-SMP hardware timers,
//!   `$F0..=$FF` I/O & 4-byte CPU<->APU port latches, and a clean-room 64-byte IPL boot
//!   routine implementing the public `$AA`/`$BB` + `$CC` upload/execute protocol.

#![no_std]
#![forbid(unsafe_code)]

#[cfg(feature = "alloc")]
extern crate alloc;

pub mod apu;
pub mod disasm;
pub mod sdsp;
#[cfg(feature = "serde")]
mod serde_arrays;
pub mod spc700;

pub use apu::{
    AramSnapshot, SmpTimer, SnesApu, Spc700SectionSnapshot, IPL_ROM, SDSP_SAMPLE_RATE_HZ,
    SPC700_CLOCK_HZ,
};
pub use disasm::{disassemble_at, DisassembledInstruction};
pub use sdsp::{EnvMode, SDsp, SDspVoice, GAUSS_TABLE};
pub use spc700::{flags, vectors, BusSpc700, Spc700, Spc700Trace};
