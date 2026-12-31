// SPDX-License-Identifier: MIT
//! Clean-room Sega Saturn Yamaha YMF292-F SCSP Sound Chip (`wasmulator-sound-scsp`).
//!
//! Tier 1 standalone chip crate providing full Sega Saturn SCSP hardware emulation
//! designed to pair directly with an external `cpu-m68k` 68EC000 @ `11.2896 MHz` and
//! SH-2 B-Bus (`0x25A0_0000..=0x25BF_FFFF`):
//! - **`512 KiB` Big-Endian Sound RAM (`0x00000..=0x7FFFF`)** with 8/16/32-bit R/W accessors.
//! - **32 FM/PCM Slots (`0x100000..=0x1003FF`, `0x20` bytes/slot)**:
//!   16-bit big-endian & 8-bit signed PCM, LFSR noise, 4 loop modes (Off / Normal / Reverse /
//!   Alternating), `KYONB`/`KYONEX` global trigger, linear-interpolated `OCT`/`FNS` pitch,
//!   inter-slot FM phase modulation (`MDL`/`MDXSL`/`MDYSL` indexing the 64-entry `SOUS` Sound
//!   Stack ring buffer, `STWINH`), 4-stage ADSR EG (`AR`/`D1R`/`D2R`/`RR`/`DL`/`KRS`/`LPSLNK`/
//!   `EGHOLD`/`SDIR` bypass/`TL`), 4-waveform Pitch & Amplitude LFO, direct stereo mix
//!   (`DISDL`/`DIPAN`), DSP `MIXS` send (`ISEL`/`IMXL`), and DSP/CD-DA return (`EFSDL`/`EFPAN`).
//! - **128-Step Programmable SCSP DSP (`0x100700..=0x100FFF`)**:
//!   `COEF[64]`, `MADRS[32]`, `MPRO[128]`, `TEMP[128]`, `MEMS[32]`, `MIXS[16]`, `EFREG[16]`,
//!   `EXTS[2]` (external CD-DA L/R routed into stereo output even when DSP is idle/passthrough),
//!   `RBP`/`RBL` ring-buffer addressing, and 16-bit float `PACK`/`UNPACK` + `NOFL`.
//! - **Control Registers (`0x100400..=0x10042F`)**:
//!   `MVOL`, `MEM4MB`, `DAC18B`, slot monitor (`MSLC`/`CA`/`SGC`/`EG`), SCSP internal DMA
//!   (`DMEA`/`DRGA`/`DTLG`/`DEXE`/`DDIR`/`DGATE`), 4-byte MIDI In/Out FIFOs (`MIBUF`/`MOBUF`/
//!   `MOEMP`/`MOFUL`/`MIOVF`/`MIFUL`/`MIEMP`), 3 timers (`TIMA`/`TIMB`/`TIMC`), priority-encoded
//!   3-bit M68k `IPL` (`SCILV0..2`), and SH-2 SCU sound-request IRQ (`MCIEB`/`MCIPD`/`MCIRE`).
//! - Deterministic `no_std`, `#![forbid(unsafe_code)]`, zero `dyn`, and `serde` SaveState support.

#![cfg_attr(not(feature = "std"), no_std)]
#![forbid(unsafe_code)]

extern crate alloc;

pub mod dsp;
mod serde_helpers;
pub mod slot;
pub mod tables;
pub mod timers_intc;

#[cfg(test)]
mod tests;

use alloc::boxed::Box;
use alloc::vec;
use alloc::vec::Vec;

#[cfg(feature = "serde")]
use serde::{Deserialize, Serialize};

pub use dsp::{
    clamp_i24, clamp_i26, encode_dsp_coef, pack_scsp_float, sign_extend_13, sign_extend_20,
    sign_extend_24, unpack_scsp_float, Dsp, DspOp,
};
pub use slot::{mdxsl_for_slot, EgState, LoopMode, Slot, SoundSource};
pub use tables::{
    pan_gains, DB_TO_LINEAR_LUT, EG_ATTACK_STEP, EG_DECAY_STEP, EG_MAX, LFO_PHASE_INC,
    PAN_ATTEN_LUT, SEND_LEVEL_3BIT_LUT, SEND_LEVEL_4BIT_LUT,
};
pub use timers_intc::{irq_bit, ScspIntc, ScspTimer};

/// Native Sega Saturn SCSP output sample rate (`44,100 Hz`).
pub const SCSP_SAMPLE_RATE_HZ: u32 = 44_100;

/// Exact Motorola 68EC000 clock cycles per `44.1 kHz` sample (`256`).
pub const SCSP_M68K_CYCLES_PER_SAMPLE: u32 = 256;

/// External Motorola 68EC000 sound CPU clock frequency (`44,100 * 256 = 11,289,600 Hz`).
pub const SCSP_M68K_CLOCK_HZ: u32 = SCSP_SAMPLE_RATE_HZ * SCSP_M68K_CYCLES_PER_SAMPLE;

/// Total SCSP Sound RAM size (`512 KiB = 0x80000` bytes).
pub const SCSP_RAM_BYTES: usize = 512 * 1024;

/// Address mask for 512 KiB Sound RAM (`0x7FFFF`).
pub const SCSP_RAM_MASK: usize = SCSP_RAM_BYTES - 1;

/// Number of hardware SCSP sound slots (`32`).
pub const SCSP_SLOT_COUNT: usize = 32;

/// Number of 16-bit entries in the SCSP `SOUS` Sound Stack ring buffer (`64`).
pub const SCSP_SOUS_SIZE: usize = 64;

/// Number of programmable SCSP DSP microprogram steps per sample (`128`).
pub const SCSP_DSP_STEPS: usize = 128;

/// Capacity (in bytes) of the SCSP MIDI In and MIDI Out FIFOs (`4` bytes each).
pub const SCSP_MIDI_FIFO_CAPACITY: usize = 4;

/// Canonical Sega Saturn Yamaha YMF292-F SCSP memory map & register offsets.
pub mod reg {
    // ---- M68k / SCSP Local Address Windows (identical to SH-2 offset from 0x05A0_0000) ----
    /// Sound RAM base address (`0x000000..=0x07FFFF`, mirrored up to `0x0FFFFF`).
    pub const RAM_BASE: u32 = 0x000000;
    /// Sound RAM physical end (inclusive, 512 KiB).
    pub const RAM_END: u32 = 0x07FFFF;
    /// Sound RAM mirrored window end (inclusive).
    pub const RAM_MIRROR_END: u32 = 0x0FFFFF;
    /// SCSP register space base address (`0x100000..=0x100FFF`).
    pub const REG_BASE: u32 = 0x100000;
    /// SCSP register space end (inclusive).
    pub const REG_END: u32 = 0x100FFF;

    // ---- Per-Slot Register Offsets (`slot * 0x20 + SLOT_*`, `0x000..=0x3FF`) ----
    pub const SLOT_STRIDE: u32 = 0x20;
    /// `KYONEX`[12], `KYONB`[11], `SBCTL`[10:9], `SSCTL`[8:7], `LPCTL`[6:5], `PCM8B`[4], `SA[19:16]`[3:0].
    pub const SLOT_CTRL: u32 = 0x00;
    /// `SA[15:0]` Sound RAM start byte address (low 16 bits).
    pub const SLOT_SA_LO: u32 = 0x02;
    /// `LSA[15:0]` Loop Start Address (samples).
    pub const SLOT_LSA: u32 = 0x04;
    /// `LEA[15:0]` Loop End Address (samples).
    pub const SLOT_LEA: u32 = 0x06;
    /// `D2R`[15:11], `D1R`[10:6], `EGHOLD`[5], `AR`[4:0].
    pub const SLOT_ADSR1: u32 = 0x08;
    /// `LPSLNK`[14], `KRS`[13:10], `DL`[9:5], `RR`[4:0].
    pub const SLOT_ADSR2: u32 = 0x0A;
    /// `STWINH`[9], `SDIR`[8], `TL`[7:0].
    pub const SLOT_TL: u32 = 0x0C;
    /// `MDL`[15:12], `MDXSL`[11:6], `MDYSL`[5:0].
    pub const SLOT_FM: u32 = 0x0E;
    /// `OCT`[14:11], `FNS`[9:0].
    pub const SLOT_PITCH: u32 = 0x10;
    /// `LFORE`[15], `LFOF`[14:10], `PLFOWS`[9:8], `PLFOS`[7:5], `ALFOWS`[4:3], `ALFOS`[2:0].
    pub const SLOT_LFO: u32 = 0x12;
    /// `ISEL`[6:3], `IMXL`[2:0].
    pub const SLOT_DSP_SEND: u32 = 0x14;
    /// `DISDL`[15:13], `DIPAN`[12:8], `EFSDL`[7:5], `EFPAN`[4:0].
    pub const SLOT_VOL_PAN: u32 = 0x16;

    /// Compute the SCSP register offset (`0x000..=0x3FE`) for `slot` (`0..32`) and intra-slot `off`.
    #[inline]
    pub const fn slot_reg(slot: usize, off: u32) -> u32 {
        (((slot & 0x1F) as u32) << 5) + (off & 0x1E)
    }

    // ---- Common Control, MIDI, Monitor, DMA, Timers & Dual Interrupts (`0x400..=0x42F`) ----
    /// `MEM4MB`[9], `DAC18B`[8], `VER`[7:4], `MVOL`[3:0].
    pub const COMMON_CTRL: u32 = 0x400;
    /// `RBL`[8:7], `RBP`[6:0].
    pub const DSP_RING: u32 = 0x402;
    /// `MOEMP`[12], `MOFUL`[11], `MIOVF`[10], `MIFUL`[9], `MIEMP`[8], `MIBUF`[7:0].
    pub const MIDI_IN: u32 = 0x404;
    /// `MOBUF`[7:0] (MIDI Output FIFO write port).
    pub const MIDI_OUT: u32 = 0x406;
    /// Write: `MSLC`[15:11]. Read: `CA`[10:7], `SGC`[6:5], `EG`[4:0].
    pub const MONITOR: u32 = 0x408;
    /// SCSP Internal DMA Sound RAM Address Low (`DMEA[15:1]`).
    pub const DMEA_LO: u32 = 0x412;
    /// SCSP Internal DMA Sound RAM Address High (`DMEA[19:16]`[15:12]) & Reg Offset (`DRGA[11:1]`[11:1]).
    pub const DMEA_HI_DRGA: u32 = 0x414;
    /// SCSP Internal DMA Control (`DGATE`[14], `DDIR`[13], `DEXE`[12]) & Byte Length (`DTLG[11:1]`[11:1]).
    pub const DTLG_CTRL: u32 = 0x416;
    /// Timer A (`TACTL`[10:8], `TIMA`[7:0]).
    pub const TIMA: u32 = 0x418;
    /// Timer B (`TBCTL`[10:8], `TIMB`[7:0]).
    pub const TIMB: u32 = 0x41A;
    /// Timer C (`TCCTL`[10:8], `TIMC`[7:0]).
    pub const TIMC: u32 = 0x41C;
    /// M68k Sound CPU Interrupt Enable (`SCIEB`).
    pub const SCIEB: u32 = 0x41E;
    /// M68k Sound CPU Interrupt Pending (`SCIPD`).
    pub const SCIPD: u32 = 0x420;
    /// M68k Sound CPU Interrupt Reset (`SCIRE`, write-1-to-clear).
    pub const SCIRE: u32 = 0x422;
    /// M68k Sound CPU Interrupt Level bit-plane 0 (`SCILV0`).
    pub const SCILV0: u32 = 0x424;
    /// M68k Sound CPU Interrupt Level bit-plane 1 (`SCILV1`).
    pub const SCILV1: u32 = 0x426;
    /// M68k Sound CPU Interrupt Level bit-plane 2 (`SCILV2`).
    pub const SCILV2: u32 = 0x428;
    /// SH-2 SCU Main CPU Interrupt Enable (`MCIEB`).
    pub const MCIEB: u32 = 0x42A;
    /// SH-2 SCU Main CPU Interrupt Pending (`MCIPD`).
    pub const MCIPD: u32 = 0x42C;
    /// SH-2 SCU Main CPU Interrupt Reset (`MCIRE`, write-1-to-clear).
    pub const MCIRE: u32 = 0x42E;

    // ---- Sound Stack & DSP Memory Regions (`0x600..=0xFFF`) ----
    /// `SOUS[64]` Sound Stack ring buffer (`0x600..=0x67E`, 64 × 16-bit signed words).
    pub const SOUS_BASE: u32 = 0x600;
    pub const SOUS_END: u32 = 0x67E;
    /// `COEF[64]` DSP 13-bit signed coefficients (`0x700..=0x77E`).
    pub const DSP_COEF_BASE: u32 = 0x700;
    /// `MADRS[32]` DSP 16-bit Sound RAM delay offsets (`0x780..=0x7BE`).
    pub const DSP_MADRS_BASE: u32 = 0x780;
    /// `MPRO[128]` DSP 64-bit microinstructions (`0x800..=0xBFE`).
    pub const DSP_MPRO_BASE: u32 = 0x800;
    /// `TEMP[128]` DSP 24-bit scratch ring RAM (`0xC00..=0xDFE`).
    pub const DSP_TEMP_BASE: u32 = 0xC00;
    /// `MEMS[32]` DSP 24-bit Sound RAM input registers (`0xE00..=0xE7E`).
    pub const DSP_MEMS_BASE: u32 = 0xE00;
    /// `MIXS[16]` DSP 20-bit slot mix accumulators (`0xE80..=0xEBE`).
    pub const DSP_MIXS_BASE: u32 = 0xE80;
    /// `EFREG[16]` DSP 16-bit effect outputs (`0xEC0..=0xEDE`).
    pub const DSP_EFREG_BASE: u32 = 0xEC0;
    /// `EXTS[2]` External CD-DA L/R 16-bit inputs (`0xEE0..=0xEE2`).
    pub const DSP_EXTS_BASE: u32 = 0xEE0;
}

/// 4-byte ring FIFO used for SCSP MIDI Input (`MIBUF`) and MIDI Output (`MOBUF`).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct MidiFifo {
    buf: [u8; SCSP_MIDI_FIFO_CAPACITY],
    head: u8,
    len: u8,
    /// Set when a byte is pushed into a full FIFO; cleared on pop or reset.
    pub overflow: bool,
}

impl MidiFifo {
    /// Construct an empty 4-byte MIDI FIFO.
    #[inline]
    pub const fn new() -> Self {
        Self {
            buf: [0; SCSP_MIDI_FIFO_CAPACITY],
            head: 0,
            len: 0,
            overflow: false,
        }
    }

    /// Clear FIFO contents and overflow flag.
    #[inline]
    pub fn reset(&mut self) {
        self.buf = [0; SCSP_MIDI_FIFO_CAPACITY];
        self.head = 0;
        self.len = 0;
        self.overflow = false;
    }

    /// Returns `true` when the FIFO contains no bytes.
    #[inline]
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Returns `true` when the FIFO is at full 4-byte capacity.
    #[inline]
    pub const fn is_full(&self) -> bool {
        (self.len as usize) >= SCSP_MIDI_FIFO_CAPACITY
    }

    /// Number of bytes currently queued (`0..=4`).
    #[inline]
    pub const fn len(&self) -> usize {
        self.len as usize
    }

    /// Peek at the front byte without popping (returns `0` if empty).
    #[inline]
    pub const fn peek_front(&self) -> u8 {
        if self.len == 0 {
            0
        } else {
            self.buf[(self.head as usize) & 3]
        }
    }

    /// Push a byte into the FIFO. Sets `overflow = true` if already full.
    #[inline]
    pub fn push(&mut self, byte: u8) {
        if self.is_full() {
            self.overflow = true;
            return;
        }
        let tail = ((self.head as usize) + (self.len as usize)) & 3;
        self.buf[tail] = byte;
        self.len += 1;
    }

    /// Pop the oldest byte from the FIFO (clearing `overflow`).
    #[inline]
    pub fn pop(&mut self) -> Option<u8> {
        if self.len == 0 {
            return None;
        }
        let byte = self.buf[(self.head as usize) & 3];
        self.head = (self.head + 1) & 3;
        self.len -= 1;
        self.overflow = false;
        Some(byte)
    }
}

/// Complete Sega Saturn Yamaha YMF292-F SCSP Sound Chip.
///
/// Owns `512 KiB` Sound RAM, 32 FM/PCM slots, the 64-entry `SOUS` Sound Stack ring buffer,
/// the 128-step programmable DSP, SCSP internal DMA registers, MIDI In/Out FIFOs, 3 hardware
/// timers, and dual M68k (`IPL2..0`) / SH-2 SCU interrupt controllers.
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct Scsp {
    /// 512 KiB Sound RAM (`0x00000..=0x7FFFF`, big-endian).
    #[cfg_attr(feature = "serde", serde(with = "crate::serde_helpers::byte_vec"))]
    pub sound_ram: Vec<u8>,
    /// 32 hardware FM/PCM slots (`0x100000..=0x1003FF`).
    #[cfg_attr(
        feature = "serde",
        serde(with = "crate::serde_helpers::boxed_array_fixed")
    )]
    pub slots: Box<[Slot; SCSP_SLOT_COUNT]>,
    /// 64-entry 16-bit signed `SOUS` Sound Stack ring buffer (`0x100600..=0x10067F`).
    #[cfg_attr(feature = "serde", serde(with = "crate::serde_helpers::array_fixed"))]
    pub sous: [i16; SCSP_SOUS_SIZE],
    /// Current `SOUS` write pointer (`0..=63`, increments per slot modulo 64).
    pub sous_ptr: u8,
    /// 128-step programmable SCSP DSP (`0x100700..=0x100FFF`).
    pub dsp: Dsp,
    /// 3 hardware timers (`TIMA`/`TIMB`/`TIMC`) and dual M68k/SH-2 interrupt controllers.
    pub intc: ScspIntc,
    /// Master Volume (`0x400` bits `3:0`, `0` = muted .. `15` = 0 dB).
    pub mvol: u8,
    /// 18-bit DAC mode flag (`0x400` bit 8).
    pub dac18b: bool,
    /// 4 Mbit (512 KiB) Sound RAM select flag (`0x400` bit 9).
    pub mem4mb: bool,
    /// Monitor Slot Select (`0x408` bits `15:11`, `0..=31`).
    pub mslc: u8,
    /// SCSP internal DMA Sound RAM byte address (`DMEA[19:1]`, word-aligned).
    pub dmea: u32,
    /// SCSP internal DMA Register offset (`DRGA[11:1]`, word-aligned `0x000..=0xFFE`).
    pub drga: u16,
    /// SCSP internal DMA transfer length in bytes (`DTLG[11:1]`, word-aligned).
    pub dtlg: u16,
    /// SCSP internal DMA gate / zero-fill enable (`DGATE`, `0x416` bit 14).
    pub dgate: bool,
    /// SCSP internal DMA direction (`DDIR`, `0x416` bit 13: `false`=RAM->Reg, `true`=Reg->RAM).
    pub ddir: bool,
    /// MIDI Input FIFO (`0x404`).
    pub midi_in: MidiFifo,
    /// MIDI Output FIFO (`0x406`).
    pub midi_out: MidiFifo,
    /// Total rendered `44.1 kHz` audio samples.
    pub total_samples: u64,
}

impl Default for Scsp {
    fn default() -> Self {
        Self::new()
    }
}

impl Scsp {
    /// Construct a freshly reset [`Scsp`] with zeroed `512 KiB` Sound RAM.
    pub fn new() -> Self {
        let slots_vec: Vec<Slot> = vec![Slot::new(); SCSP_SLOT_COUNT];
        let slots_box: Box<[Slot]> = slots_vec.into_boxed_slice();
        let slots: Box<[Slot; SCSP_SLOT_COUNT]> = match slots_box.try_into() {
            Ok(b) => b,
            Err(_) => unreachable!("allocated exact SCSP_SLOT_COUNT slots"),
        };

        Self {
            sound_ram: vec![0u8; SCSP_RAM_BYTES],
            slots,
            sous: [0; SCSP_SOUS_SIZE],
            sous_ptr: 0,
            dsp: Dsp::new(),
            intc: ScspIntc::new(),
            mvol: 0,
            dac18b: false,
            mem4mb: false,
            mslc: 0,
            dmea: 0,
            drga: 0,
            dtlg: 0,
            dgate: false,
            ddir: false,
            midi_in: MidiFifo::new(),
            midi_out: MidiFifo::new(),
            total_samples: 0,
        }
    }

    /// Reset all Sound RAM, slots, `SOUS` stack, DSP, DMA, MIDI FIFOs, timers, and interrupts.
    pub fn reset(&mut self) {
        self.sound_ram.fill(0);
        for s in self.slots.iter_mut() {
            s.reset();
        }
        self.sous = [0; SCSP_SOUS_SIZE];
        self.sous_ptr = 0;
        self.dsp.reset();
        self.intc.reset();
        self.mvol = 0;
        self.dac18b = false;
        self.mem4mb = false;
        self.mslc = 0;
        self.dmea = 0;
        self.drga = 0;
        self.dtlg = 0;
        self.dgate = false;
        self.ddir = false;
        self.midi_in.reset();
        self.midi_out.reset();
        self.total_samples = 0;
    }

    /// Enforce invariants and rebuild transient caches after loading a `serde` SaveState.
    ///
    /// Guarantees `sound_ram` is exactly `512 KiB` and recomputes `dsp.mpro_active`.
    pub fn post_load_restore(&mut self) {
        if self.sound_ram.len() != SCSP_RAM_BYTES {
            self.sound_ram.resize(SCSP_RAM_BYTES, 0);
        }
        self.sous_ptr &= 63;
        self.dsp.recompute_mpro_active();
    }

    /// Immutable reference to the `512 KiB` Sound RAM slice.
    #[inline]
    pub fn ram(&self) -> &[u8] {
        &self.sound_ram
    }

    /// Mutable reference to the `512 KiB` Sound RAM slice.
    #[inline]
    pub fn ram_mut(&mut self) -> &mut [u8] {
        &mut self.sound_ram
    }

    // ---- External Interrupts, CD-DA & MIDI Host Interface ----

    /// Priority-encoded 3-bit Motorola 68EC000 Interrupt Priority Level (`IPL2..IPL0`, `0..=7`).
    #[inline]
    pub const fn m68k_ipl(&self) -> u8 {
        self.intc.m68k_ipl()
    }

    /// Returns `true` when an unmasked interrupt is pending for the SH-2 SCU Sound Request line.
    #[inline]
    pub const fn sh2_irq_pending(&self) -> bool {
        self.intc.sh2_irq_pending()
    }

    /// Convenience alias for [`Scsp::sh2_irq_pending`] (SH-2 SCU Sound Request IRQ).
    #[inline]
    pub const fn scu_irq_pending(&self) -> bool {
        self.intc.sh2_irq_pending()
    }

    /// Raise an interrupt source bit (`0..=10`) in both M68k (`SCIPD`) and SH-2 (`MCIPD`).
    #[inline]
    pub fn raise_irq(&mut self, bit: u8) {
        self.intc.raise_irq(bit);
    }

    /// Set external CD-DA stereo input (`EXTS[0]`, `EXTS[1]`) routed through slots `16`/`17`
    /// (`EFSDL`/`EFPAN`) and readable inside DSP microcode at `IRA = 0x30 / 0x31`.
    #[inline]
    pub fn set_cdda_input(&mut self, left: i16, right: i16) {
        self.dsp.exts[0] = left;
        self.dsp.exts[1] = right;
    }

    /// Push a received MIDI byte into the 4-byte MIDI-In FIFO (`MIBUF`) and raise `MIDI_IN` IRQ.
    #[inline]
    pub fn push_midi_in(&mut self, byte: u8) {
        self.midi_in.push(byte);
        self.intc.raise_irq(irq_bit::MIDI_IN);
    }

    /// Pop a transmitted MIDI byte from the 4-byte MIDI-Out FIFO (`MOBUF`), raising `MIDI_OUT`
    /// IRQ if the output FIFO becomes empty.
    #[inline]
    pub fn pop_midi_out(&mut self) -> Option<u8> {
        let out = self.midi_out.pop();
        if out.is_some() && self.midi_out.is_empty() {
            self.intc.raise_irq(irq_bit::MIDI_OUT);
        }
        out
    }

    // ---- Big-Endian 512 KiB Sound RAM Accessors (`0x00000..=0x7FFFF`) ----

    /// Read 8-bit byte from `512 KiB` Sound RAM at `addr` (wrapped modulo `512 KiB`).
    #[inline]
    pub fn read_ram_u8(&self, addr: u32) -> u8 {
        self.sound_ram[(addr as usize) & SCSP_RAM_MASK]
    }

    /// Read big-endian 16-bit halfword from `512 KiB` Sound RAM at `addr`.
    #[inline]
    pub fn read_ram_u16(&self, addr: u32) -> u16 {
        let a = (addr as usize) & SCSP_RAM_MASK;
        let hi = self.sound_ram[a];
        let lo = self.sound_ram[(a + 1) & SCSP_RAM_MASK];
        u16::from_be_bytes([hi, lo])
    }

    /// Read big-endian 32-bit word from `512 KiB` Sound RAM at `addr`.
    #[inline]
    pub fn read_ram_u32(&self, addr: u32) -> u32 {
        let a = (addr as usize) & SCSP_RAM_MASK;
        let b0 = self.sound_ram[a];
        let b1 = self.sound_ram[(a + 1) & SCSP_RAM_MASK];
        let b2 = self.sound_ram[(a + 2) & SCSP_RAM_MASK];
        let b3 = self.sound_ram[(a + 3) & SCSP_RAM_MASK];
        u32::from_be_bytes([b0, b1, b2, b3])
    }

    /// Copy a byte slice out of `512 KiB` Sound RAM starting at `addr` (wrapping cleanly).
    pub fn read_ram_slice(&self, addr: u32, dst: &mut [u8]) {
        for (i, byte) in dst.iter_mut().enumerate() {
            *byte = self.sound_ram[((addr as usize).wrapping_add(i)) & SCSP_RAM_MASK];
        }
    }

    /// Write 8-bit byte to `512 KiB` Sound RAM at `addr`.
    #[inline]
    pub fn write_ram_u8(&mut self, addr: u32, val: u8) {
        self.sound_ram[(addr as usize) & SCSP_RAM_MASK] = val;
    }

    /// Write big-endian 16-bit halfword to `512 KiB` Sound RAM at `addr`.
    #[inline]
    pub fn write_ram_u16(&mut self, addr: u32, val: u16) {
        let a = (addr as usize) & SCSP_RAM_MASK;
        let bytes = val.to_be_bytes();
        self.sound_ram[a] = bytes[0];
        self.sound_ram[(a + 1) & SCSP_RAM_MASK] = bytes[1];
    }

    /// Write big-endian 32-bit word to `512 KiB` Sound RAM at `addr`.
    #[inline]
    pub fn write_ram_u32(&mut self, addr: u32, val: u32) {
        let a = (addr as usize) & SCSP_RAM_MASK;
        let bytes = val.to_be_bytes();
        self.sound_ram[a] = bytes[0];
        self.sound_ram[(a + 1) & SCSP_RAM_MASK] = bytes[1];
        self.sound_ram[(a + 2) & SCSP_RAM_MASK] = bytes[2];
        self.sound_ram[(a + 3) & SCSP_RAM_MASK] = bytes[3];
    }

    /// Copy `data` into `512 KiB` Sound RAM starting at `addr` (wrapping cleanly).
    pub fn write_ram_slice(&mut self, addr: u32, data: &[u8]) {
        for (i, &b) in data.iter().enumerate() {
            self.sound_ram[((addr as usize).wrapping_add(i)) & SCSP_RAM_MASK] = b;
        }
    }

    // ---- Big-Endian SCSP Register Accessors (`0x000..=0xFFF`) ----

    /// Side-effect-free 16-bit read of an aligned SCSP register (`offset & 0x0FFE`).
    pub fn peek_reg_u16(&self, offset: u32) -> u16 {
        let off = offset & 0x0FFE;
        match off {
            0x000..=0x3FE => {
                let slot = ((off >> 5) & 0x1F) as usize;
                self.slots[slot].read_reg(off & 0x1E)
            }
            reg::COMMON_CTRL => {
                ((self.mem4mb as u16) << 9)
                    | ((self.dac18b as u16) << 8)
                    | u16::from(self.mvol & 0x0F)
            }
            reg::DSP_RING => self.dsp.read_ring_reg(),
            reg::MIDI_IN => self.midi_status_bits() | u16::from(self.midi_in.peek_front()),
            reg::MIDI_OUT => 0,
            reg::MONITOR => {
                let slot = &self.slots[usize::from(self.mslc & 0x1F)];
                (u16::from(slot.monitor_ca_4bit()) << 7)
                    | (u16::from(slot.sgc_bits()) << 5)
                    | u16::from(slot.monitor_eg_5bit())
            }
            reg::DMEA_LO => (self.dmea & 0xFFFE) as u16,
            reg::DMEA_HI_DRGA => ((((self.dmea >> 16) & 0x0F) as u16) << 12) | (self.drga & 0x0FFE),
            reg::DTLG_CTRL => {
                ((self.dgate as u16) << 14) | ((self.ddir as u16) << 13) | (self.dtlg & 0x0FFE)
            }
            0x418..=0x42E => self.intc.read_reg(off),
            reg::SOUS_BASE..=reg::SOUS_END => {
                let idx = ((off - reg::SOUS_BASE) >> 1) as usize;
                self.sous[idx] as u16
            }
            0x700..=0xFFE => self.dsp.read_reg(off),
            _ => 0,
        }
    }

    /// Encode MIDI FIFO status flags in bits `12:8` of `0x404`.
    #[inline]
    const fn midi_status_bits(&self) -> u16 {
        ((self.midi_out.is_empty() as u16) << 12)
            | ((self.midi_out.is_full() as u16) << 11)
            | ((self.midi_in.overflow as u16) << 10)
            | ((self.midi_in.is_full() as u16) << 9)
            | ((self.midi_in.is_empty() as u16) << 8)
    }

    /// Read an 8-bit value from SCSP register space (`offset & 0x0FFF`, big-endian byte lanes).
    ///
    /// Reading even address `0x404` returns MIDI status without popping `MIBUF`;
    /// reading odd address `0x405` pops and returns `MIBUF`.
    #[inline]
    pub fn read_reg_u8(&mut self, offset: u32) -> u8 {
        let off = offset & 0x0FFF;
        let aligned = off & 0x0FFE;
        if aligned == reg::MIDI_IN {
            if (off & 1) == 0 {
                (self.midi_status_bits() >> 8) as u8
            } else {
                self.midi_in.pop().unwrap_or(0)
            }
        } else {
            let val = self.peek_reg_u16(aligned);
            if (off & 1) == 0 {
                (val >> 8) as u8
            } else {
                val as u8
            }
        }
    }

    /// Read a big-endian 16-bit value from SCSP register space (`offset & 0x0FFE`).
    ///
    /// Reading `0x404` (`MIDI_IN`) returns status flags in bits `12:8` and pops `MIBUF` in `7:0`.
    #[inline]
    pub fn read_reg_u16(&mut self, offset: u32) -> u16 {
        let aligned = offset & 0x0FFE;
        if aligned == reg::MIDI_IN {
            let status = self.midi_status_bits();
            let byte = self.midi_in.pop().unwrap_or(0);
            status | u16::from(byte)
        } else {
            self.peek_reg_u16(aligned)
        }
    }

    /// Read a big-endian 32-bit value from SCSP register space (two consecutive 16-bit regs).
    #[inline]
    pub fn read_reg_u32(&mut self, offset: u32) -> u32 {
        let aligned = offset & 0x0FFE;
        let hi = self.read_reg_u16(aligned);
        let lo = self.read_reg_u16((aligned + 2) & 0x0FFE);
        (u32::from(hi) << 16) | u32::from(lo)
    }

    /// Write a masked 16-bit value to aligned SCSP register (`offset & 0x0FFE`).
    fn write_reg_u16_masked(&mut self, aligned_offset: u32, val: u16, mask: u16, allow_dma: bool) {
        if mask == 0 {
            return;
        }
        let off = aligned_offset & 0x0FFE;
        match off {
            0x000..=0x3FE => {
                let slot_idx = ((off >> 5) & 0x1F) as usize;
                let kyonex = self.slots[slot_idx].write_reg(off & 0x1E, val, mask);
                if kyonex {
                    for s in self.slots.iter_mut() {
                        s.apply_kyonex();
                    }
                }
            }
            reg::COMMON_CTRL => {
                let next = (self.peek_reg_u16(off) & !mask) | (val & mask);
                self.mem4mb = (next & (1 << 9)) != 0;
                self.dac18b = (next & (1 << 8)) != 0;
                self.mvol = (next & 0x0F) as u8;
            }
            reg::DSP_RING => {
                self.dsp.write_ring_reg(val, mask);
            }
            reg::MIDI_OUT => {
                if (mask & 0x00FF) != 0 {
                    self.midi_out.push((val & 0xFF) as u8);
                }
            }
            reg::MONITOR => {
                if (mask & 0xF800) != 0 {
                    let cur = u16::from(self.mslc & 0x1F) << 11;
                    let next = (cur & !mask) | (val & mask);
                    self.mslc = ((next >> 11) & 0x1F) as u8;
                }
            }
            reg::DMEA_LO => {
                let cur = (self.dmea & 0xFFFE) as u16;
                let next = ((cur & !mask) | (val & mask)) & 0xFFFE;
                self.dmea = (self.dmea & 0x000F_0000) | u32::from(next);
            }
            reg::DMEA_HI_DRGA => {
                let cur = self.peek_reg_u16(off);
                let next = (cur & !mask) | (val & mask);
                self.dmea = (self.dmea & 0x0000_FFFE) | (u32::from((next >> 12) & 0x0F) << 16);
                self.drga = next & 0x0FFE;
            }
            reg::DTLG_CTRL => {
                let cur = self.peek_reg_u16(off);
                let next = (cur & !mask) | (val & mask);
                self.dgate = (next & (1 << 14)) != 0;
                self.ddir = (next & (1 << 13)) != 0;
                self.dtlg = next & 0x0FFE;
                if allow_dma && ((val & mask) & (1 << 12)) != 0 {
                    self.execute_dma();
                }
            }
            0x418..=0x42E => {
                self.intc.write_reg(off, val, mask);
            }
            reg::SOUS_BASE..=reg::SOUS_END => {
                let idx = ((off - reg::SOUS_BASE) >> 1) as usize;
                let cur = self.sous[idx] as u16;
                self.sous[idx] = ((cur & !mask) | (val & mask)) as i16;
            }
            0x700..=0xFFE => {
                self.dsp.write_reg(off, val, mask);
            }
            _ => {}
        }
    }

    /// Execute an SCSP internal DMA transfer (`DMEA` <-> `DRGA`, `DTLG` bytes) and raise `DMA_END`.
    fn execute_dma(&mut self) {
        let words = usize::from((self.dtlg & 0x0FFE) >> 1);
        let mut mem_addr = self.dmea & 0x000F_FFFE;
        let mut reg_addr = u32::from(self.drga & 0x0FFE);

        for _ in 0..words {
            if self.ddir {
                // Register -> Sound RAM
                let word = if self.dgate {
                    0
                } else {
                    self.peek_reg_u16(reg_addr)
                };
                self.write_ram_u16(mem_addr, word);
            } else {
                // Sound RAM -> Register (disallow recursive DEXE re-trigger)
                let word = if self.dgate {
                    0
                } else {
                    self.read_ram_u16(mem_addr)
                };
                self.write_reg_u16_masked(reg_addr, word, 0xFFFF, false);
            }
            mem_addr = mem_addr.wrapping_add(2) & 0x000F_FFFE;
            reg_addr = reg_addr.wrapping_add(2) & 0x0FFE;
        }

        self.intc.raise_irq(irq_bit::DMA_END);
    }

    /// Write an 8-bit value to SCSP register space (`offset & 0x0FFF`, big-endian byte lanes).
    #[inline]
    pub fn write_reg_u8(&mut self, offset: u32, val: u8) {
        let off = offset & 0x0FFF;
        if (off & 1) == 0 {
            self.write_reg_u16_masked(off & 0x0FFE, u16::from(val) << 8, 0xFF00, true);
        } else {
            self.write_reg_u16_masked(off & 0x0FFE, u16::from(val), 0x00FF, true);
        }
    }

    /// Write a big-endian 16-bit value to SCSP register space (`offset & 0x0FFE`).
    #[inline]
    pub fn write_reg_u16(&mut self, offset: u32, val: u16) {
        self.write_reg_u16_masked(offset & 0x0FFE, val, 0xFFFF, true);
    }

    /// Write a big-endian 32-bit value to SCSP register space (two consecutive 16-bit regs).
    #[inline]
    pub fn write_reg_u32(&mut self, offset: u32, val: u32) {
        let aligned = offset & 0x0FFE;
        self.write_reg_u16(aligned, (val >> 16) as u16);
        self.write_reg_u16((aligned + 2) & 0x0FFE, val as u16);
    }

    // ---- Unified M68k / SH-2 B-Bus Address Space (`0x000000..=0x1FFFFF`) ----

    /// Unified 8-bit read across Sound RAM (`0x000000..=0x0FFFFF`) and SCSP registers
    /// (`0x100000..=0x1FFFFF`, masked to `0x0FFF`).
    #[inline]
    pub fn read_u8(&mut self, addr: u32) -> u8 {
        if (addr & reg::REG_BASE) != 0 {
            self.read_reg_u8(addr & 0x0FFF)
        } else {
            self.read_ram_u8(addr)
        }
    }

    /// Unified big-endian 16-bit read across Sound RAM and SCSP registers.
    #[inline]
    pub fn read_u16(&mut self, addr: u32) -> u16 {
        if (addr & reg::REG_BASE) != 0 {
            self.read_reg_u16(addr & 0x0FFE)
        } else {
            self.read_ram_u16(addr)
        }
    }

    /// Unified big-endian 32-bit read across Sound RAM and SCSP registers.
    #[inline]
    pub fn read_u32(&mut self, addr: u32) -> u32 {
        if (addr & reg::REG_BASE) != 0 {
            self.read_reg_u32(addr & 0x0FFE)
        } else {
            self.read_ram_u32(addr)
        }
    }

    /// Unified 8-bit write across Sound RAM and SCSP registers.
    #[inline]
    pub fn write_u8(&mut self, addr: u32, val: u8) {
        if (addr & reg::REG_BASE) != 0 {
            self.write_reg_u8(addr & 0x0FFF, val);
        } else {
            self.write_ram_u8(addr, val);
        }
    }

    /// Unified big-endian 16-bit write across Sound RAM and SCSP registers.
    #[inline]
    pub fn write_u16(&mut self, addr: u32, val: u16) {
        if (addr & reg::REG_BASE) != 0 {
            self.write_reg_u16(addr & 0x0FFE, val);
        } else {
            self.write_ram_u16(addr, val);
        }
    }

    /// Unified big-endian 32-bit write across Sound RAM and SCSP registers.
    #[inline]
    pub fn write_u32(&mut self, addr: u32, val: u32) {
        if (addr & reg::REG_BASE) != 0 {
            self.write_reg_u32(addr & 0x0FFE, val);
        } else {
            self.write_ram_u32(addr, val);
        }
    }

    /// Side-effect-free unified 8-bit peek across Sound RAM and SCSP registers.
    #[inline]
    pub fn peek_u8(&self, addr: u32) -> u8 {
        if (addr & reg::REG_BASE) != 0 {
            let word = self.peek_reg_u16(addr & 0x0FFE);
            if (addr & 1) == 0 {
                (word >> 8) as u8
            } else {
                word as u8
            }
        } else {
            self.read_ram_u8(addr)
        }
    }

    /// Side-effect-free unified big-endian 16-bit peek across Sound RAM and SCSP registers.
    #[inline]
    pub fn peek_u16(&self, addr: u32) -> u16 {
        if (addr & reg::REG_BASE) != 0 {
            self.peek_reg_u16(addr & 0x0FFE)
        } else {
            self.read_ram_u16(addr)
        }
    }

    // ---- Stepping & Audio Generation (`44,100 Hz`) ----

    /// Execute one 128-step SCSP DSP cycle against `512 KiB` Sound RAM.
    #[inline]
    pub fn step_dsp(&mut self) {
        self.dsp.step(&mut self.sound_ram);
    }

    /// Advance the SCSP by one `44.1 kHz` audio sample:
    /// 1. Steps Timers A/B/C and raises Timer/Sample interrupts for M68k (`m68k_ipl()`) and SH-2.
    /// 2. Steps all 32 FM/PCM slots in order `0..32`, updating the 64-entry `SOUS` Sound Stack
    ///    and accumulating direct stereo + DSP `MIXS[0..15]`.
    /// 3. Runs `step_dsp()` (128-step programmable DSP; preserves `EXTS[0..1]` CD-DA passthrough).
    /// 4. Mixes `EFREG[0..15]` (via slots `0..15` `EFSDL`/`EFPAN`) and `EXTS[0..1]` CD-DA
    ///    (via slots `16..17` `EFSDL`/`EFPAN`), scales by `MVOL`, and returns stereo `(i16, i16)`.
    pub fn step_sample_i16(&mut self) -> (i16, i16) {
        // 1. Timers A/B/C & 44.1 kHz Sample IRQ.
        self.intc.step_sample();

        let mut mix_l: i32 = 0;
        let mut mix_r: i32 = 0;

        // 2. Step all 32 FM/PCM slots -> SOUS Sound Stack, direct stereo mix, and DSP MIXS[0..15].
        for slot in self.slots.iter_mut() {
            let ptr = self.sous_ptr;
            let sample = if slot.active {
                slot.step_sample(&self.sound_ram, &self.sous, ptr)
            } else {
                0
            };

            if !slot.stwinh {
                self.sous[usize::from(ptr)] = sample as i16;
            }
            self.sous_ptr = (ptr + 1) & 63;

            if sample == 0 {
                continue;
            }

            if slot.disdl > 0 {
                let send = i32::from(SEND_LEVEL_3BIT_LUT[(slot.disdl & 0x07) as usize]);
                let base = (sample * send) >> 15;
                let (pl, pr) = pan_gains(slot.dipan);
                mix_l += (base * pl) >> 15;
                mix_r += (base * pr) >> 15;
            }

            if slot.imxl > 0 {
                let imx = i32::from(SEND_LEVEL_3BIT_LUT[(slot.imxl & 0x07) as usize]);
                // Scale 16-bit sample into 20-bit MIXS (`<< 4` relative to Q15 >> 15 -> `>> 11`).
                let to_dsp = (sample * imx) >> 11;
                let isel = usize::from(slot.isel & 0x0F);
                self.dsp.mixs[isel] = (self.dsp.mixs[isel] + to_dsp).clamp(-524_288, 524_287);
            }
        }

        // 3. Execute 128-step programmable SCSP DSP.
        self.dsp.step(&mut self.sound_ram);

        // 4. Mix 16 EFREG outputs (slots 0..16) + 2 EXTS external CD-DA stereo inputs (slots 16..18).
        for i in 0..16 {
            let lvl = self.slots[i].efsdl & 0x07;
            if lvl > 0 {
                let s = i32::from(self.dsp.efreg[i]);
                let send = i32::from(SEND_LEVEL_3BIT_LUT[usize::from(lvl)]);
                let base = (s * send) >> 15;
                let (pl, pr) = pan_gains(self.slots[i].efpan);
                mix_l += (base * pl) >> 15;
                mix_r += (base * pr) >> 15;
            }
        }
        for i in 0..2 {
            let lvl = self.slots[16 + i].efsdl & 0x07;
            if lvl > 0 {
                let s = i32::from(self.dsp.exts[i]);
                let send = i32::from(SEND_LEVEL_3BIT_LUT[usize::from(lvl)]);
                let base = (s * send) >> 15;
                let (pl, pr) = pan_gains(self.slots[16 + i].efpan);
                mix_l += (base * pl) >> 15;
                mix_r += (base * pr) >> 15;
            }
        }

        // 5. Apply 4-bit Master Volume (`MVOL`) and saturate to signed 16-bit stereo.
        let mv = i32::from(SEND_LEVEL_4BIT_LUT[(self.mvol & 0x0F) as usize]);
        let out_l = ((mix_l * mv) >> 15).clamp(-32768, 32767) as i16;
        let out_r = ((mix_r * mv) >> 15).clamp(-32768, 32767) as i16;

        self.total_samples = self.total_samples.wrapping_add(1);
        (out_l, out_r)
    }

    /// Convenience alias for [`Scsp::step_sample_i16`].
    #[inline]
    pub fn step_sample(&mut self) -> (i16, i16) {
        self.step_sample_i16()
    }

    /// Advance the SCSP by one `44.1 kHz` sample and return normalized stereo `(f32, f32)` in
    /// `[-1.0, 1.0)`.
    #[inline]
    pub fn step_sample_f32(&mut self) -> (f32, f32) {
        let (l, r) = self.step_sample_i16();
        (f32::from(l) / 32768.0, f32::from(r) / 32768.0)
    }

    /// Render `out.len()` consecutive `44.1 kHz` stereo `(i16, i16)` frames.
    pub fn step_samples_i16(&mut self, out: &mut [(i16, i16)]) {
        for frame in out.iter_mut() {
            *frame = self.step_sample_i16();
        }
    }

    /// Render `out.len()` consecutive `44.1 kHz` normalized stereo `(f32, f32)` frames.
    pub fn step_samples_f32(&mut self, out: &mut [(f32, f32)]) {
        for frame in out.iter_mut() {
            *frame = self.step_sample_f32();
        }
    }
}
