// SPDX-License-Identifier: MIT
//! Clean-room Sega Dreamcast Yamaha AICA Sound Coprocessor (`wasmulator-sound-aica`).
//!
//! Tier 1 standalone chip crate providing full Dreamcast AICA hardware emulation:
//! - **Reused ARM7DI @ `2.8224 MHz`** (`wasmulator-cpu-arm::Arm7Tdmi`, zero duplicated CPU code):
//!   exact `64` ARM7 cycles per `44.1 kHz` audio sample (`44_100 * 64 = 2_822_400 Hz`), `ARM_RESET`
//!   (`0x2C00` bit 0) reset-release semantics (`1 -> 0` resets ARM7 to `PC = 0` & flushes block
//!   cache), and automatic 4 KiB page cache invalidation on SH-4 Wave RAM writes.
//! - **`2 MiB` Wave RAM & Dual Address Maps**:
//!   - ARM7 internal space (`0x0000_0000..=0x007F_FFFF` mirrored 2 MiB Wave RAM,
//!     `0x0080_0000..=0x0080_FFFF` AICA registers).
//!   - SH-4 external space (`0x0070_0000..=0x0070_7FFF` AICA registers, `0x0071_0000..=0x0071_000F`
//!     Dreamcast RTC, `0x0080_0000..=0x009F_FFFF` 2 MiB Wave RAM).
//! - **64-Channel Yamaha AICA Sound Engine** (`0x0000..=0x1FFF`, `0x80` bytes/channel):
//!   PCM16, PCM8, Yamaha 4-bit ADPCM, streaming ADPCM, LFSR noise, looping (`LSA`/`LEA`),
//!   `KYONB`/`KYONEX`, monitor readback (`MSLC`/`LP`/`SGC`/`EG`/`CA`), fixed-point pitch with
//!   linear interpolation, 5-stage ADSR EG with deterministic `no_std` 1024-entry dB-to-linear
//!   LUT, per-channel 4-waveform pitch/amp LFO, unconditionally stable 2-pole resonant low-pass
//!   filter (bit-clean bypassed when flat/open), direct pan/send, DSP `MIXS` send, and master mix.
//! - **128-Step Programmable AICA DSP** (`0x3000..=0x45FF`, `0x2000..=0x2047`, `0x2804`):
//!   `COEF[128]`, `MADRS[64]`, `MPRO[128]`, `TEMP[128]`, `MEMS[32]`, `MIXS[16]`, `EFREG[16]`,
//!   `EXTS[2]`, 24-bit MAC, ring delay addressing, and 16-bit float `PACK`/`UNPACK` + `NOFL`.
//! - **3 Timers (`TIMA`/`TIMB`/`TIMC`)**, **Dual Interrupt Controllers** (ARM7 `SCIEB`/`SCIPD`/
//!   `SCIRE`/`SCILV0..2`/`INT_REQ`/`INT_CLR` driving `arm.set_fiq_line` + SH-4 `MCIEB`/`MCIPD`/
//!   `MCIRE` exposing `sh4_irq_pending`), and **Dreamcast RTC** (`RTC_HI`/`RTC_LO`/`RTC_CTRL`).
//! - Guest-only `serde` SaveState support (`postcard` & `serde_json` in `no_std` + `alloc`).

#![cfg_attr(not(feature = "std"), no_std)]
#![forbid(unsafe_code)]

extern crate alloc;

pub mod adpcm;
pub mod channel;
pub mod dsp;
mod serde_helpers;
pub mod tables;
pub mod timers_intc;

#[cfg(test)]
mod tests;

use alloc::boxed::Box;
use alloc::vec;
use alloc::vec::Vec;

#[cfg(feature = "serde")]
use serde::{Deserialize, Serialize};

pub use wasmulator_cpu_arm::{Arm7Tdmi, ArmV4T, BusArm, CpuArm, DecodedBlockCache};

pub use adpcm::{
    decode_yamaha_adpcm, encode_yamaha_adpcm, AdpcmState, ADPCM_SCALE_TABLE, ADPCM_STEP_INIT,
    ADPCM_STEP_MAX, ADPCM_STEP_MIN,
};
pub use channel::{
    Channel, EgState, FilterEgState, SampleFormat, FILTER_BYPASS_THRESHOLD, FILTER_MAX_LEVEL,
};
pub use dsp::{
    clamp_i24, clamp_i26, pack_aica_float, sign_extend_13, sign_extend_20, sign_extend_24,
    unpack_aica_float, Dsp, DspOp,
};
pub use tables::{
    filter_freq_coeff, pan_gains, DB_TO_LINEAR_LUT, EG_ATTACK_STEP, EG_DECAY_STEP, EG_MAX,
    FILTER_DAMP_LUT, FILTER_FREQ_LUT, FILTER_RATE_STEP, LFO_PHASE_INC, PAN_ATTEN_LUT,
    SEND_LEVEL_LUT,
};
pub use timers_intc::{
    irq_bit, AicaIntc, AicaRtc, AicaTimer, DC_RTC_DEFAULT_SECONDS, DC_RTC_UNIX_EPOCH_OFFSET,
};

/// Native Sega Dreamcast AICA output sample rate (`44,100 Hz`).
pub const AICA_SAMPLE_RATE_HZ: u32 = 44_100;

/// Exact ARM7DI clock cycles executed per `44.1 kHz` sample (`64`).
pub const AICA_ARM_CYCLES_PER_SAMPLE: u32 = 64;

/// AICA ARM7DI clock frequency (`44,100 * 64 = 2,822,400 Hz = 2.8224 MHz`).
pub const AICA_ARM_CLOCK_HZ: u32 = AICA_SAMPLE_RATE_HZ * AICA_ARM_CYCLES_PER_SAMPLE;

/// Total AICA Wave RAM size (`2 MiB = 0x20_0000` bytes).
pub const AICA_RAM_BYTES: usize = 2 * 1024 * 1024;

/// Address mask for 2 MiB Wave RAM (`0x1F_FFFF`).
pub const AICA_RAM_MASK: usize = AICA_RAM_BYTES - 1;

/// Number of hardware AICA sound channels (`64`).
pub const AICA_CHANNEL_COUNT: usize = 64;

/// Number of programmable DSP microprogram steps per sample (`128`).
pub const AICA_DSP_STEPS: usize = 128;

/// Canonical Sega Dreamcast AICA memory map & register offsets.
pub mod reg {
    // ---- SH-4 External Physical Memory Windows ----
    /// SH-4 AICA register aperture base (`0x0070_0000..=0x0070_7FFF`).
    pub const SH4_REG_BASE: u32 = 0x0070_0000;
    /// SH-4 AICA register aperture end (inclusive).
    pub const SH4_REG_END: u32 = 0x0070_7FFF;
    /// SH-4 Dreamcast RTC aperture base (`0x0071_0000..=0x0071_000F`).
    pub const SH4_RTC_BASE: u32 = 0x0071_0000;
    /// SH-4 Dreamcast RTC aperture end (inclusive).
    pub const SH4_RTC_END: u32 = 0x0071_000F;
    /// SH-4 2 MiB Wave RAM window base (`0x0080_0000..=0x009F_FFFF`).
    pub const SH4_RAM_BASE: u32 = 0x0080_0000;
    /// SH-4 2 MiB Wave RAM window end (inclusive).
    pub const SH4_RAM_END: u32 = 0x009F_FFFF;

    // ---- RTC Registers (SH-4 space) ----
    /// RTC upper 16 bits of 32-bit seconds counter.
    pub const RTC_HI: u32 = 0x0071_0000;
    /// RTC lower 16 bits of 32-bit seconds counter.
    pub const RTC_LO: u32 = 0x0071_0004;
    /// RTC control register (bit 0 = write-enable).
    pub const RTC_CTRL: u32 = 0x0071_0008;

    // ---- ARM7 Internal Memory Windows ----
    /// ARM7 mirrored 2 MiB Wave RAM window (`0x0000_0000..=0x007F_FFFF`).
    pub const ARM_RAM_END: u32 = 0x007F_FFFF;
    /// ARM7 AICA register aperture base (`0x0080_0000..=0x0080_FFFF`).
    pub const ARM_REG_BASE: u32 = 0x0080_0000;
    /// ARM7 AICA register aperture end (inclusive).
    pub const ARM_REG_END: u32 = 0x0080_FFFF;

    // ---- Per-Channel Register Offsets (`ch * 0x80 + CH_*`) ----
    pub const CH_STRIDE: u32 = 0x80;
    pub const CH_PLAY_CTRL: u32 = 0x00;
    pub const CH_SA_LO: u32 = 0x04;
    pub const CH_LSA: u32 = 0x08;
    pub const CH_LEA: u32 = 0x0C;
    pub const CH_ADSR1: u32 = 0x10;
    pub const CH_ADSR2: u32 = 0x14;
    pub const CH_PITCH: u32 = 0x18;
    pub const CH_LFO: u32 = 0x1C;
    pub const CH_DSP_SEND: u32 = 0x20;
    pub const CH_VOL_PAN: u32 = 0x24;
    pub const CH_TL_Q: u32 = 0x28;
    pub const CH_FLV0: u32 = 0x2C;
    pub const CH_FLV1: u32 = 0x30;
    pub const CH_FLV2: u32 = 0x34;
    pub const CH_FLV3: u32 = 0x38;
    pub const CH_FLV4: u32 = 0x3C;
    pub const CH_FAR_FD1R: u32 = 0x40;
    pub const CH_FD2R_FRR: u32 = 0x44;

    /// Compute the AICA register offset for channel `ch` (`0..64`) and intra-channel register `off`.
    #[inline]
    pub const fn channel_reg(ch: usize, off: u32) -> u32 {
        ((ch as u32) << 7) + off
    }

    // ---- DSP Effect Output Mixer (`0x2000..=0x2047`) ----
    /// Base of 18 `EFSDL`/`EFPAN` output registers (`16 EFREG + 2 EXTS`, stride 4 bytes).
    pub const EF_MIX_BASE: u32 = 0x2000;
    pub const EF_MIX_END: u32 = 0x2047;

    // ---- Common Control, Monitor, Timers, INTC & ARM Control (`0x2800..=0x2D07`) ----
    /// Master volume (`MVOL` bits `3:0`), `DAC18B` (bit 8), `MEM8MB` (bit 9), `MONO` (bit 15).
    pub const COMMON_CTRL: u32 = 0x2800;
    /// DSP Ring Buffer Pointer (`RBP` bits `11:0`) & Length (`RBL` bits `14:13`).
    pub const DSP_RING: u32 = 0x2804;
    /// MIDI input/status stub (`MIEMP`/`MOEMP`).
    pub const MIDI_IN: u32 = 0x2808;
    /// Monitor Slot Select (`MSLC` bits `13:8`, `AFSET` bits `15:14`).
    pub const MSLC: u32 = 0x280C;
    /// Monitored channel `LP` (bit 15), `SGC` (bits `14:13`), and `EG`/`FV` (bits `12:0`).
    pub const MONITOR_EG: u32 = 0x2810;
    /// Monitored channel Current Sample Address (`CA` bits `15:0`).
    pub const MONITOR_CA: u32 = 0x2814;
    /// Memory read/write inhibit debug register.
    pub const MRWINH: u32 = 0x2880;
    /// Timer A (`TACTL` bits `10:8`, `TIMA` bits `7:0`).
    pub const TIMA: u32 = 0x2890;
    /// Timer B (`TBCTL` bits `10:8`, `TIMB` bits `7:0`).
    pub const TIMB: u32 = 0x2894;
    /// Timer C (`TCCTL` bits `10:8`, `TIMC` bits `7:0`).
    pub const TIMC: u32 = 0x2898;
    /// ARM7 Sound CPU Interrupt Enable.
    pub const SCIEB: u32 = 0x289C;
    /// ARM7 Sound CPU Interrupt Pending.
    pub const SCIPD: u32 = 0x28A0;
    /// ARM7 Sound CPU Interrupt Reset (write-1-to-clear).
    pub const SCIRE: u32 = 0x28A4;
    /// ARM7 Sound CPU Interrupt Level bit-plane 0.
    pub const SCILV0: u32 = 0x28A8;
    /// ARM7 Sound CPU Interrupt Level bit-plane 1.
    pub const SCILV1: u32 = 0x28AC;
    /// ARM7 Sound CPU Interrupt Level bit-plane 2.
    pub const SCILV2: u32 = 0x28B0;
    /// SH-4 Main CPU Interrupt Enable.
    pub const MCIEB: u32 = 0x28B4;
    /// SH-4 Main CPU Interrupt Pending.
    pub const MCIPD: u32 = 0x28B8;
    /// SH-4 Main CPU Interrupt Reset (write-1-to-clear).
    pub const MCIRE: u32 = 0x28BC;
    /// ARM7DI Reset control (bit 0: `1` = held in reset, `0` = running).
    pub const ARM_RESET: u32 = 0x2C00;
    /// ARM7 latched highest pending interrupt priority level (`0..=7`).
    pub const INT_REQ: u32 = 0x2D00;
    /// ARM7 interrupt request clear/acknowledge (write clears latch & re-evaluates).
    pub const INT_CLR: u32 = 0x2D04;

    // ---- DSP Register Regions (`0x3000..=0x45FF`) ----
    pub const DSP_COEF_BASE: u32 = 0x3000;
    pub const DSP_MADRS_BASE: u32 = 0x3200;
    pub const DSP_MPRO_BASE: u32 = 0x3400;
    pub const DSP_TEMP_BASE: u32 = 0x4000;
    pub const DSP_MEMS_BASE: u32 = 0x4400;
    pub const DSP_MIXS_BASE: u32 = 0x4500;
    pub const DSP_EFREG_BASE: u32 = 0x4580;
    pub const DSP_EXTS_BASE: u32 = 0x45C0;
}

/// Encode a 13-bit signed DSP coefficient (`-4096..=+4095`) into AICA `COEF` register bits `15:3`.
#[inline]
pub const fn encode_dsp_coef(signed_13bit: i16) -> u16 {
    ((signed_13bit as u16) & 0x1FFF) << 3
}

/// Pure AICA hardware state owned separately from [`Arm7Tdmi`] so [`BusArm`] can be
/// implemented cleanly without borrow conflicts during ARM7 execution.
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct AicaCore {
    /// 2 MiB Wave RAM (`0x000000..=0x1FFFFF`).
    #[cfg_attr(feature = "serde", serde(with = "crate::serde_helpers::byte_vec"))]
    pub wave_ram: Vec<u8>,
    /// 64 hardware synthesis channels.
    #[cfg_attr(
        feature = "serde",
        serde(with = "crate::serde_helpers::boxed_array_fixed")
    )]
    pub channels: Box<[Channel; AICA_CHANNEL_COUNT]>,
    /// 128-step programmable AICA DSP.
    pub dsp: Dsp,
    /// 3 timers (`TIMA`/`TIMB`/`TIMC`) and dual ARM7/SH-4 interrupt controllers.
    pub intc: AicaIntc,
    /// Dreamcast AICA Real-Time Clock (`0x0071_0000..=0x0071_000F`).
    pub rtc: AicaRtc,
    /// Master Volume (`0x2800` bits `3:0`, `0` = muted .. `15` = 0 dB).
    pub mvol: u8,
    /// Mono downmix enable (`0x2800` bit 15).
    pub mono: bool,
    /// 18-bit DAC mode flag (`0x2800` bit 8, stored/readable).
    pub dac18b: bool,
    /// 8 MiB RAM mode flag (`0x2800` bit 9, stored/readable).
    pub mem8mb: bool,
    /// Monitor slot select (`0x280C` bits `13:8`, `0..=63`).
    pub mslc: u8,
    /// Monitor mode select (`0x280C` bits `15:14`, bit 0 selects filter `FV` vs `EG`).
    pub afset: u8,
    /// Memory read/write inhibit debug register (`0x2880` bits `3:0`).
    pub mrwinh: u8,
    /// ARM7DI reset line (`0x2C00` bit 0: `true` = held in reset, `false` = running).
    pub arm_reset: bool,
    /// Sub-sample ARM7 cycle overshoot carried to the next sample for exact `2.8224 MHz` pacing.
    pub arm_cycle_overshoot: u32,
    /// Total rendered `44.1 kHz` audio samples.
    pub total_samples: u64,

    /// Transient flag requesting an early break from `Arm7Tdmi::step_block` when ARM7 writes
    /// INTC, `ARM_RESET`, or mirrored Wave RAM so FIQ/reset/cache stay cycle-coherent.
    #[cfg_attr(feature = "serde", serde(skip))]
    arm_sync_yield: bool,
    /// Transient flag set if `ARM_RESET` transitions `1 -> 0` via bus write.
    #[cfg_attr(feature = "serde", serde(skip))]
    arm_reset_released: bool,
    /// Transient canonical 4 KiB page address written through a Wave RAM mirror (`>= 0x20_0000`).
    #[cfg_attr(feature = "serde", serde(skip))]
    arm_dirty_mirror_page: Option<u32>,
}

impl Default for AicaCore {
    fn default() -> Self {
        Self::new()
    }
}

impl AicaCore {
    /// Construct a freshly reset [`AicaCore`] with zeroed 2 MiB Wave RAM and ARM7 held in reset.
    pub fn new() -> Self {
        let channels_vec: Vec<Channel> = vec![Channel::new(); AICA_CHANNEL_COUNT];
        let channels_box: Box<[Channel]> = channels_vec.into_boxed_slice();
        let channels: Box<[Channel; AICA_CHANNEL_COUNT]> = match channels_box.try_into() {
            Ok(b) => b,
            Err(_) => unreachable!("allocated exact AICA_CHANNEL_COUNT channels"),
        };

        Self {
            wave_ram: vec![0u8; AICA_RAM_BYTES],
            channels,
            dsp: Dsp::new(),
            intc: AicaIntc::new(),
            rtc: AicaRtc::new(),
            mvol: 0,
            mono: false,
            dac18b: false,
            mem8mb: false,
            mslc: 0,
            afset: 0,
            mrwinh: 0,
            arm_reset: true,
            arm_cycle_overshoot: 0,
            total_samples: 0,
            arm_sync_yield: false,
            arm_reset_released: false,
            arm_dirty_mirror_page: None,
        }
    }

    /// Reset all registers, channels, DSP, timers, INTC, RTC, and clear Wave RAM.
    pub fn reset(&mut self) {
        self.wave_ram.fill(0);
        for ch in self.channels.iter_mut() {
            ch.reset();
        }
        self.dsp.reset();
        self.intc.reset();
        self.rtc.reset();
        self.mvol = 0;
        self.mono = false;
        self.dac18b = false;
        self.mem8mb = false;
        self.mslc = 0;
        self.afset = 0;
        self.mrwinh = 0;
        self.arm_reset = true;
        self.arm_cycle_overshoot = 0;
        self.total_samples = 0;
        self.arm_sync_yield = false;
        self.arm_reset_released = false;
        self.arm_dirty_mirror_page = None;
    }

    /// Side-effect-free 16-bit read of an aligned AICA register (`offset & 0x7FFC`).
    pub fn peek_reg_u16(&self, aligned_offset: u32) -> u16 {
        let off = aligned_offset & 0x7FFC;
        match off {
            0x0000..=0x1FFC => {
                let ch = ((off >> 7) & 0x3F) as usize;
                self.channels[ch].read_reg(off & 0x7C)
            }
            0x2000..=0x2044 => {
                let idx = ((off - 0x2000) >> 2) as usize;
                self.dsp.read_ef_mix(idx)
            }
            reg::COMMON_CTRL => {
                ((self.mono as u16) << 15)
                    | ((self.mem8mb as u16) << 9)
                    | ((self.dac18b as u16) << 8)
                    | u16::from(self.mvol & 0x0F)
            }
            reg::DSP_RING => self.dsp.read_ring_reg(),
            reg::MIDI_IN => {
                // Report empty MIDI IN/OUT FIFOs (MOEMP bit 12, MIEMP bit 8).
                (1 << 12) | (1 << 8)
            }
            reg::MSLC => (u16::from(self.afset & 3) << 14) | (u16::from(self.mslc & 0x3F) << 8),
            reg::MONITOR_EG => {
                let ch = &self.channels[usize::from(self.mslc & 0x3F)];
                let lp = if ch.lp_flag { 1u16 << 15 } else { 0 };
                let sgc = u16::from(ch.sgc_bits()) << 13;
                let level = if (self.afset & 1) != 0 {
                    ch.current_fv() & 0x1FFF
                } else {
                    ch.monitor_eg_13bit()
                };
                lp | sgc | level
            }
            reg::MONITOR_CA => {
                let ch = &self.channels[usize::from(self.mslc & 0x3F)];
                (ch.sample_pos & 0xFFFF) as u16
            }
            reg::MRWINH => u16::from(self.mrwinh & 0x0F),
            0x2890..=0x28BC | reg::INT_REQ | reg::INT_CLR => self.intc.read_reg(off),
            reg::ARM_RESET => self.arm_reset as u16,
            0x3000..=0x45FC => self.dsp.read_reg(off),
            _ => 0,
        }
    }

    /// 16-bit register read at aligned offset (`offset & 0x7FFC`), clearing `LP` on `0x2810` read.
    pub fn read_reg_u16_aligned(&mut self, aligned_offset: u32) -> u16 {
        let off = aligned_offset & 0x7FFC;
        let val = self.peek_reg_u16(off);
        if off == reg::MONITOR_EG {
            let idx = usize::from(self.mslc & 0x3F);
            self.channels[idx].lp_flag = false;
        }
        val
    }

    /// Read an 8-bit value from AICA register space (`offset & 0x7FFF`).
    #[inline]
    pub fn read_reg_u8(&mut self, offset: u32) -> u8 {
        let lane = offset & 3;
        if lane >= 2 {
            return 0;
        }
        let val = self.read_reg_u16_aligned(offset & 0x7FFC);
        (val >> (lane * 8)) as u8
    }

    /// Read a 16-bit value from AICA register space (`offset & 0x7FFF`).
    #[inline]
    pub fn read_reg_u16(&mut self, offset: u32) -> u16 {
        if (offset & 2) != 0 {
            return 0;
        }
        self.read_reg_u16_aligned(offset & 0x7FFC)
    }

    /// Read a 32-bit value from AICA register space (`offset & 0x7FFF`).
    #[inline]
    pub fn read_reg_u32(&mut self, offset: u32) -> u32 {
        u32::from(self.read_reg_u16_aligned(offset & 0x7FFC))
    }

    /// Write a masked 16-bit value to aligned AICA register (`offset & 0x7FFC`).
    ///
    /// Returns `true` if ARM7 FIQ or `ARM_RESET` state changed.
    pub fn write_reg_u16_masked(&mut self, aligned_offset: u32, val: u16, mask: u16) -> bool {
        if mask == 0 {
            return false;
        }
        let off = aligned_offset & 0x7FFC;
        match off {
            0x0000..=0x1FFC => {
                let ch_idx = ((off >> 7) & 0x3F) as usize;
                let kyonex = self.channels[ch_idx].write_reg(off & 0x7C, val, mask);
                if kyonex {
                    for ch in self.channels.iter_mut() {
                        ch.apply_kyonex();
                    }
                }
                false
            }
            0x2000..=0x2044 => {
                let idx = ((off - 0x2000) >> 2) as usize;
                self.dsp.write_ef_mix(idx, val, mask);
                false
            }
            reg::COMMON_CTRL => {
                let next = (self.peek_reg_u16(off) & !mask) | (val & mask);
                self.mono = (next & (1 << 15)) != 0;
                self.mem8mb = (next & (1 << 9)) != 0;
                self.dac18b = (next & (1 << 8)) != 0;
                self.mvol = (next & 0x0F) as u8;
                false
            }
            reg::DSP_RING => {
                self.dsp.write_ring_reg(val, mask);
                false
            }
            reg::MSLC => {
                let next = (self.peek_reg_u16(off) & !mask) | (val & mask);
                self.afset = ((next >> 14) & 3) as u8;
                self.mslc = ((next >> 8) & 0x3F) as u8;
                false
            }
            reg::MRWINH => {
                let next = (self.peek_reg_u16(off) & !mask) | (val & mask);
                self.mrwinh = (next & 0x0F) as u8;
                false
            }
            0x2890..=0x28BC | reg::INT_REQ | reg::INT_CLR => self.intc.write_reg(off, val, mask),
            reg::ARM_RESET => {
                if (mask & 1) != 0 {
                    let prev = self.arm_reset;
                    let next = (val & 1) != 0;
                    self.arm_reset = next;
                    if prev && !next {
                        self.arm_reset_released = true;
                        self.arm_cycle_overshoot = 0;
                    }
                    return prev != next;
                }
                false
            }
            0x3000..=0x45FC => {
                self.dsp.write_reg(off, val, mask);
                false
            }
            _ => false,
        }
    }

    /// Write an 8-bit value to AICA register space (`offset & 0x7FFF`).
    #[inline]
    pub fn write_reg_u8(&mut self, offset: u32, val: u8) -> bool {
        let lane = offset & 3;
        match lane {
            0 => self.write_reg_u16_masked(offset & 0x7FFC, u16::from(val), 0x00FF),
            1 => self.write_reg_u16_masked(offset & 0x7FFC, u16::from(val) << 8, 0xFF00),
            _ => false,
        }
    }

    /// Write a 16-bit value to AICA register space (`offset & 0x7FFF`).
    #[inline]
    pub fn write_reg_u16(&mut self, offset: u32, val: u16) -> bool {
        if (offset & 2) != 0 {
            return false;
        }
        self.write_reg_u16_masked(offset & 0x7FFC, val, 0xFFFF)
    }

    /// Write a 32-bit value to AICA register space (`offset & 0x7FFF`).
    #[inline]
    pub fn write_reg_u32(&mut self, offset: u32, val: u32) -> bool {
        self.write_reg_u16_masked(offset & 0x7FFC, val as u16, 0xFFFF)
    }

    /// Render one `44.1 kHz` audio sample across all 64 channels, the 128-step DSP, and master mix.
    pub fn step_audio_sample(&mut self) -> (i16, i16) {
        let mut mix_l: i32 = 0;
        let mut mix_r: i32 = 0;

        // 1. Step all 64 synthesis channels -> direct stereo mix + DSP MIXS[0..15].
        for ch in self.channels.iter_mut() {
            if !ch.active {
                continue;
            }
            let sample = ch.step_sample(&self.wave_ram);
            if sample == 0 {
                continue;
            }

            if ch.disdl > 0 {
                let send = i32::from(SEND_LEVEL_LUT[(ch.disdl & 0x0F) as usize]);
                let base = (sample * send) >> 15;
                let (pl, pr) = pan_gains(ch.dipan);
                mix_l += (base * pl) >> 15;
                mix_r += (base * pr) >> 15;
            }

            if ch.imxl > 0 {
                let imx = i32::from(SEND_LEVEL_LUT[(ch.imxl & 0x0F) as usize]);
                // Scale 16-bit sample into 20-bit MIXS (`<< 4` relative to Q15 >> 15 -> `>> 11`).
                let to_dsp = (sample * imx) >> 11;
                let isel = usize::from(ch.isel & 0x0F);
                self.dsp.mixs[isel] = (self.dsp.mixs[isel] + to_dsp).clamp(-524_288, 524_287);
            }
        }

        // 2. Execute 128-step programmable DSP.
        self.dsp.step(&mut self.wave_ram);

        // 3. Mix 16 EFREG outputs (`0..16`) + 2 EXTS external CD-DA stereo inputs (`16..18`).
        for i in 0..16 {
            let lvl = self.dsp.efsdl[i] & 0x0F;
            if lvl > 0 {
                let s = i32::from(self.dsp.efreg[i]);
                let send = i32::from(SEND_LEVEL_LUT[usize::from(lvl)]);
                let base = (s * send) >> 15;
                let (pl, pr) = pan_gains(self.dsp.efpan[i]);
                mix_l += (base * pl) >> 15;
                mix_r += (base * pr) >> 15;
            }
        }
        for i in 0..2 {
            let lvl = self.dsp.efsdl[16 + i] & 0x0F;
            if lvl > 0 {
                let s = i32::from(self.dsp.exts[i]);
                let send = i32::from(SEND_LEVEL_LUT[usize::from(lvl)]);
                let base = (s * send) >> 15;
                let (pl, pr) = pan_gains(self.dsp.efpan[16 + i]);
                mix_l += (base * pl) >> 15;
                mix_r += (base * pr) >> 15;
            }
        }

        // 4. Optional mono folddown & 4-bit Master Volume (`MVOL`).
        if self.mono {
            let m = (mix_l + mix_r) >> 1;
            mix_l = m;
            mix_r = m;
        }
        let mv = i32::from(SEND_LEVEL_LUT[(self.mvol & 0x0F) as usize]);
        let out_l = ((mix_l * mv) >> 15).clamp(-32768, 32767) as i16;
        let out_r = ((mix_r * mv) >> 15).clamp(-32768, 32767) as i16;

        self.total_samples = self.total_samples.wrapping_add(1);
        (out_l, out_r)
    }

    #[inline]
    fn ram_read16(&self, addr: u32) -> u16 {
        let a = (addr as usize) & AICA_RAM_MASK;
        let lo = self.wave_ram[a];
        let hi = self.wave_ram[(a + 1) & AICA_RAM_MASK];
        u16::from_le_bytes([lo, hi])
    }

    #[inline]
    fn ram_read32(&self, addr: u32) -> u32 {
        let a = (addr as usize) & AICA_RAM_MASK;
        let b0 = self.wave_ram[a];
        let b1 = self.wave_ram[(a + 1) & AICA_RAM_MASK];
        let b2 = self.wave_ram[(a + 2) & AICA_RAM_MASK];
        let b3 = self.wave_ram[(a + 3) & AICA_RAM_MASK];
        u32::from_le_bytes([b0, b1, b2, b3])
    }

    #[inline]
    fn ram_write16(&mut self, addr: u32, val: u16) {
        let a = (addr as usize) & AICA_RAM_MASK;
        let bytes = val.to_le_bytes();
        self.wave_ram[a] = bytes[0];
        self.wave_ram[(a + 1) & AICA_RAM_MASK] = bytes[1];
    }

    #[inline]
    fn ram_write32(&mut self, addr: u32, val: u32) {
        let a = (addr as usize) & AICA_RAM_MASK;
        let bytes = val.to_le_bytes();
        self.wave_ram[a] = bytes[0];
        self.wave_ram[(a + 1) & AICA_RAM_MASK] = bytes[1];
        self.wave_ram[(a + 2) & AICA_RAM_MASK] = bytes[2];
        self.wave_ram[(a + 3) & AICA_RAM_MASK] = bytes[3];
    }

    #[inline]
    fn note_arm_ram_write(&mut self, addr: u32) {
        if (addr & 0x0060_0000) != 0 {
            self.arm_dirty_mirror_page = Some(addr & 0x001F_F000);
            self.arm_sync_yield = true;
        }
    }
}

impl BusArm for AicaCore {
    #[inline]
    fn read8(&mut self, addr: u32) -> (u8, u32) {
        if addr <= reg::ARM_RAM_END {
            (self.wave_ram[(addr as usize) & AICA_RAM_MASK], 1)
        } else if (reg::ARM_REG_BASE..=reg::ARM_REG_END).contains(&addr) {
            (self.read_reg_u8(addr & 0x7FFF), 1)
        } else {
            (0, 1)
        }
    }

    #[inline]
    fn read16(&mut self, addr: u32) -> (u16, u32) {
        let aligned = addr & !1;
        if aligned <= reg::ARM_RAM_END {
            (self.ram_read16(aligned), 1)
        } else if (reg::ARM_REG_BASE..=reg::ARM_REG_END).contains(&aligned) {
            (self.read_reg_u16(aligned & 0x7FFF), 1)
        } else {
            (0, 1)
        }
    }

    #[inline]
    fn read32(&mut self, addr: u32) -> (u32, u32) {
        let aligned = addr & !3;
        if aligned <= reg::ARM_RAM_END {
            (self.ram_read32(aligned), 1)
        } else if (reg::ARM_REG_BASE..=reg::ARM_REG_END).contains(&aligned) {
            (self.read_reg_u32(aligned & 0x7FFF), 1)
        } else {
            (0, 1)
        }
    }

    #[inline]
    fn write8(&mut self, addr: u32, val: u8) -> u32 {
        if addr <= reg::ARM_RAM_END {
            self.wave_ram[(addr as usize) & AICA_RAM_MASK] = val;
            self.note_arm_ram_write(addr);
        } else if (reg::ARM_REG_BASE..=reg::ARM_REG_END).contains(&addr)
            && self.write_reg_u8(addr & 0x7FFF, val)
        {
            self.arm_sync_yield = true;
        }
        1
    }

    #[inline]
    fn write16(&mut self, addr: u32, val: u16) -> u32 {
        let aligned = addr & !1;
        if aligned <= reg::ARM_RAM_END {
            self.ram_write16(aligned, val);
            self.note_arm_ram_write(aligned);
        } else if (reg::ARM_REG_BASE..=reg::ARM_REG_END).contains(&aligned)
            && self.write_reg_u16(aligned & 0x7FFF, val)
        {
            self.arm_sync_yield = true;
        }
        1
    }

    #[inline]
    fn write32(&mut self, addr: u32, val: u32) -> u32 {
        let aligned = addr & !3;
        if aligned <= reg::ARM_RAM_END {
            self.ram_write32(aligned, val);
            self.note_arm_ram_write(aligned);
        } else if (reg::ARM_REG_BASE..=reg::ARM_REG_END).contains(&aligned)
            && self.write_reg_u32(aligned & 0x7FFF, val)
        {
            self.arm_sync_yield = true;
        }
        1
    }

    #[inline]
    fn peek32(&self, addr: u32) -> u32 {
        let aligned = addr & !3;
        if aligned <= reg::ARM_RAM_END {
            self.ram_read32(aligned)
        } else if (reg::ARM_REG_BASE..=reg::ARM_REG_END).contains(&aligned) {
            u32::from(self.peek_reg_u16(aligned & 0x7FFC))
        } else {
            0
        }
    }

    #[inline]
    fn fetch_cycles(&mut self, _addr: u32, _thumb: bool) -> u32 {
        1
    }

    #[inline]
    fn should_yield(&self) -> bool {
        self.arm_sync_yield
    }
}

/// Complete Sega Dreamcast Yamaha AICA Sound Coprocessor (`Arm7Tdmi` + [`AicaCore`]).
///
/// Guest-only `serde` SaveState serializes `arm` (`CpuCore<ArmV4T>`, skipping the decoded block
/// cache) and `core` (2 MiB Wave RAM, 64 channels, 128-step DSP, timers, dual INTC, and RTC).
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct Aica {
    /// Reused ARM7DI (`Arm7Tdmi` / `CpuArm<ArmV4T, DecodedBlockCache>`) @ `2.8224 MHz`.
    pub arm: Arm7Tdmi,
    /// AICA Wave RAM, 64-channel sound engine, 128-step DSP, timers, INTC, and RTC.
    pub core: AicaCore,
}

impl Default for Aica {
    fn default() -> Self {
        Self::new()
    }
}

impl Aica {
    /// Construct a new Dreamcast AICA in hardware reset state (`ARM_RESET = 1`, zeroed Wave RAM).
    pub fn new() -> Self {
        let mut arm = Arm7Tdmi::new();
        arm.reset();
        Self {
            arm,
            core: AicaCore::new(),
        }
    }

    /// Reset the ARM7DI core and all AICA registers, channels, DSP, timers, INTC, RTC, and RAM.
    pub fn reset(&mut self) {
        self.core.reset();
        self.arm.reset();
        self.arm.set_fiq_line(false);
        self.arm.set_irq_line(false);
    }

    /// Enforce invariants and rebuild transient caches after loading a `serde` SaveState.
    ///
    /// Guarantees Wave RAM is exactly 2 MiB (`2_097_152` bytes), recomputes DSP active state,
    /// invalidates the ARM7DI decoded block cache, and syncs the ARM7 `FIQ` input line.
    pub fn post_load_restore(&mut self) {
        if self.core.wave_ram.len() != AICA_RAM_BYTES {
            self.core.wave_ram.resize(AICA_RAM_BYTES, 0);
        }
        self.core.dsp.recompute_mpro_active();
        self.core.arm_sync_yield = false;
        self.core.arm_reset_released = false;
        self.core.arm_dirty_mirror_page = None;
        self.arm.invalidate_all();
        self.arm.set_fiq_line(self.core.intc.fiq_asserted());
    }

    /// Immutable reference to the embedded `Arm7Tdmi` sound CPU.
    #[inline]
    pub const fn arm(&self) -> &Arm7Tdmi {
        &self.arm
    }

    /// Mutable reference to the embedded `Arm7Tdmi` sound CPU.
    #[inline]
    pub fn arm_mut(&mut self) -> &mut Arm7Tdmi {
        &mut self.arm
    }

    /// Immutable reference to the 2 MiB Wave RAM slice.
    #[inline]
    pub fn wave_ram(&self) -> &[u8] {
        &self.core.wave_ram
    }

    /// Returns `true` when the ARM7DI is currently held in reset (`0x2C00` bit 0 == `1`).
    #[inline]
    pub const fn arm_in_reset(&self) -> bool {
        self.core.arm_reset
    }

    /// Returns `true` when an unmasked AICA interrupt is pending for the SH-4 main CPU.
    #[inline]
    pub const fn sh4_irq_pending(&self) -> bool {
        self.core.intc.sh4_irq_pending()
    }

    /// Set external CD-DA stereo input (`EXTS[0]`, `EXTS[1]`) mixed through `EFSDL[16..18]` and
    /// readable inside DSP microcode at `IRA = 0x30 / 0x31`.
    #[inline]
    pub fn set_cdda_input(&mut self, left: i16, right: i16) {
        self.core.dsp.exts[0] = left;
        self.core.dsp.exts[1] = right;
    }

    /// Advance the Dreamcast RTC by one full second explicitly.
    #[inline]
    pub fn tick_rtc_second(&mut self) {
        self.core.rtc.tick_second();
    }

    /// Invalidate all 4 ARM7 Wave RAM mirror mappings (`0x0000_0000..=0x007F_FFFF`) for the
    /// 4 KiB page containing canonical Wave RAM offset `canonical_addr`.
    #[inline]
    fn invalidate_arm_ram_page(&mut self, canonical_addr: u32) {
        let base = canonical_addr & 0x001F_F000;
        self.arm.invalidate_page(base);
        self.arm.invalidate_page(base | 0x0020_0000);
        self.arm.invalidate_page(base | 0x0040_0000);
        self.arm.invalidate_page(base | 0x0060_0000);
    }

    /// Invalidate every 4 KiB page touched by a Wave RAM write starting at `offset` of `len` bytes.
    #[inline]
    fn invalidate_arm_ram_range(&mut self, offset: u32, len: usize) {
        if len == 0 {
            return;
        }
        if len >= AICA_RAM_BYTES {
            self.arm.invalidate_all();
            return;
        }
        let first_page = (offset & (AICA_RAM_MASK as u32)) & 0x001F_F000;
        let last_off = offset.wrapping_add((len - 1) as u32) & (AICA_RAM_MASK as u32);
        let last_page = last_off & 0x001F_F000;

        let mut page = first_page;
        loop {
            self.invalidate_arm_ram_page(page);
            if page == last_page {
                break;
            }
            page = (page + 0x1000) & 0x001F_F000;
        }
    }

    /// Apply any pending ARM7 reset release (`1 -> 0` on `0x2C00`) and synchronize `FIQ` line.
    #[inline]
    fn sync_arm_control(&mut self) {
        if self.core.arm_reset_released {
            self.core.arm_reset_released = false;
            self.arm.reset();
            self.core.arm_cycle_overshoot = 0;
        }
        if let Some(page) = self.core.arm_dirty_mirror_page.take() {
            self.invalidate_arm_ram_page(page);
        }
        self.arm.set_fiq_line(self.core.intc.fiq_asserted());
    }

    // ---- SH-4 Wave RAM Accessors (with automatic ARM7 block-cache page invalidation) ----

    /// Read 8-bit byte from 2 MiB Wave RAM at `offset` (`0..0x20_0000`).
    #[inline]
    pub fn sh4_read_ram_u8(&self, offset: u32) -> u8 {
        self.core.wave_ram[(offset as usize) & AICA_RAM_MASK]
    }

    /// Read little-endian 16-bit halfword from 2 MiB Wave RAM at `offset`.
    #[inline]
    pub fn sh4_read_ram_u16(&self, offset: u32) -> u16 {
        self.core.ram_read16(offset)
    }

    /// Read little-endian 32-bit word from 2 MiB Wave RAM at `offset`.
    #[inline]
    pub fn sh4_read_ram_u32(&self, offset: u32) -> u32 {
        self.core.ram_read32(offset)
    }

    /// Copy a slice out of 2 MiB Wave RAM starting at `offset` (wrapping cleanly at 2 MiB).
    pub fn sh4_read_ram_slice(&self, offset: u32, dst: &mut [u8]) {
        for (i, byte) in dst.iter_mut().enumerate() {
            *byte = self.core.wave_ram[((offset as usize).wrapping_add(i)) & AICA_RAM_MASK];
        }
    }

    /// Write 8-bit byte to 2 MiB Wave RAM and invalidate the corresponding ARM7 4 KiB page.
    #[inline]
    pub fn sh4_write_ram_u8(&mut self, offset: u32, val: u8) {
        self.core.wave_ram[(offset as usize) & AICA_RAM_MASK] = val;
        self.invalidate_arm_ram_page(offset);
    }

    /// Write little-endian 16-bit halfword to 2 MiB Wave RAM and invalidate affected ARM7 page(s).
    #[inline]
    pub fn sh4_write_ram_u16(&mut self, offset: u32, val: u16) {
        self.core.ram_write16(offset, val);
        self.invalidate_arm_ram_range(offset, 2);
    }

    /// Write little-endian 32-bit word to 2 MiB Wave RAM and invalidate affected ARM7 page(s).
    #[inline]
    pub fn sh4_write_ram_u32(&mut self, offset: u32, val: u32) {
        self.core.ram_write32(offset, val);
        self.invalidate_arm_ram_range(offset, 4);
    }

    /// Copy `data` into 2 MiB Wave RAM (e.g., G2 DMA / ARM driver upload) and invalidate every
    /// affected ARM7 4 KiB block-cache page.
    pub fn sh4_write_ram_slice(&mut self, offset: u32, data: &[u8]) {
        if data.is_empty() {
            return;
        }
        for (i, &b) in data.iter().enumerate() {
            self.core.wave_ram[((offset as usize).wrapping_add(i)) & AICA_RAM_MASK] = b;
        }
        self.invalidate_arm_ram_range(offset, data.len());
    }

    // ---- SH-4 AICA Register Accessors (`0x0000..=0x7FFF` register offset) ----

    /// Read 8-bit AICA register at offset `0x0000..=0x7FFF`.
    #[inline]
    pub fn sh4_read_reg_u8(&mut self, offset: u32) -> u8 {
        self.core.read_reg_u8(offset)
    }

    /// Read 16-bit AICA register at offset `0x0000..=0x7FFF`.
    #[inline]
    pub fn sh4_read_reg_u16(&mut self, offset: u32) -> u16 {
        self.core.read_reg_u16(offset)
    }

    /// Read 32-bit AICA register at offset `0x0000..=0x7FFF`.
    #[inline]
    pub fn sh4_read_reg_u32(&mut self, offset: u32) -> u32 {
        self.core.read_reg_u32(offset)
    }

    /// Write 8-bit AICA register at offset `0x0000..=0x7FFF` (syncing ARM reset/FIQ).
    #[inline]
    pub fn sh4_write_reg_u8(&mut self, offset: u32, val: u8) {
        if self.core.write_reg_u8(offset, val) {
            self.sync_arm_control();
        }
    }

    /// Write 16-bit AICA register at offset `0x0000..=0x7FFF` (syncing ARM reset/FIQ).
    #[inline]
    pub fn sh4_write_reg_u16(&mut self, offset: u32, val: u16) {
        if self.core.write_reg_u16(offset, val) {
            self.sync_arm_control();
        }
    }

    /// Write 32-bit AICA register at offset `0x0000..=0x7FFF` (syncing ARM reset/FIQ).
    #[inline]
    pub fn sh4_write_reg_u32(&mut self, offset: u32, val: u32) {
        if self.core.write_reg_u32(offset, val) {
            self.sync_arm_control();
        }
    }

    // ---- SH-4 RTC Accessors (`0x0071_0000..=0x0071_000F`) ----

    /// Read 32-bit RTC register (`0x00` = `RTC_HI`, `0x04` = `RTC_LO`, `0x08` = `RTC_CTRL`).
    #[inline]
    pub const fn sh4_read_rtc_u32(&self, offset: u32) -> u32 {
        self.core.rtc.read_u32(offset)
    }

    /// Write 32-bit RTC register (`0x00` = `RTC_HI`, `0x04` = `RTC_LO`, `0x08` = `RTC_CTRL`).
    #[inline]
    pub fn sh4_write_rtc_u32(&mut self, offset: u32, val: u32) {
        self.core.rtc.write_u32(offset, val);
    }

    // ---- Unified SH-4 Physical Address Space (`0x0070_0000..=0x009F_FFFF`) ----

    /// Unified SH-4 8-bit read across AICA registers (`0x0070_0000..=0x0070_7FFF`),
    /// RTC (`0x0071_0000..=0x0071_000F`), and 2 MiB Wave RAM (`0x0080_0000..=0x009F_FFFF`).
    #[inline]
    pub fn sh4_read_u8(&mut self, addr: u32) -> u8 {
        let phys = addr & 0x1FFF_FFFF;
        if (reg::SH4_REG_BASE..=reg::SH4_REG_END).contains(&phys) {
            self.sh4_read_reg_u8(phys - reg::SH4_REG_BASE)
        } else if (reg::SH4_RTC_BASE..=reg::SH4_RTC_END).contains(&phys) {
            let word = self.sh4_read_rtc_u32(phys - reg::SH4_RTC_BASE);
            (word >> ((phys & 3) * 8)) as u8
        } else if (reg::SH4_RAM_BASE..=reg::SH4_RAM_END).contains(&phys) {
            self.sh4_read_ram_u8(phys - reg::SH4_RAM_BASE)
        } else {
            0
        }
    }

    /// Unified SH-4 16-bit read across AICA registers, RTC, and 2 MiB Wave RAM.
    #[inline]
    pub fn sh4_read_u16(&mut self, addr: u32) -> u16 {
        let phys = addr & 0x1FFF_FFFF;
        if (reg::SH4_REG_BASE..=reg::SH4_REG_END).contains(&phys) {
            self.sh4_read_reg_u16(phys - reg::SH4_REG_BASE)
        } else if (reg::SH4_RTC_BASE..=reg::SH4_RTC_END).contains(&phys) {
            if (phys & 2) == 0 {
                self.sh4_read_rtc_u32(phys - reg::SH4_RTC_BASE) as u16
            } else {
                0
            }
        } else if (reg::SH4_RAM_BASE..=reg::SH4_RAM_END).contains(&phys) {
            self.sh4_read_ram_u16(phys - reg::SH4_RAM_BASE)
        } else {
            0
        }
    }

    /// Unified SH-4 32-bit read across AICA registers, RTC, and 2 MiB Wave RAM.
    #[inline]
    pub fn sh4_read_u32(&mut self, addr: u32) -> u32 {
        let phys = addr & 0x1FFF_FFFF;
        if (reg::SH4_REG_BASE..=reg::SH4_REG_END).contains(&phys) {
            self.sh4_read_reg_u32(phys - reg::SH4_REG_BASE)
        } else if (reg::SH4_RTC_BASE..=reg::SH4_RTC_END).contains(&phys) {
            self.sh4_read_rtc_u32(phys - reg::SH4_RTC_BASE)
        } else if (reg::SH4_RAM_BASE..=reg::SH4_RAM_END).contains(&phys) {
            self.sh4_read_ram_u32(phys - reg::SH4_RAM_BASE)
        } else {
            0
        }
    }

    /// Unified SH-4 8-bit write across AICA registers, RTC, and 2 MiB Wave RAM.
    #[inline]
    pub fn sh4_write_u8(&mut self, addr: u32, val: u8) {
        let phys = addr & 0x1FFF_FFFF;
        if (reg::SH4_REG_BASE..=reg::SH4_REG_END).contains(&phys) {
            self.sh4_write_reg_u8(phys - reg::SH4_REG_BASE, val);
        } else if (reg::SH4_RTC_BASE..=reg::SH4_RTC_END).contains(&phys) {
            if (phys & 3) == 0 {
                self.sh4_write_rtc_u32(phys - reg::SH4_RTC_BASE, u32::from(val));
            }
        } else if (reg::SH4_RAM_BASE..=reg::SH4_RAM_END).contains(&phys) {
            self.sh4_write_ram_u8(phys - reg::SH4_RAM_BASE, val);
        }
    }

    /// Unified SH-4 16-bit write across AICA registers, RTC, and 2 MiB Wave RAM.
    #[inline]
    pub fn sh4_write_u16(&mut self, addr: u32, val: u16) {
        let phys = addr & 0x1FFF_FFFF;
        if (reg::SH4_REG_BASE..=reg::SH4_REG_END).contains(&phys) {
            self.sh4_write_reg_u16(phys - reg::SH4_REG_BASE, val);
        } else if (reg::SH4_RTC_BASE..=reg::SH4_RTC_END).contains(&phys) {
            if (phys & 2) == 0 {
                self.sh4_write_rtc_u32(phys - reg::SH4_RTC_BASE, u32::from(val));
            }
        } else if (reg::SH4_RAM_BASE..=reg::SH4_RAM_END).contains(&phys) {
            self.sh4_write_ram_u16(phys - reg::SH4_RAM_BASE, val);
        }
    }

    /// Unified SH-4 32-bit write across AICA registers, RTC, and 2 MiB Wave RAM.
    #[inline]
    pub fn sh4_write_u32(&mut self, addr: u32, val: u32) {
        let phys = addr & 0x1FFF_FFFF;
        if (reg::SH4_REG_BASE..=reg::SH4_REG_END).contains(&phys) {
            self.sh4_write_reg_u32(phys - reg::SH4_REG_BASE, val);
        } else if (reg::SH4_RTC_BASE..=reg::SH4_RTC_END).contains(&phys) {
            self.sh4_write_rtc_u32(phys - reg::SH4_RTC_BASE, val);
        } else if (reg::SH4_RAM_BASE..=reg::SH4_RAM_END).contains(&phys) {
            self.sh4_write_ram_u32(phys - reg::SH4_RAM_BASE, val);
        }
    }

    // ---- Stepping & Audio Generation ----

    /// Execute up to `cycles` ARM7DI cycles (no-op while held in reset), handling mid-quantum
    /// INTC / `ARM_RESET` / mirrored-RAM yields cleanly for cycle-accurate FIQ delivery.
    ///
    /// Returns the total ARM7 cycles executed.
    pub fn step_arm_cycles(&mut self, cycles: u32) -> u32 {
        if self.core.arm_reset || cycles == 0 {
            return 0;
        }

        let mut remaining = cycles;
        let mut total = 0u32;

        while remaining > 0 && !self.core.arm_reset {
            self.sync_arm_control();
            self.core.arm_sync_yield = false;
            let ran = self.arm.step_block(&mut self.core, remaining);
            total = total.saturating_add(ran);
            self.sync_arm_control();

            if ran >= remaining {
                self.core.arm_cycle_overshoot = ran - remaining;
                break;
            }
            remaining -= ran;
            if ran == 0 {
                break;
            }
        }

        total
    }

    /// Advance the entire AICA by one `44.1 kHz` audio sample:
    /// 1. Executes exact `64` ARM7DI cycles (accounting for any prior instruction overshoot).
    /// 2. Steps Timers A/B/C and Sample IRQ, updating ARM7 `FIQ` and SH-4 IRQ pending lines.
    /// 3. Advances the Dreamcast RTC 44.1 kHz sample accumulator.
    /// 4. Renders all 64 sound channels, executes the 128-step DSP, and returns stereo `(i16, i16)`.
    #[inline]
    pub fn step_sample_i16(&mut self) -> (i16, i16) {
        if !self.core.arm_reset {
            let carry = self.core.arm_cycle_overshoot;
            if carry >= AICA_ARM_CYCLES_PER_SAMPLE {
                self.core.arm_cycle_overshoot = carry - AICA_ARM_CYCLES_PER_SAMPLE;
            } else {
                self.core.arm_cycle_overshoot = 0;
                let budget = AICA_ARM_CYCLES_PER_SAMPLE - carry;
                let _ = self.step_arm_cycles(budget);
            }
        }

        self.core.intc.step_sample();
        self.arm.set_fiq_line(self.core.intc.fiq_asserted());
        self.core.rtc.tick_sample();

        self.core.step_audio_sample()
    }

    /// Convenience alias for [`Aica::step_sample_i16`].
    #[inline]
    pub fn step_sample(&mut self) -> (i16, i16) {
        self.step_sample_i16()
    }

    /// Advance the AICA by one `44.1 kHz` sample and return normalized stereo `(f32, f32)` in
    /// `[-1.0, 1.0)`.
    #[inline]
    pub fn step_sample_f32(&mut self) -> (f32, f32) {
        let (l, r) = self.step_sample_i16();
        (f32::from(l) / 32768.0, f32::from(r) / 32768.0)
    }

    /// Render `out.len()` consecutive `44.1 kHz` stereo `(i16, i16)` frames.
    pub fn step_samples_i16(&mut self, out: &mut [(i16, i16)]) {
        for slot in out.iter_mut() {
            *slot = self.step_sample_i16();
        }
    }

    /// Render `out.len()` consecutive `44.1 kHz` normalized stereo `(f32, f32)` frames.
    pub fn step_samples_f32(&mut self, out: &mut [(f32, f32)]) {
        for slot in out.iter_mut() {
            *slot = self.step_sample_f32();
        }
    }
}
