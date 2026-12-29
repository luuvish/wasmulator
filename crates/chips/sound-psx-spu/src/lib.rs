// SPDX-License-Identifier: MIT
//! Clean-room PlayStation 1 (PSX) 24-Channel Sound Processing Unit (`wasmulator-sound-psx-spu`).
//!
//! Tier 1 standalone chip crate providing full PS1 SPU hardware synthesis:
//! - `512 KiB` Sound RAM (`0x00000..=0x7FFFF`) with 32-halfword manual transfer FIFO
//!   (`0x1F80_1DA6`/`0x1F80_1DA8`), DMA4 read/write, and `IRQ9` address-match trap (`0x1F80_1DA4`)
//! - **24 ADPCM Voices**: Sony 4-bit ADPCM 16-byte block decoding (5 filter pairs, shift `0..=12`,
//!   loop-start/repeat/end flags, `KON`/`KOFF`/`ENDX`), 16-bit pitch counter with **4-tap Gaussian
//!   interpolation LUT**, channel-to-channel **Pitch Modulation (`PMON`)**, global 16-bit LFSR
//!   **White Noise Generator (`NON`)**, and exact hardware **ADSR** linear/exponential envelopes
//! - **Stereo Mixer & Capture Buffers**: Main L/R + Voice L/R volume & sweep, CD-DA/XA & external
//!   stereo inputs (`CDVOL`/`EXTVOL`), and `0x0000..=0x0FFF` Sound RAM capture ring buffers for
//!   CD L/R and Voice 1 / Voice 3
//! - **PSX Hardware Reverb**: All 32 reverb registers (`0x1F80_1DC0..=0x1F80_1DFE`), `mBASE` ring
//!   buffer, same/diff-side reflection, 4-tap comb filters, 2-stage all-pass filters, and 39-tap
//!   half-band FIR `44.1 kHz <-> 22.05 kHz` downsampling/upsampling
//! - `44,100 Hz` stereo `(i16, i16)` and `(f32, f32)` output ready for
//!   `wasmulator-runtime-common::DrcResampler`, plus guest-only `serde` SaveState snapshots.
//!
//! `#![no_std]` (+ `alloc`) compatible, `#![forbid(unsafe_code)]`, zero `dyn` in hot loops.

#![cfg_attr(not(feature = "std"), no_std)]
#![forbid(unsafe_code)]

extern crate alloc;

pub mod adpcm;
pub mod envelope;
pub mod gaussian;
pub mod reverb;
pub mod voice;

use alloc::vec;
use alloc::vec::Vec;

pub use adpcm::{
    encode_adpcm_block, AdpcmDecoder, AdpcmFlags, AdpcmHeader, ADPCM_BLOCK_BYTES,
    ADPCM_BLOCK_SAMPLES, ADPCM_FILTER_COEFFS,
};
pub use envelope::{
    compute_envelope_step, AdsrConfig, AdsrEnvelope, AdsrPhase, VolumeSweep, ADSR_MAX_LEVEL,
};
pub use gaussian::{gaussian_interpolate, GAUSS_TABLE};
pub use reverb::{ReverbEngine, ReverbRegs, REVERB_FIR_ODD};
pub use voice::{SpuVoice, MAX_PITCH_STEP, PITCH_UNITY};

/// Native PS1 SPU output sample rate (`44,100 Hz`).
pub const SPU_SAMPLE_RATE_HZ: u32 = 44_100;

/// Total PS1 SPU Sound RAM size (`512 KiB = 0x80000` bytes).
pub const SPU_RAM_BYTES: usize = 512 * 1024;

/// Number of hardware ADPCM voices (`24`).
pub const SPU_VOICE_COUNT: usize = 24;

/// Capacity of the manual Sound RAM transfer FIFO in 16-bit halfwords (`32` halfwords = `64` bytes).
pub const SPU_FIFO_CAPACITY: usize = 32;

/// Number of 16-bit samples per Sound RAM capture ring buffer (`512` samples = `1024` bytes each).
pub const SPU_CAPTURE_SAMPLES: usize = 512;

/// Canonical PS1 SPU MMIO register addresses (`0x1F80_1C00..=0x1F80_1FFF`).
pub mod reg {
    /// Base MMIO address of PS1 SPU register space.
    pub const SPU_BASE: u32 = 0x1F80_1C00;
    /// End MMIO address (inclusive) of PS1 SPU register space.
    pub const SPU_END: u32 = 0x1F80_1FFF;

    // Per-voice register offsets (`SPU_BASE + voice * 0x10 + VOICE_*`).
    pub const VOICE_VOL_L: u32 = 0x00;
    pub const VOICE_VOL_R: u32 = 0x02;
    pub const VOICE_PITCH: u32 = 0x04;
    pub const VOICE_START_ADDR: u32 = 0x06;
    pub const VOICE_ADSR_LO: u32 = 0x08;
    pub const VOICE_ADSR_HI: u32 = 0x0A;
    pub const VOICE_ADSR_CUR: u32 = 0x0C;
    pub const VOICE_REPEAT_ADDR: u32 = 0x0E;

    /// Helper returning the exact MMIO address for voice `v` (`0..24`) and per-voice `offset`.
    #[inline]
    pub const fn voice_addr(voice: usize, offset: u32) -> u32 {
        SPU_BASE + ((voice as u32) << 4) + offset
    }

    // Global Control & Mixing Registers (`0x1F80_1D80..=0x1F80_1DBE`).
    pub const MVOLL: u32 = 0x1F80_1D80;
    pub const MVOLR: u32 = 0x1F80_1D82;
    pub const VOUTL: u32 = 0x1F80_1D84;
    pub const VOUTR: u32 = 0x1F80_1D86;
    pub const KON_LO: u32 = 0x1F80_1D88;
    pub const KON_HI: u32 = 0x1F80_1D8A;
    pub const KOFF_LO: u32 = 0x1F80_1D8C;
    pub const KOFF_HI: u32 = 0x1F80_1D8E;
    pub const PMON_LO: u32 = 0x1F80_1D90;
    pub const PMON_HI: u32 = 0x1F80_1D92;
    pub const NON_LO: u32 = 0x1F80_1D94;
    pub const NON_HI: u32 = 0x1F80_1D96;
    pub const EON_LO: u32 = 0x1F80_1D98;
    pub const EON_HI: u32 = 0x1F80_1D9A;
    pub const ENDX_LO: u32 = 0x1F80_1D9C;
    pub const ENDX_HI: u32 = 0x1F80_1D9E;
    pub const UNUSED_1DA0: u32 = 0x1F80_1DA0;
    pub const MBASE: u32 = 0x1F80_1DA2;
    pub const IRQ_ADDR: u32 = 0x1F80_1DA4;
    pub const XFER_ADDR: u32 = 0x1F80_1DA6;
    pub const XFER_FIFO: u32 = 0x1F80_1DA8;
    pub const SPUCNT: u32 = 0x1F80_1DAA;
    pub const XFER_CTRL: u32 = 0x1F80_1DAC;
    pub const SPUSTAT: u32 = 0x1F80_1DAE;
    pub const CDVOL_L: u32 = 0x1F80_1DB0;
    pub const CDVOL_R: u32 = 0x1F80_1DB2;
    pub const EXTVOL_L: u32 = 0x1F80_1DB4;
    pub const EXTVOL_R: u32 = 0x1F80_1DB6;
    pub const CUR_MVOLL: u32 = 0x1F80_1DB8;
    pub const CUR_MVOLR: u32 = 0x1F80_1DBA;

    // Hardware Reverb Registers (`0x1F80_1DC0..=0x1F80_1DFE`).
    pub const REV_DAPF1: u32 = 0x1F80_1DC0;
    pub const REV_DAPF2: u32 = 0x1F80_1DC2;
    pub const REV_VIIR: u32 = 0x1F80_1DC4;
    pub const REV_VCOMB1: u32 = 0x1F80_1DC6;
    pub const REV_VCOMB2: u32 = 0x1F80_1DC8;
    pub const REV_VCOMB3: u32 = 0x1F80_1DCA;
    pub const REV_VCOMB4: u32 = 0x1F80_1DCC;
    pub const REV_VWALL: u32 = 0x1F80_1DCE;
    pub const REV_VAPF1: u32 = 0x1F80_1DD0;
    pub const REV_VAPF2: u32 = 0x1F80_1DD2;
    pub const REV_MLSAME: u32 = 0x1F80_1DD4;
    pub const REV_MRSAME: u32 = 0x1F80_1DD6;
    pub const REV_MLCOMB1: u32 = 0x1F80_1DD8;
    pub const REV_MRCOMB1: u32 = 0x1F80_1DDA;
    pub const REV_MLCOMB2: u32 = 0x1F80_1DDC;
    pub const REV_MRCOMB2: u32 = 0x1F80_1DDE;
    pub const REV_DLSAME: u32 = 0x1F80_1DE0;
    pub const REV_DRSAME: u32 = 0x1F80_1DE2;
    pub const REV_MLDIFF: u32 = 0x1F80_1DE4;
    pub const REV_MRDIFF: u32 = 0x1F80_1DE6;
    pub const REV_MLCOMB3: u32 = 0x1F80_1DE8;
    pub const REV_MRCOMB3: u32 = 0x1F80_1DEA;
    pub const REV_MLCOMB4: u32 = 0x1F80_1DEC;
    pub const REV_MRCOMB4: u32 = 0x1F80_1DEE;
    pub const REV_DLDIFF: u32 = 0x1F80_1DF0;
    pub const REV_DRDIFF: u32 = 0x1F80_1DF2;
    pub const REV_MLAPF1: u32 = 0x1F80_1DF4;
    pub const REV_MRAPF1: u32 = 0x1F80_1DF6;
    pub const REV_MLAPF2: u32 = 0x1F80_1DF8;
    pub const REV_MRAPF2: u32 = 0x1F80_1DFA;
    pub const REV_VLIN: u32 = 0x1F80_1DFC;
    pub const REV_VRIN: u32 = 0x1F80_1DFE;

    /// Base address of per-voice internal current volume registers (`0x1F80_1E00..=0x1F80_1E5E`).
    pub const VOICE_CUR_VOL_BASE: u32 = 0x1F80_1E00;
}

/// Bit masks for `SPUCNT` (`0x1F80_1DAA`).
pub mod spucnt {
    pub const CD_AUDIO_ENABLE: u16 = 1 << 0;
    pub const EXT_AUDIO_ENABLE: u16 = 1 << 1;
    pub const CD_REVERB_ENABLE: u16 = 1 << 2;
    pub const EXT_REVERB_ENABLE: u16 = 1 << 3;
    pub const TRANSFER_MODE_MASK: u16 = 0x0030;
    pub const TRANSFER_MODE_SHIFT: u16 = 4;
    pub const IRQ9_ENABLE: u16 = 1 << 6;
    pub const REVERB_MASTER_ENABLE: u16 = 1 << 7;
    pub const NOISE_STEP_MASK: u16 = 0x0300;
    pub const NOISE_STEP_SHIFT: u16 = 8;
    pub const NOISE_SHIFT_MASK: u16 = 0x3C00;
    pub const NOISE_SHIFT_SHIFT: u16 = 10;
    pub const UNMUTE: u16 = 1 << 14;
    pub const SPU_ENABLE: u16 = 1 << 15;
}

/// Bit masks for `SPUSTAT` (`0x1F80_1DAE`).
pub mod spustat {
    pub const MODE_MASK: u16 = 0x003F;
    pub const IRQ9_FLAG: u16 = 1 << 6;
    pub const DMA_RW_REQUEST: u16 = 1 << 7;
    pub const DMA_WRITE_REQUEST: u16 = 1 << 8;
    pub const DMA_READ_REQUEST: u16 = 1 << 9;
    pub const TRANSFER_BUSY: u16 = 1 << 10;
    pub const CAPTURE_SECOND_HALF: u16 = 1 << 11;
}

/// Sound RAM transfer mode decoded from `SPUCNT` bits `4..=5`.
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum TransferMode {
    #[default]
    Stop = 0,
    ManualWrite = 1,
    DmaWrite = 2,
    DmaRead = 3,
}

impl TransferMode {
    #[inline]
    pub const fn from_spucnt(spucnt: u16) -> Self {
        match (spucnt >> spucnt::TRANSFER_MODE_SHIFT) & 0x03 {
            0 => Self::Stop,
            1 => Self::ManualWrite,
            2 => Self::DmaWrite,
            _ => Self::DmaRead,
        }
    }
}

/// Converts a signed 16-bit SPU PCM sample into normalized `f32` (`[-1.0, 1.0)`) ready for
/// `wasmulator-runtime-common::DrcResampler`.
#[inline]
pub fn sample_i16_to_f32(sample: i16) -> f32 {
    f32::from(sample) * (1.0 / 32768.0)
}

/// Guest-only serializable SaveState snapshot of [`PsxSpu`].
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct PsxSpuSnapshot {
    pub ram: Vec<u8>,
    pub voices: Vec<SpuVoice>,
    pub main_vol_l: VolumeSweep,
    pub main_vol_r: VolumeSweep,
    pub vout_l: i16,
    pub vout_r: i16,
    pub cdvol_l: i16,
    pub cdvol_r: i16,
    pub extvol_l: i16,
    pub extvol_r: i16,
    pub kon: u32,
    pub koff: u32,
    pub pmon: u32,
    pub non: u32,
    pub eon: u32,
    pub endx: u32,
    pub irq_addr_reg: u16,
    pub xfer_addr_reg: u16,
    pub current_xfer_addr: u32,
    pub xfer_ctrl: u16,
    pub spucnt: u16,
    pub irq_flag: bool,
    pub fifo: [u16; SPU_FIFO_CAPACITY],
    pub fifo_len: u8,
    pub capture_index: u16,
    pub noise_level: i16,
    pub noise_timer: i32,
    pub reverb: ReverbEngine,
    pub unused_1da0: u16,
    pub unused_1dbc: u16,
    pub unused_1dbe: u16,
}

/// Complete PlayStation 1 (PSX) 24-Channel Sound Processing Unit (`SPU`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PsxSpu {
    /// `512 KiB` Sound RAM (`0x00000..=0x7FFFF`).
    ram: Vec<u8>,
    /// `24` ADPCM voice channels.
    voices: [SpuVoice; SPU_VOICE_COUNT],
    main_vol_l: VolumeSweep,
    main_vol_r: VolumeSweep,
    vout_l: i16,
    vout_r: i16,
    cdvol_l: i16,
    cdvol_r: i16,
    extvol_l: i16,
    extvol_r: i16,
    kon: u32,
    koff: u32,
    pmon: u32,
    non: u32,
    eon: u32,
    endx: u32,
    irq_addr_reg: u16,
    xfer_addr_reg: u16,
    current_xfer_addr: u32,
    xfer_ctrl: u16,
    spucnt: u16,
    irq_flag: bool,
    fifo: [u16; SPU_FIFO_CAPACITY],
    fifo_len: u8,
    capture_index: u16,
    noise_level: i16,
    noise_timer: i32,
    reverb: ReverbEngine,
    unused_1da0: u16,
    unused_1dbc: u16,
    unused_1dbe: u16,
}

impl Default for PsxSpu {
    fn default() -> Self {
        Self::new()
    }
}

impl PsxSpu {
    /// Creates a new PS1 SPU with zeroed `512 KiB` Sound RAM and power-on register defaults.
    pub fn new() -> Self {
        Self {
            ram: vec![0u8; SPU_RAM_BYTES],
            voices: core::array::from_fn(|_| SpuVoice::new()),
            main_vol_l: VolumeSweep::new(),
            main_vol_r: VolumeSweep::new(),
            vout_l: 0,
            vout_r: 0,
            cdvol_l: 0,
            cdvol_r: 0,
            extvol_l: 0,
            extvol_r: 0,
            kon: 0,
            koff: 0,
            pmon: 0,
            non: 0,
            eon: 0,
            endx: 0,
            irq_addr_reg: 0,
            xfer_addr_reg: 0,
            current_xfer_addr: 0,
            xfer_ctrl: 0x0004,
            spucnt: 0,
            irq_flag: false,
            fifo: [0u16; SPU_FIFO_CAPACITY],
            fifo_len: 0,
            capture_index: 0,
            noise_level: 0x0001,
            noise_timer: 0,
            reverb: ReverbEngine::new(),
            unused_1da0: 0,
            unused_1dbc: 0,
            unused_1dbe: 0,
        }
    }

    /// Resets the SPU to power-on state (clears registers, envelopes, FIFO, reverb, and Sound RAM).
    pub fn reset(&mut self) {
        self.ram.fill(0);
        for v in &mut self.voices {
            v.reset();
        }
        self.main_vol_l = VolumeSweep::new();
        self.main_vol_r = VolumeSweep::new();
        self.vout_l = 0;
        self.vout_r = 0;
        self.cdvol_l = 0;
        self.cdvol_r = 0;
        self.extvol_l = 0;
        self.extvol_r = 0;
        self.kon = 0;
        self.koff = 0;
        self.pmon = 0;
        self.non = 0;
        self.eon = 0;
        self.endx = 0;
        self.irq_addr_reg = 0;
        self.xfer_addr_reg = 0;
        self.current_xfer_addr = 0;
        self.xfer_ctrl = 0x0004;
        self.spucnt = 0;
        self.irq_flag = false;
        self.fifo = [0u16; SPU_FIFO_CAPACITY];
        self.fifo_len = 0;
        self.capture_index = 0;
        self.noise_level = 0x0001;
        self.noise_timer = 0;
        self.reverb.reset();
        self.unused_1da0 = 0;
        self.unused_1dbc = 0;
        self.unused_1dbe = 0;
    }

    /// Direct read-only view of the `512 KiB` Sound RAM.
    #[inline]
    pub fn ram(&self) -> &[u8] {
        &self.ram
    }

    /// Direct mutable view of the `512 KiB` Sound RAM (for tests / debug inspector).
    #[inline]
    pub fn ram_mut(&mut self) -> &mut [u8] {
        &mut self.ram
    }

    /// Read-only access to the 24 hardware voice channels.
    #[inline]
    pub fn voices(&self) -> &[SpuVoice; SPU_VOICE_COUNT] {
        &self.voices
    }

    /// Read-only access to the reverb engine state.
    #[inline]
    pub fn reverb(&self) -> &ReverbEngine {
        &self.reverb
    }

    /// Returns `true` when `IRQ9` has latched in `SPUSTAT.bit6`.
    #[inline]
    pub const fn irq_pending(&self) -> bool {
        self.irq_flag
    }

    /// Returns the currently active Sound RAM transfer mode (`SPUCNT` bits `4..=5`).
    #[inline]
    pub const fn transfer_mode(&self) -> TransferMode {
        TransferMode::from_spucnt(self.spucnt)
    }

    /// Returns `true` if SPU DMA4 write or read request is active.
    #[inline]
    pub const fn dma_request(&self) -> bool {
        matches!(
            self.transfer_mode(),
            TransferMode::DmaWrite | TransferMode::DmaRead
        )
    }

    /// Returns the current `IRQ9` byte trap address (`(irq_addr_reg << 3) & 0x7FFFF`).
    #[inline]
    pub const fn irq_byte_addr(&self) -> u32 {
        ((self.irq_addr_reg as u32) << 3) & ((SPU_RAM_BYTES as u32) - 1)
    }

    /// Returns the current Sound RAM transfer byte cursor (`0..0x80000`).
    #[inline]
    pub const fn current_xfer_addr(&self) -> u32 {
        self.current_xfer_addr
    }

    /// Returns the current global white-noise generator output sample.
    #[inline]
    pub const fn noise_level(&self) -> i16 {
        self.noise_level
    }

    /// Returns the current capture buffer sample index (`0..512`).
    #[inline]
    pub const fn capture_index(&self) -> u16 {
        self.capture_index
    }

    /// Captures a complete guest-only SaveState snapshot.
    pub fn save_state(&self) -> PsxSpuSnapshot {
        PsxSpuSnapshot {
            ram: self.ram.clone(),
            voices: self.voices.to_vec(),
            main_vol_l: self.main_vol_l,
            main_vol_r: self.main_vol_r,
            vout_l: self.vout_l,
            vout_r: self.vout_r,
            cdvol_l: self.cdvol_l,
            cdvol_r: self.cdvol_r,
            extvol_l: self.extvol_l,
            extvol_r: self.extvol_r,
            kon: self.kon,
            koff: self.koff,
            pmon: self.pmon,
            non: self.non,
            eon: self.eon,
            endx: self.endx,
            irq_addr_reg: self.irq_addr_reg,
            xfer_addr_reg: self.xfer_addr_reg,
            current_xfer_addr: self.current_xfer_addr,
            xfer_ctrl: self.xfer_ctrl,
            spucnt: self.spucnt,
            irq_flag: self.irq_flag,
            fifo: self.fifo,
            fifo_len: self.fifo_len,
            capture_index: self.capture_index,
            noise_level: self.noise_level,
            noise_timer: self.noise_timer,
            reverb: self.reverb.clone(),
            unused_1da0: self.unused_1da0,
            unused_1dbc: self.unused_1dbc,
            unused_1dbe: self.unused_1dbe,
        }
    }

    /// Restores guest state from a [`PsxSpuSnapshot`]. Returns `false` if snapshot sizes are invalid.
    pub fn load_state(&mut self, snap: &PsxSpuSnapshot) -> bool {
        if snap.ram.len() != SPU_RAM_BYTES
            || snap.voices.len() != SPU_VOICE_COUNT
            || usize::from(snap.fifo_len) > SPU_FIFO_CAPACITY
            || !snap.reverb.is_valid()
        {
            return false;
        }
        self.ram.copy_from_slice(&snap.ram);
        for (dst, src) in self.voices.iter_mut().zip(snap.voices.iter()) {
            *dst = src.clone();
        }
        self.main_vol_l = snap.main_vol_l;
        self.main_vol_r = snap.main_vol_r;
        self.vout_l = snap.vout_l;
        self.vout_r = snap.vout_r;
        self.cdvol_l = snap.cdvol_l;
        self.cdvol_r = snap.cdvol_r;
        self.extvol_l = snap.extvol_l;
        self.extvol_r = snap.extvol_r;
        self.kon = snap.kon;
        self.koff = snap.koff;
        self.pmon = snap.pmon & 0x00FF_FFFE;
        self.non = snap.non & 0x00FF_FFFF;
        self.eon = snap.eon & 0x00FF_FFFF;
        self.endx = snap.endx & 0x00FF_FFFF;
        self.irq_addr_reg = snap.irq_addr_reg;
        self.xfer_addr_reg = snap.xfer_addr_reg;
        self.current_xfer_addr = snap.current_xfer_addr & ((SPU_RAM_BYTES as u32) - 1);
        self.xfer_ctrl = snap.xfer_ctrl;
        self.spucnt = snap.spucnt;
        self.irq_flag = snap.irq_flag;
        self.fifo = snap.fifo;
        self.fifo_len = snap.fifo_len;
        self.capture_index = snap.capture_index & 0x1FF;
        self.noise_level = snap.noise_level;
        self.noise_timer = snap.noise_timer;
        self.reverb = snap.reverb.clone();
        self.unused_1da0 = snap.unused_1da0;
        self.unused_1dbc = snap.unused_1dbc;
        self.unused_1dbe = snap.unused_1dbe;
        true
    }

    #[inline]
    fn check_irq_at(spucnt: u16, irq_byte_addr: u32, irq_flag: &mut bool, byte_addr: u32) {
        if (spucnt & spucnt::IRQ9_ENABLE) != 0
            && (byte_addr & ((SPU_RAM_BYTES as u32) - 2)) == irq_byte_addr
        {
            *irq_flag = true;
        }
    }

    #[inline]
    fn ram_read_u16_checked(&mut self, byte_addr: u32) -> u16 {
        let addr = (byte_addr & ((SPU_RAM_BYTES as u32) - 2)) as usize;
        let irq_target = self.irq_byte_addr();
        Self::check_irq_at(self.spucnt, irq_target, &mut self.irq_flag, addr as u32);
        u16::from_le_bytes([self.ram[addr], self.ram[addr + 1]])
    }

    #[inline]
    fn ram_write_u16_checked(&mut self, byte_addr: u32, val: u16) {
        let addr = (byte_addr & ((SPU_RAM_BYTES as u32) - 2)) as usize;
        let irq_target = self.irq_byte_addr();
        Self::check_irq_at(self.spucnt, irq_target, &mut self.irq_flag, addr as u32);
        let bytes = val.to_le_bytes();
        self.ram[addr] = bytes[0];
        self.ram[addr + 1] = bytes[1];
    }

    fn flush_fifo_to_ram(&mut self) {
        let count = usize::from(self.fifo_len);
        for i in 0..count {
            let half = self.fifo[i];
            let addr = self.current_xfer_addr;
            self.ram_write_u16_checked(addr, half);
            self.current_xfer_addr = (addr + 2) & ((SPU_RAM_BYTES as u32) - 1);
        }
        self.fifo_len = 0;
    }

    /// Reads a 16-bit halfword from the PS1 SPU MMIO register space (`0x1F80_1C00..=0x1F80_1FFF`).
    pub fn read_u16(&self, addr: u32) -> u16 {
        let offset = (addr & 0x3FE) as usize;

        // 0x000..=0x17E: 24 Voice Registers (16 bytes per voice).
        if offset < 0x180 {
            let v = offset >> 4;
            let reg_idx = (offset & 0x0E) >> 1;
            return self.voices[v].read_reg(reg_idx);
        }

        // 0x1C0..=0x1FE: 32 Hardware Reverb Registers.
        if (0x1C0..0x200).contains(&offset) {
            return self.reverb.regs.read_index((offset - 0x1C0) >> 1);
        }

        // 0x200..=0x25E: 24 Voice Internal Current Volume Left/Right.
        if (0x200..0x260).contains(&offset) {
            let rel = offset - 0x200;
            let v = rel >> 2;
            return if (rel & 0x02) == 0 {
                self.voices[v].vol_l.current as u16
            } else {
                self.voices[v].vol_r.current as u16
            };
        }

        match offset {
            0x180 => self.main_vol_l.raw_reg,
            0x182 => self.main_vol_r.raw_reg,
            0x184 => self.vout_l as u16,
            0x186 => self.vout_r as u16,
            0x188 => (self.kon & 0xFFFF) as u16,
            0x18A => ((self.kon >> 16) & 0xFF) as u16,
            0x18C => (self.koff & 0xFFFF) as u16,
            0x18E => ((self.koff >> 16) & 0xFF) as u16,
            0x190 => (self.pmon & 0xFFFF) as u16,
            0x192 => ((self.pmon >> 16) & 0xFF) as u16,
            0x194 => (self.non & 0xFFFF) as u16,
            0x196 => ((self.non >> 16) & 0xFF) as u16,
            0x198 => (self.eon & 0xFFFF) as u16,
            0x19A => ((self.eon >> 16) & 0xFF) as u16,
            0x19C => (self.endx & 0xFFFF) as u16,
            0x19E => ((self.endx >> 16) & 0xFF) as u16,
            0x1A0 => self.unused_1da0,
            0x1A2 => self.reverb.mbase_reg,
            0x1A4 => self.irq_addr_reg,
            0x1A6 => self.xfer_addr_reg,
            0x1A8 => 0, // Transfer FIFO is write-only on PS1 hardware.
            0x1AA => self.spucnt,
            0x1AC => self.xfer_ctrl,
            0x1AE => self.read_spustat(),
            0x1B0 => self.cdvol_l as u16,
            0x1B2 => self.cdvol_r as u16,
            0x1B4 => self.extvol_l as u16,
            0x1B6 => self.extvol_r as u16,
            0x1B8 => self.main_vol_l.current as u16,
            0x1BA => self.main_vol_r.current as u16,
            0x1BC => self.unused_1dbc,
            0x1BE => self.unused_1dbe,
            _ => 0,
        }
    }

    /// Reads a 32-bit word from PS1 SPU MMIO register space (two consecutive 16-bit reads).
    #[inline]
    pub fn read_u32(&self, addr: u32) -> u32 {
        let lo = u32::from(self.read_u16(addr));
        let hi = u32::from(self.read_u16(addr.wrapping_add(2)));
        lo | (hi << 16)
    }

    /// Computes live `SPUSTAT` (`0x1F80_1DAE`).
    #[inline]
    pub fn read_spustat(&self) -> u16 {
        let mut status = self.spucnt & spustat::MODE_MASK;
        if self.irq_flag {
            status |= spustat::IRQ9_FLAG;
        }
        match self.transfer_mode() {
            TransferMode::DmaWrite => {
                status |= spustat::DMA_RW_REQUEST | spustat::DMA_WRITE_REQUEST;
            }
            TransferMode::DmaRead => {
                status |= spustat::DMA_RW_REQUEST | spustat::DMA_READ_REQUEST;
            }
            TransferMode::Stop | TransferMode::ManualWrite => {}
        }
        if self.fifo_len > 0 && self.transfer_mode() == TransferMode::ManualWrite {
            status |= spustat::TRANSFER_BUSY;
        }
        if (self.capture_index & 0x100) != 0 {
            status |= spustat::CAPTURE_SECOND_HALF;
        }
        status
    }

    /// Writes a 16-bit halfword into the PS1 SPU MMIO register space (`0x1F80_1C00..=0x1F80_1FFF`).
    pub fn write_u16(&mut self, addr: u32, val: u16) {
        let offset = (addr & 0x3FE) as usize;

        // 0x000..=0x17E: 24 Voice Registers.
        if offset < 0x180 {
            let v = offset >> 4;
            let reg_idx = (offset & 0x0E) >> 1;
            self.voices[v].write_reg(reg_idx, val);
            return;
        }

        // 0x1C0..=0x1FE: 32 Hardware Reverb Registers.
        if (0x1C0..0x200).contains(&offset) {
            self.reverb.regs.write_index((offset - 0x1C0) >> 1, val);
            return;
        }

        match offset {
            0x180 => self.main_vol_l.write(val),
            0x182 => self.main_vol_r.write(val),
            0x184 => self.vout_l = val as i16,
            0x186 => self.vout_r = val as i16,
            0x188 => {
                self.kon = (self.kon & 0x00FF_0000) | u32::from(val);
                self.apply_key_on_mask(u32::from(val));
            }
            0x18A => {
                let hi = u32::from(val & 0xFF) << 16;
                self.kon = (self.kon & 0x0000_FFFF) | hi;
                self.apply_key_on_mask(hi);
            }
            0x18C => {
                self.koff = (self.koff & 0x00FF_0000) | u32::from(val);
                self.apply_key_off_mask(u32::from(val));
            }
            0x18E => {
                let hi = u32::from(val & 0xFF) << 16;
                self.koff = (self.koff & 0x0000_FFFF) | hi;
                self.apply_key_off_mask(hi);
            }
            0x190 => {
                // Bit 0 is ignored on hardware (Voice 0 cannot be pitch-modulated).
                self.pmon = (self.pmon & 0x00FF_0000) | (u32::from(val) & 0xFFFE);
            }
            0x192 => {
                self.pmon = (self.pmon & 0x0000_FFFE) | (u32::from(val & 0xFF) << 16);
            }
            0x194 => {
                self.non = (self.non & 0x00FF_0000) | u32::from(val);
            }
            0x196 => {
                self.non = (self.non & 0x0000_FFFF) | (u32::from(val & 0xFF) << 16);
            }
            0x198 => {
                self.eon = (self.eon & 0x00FF_0000) | u32::from(val);
            }
            0x19A => {
                self.eon = (self.eon & 0x0000_FFFF) | (u32::from(val & 0xFF) << 16);
            }
            0x19C | 0x19E => {
                // ENDX is hardware-managed (read-only).
            }
            0x1A0 => self.unused_1da0 = val,
            0x1A2 => self.reverb.set_mbase(val),
            0x1A4 => self.irq_addr_reg = val,
            0x1A6 => {
                self.xfer_addr_reg = val;
                self.current_xfer_addr = ((val as u32) << 3) & ((SPU_RAM_BYTES as u32) - 1);
            }
            0x1A8 => {
                if self.transfer_mode() == TransferMode::ManualWrite {
                    // Flush any buffered words first, then write directly to Sound RAM.
                    if self.fifo_len > 0 {
                        self.flush_fifo_to_ram();
                    }
                    let addr = self.current_xfer_addr;
                    self.ram_write_u16_checked(addr, val);
                    self.current_xfer_addr = (addr + 2) & ((SPU_RAM_BYTES as u32) - 1);
                } else if usize::from(self.fifo_len) < SPU_FIFO_CAPACITY {
                    self.fifo[usize::from(self.fifo_len)] = val;
                    self.fifo_len += 1;
                }
            }
            0x1AA => {
                self.spucnt = val;
                // Clearing SPUCNT.bit6 acknowledges and resets the latched IRQ9 flag.
                if (val & spucnt::IRQ9_ENABLE) == 0 {
                    self.irq_flag = false;
                }
                if self.transfer_mode() == TransferMode::ManualWrite && self.fifo_len > 0 {
                    self.flush_fifo_to_ram();
                }
            }
            0x1AC => self.xfer_ctrl = val,
            0x1AE => {
                // SPUSTAT is read-only.
            }
            0x1B0 => self.cdvol_l = val as i16,
            0x1B2 => self.cdvol_r = val as i16,
            0x1B4 => self.extvol_l = val as i16,
            0x1B6 => self.extvol_r = val as i16,
            0x1BC => self.unused_1dbc = val,
            0x1BE => self.unused_1dbe = val,
            _ => {}
        }
    }

    /// Writes a 32-bit word into PS1 SPU MMIO register space (two consecutive 16-bit writes).
    #[inline]
    pub fn write_u32(&mut self, addr: u32, val: u32) {
        self.write_u16(addr, (val & 0xFFFF) as u16);
        self.write_u16(addr.wrapping_add(2), (val >> 16) as u16);
    }

    fn apply_key_on_mask(&mut self, mask: u32) {
        for v in 0..SPU_VOICE_COUNT {
            if (mask & (1u32 << v)) != 0 {
                self.voices[v].key_on();
                self.endx &= !(1u32 << v);
            }
        }
    }

    fn apply_key_off_mask(&mut self, mask: u32) {
        for v in 0..SPU_VOICE_COUNT {
            if (mask & (1u32 << v)) != 0 {
                self.voices[v].key_off();
            }
        }
    }

    /// DMA4 write of one 16-bit halfword into Sound RAM at `current_xfer_addr` (triggers `IRQ9` on match).
    #[inline]
    pub fn dma_write_u16(&mut self, val: u16) {
        let addr = self.current_xfer_addr;
        self.ram_write_u16_checked(addr, val);
        self.current_xfer_addr = (addr + 2) & ((SPU_RAM_BYTES as u32) - 1);
    }

    /// DMA4 write of one 32-bit word (two little-endian 16-bit halfwords) into Sound RAM.
    #[inline]
    pub fn dma_write_u32(&mut self, val: u32) {
        self.dma_write_u16((val & 0xFFFF) as u16);
        self.dma_write_u16((val >> 16) as u16);
    }

    /// DMA4 bulk write of a slice of 32-bit words into Sound RAM.
    pub fn dma_write_words(&mut self, words: &[u32]) {
        for &w in words {
            self.dma_write_u32(w);
        }
    }

    /// DMA4 read of one 16-bit halfword from Sound RAM at `current_xfer_addr` (triggers `IRQ9` on match).
    #[inline]
    pub fn dma_read_u16(&mut self) -> u16 {
        let addr = self.current_xfer_addr;
        let val = self.ram_read_u16_checked(addr);
        self.current_xfer_addr = (addr + 2) & ((SPU_RAM_BYTES as u32) - 1);
        val
    }

    /// DMA4 read of one 32-bit word (two little-endian 16-bit halfwords) from Sound RAM.
    #[inline]
    pub fn dma_read_u32(&mut self) -> u32 {
        let lo = u32::from(self.dma_read_u16());
        let hi = u32::from(self.dma_read_u16());
        lo | (hi << 16)
    }

    /// DMA4 bulk read of 32-bit words from Sound RAM into `out`.
    pub fn dma_read_words(&mut self, out: &mut [u32]) {
        for slot in out.iter_mut() {
            *slot = self.dma_read_u32();
        }
    }

    /// Advances the PS1 hardware 16-bit LFSR white noise generator by one 44.1 kHz tick.
    #[inline]
    fn tick_noise(&mut self) {
        let step =
            4 + i32::from((self.spucnt & spucnt::NOISE_STEP_MASK) >> spucnt::NOISE_STEP_SHIFT);
        let shift = (self.spucnt & spucnt::NOISE_SHIFT_MASK) >> spucnt::NOISE_SHIFT_SHIFT;
        self.noise_timer -= step;
        if self.noise_timer < 0 {
            let level = self.noise_level as u16;
            let parity = ((level >> 15) ^ (level >> 12) ^ (level >> 11) ^ (level >> 10) ^ 1) & 1;
            self.noise_level = ((level << 1) | parity) as i16;
            let period = 0x20000i32 >> shift;
            while self.noise_timer < 0 {
                self.noise_timer += period;
            }
        }
    }

    /// Steps the SPU by one `44,100 Hz` sample tick with CD-DA/XA stereo audio `(cd_l, cd_r)`
    /// and zero external audio, returning stereo `(left, right)` signed 16-bit PCM.
    #[inline]
    pub fn step_sample(&mut self, cd_l: i16, cd_r: i16) -> (i16, i16) {
        self.step_sample_with_ext(cd_l, cd_r, 0, 0)
    }

    /// Steps the SPU by one `44,100 Hz` sample tick with zero CD and external inputs.
    #[inline]
    pub fn step_sample_silence(&mut self) -> (i16, i16) {
        self.step_sample_with_ext(0, 0, 0, 0)
    }

    /// Steps the SPU by one `44,100 Hz` sample tick and returns normalized `f32` stereo `(l, r)`
    /// in `[-1.0, 1.0)` ready for `wasmulator-runtime-common::DrcResampler`.
    #[inline]
    pub fn step_sample_f32(&mut self, cd_l: i16, cd_r: i16) -> (f32, f32) {
        let (l, r) = self.step_sample_with_ext(cd_l, cd_r, 0, 0);
        (sample_i16_to_f32(l), sample_i16_to_f32(r))
    }

    /// Steps the SPU by one `44,100 Hz` sample tick with both CD-DA/XA and external stereo inputs.
    ///
    /// Performs zero heap allocations and zero dynamic dispatch.
    pub fn step_sample_with_ext(
        &mut self,
        cd_l: i16,
        cd_r: i16,
        ext_l: i16,
        ext_r: i16,
    ) -> (i16, i16) {
        // 1. Tick noise generator and Main L/R volume sweeps.
        self.tick_noise();
        self.main_vol_l.tick();
        self.main_vol_r.tick();

        let spucnt = self.spucnt;
        let irq_target = self.irq_byte_addr();
        let noise_sample = self.noise_level;
        let pmon = self.pmon;
        let non = self.non;
        let eon = self.eon;

        // 2. Mix all 24 ADPCM voices.
        let mut dry_l: i32 = 0;
        let mut dry_r: i32 = 0;
        let mut rev_in_l: i32 = 0;
        let mut rev_in_r: i32 = 0;
        let mut prev_voice_out: i16 = 0;
        let mut voice1_out: i16 = 0;
        let mut voice3_out: i16 = 0;
        let mut endx_set_mask: u32 = 0;
        let mut irq_flag = self.irq_flag;

        {
            let ram = self.ram.as_slice();
            let mut on_block_read = |addr: u32| {
                Self::check_irq_at(spucnt, irq_target, &mut irq_flag, addr);
            };

            for v in 0..SPU_VOICE_COUNT {
                let bit = 1u32 << v;
                let noise_en = (non & bit) != 0;
                let pmon_en = v > 0 && (pmon & bit) != 0;

                let (voice_out, hit_end) = self.voices[v].tick(
                    ram,
                    noise_en,
                    noise_sample,
                    pmon_en,
                    prev_voice_out,
                    &mut on_block_read,
                );
                if hit_end {
                    endx_set_mask |= bit;
                }
                if v == 1 {
                    voice1_out = voice_out;
                } else if v == 3 {
                    voice3_out = voice_out;
                }
                prev_voice_out = voice_out;

                if voice_out != 0 {
                    let vl = (i32::from(voice_out) * i32::from(self.voices[v].vol_l.current)) >> 15;
                    let vr = (i32::from(voice_out) * i32::from(self.voices[v].vol_r.current)) >> 15;
                    dry_l += vl;
                    dry_r += vr;

                    if (eon & bit) != 0 {
                        rev_in_l += vl;
                        rev_in_r += vr;
                    }
                }
            }
        }
        self.endx |= endx_set_mask;
        self.irq_flag = irq_flag;

        // 3. Write 4 × 1 KiB Sound RAM Capture Ring Buffers (`0x0000..=0x0FFF`).
        let cap_off = u32::from(self.capture_index) << 1;
        self.ram_write_u16_checked(cap_off, cd_l as u16);
        self.ram_write_u16_checked(0x0400 + cap_off, cd_r as u16);
        self.ram_write_u16_checked(0x0800 + cap_off, voice1_out as u16);
        self.ram_write_u16_checked(0x0C00 + cap_off, voice3_out as u16);
        self.capture_index = (self.capture_index + 1) & 0x01FF;

        // 4. Scale CD-DA/XA and external audio inputs & route into reverb if enabled.
        let cd_scaled_l = (i32::from(cd_l) * i32::from(self.cdvol_l)) >> 15;
        let cd_scaled_r = (i32::from(cd_r) * i32::from(self.cdvol_r)) >> 15;
        let ext_scaled_l = (i32::from(ext_l) * i32::from(self.extvol_l)) >> 15;
        let ext_scaled_r = (i32::from(ext_r) * i32::from(self.extvol_r)) >> 15;

        if (spucnt & spucnt::CD_REVERB_ENABLE) != 0 {
            rev_in_l += cd_scaled_l;
            rev_in_r += cd_scaled_r;
        }
        if (spucnt & spucnt::EXT_REVERB_ENABLE) != 0 {
            rev_in_l += ext_scaled_l;
            rev_in_r += ext_scaled_r;
        }

        let rev_in_l_i16 = rev_in_l.clamp(i16::MIN as i32, i16::MAX as i32) as i16;
        let rev_in_r_i16 = rev_in_r.clamp(i16::MIN as i32, i16::MAX as i32) as i16;

        // 5. Step 22.05 kHz Hardware Reverb Engine (with 39-tap FIR downsample/upsample).
        let master_rev_write = (spucnt & spucnt::REVERB_MASTER_ENABLE) != 0;
        let irq9_enabled = (spucnt & spucnt::IRQ9_ENABLE) != 0;
        let (rev_out_l, rev_out_r) =
            if !master_rev_write && !irq9_enabled && self.reverb.regs == ReverbRegs::default() {
                self.reverb
                    .tick_zero_regs(rev_in_l_i16, rev_in_r_i16, &self.ram)
            } else {
                let mut rev_irq_flag = self.irq_flag;
                let out = {
                    let ram = self.ram.as_mut_slice();
                    let reverb = &mut self.reverb;
                    reverb.tick(rev_in_l_i16, rev_in_r_i16, master_rev_write, ram, |addr| {
                        Self::check_irq_at(spucnt, irq_target, &mut rev_irq_flag, addr);
                    })
                };
                self.irq_flag = rev_irq_flag;
                out
            };

        // 6. Final Stereo Main Output.
        if (spucnt & spucnt::SPU_ENABLE) == 0 {
            return (0, 0);
        }

        let cd_out_l = if (spucnt & spucnt::CD_AUDIO_ENABLE) != 0 {
            cd_scaled_l
        } else {
            0
        };
        let cd_out_r = if (spucnt & spucnt::CD_AUDIO_ENABLE) != 0 {
            cd_scaled_r
        } else {
            0
        };
        let ext_out_l = if (spucnt & spucnt::EXT_AUDIO_ENABLE) != 0 {
            ext_scaled_l
        } else {
            0
        };
        let ext_out_r = if (spucnt & spucnt::EXT_AUDIO_ENABLE) != 0 {
            ext_scaled_r
        } else {
            0
        };

        // When SPUCNT.bit14 (Unmute) is 0, dry voices and reverb are muted while CD/Ext audio remain active.
        let (voice_rev_l, voice_rev_r) = if (spucnt & spucnt::UNMUTE) != 0 {
            let dry_clamped_l = dry_l.clamp(i16::MIN as i32, i16::MAX as i32);
            let dry_clamped_r = dry_r.clamp(i16::MIN as i32, i16::MAX as i32);
            let main_l = (dry_clamped_l * i32::from(self.main_vol_l.current)) >> 15;
            let main_r = (dry_clamped_r * i32::from(self.main_vol_r.current)) >> 15;
            let wet_l = (i32::from(rev_out_l) * i32::from(self.vout_l)) >> 15;
            let wet_r = (i32::from(rev_out_r) * i32::from(self.vout_r)) >> 15;
            (main_l + wet_l, main_r + wet_r)
        } else {
            (0, 0)
        };

        let out_l = (voice_rev_l + cd_out_l + ext_out_l).clamp(i16::MIN as i32, i16::MAX as i32);
        let out_r = (voice_rev_r + cd_out_r + ext_out_r).clamp(i16::MIN as i32, i16::MAX as i32);
        (out_l as i16, out_r as i16)
    }

    /// Generates `frames` interleaved stereo `i16` samples into `out_interleaved` (`len >= frames * 2`),
    /// optionally consuming matching CD stereo inputs from `cd_stereo` (padded with `(0, 0)` if shorter).
    /// Returns the number of stereo frames written.
    pub fn step_samples_i16(
        &mut self,
        cd_stereo: &[(i16, i16)],
        out_interleaved: &mut [i16],
    ) -> usize {
        let frames = out_interleaved.len() / 2;
        for i in 0..frames {
            let (cd_l, cd_r) = cd_stereo.get(i).copied().unwrap_or((0, 0));
            let (l, r) = self.step_sample(cd_l, cd_r);
            out_interleaved[i * 2] = l;
            out_interleaved[i * 2 + 1] = r;
        }
        frames
    }

    /// Generates `frames` interleaved stereo `f32` samples (`[-1.0, 1.0)`) into `out_interleaved`
    /// (`len >= frames * 2`), ready for direct submission into `DrcResampler`.
    /// Returns the number of stereo frames written.
    pub fn step_samples_f32(
        &mut self,
        cd_stereo: &[(i16, i16)],
        out_interleaved: &mut [f32],
    ) -> usize {
        let frames = out_interleaved.len() / 2;
        for i in 0..frames {
            let (cd_l, cd_r) = cd_stereo.get(i).copied().unwrap_or((0, 0));
            let (l, r) = self.step_sample_f32(cd_l, cd_r);
            out_interleaved[i * 2] = l;
            out_interleaved[i * 2 + 1] = r;
        }
        frames
    }
}
