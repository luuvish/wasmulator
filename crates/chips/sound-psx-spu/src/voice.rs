// SPDX-License-Identifier: MIT
//! Clean-room PS1 / PSX SPU voice channel (`24` identical hardware voices).
//!
//! Each voice maintains:
//! - Left/Right volume sweep units (`VOL_L`/`VOL_R`)
//! - 16-bit ADPCM sample rate (`PITCH`, `0x1000` = `44,100 Hz`, clamped to `<= 0x4000`)
//! - 16-byte ADPCM block decoder + 28-sample decoded cache + 4-sample Gaussian interpolation ring
//! - Loop start/repeat/end tracking (`START_ADDR`, `REPEAT_ADDR`, `ENDX`)
//! - Full hardware ADSR envelope generator (`Attack`, `Decay`, `Sustain`, `Release`, `Off`).

use crate::adpcm::{AdpcmDecoder, AdpcmFlags, ADPCM_BLOCK_BYTES, ADPCM_BLOCK_SAMPLES};
use crate::envelope::{AdsrEnvelope, AdsrPhase, VolumeSweep};
use crate::gaussian::gaussian_interpolate;
use crate::SPU_RAM_BYTES;

/// Maximum effective pitch increment per 44.1 kHz tick (`0x4000` = 4.0× = `176.4 kHz`).
pub const MAX_PITCH_STEP: u32 = 0x4000;

/// Unity pitch value (`0x1000` = 1.0× = `44,100 Hz`).
pub const PITCH_UNITY: u16 = 0x1000;

/// Single PS1 SPU hardware audio voice (`0..24`).
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct SpuVoice {
    pub vol_l: VolumeSweep,
    pub vol_r: VolumeSweep,
    /// ADPCM sample rate (`0x1000` = 44.1 kHz).
    pub pitch: u16,
    /// ADPCM start address register (in 8-byte units).
    pub start_addr_reg: u16,
    /// ADPCM repeat/loop address register (in 8-byte units).
    pub repeat_addr_reg: u16,
    /// Active ADSR envelope state.
    pub adsr: AdsrEnvelope,
    /// Current SPU RAM byte address of the active 16-byte ADPCM block.
    pub current_addr: u32,
    /// Prevents block `LOOP_START` flags from overwriting an explicit post-`KON` repeat address.
    pub has_manual_repeat_addr: bool,
    /// Stateful 2-sample ADPCM prediction history.
    pub adpcm: AdpcmDecoder,
    /// Whether the current 16-byte ADPCM block has been fetched into `decoded_block`.
    pub block_loaded: bool,
    /// Flags from the currently loaded 16-byte ADPCM block.
    pub block_flags: AdpcmFlags,
    /// Decoded 28 PCM16 samples for the active block.
    pub decoded_block: [i16; ADPCM_BLOCK_SAMPLES],
    /// Index (`0..28`) of the next decoded sample to push into `gauss_ring`.
    pub sample_idx: u8,
    /// 4-sample sliding window `[oldest, s1, s2, newest]` fed into the Gaussian interpolator.
    pub gauss_ring: [i16; 4],
    /// Fractional 12-bit pitch counter (`0x0000..0xFFFF`; step `>= 0x1000` advances sample).
    pub pitch_counter: u32,
    /// Most recent post-ADSR output sample (before L/R volume scaling; used for `PMON` & capture).
    pub last_out: i16,
}

impl Default for SpuVoice {
    fn default() -> Self {
        Self::new()
    }
}

impl SpuVoice {
    /// Creates a silent power-on SPU voice.
    pub const fn new() -> Self {
        Self {
            vol_l: VolumeSweep::new(),
            vol_r: VolumeSweep::new(),
            pitch: 0,
            start_addr_reg: 0,
            repeat_addr_reg: 0,
            adsr: AdsrEnvelope::new(),
            current_addr: 0,
            has_manual_repeat_addr: false,
            adpcm: AdpcmDecoder::new(),
            block_loaded: false,
            block_flags: AdpcmFlags(0),
            decoded_block: [0; ADPCM_BLOCK_SAMPLES],
            sample_idx: 0,
            gauss_ring: [0; 4],
            pitch_counter: 0,
            last_out: 0,
        }
    }

    /// Resets the voice to power-on silence.
    pub fn reset(&mut self) {
        *self = Self::new();
    }

    /// Reads one of the 8 per-voice 16-bit registers (`reg_offset = (addr & 0x0F) >> 1`).
    pub fn read_reg(&self, reg_idx: usize) -> u16 {
        match reg_idx {
            0 => self.vol_l.raw_reg,
            1 => self.vol_r.raw_reg,
            2 => self.pitch,
            3 => self.start_addr_reg,
            4 => self.adsr.config.raw_lo,
            5 => self.adsr.config.raw_hi,
            6 => self.adsr.current_level() as u16,
            7 => self.repeat_addr_reg,
            _ => 0,
        }
    }

    /// Writes one of the 8 per-voice 16-bit registers (`reg_offset = (addr & 0x0F) >> 1`).
    pub fn write_reg(&mut self, reg_idx: usize, val: u16) {
        match reg_idx {
            0 => self.vol_l.write(val),
            1 => self.vol_r.write(val),
            2 => self.pitch = val,
            3 => self.start_addr_reg = val,
            4 => self.adsr.config.raw_lo = val,
            5 => self.adsr.config.raw_hi = val,
            6 => self.adsr.set_level(val as i16),
            7 => {
                self.repeat_addr_reg = val;
                self.has_manual_repeat_addr = true;
            }
            _ => {}
        }
    }

    /// Triggers `KON` for this voice.
    #[inline]
    pub fn key_on(&mut self) {
        self.current_addr = ((self.start_addr_reg as u32) << 3) & ((SPU_RAM_BYTES as u32) - 1);
        self.has_manual_repeat_addr = false;
        self.adpcm.reset();
        self.block_loaded = false;
        self.block_flags = AdpcmFlags(0);
        self.decoded_block = [0; ADPCM_BLOCK_SAMPLES];
        self.sample_idx = 0;
        self.gauss_ring = [0; 4];
        self.pitch_counter = 0;
        self.adsr.key_on();
    }

    /// Triggers `KOFF` for this voice.
    #[inline]
    pub fn key_off(&mut self) {
        self.adsr.key_off();
    }

    #[inline]
    fn decode_current_block<F>(&mut self, ram: &[u8], on_block_read: &mut F)
    where
        F: FnMut(u32),
    {
        let mask = (SPU_RAM_BYTES as u32) - 1;
        let b0 = self.current_addr & ((SPU_RAM_BYTES as u32) - 8);
        let b1 = (b0 + 8) & mask;
        on_block_read(b0);
        on_block_read(b1);

        let mut raw = [0u8; ADPCM_BLOCK_BYTES];
        let i0 = b0 as usize;
        let i1 = b1 as usize;
        raw[0..8].copy_from_slice(&ram[i0..i0 + 8]);
        raw[8..16].copy_from_slice(&ram[i1..i1 + 8]);
        let hdr = self.adpcm.decode_block(&raw, &mut self.decoded_block);
        self.block_flags = hdr.flags;
        self.block_loaded = true;
        self.sample_idx = 0;

        if hdr.flags.is_loop_start() && !self.has_manual_repeat_addr {
            self.repeat_addr_reg = (b0 >> 3) as u16;
        }
    }

    /// Advances this voice by one 44.1 kHz sample tick.
    ///
    /// Returns `(post_adsr_sample, hit_loop_end)`.
    /// `on_block_read(addr)` is invoked for each 8-byte half of any fetched 16-byte ADPCM block
    /// so `PsxSpu` can trigger `IRQ9` on exact address match.
    #[inline]
    pub fn tick<F>(
        &mut self,
        ram: &[u8],
        noise_enabled: bool,
        noise_sample: i16,
        pmon_enabled: bool,
        prev_voice_out: i16,
        on_block_read: &mut F,
    ) -> (i16, bool)
    where
        F: FnMut(u32),
    {
        // Bit-exact idle voice fast path: fixed volume, ADSR Off at level 0, pitch == 0,
        // and active block already loaded -> output is guaranteed 0 with zero state transitions.
        if self.block_loaded
            && self.pitch == 0
            && self.adsr.phase == AdsrPhase::Off
            && self.adsr.level == 0
            && !self.vol_l.is_sweep()
            && !self.vol_r.is_sweep()
            && self.pitch_counter < 0x1000
        {
            self.last_out = 0;
            return (0, false);
        }

        // Step L/R volume sweeps every 44.1 kHz tick.
        self.vol_l.tick();
        self.vol_r.tick();

        let mut hit_loop_end = false;

        if !self.block_loaded {
            self.decode_current_block(ram, on_block_read);
        }

        // Compute effective 16-bit pitch step (with optional PMON modulation from voice v - 1).
        let mut step = i32::from(self.pitch);
        if pmon_enabled {
            let factor = i32::from(prev_voice_out) + 0x8000;
            step = ((step * factor) >> 15) & 0xFFFF;
        }
        let clamped_step = (step as u32).min(MAX_PITCH_STEP);

        // Interpolate using current fractional pitch phase before advancing counter.
        let frac = ((self.pitch_counter >> 4) & 0xFF) as u8;
        let raw_sample = if noise_enabled {
            noise_sample
        } else {
            gaussian_interpolate(
                self.gauss_ring[0],
                self.gauss_ring[1],
                self.gauss_ring[2],
                self.gauss_ring[3],
                frac,
            )
        };

        // Apply current ADSR envelope level to obtain post-ADSR mono sample.
        let post_adsr = ((i32::from(raw_sample) * self.adsr.level) >> 15) as i16;
        self.last_out = post_adsr;

        // Advance ADSR envelope for the next tick.
        self.adsr.tick();

        // Advance pitch counter and shift decoded ADPCM samples into the 4-tap Gaussian ring.
        self.pitch_counter += clamped_step;
        while self.pitch_counter >= 0x1000 {
            self.pitch_counter -= 0x1000;

            let next_sample = self.decoded_block[usize::from(self.sample_idx)];
            self.gauss_ring[0] = self.gauss_ring[1];
            self.gauss_ring[1] = self.gauss_ring[2];
            self.gauss_ring[2] = self.gauss_ring[3];
            self.gauss_ring[3] = next_sample;

            self.sample_idx += 1;
            if usize::from(self.sample_idx) >= ADPCM_BLOCK_SAMPLES {
                self.sample_idx = 0;
                if self.block_flags.is_loop_end() {
                    hit_loop_end = true;
                    self.current_addr =
                        ((self.repeat_addr_reg as u32) << 3) & ((SPU_RAM_BYTES as u32) - 1);
                    if self.block_flags.should_mute_on_end() {
                        self.adsr.force_off();
                    }
                } else {
                    self.current_addr = (self.current_addr + ADPCM_BLOCK_BYTES as u32)
                        & ((SPU_RAM_BYTES as u32) - 1);
                }
                self.decode_current_block(ram, on_block_read);
            }
        }

        (post_adsr, hit_loop_end)
    }
}
