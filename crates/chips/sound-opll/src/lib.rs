// SPDX-License-Identifier: MIT
//! Clean-room Yamaha YM2413 (OPLL) and Konami VRC7 2-operator FM synthesizer.
//!
//! Shared between NES VRC7 (`sys-nes`, 6 melody channels) and MSX-MUSIC / FM-PAC
//! (`sys-msx`, 9 melody channels or 6 melody + 5 rhythm percussion channels).
//! All synthesis state is pure integer fixed-point for cross-platform bit-exactness.

#![no_std]
#![forbid(unsafe_code)]

pub mod patches;
mod tables;

use patches::{
    OperatorParams, PatchParams, VRC7_MELODY_PATCHES, YM2413_MELODY_PATCHES, YM2413_RHYTHM_PATCHES,
};
use tables::{calc_ksl, eval_waveform, EG_INC_HIGH, EG_INC_LOW, MULT_TABLE};

/// Master clocks per internal FM output sample (`3.579545 MHz / 72 ≈ 49,716 Hz`).
pub const CLOCKS_PER_SAMPLE: u32 = 72;

/// Maximum EG attenuation value representing full silence (`-48 dB`).
pub const EG_SILENCE: u8 = 127;

/// Chip variant selecting active channel count, rhythm support, and preset ROM patches.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum OpllVariant {
    /// Yamaha YM2413 (MSX-MUSIC / FM-PAC): 9 melody channels or 6 melody + 5 rhythm instruments.
    Ym2413,
    /// Konami VRC7 (NES mapper 85): 6 melody channels, VRC7 ROM instrument patches, no rhythm mode.
    Vrc7,
}

/// Envelope generator state machine phase.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum EgState {
    /// Silent / inactive (`level == 127`).
    Off,
    /// Rapid damp to silence before restarting attack on key-on.
    Dump,
    /// Exponential attack ramp (`127 -> 0`).
    Attack,
    /// Linear dB decay (`0 -> sustain_level`).
    Decay,
    /// Sustain phase (holds if `EG-TYP == 1`, decays at `RR` if percussive).
    Sustain,
    /// Key-off release (`RR`, slow rate 5 if `SUS` set, or rate 7 for percussive).
    Release,
}

/// State of a single FM operator (modulator or carrier).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Operator {
    /// 19-bit phase accumulator (`top 10 bits = phase >> 9`).
    pub phase: u32,
    /// Current ADSR envelope phase.
    pub eg_state: EgState,
    /// Current 7-bit envelope attenuation (`0` = loudest, `127` = silence).
    pub eg_level: u8,
    /// Previous two output samples (for modulator self-feedback).
    pub prev_out: [i16; 2],
}

impl Default for Operator {
    fn default() -> Self {
        Self::new()
    }
}

impl Operator {
    pub const fn new() -> Self {
        Self {
            phase: 0,
            eg_state: EgState::Off,
            eg_level: EG_SILENCE,
            prev_out: [0, 0],
        }
    }

    fn key_on(&mut self, use_dump: bool) {
        self.phase = 0;
        if use_dump && self.eg_level < EG_SILENCE {
            self.eg_state = EgState::Dump;
        } else {
            self.eg_state = EgState::Attack;
        }
    }

    fn key_off(&mut self) {
        if self.eg_state != EgState::Off {
            self.eg_state = EgState::Release;
        }
    }
}

/// State of one 2-operator FM channel (modulator + carrier).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct FmChannel {
    /// Modulator operator (also Hi-Hat on ch 7, Tom-Tom on ch 8 in rhythm mode).
    pub modulator: Operator,
    /// Carrier operator (also Snare Drum on ch 7, Top Cymbal on ch 8 in rhythm mode).
    pub carrier: Operator,
    /// 9-bit F-Number (`0..=511`).
    pub fnum: u16,
    /// 3-bit octave Block (`0..=7`).
    pub block: u8,
    /// Key-on latch (melody mode).
    pub key_on: bool,
    /// Sustain flag (`$20..$28` bit 5: slow release rate 5 on key-off).
    pub sustain: bool,
    /// Instrument patch index (`0` = custom patch, `1..=15` = ROM preset).
    pub instrument: u8,
    /// 4-bit volume attenuation (`0` = max, `15` = -45 dB).
    pub volume: u8,
    /// Last computed channel output sample.
    pub last_output: i16,
}

impl Default for FmChannel {
    fn default() -> Self {
        Self::new()
    }
}

impl FmChannel {
    pub const fn new() -> Self {
        Self {
            modulator: Operator::new(),
            carrier: Operator::new(),
            fnum: 0,
            block: 0,
            key_on: false,
            sustain: false,
            instrument: 0,
            volume: 0,
            last_output: 0,
        }
    }
}

/// Clean-room Yamaha YM2413 (OPLL) / Konami VRC7 FM synthesizer core.
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Opll {
    variant: OpllVariant,
    /// Latched register address (`$00..=$38`).
    addr_latch: u8,
    /// Custom user instrument patch registers (`$00..=$07`).
    custom_patch: [u8; 8],
    /// Rhythm control register (`$0E`, YM2413 only).
    rhythm_reg: u8,
    /// Raw `$30..=$38` registers (high nibble also stores HH/TOM volume in rhythm mode).
    inst_vol_regs: [u8; 9],
    /// Nine 2-operator channels (VRC7 activates `0..6`; YM2413 activates `0..9`).
    channels: [FmChannel; 9],
    /// Global EG sample counter.
    eg_timer: u32,
    /// Global AM LFO counter (`0..13440`, ~3.7 Hz triangle wave).
    am_phase: u16,
    /// Global PM/Vibrato LFO counter (~6.4 Hz, 8-step cycle).
    pm_phase: u16,
    /// 23-bit noise LFSR for rhythm percussion (HH/SD/TC).
    noise_lfsr: u32,
    /// Fractional master-clock remainder (`0..72`) when clocking via `step_cycles`.
    clock_accum: u32,
    /// Last mixed mono sample.
    last_sample: i16,
}

impl Default for Opll {
    fn default() -> Self {
        Self::new(OpllVariant::Ym2413)
    }
}

impl Opll {
    /// Construct a new OPLL/VRC7 synthesizer in power-on reset state.
    pub const fn new(variant: OpllVariant) -> Self {
        Self {
            variant,
            addr_latch: 0,
            custom_patch: [0; 8],
            rhythm_reg: 0,
            inst_vol_regs: [0; 9],
            channels: [FmChannel::new(); 9],
            eg_timer: 0,
            am_phase: 0,
            pm_phase: 0,
            noise_lfsr: 1,
            clock_accum: 0,
            last_sample: 0,
        }
    }

    /// Return the configured chip variant.
    #[inline]
    pub const fn variant(&self) -> OpllVariant {
        self.variant
    }

    /// Return number of active hardware channels (`6` for VRC7, `9` for YM2413).
    #[inline]
    pub const fn active_channel_count(&self) -> usize {
        match self.variant {
            OpllVariant::Vrc7 => 6,
            OpllVariant::Ym2413 => 9,
        }
    }

    /// Return whether YM2413 rhythm mode (`$0E` bit 5) is currently enabled.
    #[inline]
    pub const fn is_rhythm_mode(&self) -> bool {
        matches!(self.variant, OpllVariant::Ym2413) && (self.rhythm_reg & 0x20) != 0
    }

    /// Reset synthesizer state cleanly to power-on defaults.
    pub fn reset(&mut self) {
        *self = Self::new(self.variant);
    }

    /// Latch a register address (`$00..=$38`).
    #[inline]
    pub fn write_address(&mut self, addr: u8) {
        self.addr_latch = addr & 0x3F;
    }

    /// Return the currently latched register address.
    #[inline]
    pub const fn address_latch(&self) -> u8 {
        self.addr_latch
    }

    /// Write data to the currently latched register.
    pub fn write_data(&mut self, val: u8) {
        self.write_register(self.addr_latch, val);
    }

    /// Write `val` directly to register `reg` (`$00..=$38`).
    pub fn write_register(&mut self, reg: u8, val: u8) {
        let reg = reg & 0x3F;
        match reg {
            0x00..=0x07 => {
                self.custom_patch[usize::from(reg)] = val;
            }
            0x0E if matches!(self.variant, OpllVariant::Ym2413) => {
                let prev = self.rhythm_reg;
                self.rhythm_reg = val & 0x3F;
                self.update_rhythm_keys(prev, self.rhythm_reg);
            }
            0x10..=0x18 => {
                let ch = usize::from(reg - 0x10);
                if ch < self.active_channel_count() {
                    self.channels[ch].fnum = (self.channels[ch].fnum & 0x100) | u16::from(val);
                }
            }
            0x20..=0x28 => {
                let ch = usize::from(reg - 0x20);
                if ch < self.active_channel_count() {
                    let in_rhythm_ch = self.is_rhythm_mode() && ch >= 6;
                    let c = &mut self.channels[ch];
                    c.fnum = (c.fnum & 0x0FF) | (u16::from(val & 0x01) << 8);
                    c.block = (val >> 1) & 0x07;
                    let new_key = (val & 0x10) != 0;
                    c.sustain = (val & 0x20) != 0;
                    if !in_rhythm_ch {
                        if new_key && !c.key_on {
                            c.modulator.key_on(false);
                            c.carrier.key_on(true);
                        } else if !new_key && c.key_on {
                            c.modulator.key_off();
                            c.carrier.key_off();
                        }
                    }
                    c.key_on = new_key;
                }
            }
            0x30..=0x38 => {
                let ch = usize::from(reg - 0x30);
                if ch < self.active_channel_count() {
                    self.inst_vol_regs[ch] = val;
                    self.channels[ch].instrument = (val >> 4) & 0x0F;
                    self.channels[ch].volume = val & 0x0F;
                }
            }
            _ => {}
        }
    }

    fn update_rhythm_keys(&mut self, prev: u8, next: u8) {
        let was_rhythm = (prev & 0x20) != 0;
        let now_rhythm = (next & 0x20) != 0;
        if !now_rhythm {
            if was_rhythm {
                for ch in 6..9 {
                    self.channels[ch].modulator.key_off();
                    self.channels[ch].carrier.key_off();
                }
            }
            return;
        }
        // Bit 4: BD (ch 6 mod+car)
        if (next & 0x10) != 0 && (prev & 0x10) == 0 {
            self.channels[6].modulator.key_on(false);
            self.channels[6].carrier.key_on(false);
        } else if (next & 0x10) == 0 && (prev & 0x10) != 0 {
            self.channels[6].modulator.key_off();
            self.channels[6].carrier.key_off();
        }
        // Bit 0: HH (ch 7 mod)
        if (next & 0x01) != 0 && (prev & 0x01) == 0 {
            self.channels[7].modulator.key_on(false);
        } else if (next & 0x01) == 0 && (prev & 0x01) != 0 {
            self.channels[7].modulator.key_off();
        }
        // Bit 3: SD (ch 7 car)
        if (next & 0x08) != 0 && (prev & 0x08) == 0 {
            self.channels[7].carrier.key_on(false);
        } else if (next & 0x08) == 0 && (prev & 0x08) != 0 {
            self.channels[7].carrier.key_off();
        }
        // Bit 2: TOM (ch 8 mod)
        if (next & 0x04) != 0 && (prev & 0x04) == 0 {
            self.channels[8].modulator.key_on(false);
        } else if (next & 0x04) == 0 && (prev & 0x04) != 0 {
            self.channels[8].modulator.key_off();
        }
        // Bit 1: TC (ch 8 car)
        if (next & 0x02) != 0 && (prev & 0x02) == 0 {
            self.channels[8].carrier.key_on(false);
        } else if (next & 0x02) == 0 && (prev & 0x02) != 0 {
            self.channels[8].carrier.key_off();
        }
    }

    /// Inspect channel state (`0..9`).
    #[inline]
    pub const fn channel(&self, ch: usize) -> &FmChannel {
        &self.channels[ch]
    }

    /// Return the 8-byte custom patch (`$00..=$07`).
    #[inline]
    pub const fn custom_patch(&self) -> [u8; 8] {
        self.custom_patch
    }

    /// Return the last computed per-channel outputs (`channels 6..9` are 0 on VRC7).
    pub fn channel_outputs(&self) -> [i16; 9] {
        let mut out = [0i16; 9];
        for (i, slot) in out.iter_mut().enumerate() {
            *slot = self.channels[i].last_output;
        }
        out
    }

    /// Return the most recent mixed mono 16-bit sample without advancing clocks.
    #[inline]
    pub const fn current_sample_i16(&self) -> i16 {
        self.last_sample
    }

    /// Return the most recent mixed mono normalized `f32` sample (`-1.0..=1.0`).
    #[inline]
    pub fn current_sample_f32(&self) -> f32 {
        f32::from(self.last_sample) * (1.0 / 32768.0)
    }

    /// Advance by `master_cycles` of the 3.579545 MHz input clock (generating one FM sample every 72 clocks).
    pub fn step_cycles(&mut self, master_cycles: u32) {
        let total = self.clock_accum + master_cycles;
        let samples = total / CLOCKS_PER_SAMPLE;
        self.clock_accum = total % CLOCKS_PER_SAMPLE;
        for _ in 0..samples {
            self.clock_sample();
        }
    }

    /// Advance one internal FM sample (~49,716 Hz) and return the signed 16-bit mono sample.
    pub fn clock_sample(&mut self) -> i16 {
        self.eg_timer = self.eg_timer.wrapping_add(1);
        self.am_phase = (self.am_phase + 1) % 13_440;
        self.pm_phase = self.pm_phase.wrapping_add(1);

        // Advance 23-bit rhythm noise LFSR (polynomial x^23 + x^9 + x^8 + x + 1)
        let bit = (self.noise_lfsr
            ^ (self.noise_lfsr >> 8)
            ^ (self.noise_lfsr >> 9)
            ^ (self.noise_lfsr >> 22))
            & 1;
        self.noise_lfsr = ((self.noise_lfsr >> 1) | (bit << 22)) & 0x7F_FFFF;
        if self.noise_lfsr == 0 {
            self.noise_lfsr = 1;
        }

        // AM triangle LFO: 0..=13 in 0.375 dB EG units (0..=4.875 dB)
        let am_step = if self.am_phase < 6_720 {
            self.am_phase / 517
        } else {
            (13_439 - self.am_phase) / 517
        };
        let am_atten = u32::from(am_step.min(13));

        // PM/Vibrato 8-step cycle at ~6.4 Hz (every 1024 samples -> 8192-sample period)
        let pm_step = ((self.pm_phase >> 10) & 0x07) as u8;

        let active = self.active_channel_count();
        let rhythm = self.is_rhythm_mode();
        let melody_count = if rhythm { 6 } else { active };

        let mut mix: i32 = 0;

        for ch in 0..melody_count {
            let patch = self.resolve_melody_patch(self.channels[ch].instrument);
            let out = self.step_melody_channel(ch, &patch, am_atten, pm_step);
            self.channels[ch].last_output = out as i16;
            mix += out;
        }

        if rhythm {
            let bd = self.step_melody_channel(
                6,
                &PatchParams::from_bytes(YM2413_RHYTHM_PATCHES[0]),
                am_atten,
                pm_step,
            ) * 2;
            self.channels[6].last_output = bd.clamp(-32768, 32767) as i16;
            mix += bd;

            let hh_sd = self.step_rhythm_hh_sd(am_atten, pm_step);
            self.channels[7].last_output = hh_sd.clamp(-32768, 32767) as i16;
            mix += hh_sd;

            let tom_tc = self.step_rhythm_tom_tc(am_atten, pm_step);
            self.channels[8].last_output = tom_tc.clamp(-32768, 32767) as i16;
            mix += tom_tc;
        } else if active < 9 {
            for ch in active..9 {
                self.channels[ch].last_output = 0;
            }
        }

        // Scale cleanly into signed 16-bit PCM range with headroom for polyphonic chords.
        let scaled = (mix * 3).clamp(-32768, 32767) as i16;
        self.last_sample = scaled;
        scaled
    }

    /// Advance one internal FM sample and return normalized `f32` in `-1.0..=1.0`.
    #[inline]
    pub fn clock_sample_f32(&mut self) -> f32 {
        f32::from(self.clock_sample()) * (1.0 / 32768.0)
    }

    fn resolve_melody_patch(&self, instrument: u8) -> PatchParams {
        let bytes = if instrument == 0 {
            self.custom_patch
        } else {
            let idx = usize::from((instrument - 1).min(14));
            match self.variant {
                OpllVariant::Ym2413 => YM2413_MELODY_PATCHES[idx],
                OpllVariant::Vrc7 => VRC7_MELODY_PATCHES[idx],
            }
        };
        PatchParams::from_bytes(bytes)
    }

    fn step_melody_channel(
        &mut self,
        ch: usize,
        patch: &PatchParams,
        am_atten: u32,
        pm_step: u8,
    ) -> i32 {
        let fnum = self.channels[ch].fnum;
        let block = self.channels[ch].block;
        let sustain = self.channels[ch].sustain;
        let volume = self.channels[ch].volume;
        let eg_timer = self.eg_timer;

        // 1. Modulator PG & EG
        let mod_dphase = calc_phase_inc(fnum, block, &patch.modulator, pm_step);
        self.channels[ch].modulator.phase =
            self.channels[ch].modulator.phase.wrapping_add(mod_dphase) & 0x7FFFF;
        step_operator_eg(
            &mut self.channels[ch].modulator,
            &patch.modulator,
            fnum,
            block,
            sustain,
            eg_timer,
        );

        let mod_phase_10 = self.channels[ch].modulator.phase >> 9;
        let fb = patch.modulator.fb;
        let fb_mod = if fb == 0 {
            0i32
        } else {
            let sum = i32::from(self.channels[ch].modulator.prev_out[0])
                + i32::from(self.channels[ch].modulator.prev_out[1]);
            sum >> (9 - fb)
        };
        let mod_ksl = u32::from(calc_ksl(patch.modulator.ksl, block, fnum));
        let mod_am = if patch.modulator.am { am_atten } else { 0 };
        let mod_eg = u32::from(self.channels[ch].modulator.eg_level);
        let mod_tl = u32::from(patch.modulator.tl) * 2; // 0.75 dB -> 2 * 0.375 dB
        let mod_atten = (mod_eg + mod_tl + mod_ksl + mod_am) << 4;
        let mod_out = if self.channels[ch].modulator.eg_level >= EG_SILENCE {
            0
        } else {
            eval_waveform(
                mod_phase_10.wrapping_add(fb_mod as u32),
                mod_atten,
                patch.modulator.half_wave,
            )
        };
        self.channels[ch].modulator.prev_out[1] = self.channels[ch].modulator.prev_out[0];
        self.channels[ch].modulator.prev_out[0] = mod_out as i16;

        // 2. Carrier PG & EG
        let car_dphase = calc_phase_inc(fnum, block, &patch.carrier, pm_step);
        self.channels[ch].carrier.phase =
            self.channels[ch].carrier.phase.wrapping_add(car_dphase) & 0x7FFFF;
        step_operator_eg(
            &mut self.channels[ch].carrier,
            &patch.carrier,
            fnum,
            block,
            sustain,
            eg_timer,
        );

        if self.channels[ch].carrier.eg_level >= EG_SILENCE {
            return 0;
        }
        let car_phase_10 = self.channels[ch].carrier.phase >> 9;
        let car_ksl = u32::from(calc_ksl(patch.carrier.ksl, block, fnum));
        let car_am = if patch.carrier.am { am_atten } else { 0 };
        let car_eg = u32::from(self.channels[ch].carrier.eg_level);
        let car_vol = u32::from(volume) * 8; // 3.0 dB -> 8 * 0.375 dB
        let car_atten = (car_eg + car_vol + car_ksl + car_am) << 4;
        let fm_phase = car_phase_10.wrapping_add((mod_out >> 1) as u32);
        eval_waveform(fm_phase, car_atten, patch.carrier.half_wave) >> 2
    }

    fn step_rhythm_hh_sd(&mut self, am_atten: u32, pm_step: u8) -> i32 {
        let patch = PatchParams::from_bytes(YM2413_RHYTHM_PATCHES[1]);
        let fnum = self.channels[7].fnum;
        let block = self.channels[7].block;
        let hh_vol = u32::from((self.inst_vol_regs[7] >> 4) & 0x0F) * 8;
        let sd_vol = u32::from(self.inst_vol_regs[7] & 0x0F) * 8;
        let noise_bit = (self.noise_lfsr & 1) != 0;
        let eg_timer = self.eg_timer;

        // Hi-Hat (modulator operator of ch 7)
        let hh_inc = calc_phase_inc(fnum, block, &patch.modulator, pm_step);
        self.channels[7].modulator.phase =
            self.channels[7].modulator.phase.wrapping_add(hh_inc) & 0x7FFFF;
        step_operator_eg(
            &mut self.channels[7].modulator,
            &patch.modulator,
            fnum,
            block,
            false,
            eg_timer,
        );
        let hh_out = if self.channels[7].modulator.eg_level >= EG_SILENCE {
            0
        } else {
            let phase = if noise_bit { 0xD0 } else { 0x234 };
            let am = if patch.modulator.am { am_atten } else { 0 };
            let atten = (u32::from(self.channels[7].modulator.eg_level) + hh_vol + am) << 4;
            eval_waveform(phase, atten, false) >> 1
        };

        // Snare Drum (carrier operator of ch 7)
        let sd_inc = calc_phase_inc(fnum, block, &patch.carrier, pm_step);
        self.channels[7].carrier.phase =
            self.channels[7].carrier.phase.wrapping_add(sd_inc) & 0x7FFFF;
        step_operator_eg(
            &mut self.channels[7].carrier,
            &patch.carrier,
            fnum,
            block,
            false,
            eg_timer,
        );
        let sd_out = if self.channels[7].carrier.eg_level >= EG_SILENCE {
            0
        } else {
            let bit8 = ((self.channels[7].modulator.phase >> 17) & 1) != 0;
            let phase = if bit8 ^ noise_bit { 0x100 } else { 0x300 };
            let am = if patch.carrier.am { am_atten } else { 0 };
            let atten = (u32::from(self.channels[7].carrier.eg_level) + sd_vol + am) << 4;
            eval_waveform(phase, atten, false) >> 1
        };

        hh_out + sd_out
    }

    fn step_rhythm_tom_tc(&mut self, am_atten: u32, pm_step: u8) -> i32 {
        let patch = PatchParams::from_bytes(YM2413_RHYTHM_PATCHES[2]);
        let fnum = self.channels[8].fnum;
        let block = self.channels[8].block;
        let tom_vol = u32::from((self.inst_vol_regs[8] >> 4) & 0x0F) * 8;
        let tc_vol = u32::from(self.inst_vol_regs[8] & 0x0F) * 8;
        let eg_timer = self.eg_timer;

        // Tom-Tom (modulator operator of ch 8)
        let tom_inc = calc_phase_inc(fnum, block, &patch.modulator, pm_step);
        self.channels[8].modulator.phase =
            self.channels[8].modulator.phase.wrapping_add(tom_inc) & 0x7FFFF;
        step_operator_eg(
            &mut self.channels[8].modulator,
            &patch.modulator,
            fnum,
            block,
            false,
            eg_timer,
        );
        let tom_out = if self.channels[8].modulator.eg_level >= EG_SILENCE {
            0
        } else {
            let phase = self.channels[8].modulator.phase >> 9;
            let am = if patch.modulator.am { am_atten } else { 0 };
            let atten = (u32::from(self.channels[8].modulator.eg_level) + tom_vol + am) << 4;
            eval_waveform(phase, atten, false) >> 1
        };

        // Top Cymbal (carrier operator of ch 8)
        let tc_inc = calc_phase_inc(fnum, block, &patch.carrier, pm_step);
        self.channels[8].carrier.phase =
            self.channels[8].carrier.phase.wrapping_add(tc_inc) & 0x7FFFF;
        step_operator_eg(
            &mut self.channels[8].carrier,
            &patch.carrier,
            fnum,
            block,
            false,
            eg_timer,
        );
        let tc_out = if self.channels[8].carrier.eg_level >= EG_SILENCE {
            0
        } else {
            let p7 = self.channels[7].modulator.phase >> 9;
            let p8 = self.channels[8].carrier.phase >> 9;
            let rm_bit = (((p7 >> 2) ^ (p7 >> 7)) & 1) | (((p8 >> 3) ^ (p8 >> 5)) & 1);
            let phase = if rm_bit != 0 { 0x100 } else { 0x300 };
            let am = if patch.carrier.am { am_atten } else { 0 };
            let atten = (u32::from(self.channels[8].carrier.eg_level) + tc_vol + am) << 4;
            eval_waveform(phase, atten, false) >> 1
        };

        tom_out + tc_out
    }

    /// Serialize complete synthesizer state into a deterministic 274-byte snapshot.
    pub fn to_bytes(&self) -> [u8; 274] {
        let mut out = [0u8; 274];
        out[0] = match self.variant {
            OpllVariant::Ym2413 => 0,
            OpllVariant::Vrc7 => 1,
        };
        out[1] = self.addr_latch;
        out[2..10].copy_from_slice(&self.custom_patch);
        out[10] = self.rhythm_reg;
        out[11..20].copy_from_slice(&self.inst_vol_regs);
        out[20..24].copy_from_slice(&self.eg_timer.to_le_bytes());
        out[24..26].copy_from_slice(&self.am_phase.to_le_bytes());
        out[26..28].copy_from_slice(&self.pm_phase.to_le_bytes());
        out[28..32].copy_from_slice(&self.noise_lfsr.to_le_bytes());
        out[32..36].copy_from_slice(&self.clock_accum.to_le_bytes());
        out[36..38].copy_from_slice(&self.last_sample.to_le_bytes());

        let mut off = 40;
        for ch in &self.channels {
            write_op(&mut out[off..off + 10], &ch.modulator);
            write_op(&mut out[off + 10..off + 20], &ch.carrier);
            out[off + 20..off + 22].copy_from_slice(&ch.fnum.to_le_bytes());
            let mut packed = ch.block & 0x07;
            if ch.key_on {
                packed |= 0x08;
            }
            if ch.sustain {
                packed |= 0x10;
            }
            out[off + 22] = packed;
            out[off + 23] = (ch.instrument << 4) | (ch.volume & 0x0F);
            out[off + 24..off + 26].copy_from_slice(&ch.last_output.to_le_bytes());
            off += 26;
        }
        out
    }

    /// Restore synthesizer state from a 274-byte snapshot produced by [`Opll::to_bytes`].
    pub fn from_bytes(bytes: &[u8; 274]) -> Self {
        let variant = match bytes[0] {
            1 => OpllVariant::Vrc7,
            _ => OpllVariant::Ym2413,
        };
        let mut custom_patch = [0u8; 8];
        custom_patch.copy_from_slice(&bytes[2..10]);
        let mut inst_vol_regs = [0u8; 9];
        inst_vol_regs.copy_from_slice(&bytes[11..20]);

        let mut channels = [FmChannel::new(); 9];
        let mut off = 40;
        for ch in &mut channels {
            ch.modulator = read_op(&bytes[off..off + 10]);
            ch.carrier = read_op(&bytes[off + 10..off + 20]);
            ch.fnum = u16::from_le_bytes([bytes[off + 20], bytes[off + 21]]);
            let packed = bytes[off + 22];
            ch.block = packed & 0x07;
            ch.key_on = (packed & 0x08) != 0;
            ch.sustain = (packed & 0x10) != 0;
            ch.instrument = (bytes[off + 23] >> 4) & 0x0F;
            ch.volume = bytes[off + 23] & 0x0F;
            ch.last_output = i16::from_le_bytes([bytes[off + 24], bytes[off + 25]]);
            off += 26;
        }

        Self {
            variant,
            addr_latch: bytes[1],
            custom_patch,
            rhythm_reg: bytes[10],
            inst_vol_regs,
            channels,
            eg_timer: u32::from_le_bytes([bytes[20], bytes[21], bytes[22], bytes[23]]),
            am_phase: u16::from_le_bytes([bytes[24], bytes[25]]),
            pm_phase: u16::from_le_bytes([bytes[26], bytes[27]]),
            noise_lfsr: u32::from_le_bytes([bytes[28], bytes[29], bytes[30], bytes[31]])
                & 0x7F_FFFF,
            clock_accum: u32::from_le_bytes([bytes[32], bytes[33], bytes[34], bytes[35]]),
            last_sample: i16::from_le_bytes([bytes[36], bytes[37]]),
        }
    }
}

#[inline]
fn calc_phase_inc(fnum: u16, block: u8, op: &OperatorParams, pm_step: u8) -> u32 {
    let mut f = i32::from(fnum & 0x1FF);
    if op.vib {
        let top3 = f >> 6;
        let delta = match pm_step & 0x07 {
            1 | 3 => top3 >> 1,
            2 => top3,
            5 | 7 => -(top3 >> 1),
            6 => -top3,
            _ => 0,
        };
        f = (f + delta).max(0);
    }
    (((f as u32) << u32::from(block & 0x07)) * MULT_TABLE[usize::from(op.mult & 0x0F)]) >> 1
}

#[inline]
fn eg_rate_inc(effective_rate: u8, eg_timer: u32) -> u8 {
    if effective_rate < 4 {
        return 0;
    }
    let r = effective_rate.min(63);
    if r >= 52 {
        return EG_INC_HIGH[usize::from(r - 52)][(eg_timer & 7) as usize];
    }
    let shift = 12 - u32::from(r >> 2);
    let mask = (1u32 << shift) - 1;
    if (eg_timer & mask) != 0 {
        return 0;
    }
    let step_idx = ((eg_timer >> shift) & 7) as usize;
    EG_INC_LOW[usize::from(r & 3)][step_idx]
}

fn step_operator_eg(
    op: &mut Operator,
    params: &OperatorParams,
    fnum: u16,
    block: u8,
    sustain: bool,
    eg_timer: u32,
) {
    let rks = if params.ksr {
        ((block & 0x07) << 1) | ((fnum >> 8) as u8 & 1)
    } else {
        (block & 0x07) >> 1
    };

    let eff = |base_rate: u8| -> u8 {
        if base_rate == 0 {
            0
        } else {
            (base_rate * 4 + rks).min(63)
        }
    };

    match op.eg_state {
        EgState::Off => {
            op.eg_level = EG_SILENCE;
        }
        EgState::Dump => {
            let inc = eg_rate_inc(eff(12), eg_timer);
            op.eg_level = op.eg_level.saturating_add(inc).min(EG_SILENCE);
            if op.eg_level >= EG_SILENCE {
                op.eg_state = EgState::Attack;
            }
        }
        EgState::Attack => {
            let r = eff(params.ar);
            if r >= 60 {
                op.eg_level = 0;
                op.eg_state = EgState::Decay;
                return;
            }
            let inc = u16::from(eg_rate_inc(r, eg_timer));
            if inc > 0 {
                let delta = ((u16::from(op.eg_level) * inc) >> 4) + 1;
                op.eg_level = op.eg_level.saturating_sub(delta as u8);
                if op.eg_level == 0 {
                    op.eg_state = EgState::Decay;
                }
            }
        }
        EgState::Decay => {
            let sl_target = if params.sl == 15 {
                EG_SILENCE
            } else {
                params.sl * 8
            };
            if op.eg_level >= sl_target {
                op.eg_state = EgState::Sustain;
                return;
            }
            let inc = eg_rate_inc(eff(params.dr), eg_timer);
            op.eg_level = op.eg_level.saturating_add(inc).min(EG_SILENCE);
            if op.eg_level >= sl_target {
                op.eg_state = EgState::Sustain;
            }
        }
        EgState::Sustain => {
            if !params.sustained {
                let inc = eg_rate_inc(eff(params.rr), eg_timer);
                op.eg_level = op.eg_level.saturating_add(inc).min(EG_SILENCE);
                if op.eg_level >= EG_SILENCE {
                    op.eg_state = EgState::Off;
                }
            }
        }
        EgState::Release => {
            let rel_rate = if sustain {
                5
            } else if params.sustained {
                params.rr
            } else {
                7
            };
            let inc = eg_rate_inc(eff(rel_rate), eg_timer);
            op.eg_level = op.eg_level.saturating_add(inc).min(EG_SILENCE);
            if op.eg_level >= EG_SILENCE {
                op.eg_state = EgState::Off;
            }
        }
    }
}

fn write_op(dst: &mut [u8], op: &Operator) {
    dst[0..4].copy_from_slice(&op.phase.to_le_bytes());
    dst[4] = match op.eg_state {
        EgState::Off => 0,
        EgState::Dump => 1,
        EgState::Attack => 2,
        EgState::Decay => 3,
        EgState::Sustain => 4,
        EgState::Release => 5,
    };
    dst[5] = op.eg_level;
    dst[6..8].copy_from_slice(&op.prev_out[0].to_le_bytes());
    dst[8..10].copy_from_slice(&op.prev_out[1].to_le_bytes());
}

fn read_op(src: &[u8]) -> Operator {
    let eg_state = match src[4] {
        1 => EgState::Dump,
        2 => EgState::Attack,
        3 => EgState::Decay,
        4 => EgState::Sustain,
        5 => EgState::Release,
        _ => EgState::Off,
    };
    Operator {
        phase: u32::from_le_bytes([src[0], src[1], src[2], src[3]]) & 0x7FFFF,
        eg_state,
        eg_level: src[5].min(EG_SILENCE),
        prev_out: [
            i16::from_le_bytes([src[6], src[7]]),
            i16::from_le_bytes([src[8], src[9]]),
        ],
    }
}
