// SPDX-License-Identifier: MIT
//! Clean-room 4-channel Game Boy / Game Boy Color APU + 16-tap+ SIMD windowed-Sinc 48 kHz DRC
//! resampler (`wasmulator_runtime_common::DrcResampler`).
//!
//! Implements CH1 (Pulse + Sweep), CH2 (Pulse), CH3 (4-bit Wave RAM with DMG/CGB quirks),
//! CH4 (7/15-bit LFSR Noise), 512 Hz Frame Sequencer clocked by DIV falling edge, extra length
//! clocking quirks, DMG vs CGB power-off length behavior, stereo panning + DC-blocking HPF,
//! and CGB `PCM12`/`PCM34` digital output readback (`$FF76`/`$FF77`).

use serde::{Deserialize, Serialize};
use wasmulator_core_api::AudioSink;
use wasmulator_runtime_common::{DrcConfig, DrcResampler, DrcResamplerSnapshot};

/// Master APU clock frequency (`4.194304 MHz`, invariant across DMG and CGB double-speed).
pub const APU_CLOCK_HZ: f64 = 4_194_304.0;
/// Box-decimation factor before the 16-tap Sinc DRC resampler (`4_194_304 / 32 = 131_072 Hz`).
const DECIMATE_T_CYCLES: u32 = 32;
/// Intermediate stereo sample rate fed into `DrcResampler` (`131,072 Hz`).
const INTERMEDIATE_RATE_HZ: f64 = APU_CLOCK_HZ / (DECIMATE_T_CYCLES as f64);

/// Square wave duty cycle lookup (`12.5%`, `25%`, `50%`, `75%`).
const DUTY_TABLE: [[u8; 8]; 4] = [
    [0, 0, 0, 0, 0, 0, 0, 1], // 12.5%
    [1, 0, 0, 0, 0, 0, 0, 1], // 25%
    [1, 0, 0, 0, 0, 1, 1, 1], // 50%
    [0, 1, 1, 1, 1, 1, 1, 0], // 75%
];

/// Hardware OR readback masks for `$FF10..=$FF26`.
const REG_READ_MASKS: [u8; 23] = [
    0x80, 0x3F, 0x00, 0xFF, 0xBF, // NR10..NR14 ($FF10..=$FF14)
    0xFF, 0x3F, 0x00, 0xFF, 0xBF, // $FF15, NR21..NR24 ($FF16..=$FF19)
    0x7F, 0xFF, 0x9F, 0xFF, 0xBF, // NR30..NR34 ($FF1A..=$FF1E)
    0xFF, 0xFF, 0x00, 0x00, 0xBF, // $FF1F, NR41..NR44 ($FF20..=$FF23)
    0x00, 0x00, 0x70, // NR50..NR52 ($FF24..=$FF26)
];

/// Noise divisor base values in T-cycles (`s = 0` gives `8`, `s = 1..=7` gives `s * 16`).
const NOISE_DIVISORS: [u32; 8] = [8, 16, 32, 48, 64, 80, 96, 112];

/// Volume envelope generator shared by CH1, CH2, and CH4.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Envelope {
    pub initial_volume: u8,
    pub add_mode: bool,
    pub period: u8,
    pub volume: u8,
    pub timer: u8,
    pub active: bool,
}

impl Envelope {
    #[inline]
    pub const fn dac_enabled(&self) -> bool {
        self.initial_volume != 0 || self.add_mode
    }

    pub fn write_nrx2(&mut self, val: u8, channel_enabled: &mut bool) {
        let old_add = self.add_mode;
        let old_period = self.period;
        let new_init = val >> 4;
        let new_add = (val & 0x08) != 0;
        let new_period = val & 0x07;

        // Hardware "zombie mode" volume step when modifying NRx2 while channel is active
        // (verified against SameSuite `channel_1_volume`).
        if *channel_enabled {
            if old_add != new_add {
                if new_add {
                    self.volume = 14u8.wrapping_sub(self.volume) & 0x0F;
                } else {
                    self.volume = 16u8.wrapping_sub(self.volume) & 0x0F;
                }
            }
            if old_period == 0 && self.active {
                if new_add {
                    self.volume = self.volume.wrapping_add(1) & 0x0F;
                } else if new_period != 0 {
                    self.volume = self.volume.wrapping_sub(1) & 0x0F;
                }
            }
        }

        self.initial_volume = new_init;
        self.add_mode = new_add;
        self.period = new_period;

        if !self.dac_enabled() {
            *channel_enabled = false;
        }
    }

    pub fn read_nrx2(&self) -> u8 {
        (self.initial_volume << 4) | (u8::from(self.add_mode) << 3) | (self.period & 0x07)
    }

    pub fn trigger(&mut self) {
        self.volume = self.initial_volume;
        self.timer = if self.period == 0 { 8 } else { self.period };
        self.active = true;
    }

    pub fn clock(&mut self) {
        if self.period == 0 {
            return;
        }
        if self.timer > 0 {
            self.timer -= 1;
        }
        if self.timer == 0 {
            self.timer = if self.period == 0 { 8 } else { self.period };
            if self.active {
                if self.add_mode && self.volume < 15 {
                    self.volume += 1;
                } else if !self.add_mode && self.volume > 0 {
                    self.volume -= 1;
                } else {
                    self.active = false;
                }
            }
        }
    }
}

/// Pulse channel (CH1 with frequency sweep, CH2 without sweep).
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct PulseChannel {
    pub has_sweep: bool,
    pub enabled: bool,

    // Sweep (CH1 only)
    pub sweep_period: u8,
    pub sweep_negate: bool,
    pub sweep_shift: u8,
    pub sweep_timer: u8,
    pub sweep_shadow_freq: u16,
    pub sweep_enabled: bool,
    pub sweep_negate_used: bool,
    /// Pending T-cycles until CH1 sweep's post-write second overflow check completes.
    pub sweep_second_check_delay: u16,

    // Duty & Length
    pub duty: u8,
    pub duty_pos: u8,
    /// Latched 1-bit waveform output (0 on power-on until first frequency timer expiration).
    pub sample_out: bool,
    pub length_counter: u16,
    pub length_enabled: bool,

    // Frequency & Timer (in T-cycles)
    pub freq: u16,
    pub timer: u16,

    // Envelope
    pub env: Envelope,
}

impl PulseChannel {
    pub fn new(has_sweep: bool) -> Self {
        Self {
            has_sweep,
            ..Self::default()
        }
    }

    pub fn clear_registers(&mut self, clear_length: bool) {
        self.enabled = false;
        self.sweep_period = 0;
        self.sweep_negate = false;
        self.sweep_shift = 0;
        self.sweep_timer = 0;
        self.sweep_shadow_freq = 0;
        self.sweep_enabled = false;
        self.sweep_negate_used = false;
        self.sweep_second_check_delay = 0;
        self.duty = 0;
        self.duty_pos = 0;
        self.sample_out = false;
        if clear_length {
            self.length_counter = 0;
        }
        self.length_enabled = false;
        self.freq = 0;
        self.timer = 0;
        self.env = Envelope::default();
    }

    #[inline]
    pub fn dac_enabled(&self) -> bool {
        self.env.dac_enabled()
    }

    #[inline]
    pub fn output_sample(&self) -> u8 {
        if !self.enabled || !self.dac_enabled() {
            return 0;
        }
        if self.sample_out {
            self.env.volume
        } else {
            0
        }
    }

    #[inline]
    pub fn tick_t_cycles(&mut self, t_cycles: u16) {
        if self.sweep_second_check_delay > 0 {
            if self.sweep_second_check_delay > t_cycles {
                self.sweep_second_check_delay -= t_cycles;
            } else {
                self.sweep_second_check_delay = 0;
                if self.enabled && self.sweep_enabled && self.calc_sweep_freq() > 2047 {
                    self.enabled = false;
                }
            }
        }
        if !self.enabled {
            return;
        }
        let mut rem = t_cycles;
        while rem > 0 {
            if self.timer > rem {
                self.timer -= rem;
                break;
            }
            rem -= self.timer;
            self.timer = (2048 - self.freq) * 4;
            self.duty_pos = (self.duty_pos + 1) & 7;
            self.sample_out =
                DUTY_TABLE[usize::from(self.duty & 3)][usize::from(self.duty_pos & 7)] != 0;
        }
    }

    pub fn clock_length(&mut self) {
        if self.length_enabled && self.length_counter > 0 {
            self.length_counter -= 1;
            if self.length_counter == 0 {
                self.enabled = false;
            }
        }
    }

    fn calc_sweep_freq(&mut self) -> u16 {
        let delta = self.sweep_shadow_freq >> self.sweep_shift;
        if self.sweep_negate {
            self.sweep_negate_used = true;
            self.sweep_shadow_freq.wrapping_sub(delta)
        } else {
            self.sweep_shadow_freq.wrapping_add(delta)
        }
    }

    pub fn clock_sweep(&mut self) {
        if !self.has_sweep {
            return;
        }
        if self.sweep_timer > 0 {
            self.sweep_timer -= 1;
        }
        if self.sweep_timer == 0 {
            self.sweep_timer = if self.sweep_period == 0 {
                8
            } else {
                self.sweep_period
            };
            if self.sweep_enabled && self.sweep_period > 0 {
                let new_freq = self.calc_sweep_freq();
                if new_freq > 2047 {
                    self.enabled = false;
                } else if self.sweep_shift > 0 {
                    self.sweep_shadow_freq = new_freq;
                    self.freq = new_freq;
                    // Hardware performs the second overflow check via the serial shifter
                    // after updating frequency (`channel_1_sweep`).
                    self.sweep_second_check_delay = u16::from(self.sweep_shift + 2) * 4;
                }
            }
        }
    }

    pub fn write_nr10(&mut self, val: u8) {
        if !self.has_sweep {
            return;
        }
        let new_negate = (val & 0x08) != 0;
        // Hardware quirk: switching from negate to add after a negate calculation disables CH1!
        if self.sweep_negate && !new_negate && self.sweep_negate_used {
            self.enabled = false;
        }
        self.sweep_period = (val >> 4) & 0x07;
        self.sweep_negate = new_negate;
        self.sweep_shift = val & 0x07;
    }

    pub fn trigger(&mut self, extra_len_clock: bool, apu_phase: u16) {
        let was_enabled = self.enabled;
        if self.length_counter == 0 {
            self.length_counter = 64;
            if self.length_enabled && extra_len_clock {
                self.length_counter -= 1;
            }
        }
        // Hardware 1 MHz pulse timer startup delay, aligned to APU 1 MHz sub-clock.
        let base_delay = if was_enabled { 4u16 } else { 8u16 };
        let sync_delay = (4 - (apu_phase & 0x03)) & 0x03;
        self.timer = ((2048 - self.freq) * 4) + base_delay + sync_delay;
        if !was_enabled {
            self.sample_out = false;
        }
        self.env.trigger();
        self.enabled = self.dac_enabled();

        if self.has_sweep {
            self.sweep_shadow_freq = self.freq;
            self.sweep_timer = if self.sweep_period == 0 {
                8
            } else {
                self.sweep_period
            };
            self.sweep_enabled = self.sweep_period != 0 || self.sweep_shift != 0;
            self.sweep_negate_used = false;
            self.sweep_second_check_delay = 0;
            if self.sweep_shift > 0 && self.calc_sweep_freq() > 2047 {
                self.enabled = false;
            }
        }
    }
}

/// Channel 3 (4-bit Programmable Wave RAM channel with DMG/CGB quirks).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct WaveChannel {
    pub enabled: bool,
    pub dac_enabled: bool,
    pub length_counter: u16,
    pub length_enabled: bool,
    pub volume_code: u8,
    pub freq: u16,
    /// Period timer in 2-T-cycle units (`2.097152 MHz`).
    pub timer: u16,
    /// Current 4-bit sample index (`0..=31`).
    pub sample_index: u8,
    /// Latched wave byte containing the currently outputting nibble.
    pub sample_buffer: u8,
    /// 16-byte programmable Wave RAM (`$FF30..=$FF3F`).
    pub wave_ram: [u8; 16],
    /// T-cycles elapsed since Wave RAM was last read by CH3 (`0` = same tick; used for DMG access window).
    pub t_since_read: u16,
}

impl Default for WaveChannel {
    fn default() -> Self {
        Self {
            enabled: false,
            dac_enabled: false,
            length_counter: 0,
            length_enabled: false,
            volume_code: 0,
            freq: 0,
            timer: 0,
            sample_index: 0,
            sample_buffer: 0,
            wave_ram: [
                0x84, 0x40, 0x43, 0xAA, 0x2D, 0x78, 0x92, 0x3C, 0x60, 0x59, 0x59, 0xB0, 0x34, 0xB8,
                0x2E, 0xDA,
            ],
            t_since_read: 0xFFFF,
        }
    }
}

impl WaveChannel {
    pub fn clear_registers(&mut self, clear_length: bool) {
        self.enabled = false;
        self.dac_enabled = false;
        if clear_length {
            self.length_counter = 0;
        }
        self.length_enabled = false;
        self.volume_code = 0;
        self.freq = 0;
        self.timer = 0;
        self.sample_index = 0;
        self.sample_buffer = 0;
        self.t_since_read = 0xFFFF;
        // Wave RAM is NEVER cleared by NR52 power off.
    }

    #[inline]
    pub fn output_sample(&self) -> u8 {
        if !self.enabled || !self.dac_enabled || self.volume_code == 0 {
            return 0;
        }
        let nibble = if (self.sample_index & 1) == 0 {
            (self.sample_buffer >> 4) & 0x0F
        } else {
            self.sample_buffer & 0x0F
        };
        let shift = match self.volume_code & 3 {
            1 => 0,
            2 => 1,
            3 => 2,
            _ => 4,
        };
        nibble >> shift
    }

    /// Advances CH3 by `t_cycles` (always even: `4` normal speed, `2` CGB double-speed).
    #[inline]
    pub fn tick_t_cycles(&mut self, t_cycles: u16) {
        if !self.enabled {
            self.t_since_read = 0xFFFF;
            return;
        }
        // Step in 2-T-cycle units (`2.097152 MHz`) so exact Wave RAM read timestamps are preserved.
        let steps = t_cycles >> 1;
        for _ in 0..steps {
            self.t_since_read = self.t_since_read.saturating_add(2);
            if self.timer > 1 {
                self.timer -= 1;
            } else {
                self.timer = 2048 - self.freq;
                self.sample_index = (self.sample_index + 1) & 31;
                self.sample_buffer = self.wave_ram[usize::from(self.sample_index >> 1)];
                self.t_since_read = 0;
            }
        }
    }

    pub fn clock_length(&mut self) {
        if self.length_enabled && self.length_counter > 0 {
            self.length_counter -= 1;
            if self.length_counter == 0 {
                self.enabled = false;
            }
        }
    }

    pub fn trigger(&mut self, extra_len_clock: bool, is_cgb: bool) {
        // DMG hardware quirk (`10-wave_trigger_while_on`): re-triggering CH3 while active
        // exactly 2 T-cycles (`timer == 1`) before its next Wave RAM read corrupts bytes 0..4!
        if !is_cgb && self.enabled && self.timer == 1 {
            let next_byte = usize::from(((self.sample_index + 1) & 31) >> 1);
            if next_byte < 4 {
                self.wave_ram[0] = self.wave_ram[next_byte];
            } else {
                let block = next_byte & !3;
                let tmp = [
                    self.wave_ram[block],
                    self.wave_ram[block + 1],
                    self.wave_ram[block + 2],
                    self.wave_ram[block + 3],
                ];
                self.wave_ram[0..4].copy_from_slice(&tmp);
            }
        }

        if self.length_counter == 0 {
            self.length_counter = 256;
            if self.length_enabled && extra_len_clock {
                self.length_counter -= 1;
            }
        }
        // Hardware startup delay: `(2048 - freq) * 2 + 6` T-cycles -> `(2048 - freq) + 3` wave ticks.
        self.timer = (2048 - self.freq) + 3;
        self.sample_index = 0;
        self.t_since_read = 0xFFFF;
        self.enabled = self.dac_enabled;
    }

    pub fn read_wave_ram(&self, offset: usize, is_cgb: bool) -> u8 {
        if !self.enabled {
            return self.wave_ram[offset & 0x0F];
        }
        if is_cgb || self.t_since_read == 0 {
            self.wave_ram[usize::from(self.sample_index >> 1)]
        } else {
            0xFF
        }
    }

    pub fn write_wave_ram(&mut self, offset: usize, val: u8, is_cgb: bool) {
        if !self.enabled {
            self.wave_ram[offset & 0x0F] = val;
            return;
        }
        if is_cgb || self.t_since_read == 0 {
            self.wave_ram[usize::from(self.sample_index >> 1)] = val;
        }
    }
}

/// Channel 4 (7-bit / 15-bit LFSR Noise channel).
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct NoiseChannel {
    pub enabled: bool,
    pub length_counter: u16,
    pub length_enabled: bool,
    pub clock_shift: u8,
    pub width_7bit: bool,
    pub divisor_code: u8,
    pub timer: u32,
    pub lfsr: u16,
    pub env: Envelope,
}

impl NoiseChannel {
    pub fn clear_registers(&mut self, clear_length: bool) {
        self.enabled = false;
        if clear_length {
            self.length_counter = 0;
        }
        self.length_enabled = false;
        self.clock_shift = 0;
        self.width_7bit = false;
        self.divisor_code = 0;
        self.timer = 0;
        self.lfsr = 0;
        self.env = Envelope::default();
    }

    #[inline]
    pub fn dac_enabled(&self) -> bool {
        self.env.dac_enabled()
    }

    #[inline]
    fn period_t_cycles(&self) -> u32 {
        NOISE_DIVISORS[usize::from(self.divisor_code & 7)] << self.clock_shift
    }

    #[inline]
    pub fn output_sample(&self) -> u8 {
        if !self.enabled || !self.dac_enabled() {
            return 0;
        }
        if (self.lfsr & 1) == 0 {
            self.env.volume
        } else {
            0
        }
    }

    #[inline]
    pub fn tick_t_cycles(&mut self, t_cycles: u16) {
        if !self.enabled {
            return;
        }
        // Clock shifts 14 and 15 stop the LFSR clock on DMG/CGB hardware.
        if self.clock_shift >= 14 {
            return;
        }
        let mut rem = u32::from(t_cycles);
        while rem > 0 {
            if self.timer > rem {
                self.timer -= rem;
                break;
            }
            rem -= self.timer;
            self.timer = self.period_t_cycles();
            let xor_bit = (self.lfsr & 1) ^ ((self.lfsr >> 1) & 1);
            self.lfsr = (self.lfsr >> 1) | (xor_bit << 14);
            if self.width_7bit {
                self.lfsr = (self.lfsr & !(1 << 6)) | (xor_bit << 6);
            }
        }
    }

    pub fn clock_length(&mut self) {
        if self.length_enabled && self.length_counter > 0 {
            self.length_counter -= 1;
            if self.length_counter == 0 {
                self.enabled = false;
            }
        }
    }

    pub fn trigger(&mut self, extra_len_clock: bool, apu_phase: u16) {
        if self.length_counter == 0 {
            self.length_counter = 64;
            if self.length_enabled && extra_len_clock {
                self.length_counter -= 1;
            }
        }
        let sync_delay = u32::from((4 - (apu_phase & 0x03)) & 0x03);
        self.timer = self.period_t_cycles() + 4 + sync_delay;
        self.lfsr = 0x7FFF;
        self.env.trigger();
        self.enabled = self.dac_enabled();
    }
}

fn default_resampler() -> DrcResampler {
    DrcResampler::new(DrcConfig::new(INTERMEDIATE_RATE_HZ, 48_000.0))
}

/// Complete GB / GBC 4-Channel APU with deterministic SaveState & Sinc DRC Resampler.
#[derive(Clone, Serialize, Deserialize)]
pub struct Apu {
    pub power: bool,
    pub is_cgb: bool,
    pub ch1: PulseChannel,
    pub ch2: PulseChannel,
    pub ch3: WaveChannel,
    pub ch4: NoiseChannel,
    pub nr50: u8,
    pub nr51: u8,
    /// Next 512 Hz frame sequencer step (`0..=7`).
    pub frame_seq_step: u8,
    /// Set when APU powers on while DIV bit 12/13 is already high (`div_*_10` hardware quirk).
    pub skip_first_div_tick: bool,
    /// Global 4.194304 MHz APU T-cycle phase counter (for 1 MHz CH1/CH2 trigger alignment).
    pub apu_t_phase: u16,

    // Box decimation + stereo DC-blocking high-pass filter state
    decim_l: f32,
    decim_r: f32,
    decim_count: u32,
    hp_cap_l: f32,
    hp_cap_r: f32,

    #[serde(skip)]
    sample_buf: Vec<f32>,
    #[serde(skip, default = "default_resampler")]
    resampler: DrcResampler,
}

impl Default for Apu {
    fn default() -> Self {
        Self::new(false)
    }
}

impl Apu {
    pub fn new(is_cgb: bool) -> Self {
        let mut apu = Self {
            power: false,
            is_cgb,
            ch1: PulseChannel::new(true),
            ch2: PulseChannel::new(false),
            ch3: WaveChannel::default(),
            ch4: NoiseChannel::default(),
            nr50: 0,
            nr51: 0,
            frame_seq_step: 0,
            skip_first_div_tick: false,
            apu_t_phase: 0,
            decim_l: 0.0,
            decim_r: 0.0,
            decim_count: 0,
            hp_cap_l: 0.0,
            hp_cap_r: 0.0,
            sample_buf: Vec::with_capacity(4800),
            resampler: DrcResampler::new(DrcConfig::new(INTERMEDIATE_RATE_HZ, 48_000.0)),
        };
        apu.reset_post_boot(is_cgb);
        apu
    }

    /// Cold power-on state (for BYO boot ROM execution).
    pub fn power_on(&mut self, is_cgb: bool) {
        self.is_cgb = is_cgb;
        self.power = false;
        self.ch1 = PulseChannel::new(true);
        self.ch2 = PulseChannel::new(false);
        self.ch3 = WaveChannel::default();
        if is_cgb {
            self.ch3.wave_ram = [
                0x00, 0xFF, 0x00, 0xFF, 0x00, 0xFF, 0x00, 0xFF, 0x00, 0xFF, 0x00, 0xFF, 0x00, 0xFF,
                0x00, 0xFF,
            ];
        }
        self.ch4 = NoiseChannel::default();
        self.nr50 = 0;
        self.nr51 = 0;
        self.frame_seq_step = 0;
        self.skip_first_div_tick = false;
        self.apu_t_phase = 0;
        self.decim_l = 0.0;
        self.decim_r = 0.0;
        self.decim_count = 0;
        self.hp_cap_l = 0.0;
        self.hp_cap_r = 0.0;
        self.sample_buf.clear();
        self.resampler.reset();
    }

    /// Exact post-boot DMG / CGB APU register state (`boot_hwio-*`).
    pub fn reset_post_boot(&mut self, is_cgb: bool) {
        self.power_on(is_cgb);
        self.power = true;
        // Post-boot NR10..NR52 state matching DMG/CGB boot ROM exit.
        self.ch1.sweep_period = 0;
        self.ch1.sweep_negate = false;
        self.ch1.sweep_shift = 0;
        self.ch1.duty = 2; // NR11 = 0xBF -> duty 2
        self.ch1.length_counter = 64;
        self.ch1.env.initial_volume = 0x0F; // NR12 = 0xF3
        self.ch1.env.add_mode = false;
        self.ch1.env.period = 3;
        self.ch1.env.volume = 0;
        self.ch1.freq = 0x07C1;
        self.ch1.enabled = true; // NR52 = 0xF1 (CH1 active post-boot!)
        self.ch1.timer = (2048 - self.ch1.freq) * 4;

        self.ch2.duty = 0; // NR21 = 0x3F
        self.ch3.dac_enabled = false; // NR30 = 0x7F
        self.ch3.volume_code = 0; // NR32 = 0x9F

        self.nr50 = 0x77;
        self.nr51 = 0xF3;
        self.frame_seq_step = 0;
    }

    /// Returns whether the *next* frame sequencer step does NOT clock length (`extra length clock`).
    #[inline]
    const fn next_step_no_length(&self) -> bool {
        (self.frame_seq_step & 1) == 1 || self.skip_first_div_tick
    }

    /// Clocks the 512 Hz Frame Sequencer on a DIV bit 12 (normal) / bit 13 (double-speed) falling edge.
    pub fn clock_frame_sequencer(&mut self) {
        if !self.power {
            return;
        }
        if self.skip_first_div_tick {
            self.skip_first_div_tick = false;
            return;
        }
        match self.frame_seq_step {
            0 | 4 => {
                self.ch1.clock_length();
                self.ch2.clock_length();
                self.ch3.clock_length();
                self.ch4.clock_length();
            }
            2 | 6 => {
                self.ch1.clock_length();
                self.ch2.clock_length();
                self.ch3.clock_length();
                self.ch4.clock_length();
                self.ch1.clock_sweep();
            }
            7 => {
                self.ch1.env.clock();
                self.ch2.env.clock();
                self.ch4.env.clock();
            }
            _ => {}
        }
        self.frame_seq_step = (self.frame_seq_step + 1) & 7;
    }

    /// Advances the APU by `t_cycles` at `4.194304 MHz` (`4` in normal speed, `2` in double speed).
    #[inline]
    pub fn tick_t_cycles(&mut self, t_cycles: u16) {
        self.apu_t_phase = self.apu_t_phase.wrapping_add(t_cycles);
        if self.power {
            self.ch1.tick_t_cycles(t_cycles);
            self.ch2.tick_t_cycles(t_cycles);
            self.ch3.tick_t_cycles(t_cycles);
            self.ch4.tick_t_cycles(t_cycles);
        }

        let (raw_l, raw_r) = self.mix_stereo();
        let w = f32::from(t_cycles);
        self.decim_l += raw_l * w;
        self.decim_r += raw_r * w;
        self.decim_count += u32::from(t_cycles);

        if self.decim_count >= DECIMATE_T_CYCLES {
            let inv = 1.0 / (self.decim_count as f32);
            let in_l = self.decim_l * inv;
            let in_r = self.decim_r * inv;
            self.decim_l = 0.0;
            self.decim_r = 0.0;
            self.decim_count = 0;

            // Analog DC-blocking high-pass filter (charge_factor = 0.999958^32 ≈ 0.998657).
            const HP_ALPHA: f32 = 0.998_657;
            let out_l = in_l - self.hp_cap_l;
            self.hp_cap_l = in_l - out_l * HP_ALPHA;
            let out_r = in_r - self.hp_cap_r;
            self.hp_cap_r = in_r - out_r * HP_ALPHA;

            if self.sample_buf.len() + 2 <= self.sample_buf.capacity() {
                self.sample_buf.push(out_l.clamp(-1.0, 1.0));
                self.sample_buf.push(out_r.clamp(-1.0, 1.0));
            }
        }
    }

    /// Mixes the 4 channel DAC outputs into stereo `[-1.0, 1.0]` using `NR50` & `NR51`.
    #[inline]
    fn mix_stereo(&self) -> (f32, f32) {
        if !self.power {
            return (0.0, 0.0);
        }
        let dac = |on: bool, val: u8| -> f32 {
            if on {
                (f32::from(val) / 7.5) - 1.0
            } else {
                0.0
            }
        };
        let c1 = dac(self.ch1.dac_enabled(), self.ch1.output_sample());
        let c2 = dac(self.ch2.dac_enabled(), self.ch2.output_sample());
        let c3 = dac(self.ch3.dac_enabled, self.ch3.output_sample());
        let c4 = dac(self.ch4.dac_enabled(), self.ch4.output_sample());

        let mut left = 0.0f32;
        let mut right = 0.0f32;
        if (self.nr51 & 0x10) != 0 {
            left += c1;
        }
        if (self.nr51 & 0x20) != 0 {
            left += c2;
        }
        if (self.nr51 & 0x40) != 0 {
            left += c3;
        }
        if (self.nr51 & 0x80) != 0 {
            left += c4;
        }
        if (self.nr51 & 0x01) != 0 {
            right += c1;
        }
        if (self.nr51 & 0x02) != 0 {
            right += c2;
        }
        if (self.nr51 & 0x04) != 0 {
            right += c3;
        }
        if (self.nr51 & 0x08) != 0 {
            right += c4;
        }

        let vol_l = f32::from(((self.nr50 >> 4) & 0x07) + 1) * (0.25 / 8.0);
        let vol_r = f32::from((self.nr50 & 0x07) + 1) * (0.25 / 8.0);
        (left * vol_l, right * vol_r)
    }

    /// Reads CGB `PCM12` (`$FF76`): current CH1 (low nibble) and CH2 (high nibble) DAC levels.
    #[inline]
    pub fn read_pcm12(&self) -> u8 {
        if !self.power {
            return 0;
        }
        (self.ch1.output_sample() & 0x0F) | ((self.ch2.output_sample() & 0x0F) << 4)
    }

    /// Reads CGB `PCM34` (`$FF77`): current CH3 (low nibble) and CH4 (high nibble) DAC levels.
    #[inline]
    pub fn read_pcm34(&self) -> u8 {
        if !self.power {
            return 0;
        }
        (self.ch3.output_sample() & 0x0F) | ((self.ch4.output_sample() & 0x0F) << 4)
    }

    /// Reads an APU register (`$FF10..=$FF3F`).
    pub fn read_reg(&self, addr: u16) -> u8 {
        if (0xFF30..=0xFF3F).contains(&addr) {
            return self
                .ch3
                .read_wave_ram(usize::from(addr - 0xFF30), self.is_cgb);
        }
        if !(0xFF10..=0xFF26).contains(&addr) {
            return 0xFF;
        }
        let idx = usize::from(addr - 0xFF10);
        let raw = match addr {
            0xFF10 => {
                (self.ch1.sweep_period << 4)
                    | (u8::from(self.ch1.sweep_negate) << 3)
                    | (self.ch1.sweep_shift & 0x07)
            }
            0xFF11 => self.ch1.duty << 6,
            0xFF12 => self.ch1.env.read_nrx2(),
            0xFF14 => u8::from(self.ch1.length_enabled) << 6,
            0xFF16 => self.ch2.duty << 6,
            0xFF17 => self.ch2.env.read_nrx2(),
            0xFF19 => u8::from(self.ch2.length_enabled) << 6,
            0xFF1A => u8::from(self.ch3.dac_enabled) << 7,
            0xFF1C => (self.ch3.volume_code & 0x03) << 5,
            0xFF1E => u8::from(self.ch3.length_enabled) << 6,
            0xFF21 => self.ch4.env.read_nrx2(),
            0xFF22 => {
                (self.ch4.clock_shift << 4)
                    | (u8::from(self.ch4.width_7bit) << 3)
                    | (self.ch4.divisor_code & 0x07)
            }
            0xFF23 => u8::from(self.ch4.length_enabled) << 6,
            0xFF24 => self.nr50,
            0xFF25 => self.nr51,
            0xFF26 => {
                (u8::from(self.power) << 7)
                    | (u8::from(self.ch4.enabled) << 3)
                    | (u8::from(self.ch3.enabled) << 2)
                    | (u8::from(self.ch2.enabled) << 1)
                    | u8::from(self.ch1.enabled)
            }
            _ => 0x00,
        };
        raw | REG_READ_MASKS[idx]
    }

    /// Writes an APU register (`$FF10..=$FF3F`), with `div_apu_high` indicating whether the
    /// 512 Hz DIV tap (bit 12 normal / bit 13 double speed) is currently `1`.
    pub fn write_reg(&mut self, addr: u16, val: u8, div_apu_high: bool) {
        if (0xFF30..=0xFF3F).contains(&addr) {
            self.ch3
                .write_wave_ram(usize::from(addr - 0xFF30), val, self.is_cgb);
            return;
        }

        if addr == 0xFF26 {
            let new_power = (val & 0x80) != 0;
            if self.power && !new_power {
                // Powering off clears all registers ($FF10..=$FF25); CGB also clears length counters.
                let clear_len = self.is_cgb;
                self.ch1.clear_registers(clear_len);
                self.ch2.clear_registers(clear_len);
                self.ch3.clear_registers(clear_len);
                self.ch4.clear_registers(clear_len);
                self.nr50 = 0;
                self.nr51 = 0;
                self.power = false;
                self.skip_first_div_tick = false;
            } else if !self.power && new_power {
                self.power = true;
                self.frame_seq_step = 0;
                self.skip_first_div_tick = div_apu_high;
                self.apu_t_phase = 0;
            }
            return;
        }

        // While APU power is off, only DMG length counter writes are accepted (`08-len_ctr_during_power`).
        if !self.power {
            if !self.is_cgb {
                match addr {
                    0xFF11 => self.ch1.length_counter = 64 - u16::from(val & 0x3F),
                    0xFF16 => self.ch2.length_counter = 64 - u16::from(val & 0x3F),
                    0xFF1B => self.ch3.length_counter = 256 - u16::from(val),
                    0xFF20 => self.ch4.length_counter = 64 - u16::from(val & 0x3F),
                    _ => {}
                }
            }
            return;
        }

        let extra_len = self.next_step_no_length();

        match addr {
            // --- CH1 (Pulse + Sweep) ---
            0xFF10 => self.ch1.write_nr10(val),
            0xFF11 => {
                self.ch1.duty = (val >> 6) & 0x03;
                self.ch1.length_counter = 64 - u16::from(val & 0x3F);
            }
            0xFF12 => {
                let mut en = self.ch1.enabled;
                self.ch1.env.write_nrx2(val, &mut en);
                self.ch1.enabled = en;
            }
            0xFF13 => {
                self.ch1.freq = (self.ch1.freq & 0x0700) | u16::from(val);
            }
            0xFF14 => {
                self.ch1.freq = (self.ch1.freq & 0x00FF) | (u16::from(val & 0x07) << 8);
                let old_en = self.ch1.length_enabled;
                let new_en = (val & 0x40) != 0;
                let trigger = (val & 0x80) != 0;
                self.ch1.length_enabled = new_en;
                if !old_en && new_en && extra_len && self.ch1.length_counter > 0 {
                    self.ch1.length_counter -= 1;
                    if self.ch1.length_counter == 0 && !trigger {
                        self.ch1.enabled = false;
                    }
                }
                if trigger {
                    self.ch1.trigger(extra_len, self.apu_t_phase);
                }
            }

            // --- CH2 (Pulse) ---
            0xFF16 => {
                self.ch2.duty = (val >> 6) & 0x03;
                self.ch2.length_counter = 64 - u16::from(val & 0x3F);
            }
            0xFF17 => {
                let mut en = self.ch2.enabled;
                self.ch2.env.write_nrx2(val, &mut en);
                self.ch2.enabled = en;
            }
            0xFF18 => {
                self.ch2.freq = (self.ch2.freq & 0x0700) | u16::from(val);
            }
            0xFF19 => {
                self.ch2.freq = (self.ch2.freq & 0x00FF) | (u16::from(val & 0x07) << 8);
                let old_en = self.ch2.length_enabled;
                let new_en = (val & 0x40) != 0;
                let trigger = (val & 0x80) != 0;
                self.ch2.length_enabled = new_en;
                if !old_en && new_en && extra_len && self.ch2.length_counter > 0 {
                    self.ch2.length_counter -= 1;
                    if self.ch2.length_counter == 0 && !trigger {
                        self.ch2.enabled = false;
                    }
                }
                if trigger {
                    self.ch2.trigger(extra_len, self.apu_t_phase);
                }
            }

            // --- CH3 (Wave) ---
            0xFF1A => {
                self.ch3.dac_enabled = (val & 0x80) != 0;
                if !self.ch3.dac_enabled {
                    self.ch3.enabled = false;
                }
            }
            0xFF1B => {
                self.ch3.length_counter = 256 - u16::from(val);
            }
            0xFF1C => {
                self.ch3.volume_code = (val >> 5) & 0x03;
            }
            0xFF1D => {
                self.ch3.freq = (self.ch3.freq & 0x0700) | u16::from(val);
            }
            0xFF1E => {
                self.ch3.freq = (self.ch3.freq & 0x00FF) | (u16::from(val & 0x07) << 8);
                let old_en = self.ch3.length_enabled;
                let new_en = (val & 0x40) != 0;
                let trigger = (val & 0x80) != 0;
                self.ch3.length_enabled = new_en;
                if !old_en && new_en && extra_len && self.ch3.length_counter > 0 {
                    self.ch3.length_counter -= 1;
                    if self.ch3.length_counter == 0 && !trigger {
                        self.ch3.enabled = false;
                    }
                }
                if trigger {
                    self.ch3.trigger(extra_len, self.is_cgb);
                }
            }

            // --- CH4 (Noise) ---
            0xFF20 => {
                self.ch4.length_counter = 64 - u16::from(val & 0x3F);
            }
            0xFF21 => {
                let mut en = self.ch4.enabled;
                self.ch4.env.write_nrx2(val, &mut en);
                self.ch4.enabled = en;
            }
            0xFF22 => {
                self.ch4.clock_shift = (val >> 4) & 0x0F;
                self.ch4.width_7bit = (val & 0x08) != 0;
                self.ch4.divisor_code = val & 0x07;
            }
            0xFF23 => {
                let old_en = self.ch4.length_enabled;
                let new_en = (val & 0x40) != 0;
                let trigger = (val & 0x80) != 0;
                self.ch4.length_enabled = new_en;
                if !old_en && new_en && extra_len && self.ch4.length_counter > 0 {
                    self.ch4.length_counter -= 1;
                    if self.ch4.length_counter == 0 && !trigger {
                        self.ch4.enabled = false;
                    }
                }
                if trigger {
                    self.ch4.trigger(extra_len, self.apu_t_phase);
                }
            }

            // --- Master Volume & Panning ---
            0xFF24 => self.nr50 = val,
            0xFF25 => self.nr51 = val,
            _ => {}
        }
    }

    /// Resamples all buffered intermediate stereo samples through the 16-tap+ SIMD Sinc DRC
    /// resampler into `sink` (zero heap allocations).
    pub fn flush_audio(&mut self, sink: &mut dyn AudioSink, drc_fill_ratio: f32) -> u32 {
        let out_rate = f64::from(sink.sample_rate_hz().max(8_000));
        self.resampler.set_rates(INTERMEDIATE_RATE_HZ, out_rate);
        self.resampler.update_drc(drc_fill_ratio);

        let stereo_pairs = self.sample_buf.len() / 2;
        if stereo_pairs == 0 {
            return 0;
        }
        let step = self.resampler.current_step();
        let approx_frames = ((stereo_pairs as f64) / step).round() as u32;
        self.resampler.push_stereo_slice(&self.sample_buf, sink);
        self.sample_buf.clear();
        approx_frames
    }

    /// Captures exact `DrcResampler` FIR history & fractional phase for deterministic SaveStates.
    pub fn resampler_snapshot(&self) -> DrcResamplerSnapshot {
        self.resampler.snapshot()
    }

    /// Restores non-serialized runtime buffers and `DrcResampler` state after `load_state`.
    pub fn post_load_init(&mut self, snap: &DrcResamplerSnapshot) {
        self.sample_buf = Vec::with_capacity(4800);
        self.resampler = DrcResampler::new(DrcConfig::new(INTERMEDIATE_RATE_HZ, 48_000.0));
        self.resampler.restore(snap);
    }
}
