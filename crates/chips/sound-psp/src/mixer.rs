// SPDX-License-Identifier: MIT
//! Clean-room PSP `sceAudio` 8-channel hardware + SRC audio mixer.
//!
//! Models the 8 standard PSP audio channels (`0..8`) plus the dedicated SRC (Sample Rate
//! Conversion) channel, supporting stereo/mono formats, `0..=0x8000` stereo panning volumes,
//! blocking/non-blocking queue backpressure, and zero-allocation mixing directly into
//! interleaved stereo `f32` (`[-1.0, 1.0]`) ready for `DrcResampler`.

use alloc::vec;
use alloc::vec::Vec;
use core::fmt;

/// Number of standard PSP hardware audio channels (`0..8`).
pub const PSP_AUDIO_CHANNELS: usize = 8;

/// Native output sample rate of `PspAudioMixer` in Hz.
pub const PSP_AUDIO_SAMPLE_RATE_HZ: u32 = 44_100;

/// Unity channel volume (`0x8000` = `32768` = `1.0x`).
pub const PSP_AUDIO_VOLUME_MAX: i32 = 0x8000;

/// Sentinel volume value indicating "keep existing channel volume" (`PSP_AUDIO_VOLUME_KEEP`).
pub const PSP_AUDIO_VOLUME_KEEP: i32 = -1;

/// Minimum valid `sceAudio` sample count per submission (`64`).
pub const PSP_AUDIO_SAMPLE_MIN: u32 = 64;

/// Maximum valid `sceAudio` sample count per submission (`65472`).
pub const PSP_AUDIO_SAMPLE_MAX: u32 = 65_472;

/// Default ring buffer capacity per channel in stereo frames (`8192` frames = ~185.8 ms at 44.1 kHz).
pub const DEFAULT_CHANNEL_RING_FRAMES: usize = 8192;

/// Channel sample layout (`PSP_AUDIO_FORMAT_STEREO` / `PSP_AUDIO_FORMAT_MONO`).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum AudioChannelFormat {
    #[default]
    Stereo = 0x00,
    Mono = 0x10,
}

impl AudioChannelFormat {
    /// Convert a PSP `sceAudio` format flag (`0x00` = Stereo, `0x10` = Mono).
    #[inline]
    pub const fn from_psp_format(fmt: u32) -> Option<Self> {
        match fmt {
            0x00 => Some(Self::Stereo),
            0x10 => Some(Self::Mono),
            _ => None,
        }
    }
}

/// Errors returned by [`PspAudioMixer`] operations.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum AudioMixerError {
    InvalidChannel(usize),
    ChannelNotReserved(usize),
    ChannelAlreadyReserved(usize),
    NoFreeChannel,
    InvalidSampleCount(u32),
    InvalidSampleRate(u32),
    InvalidSrcChannels(u8),
    WouldBlock,
}

impl fmt::Display for AudioMixerError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            Self::InvalidChannel(ch) => write!(f, "invalid PSP audio channel index {ch}"),
            Self::ChannelNotReserved(ch) => write!(f, "PSP audio channel {ch} is not reserved"),
            Self::ChannelAlreadyReserved(ch) => {
                write!(f, "PSP audio channel {ch} is already reserved")
            }
            Self::NoFreeChannel => f.write_str("all 8 PSP audio channels are reserved"),
            Self::InvalidSampleCount(n) => write!(f, "invalid PSP audio sample count {n}"),
            Self::InvalidSampleRate(hz) => write!(f, "invalid PSP SRC sample rate {hz} Hz"),
            Self::InvalidSrcChannels(c) => write!(f, "invalid PSP SRC channel count {c}"),
            Self::WouldBlock => f.write_str("PSP audio channel buffer is full (would block)"),
        }
    }
}

/// Fixed-capacity stereo ring buffer with zero heap allocations on push/pop.
#[derive(Clone, Debug, PartialEq, Eq)]
struct StereoRing {
    buf_l: Vec<i16>,
    buf_r: Vec<i16>,
    read_pos: usize,
    write_pos: usize,
    len: usize,
}

impl StereoRing {
    fn new(capacity: usize) -> Self {
        let cap = capacity.max(64);
        Self {
            buf_l: vec![0; cap],
            buf_r: vec![0; cap],
            read_pos: 0,
            write_pos: 0,
            len: 0,
        }
    }

    #[inline]
    fn capacity(&self) -> usize {
        self.buf_l.len()
    }

    #[inline]
    fn len(&self) -> usize {
        self.len
    }

    #[inline]
    fn free_space(&self) -> usize {
        self.capacity() - self.len
    }

    #[inline]
    fn clear(&mut self) {
        self.read_pos = 0;
        self.write_pos = 0;
        self.len = 0;
    }

    #[inline]
    fn push(&mut self, l: i16, r: i16) -> bool {
        if self.len >= self.capacity() {
            return false;
        }
        let pos = self.write_pos;
        self.buf_l[pos] = l;
        self.buf_r[pos] = r;
        self.write_pos = (pos + 1) % self.capacity();
        self.len += 1;
        true
    }

    #[inline]
    fn pop(&mut self) -> Option<(i16, i16)> {
        if self.len == 0 {
            return None;
        }
        let pos = self.read_pos;
        let out = (self.buf_l[pos], self.buf_r[pos]);
        self.read_pos = (pos + 1) % self.capacity();
        self.len -= 1;
        Some(out)
    }

    fn export_interleaved(&self) -> Vec<i16> {
        let mut out = Vec::with_capacity(self.len * 2);
        let cap = self.capacity();
        for i in 0..self.len {
            let idx = (self.read_pos + i) % cap;
            out.push(self.buf_l[idx]);
            out.push(self.buf_r[idx]);
        }
        out
    }

    fn import_interleaved(&mut self, interleaved: &[i16]) {
        self.clear();
        for pair in interleaved.chunks_exact(2) {
            if !self.push(pair[0], pair[1]) {
                break;
            }
        }
    }
}

/// State of one hardware `sceAudio` channel (`0..8`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AudioChannel {
    pub reserved: bool,
    pub sample_count: u32,
    pub format: AudioChannelFormat,
    pub left_vol: i32,
    pub right_vol: i32,
    ring: StereoRing,
}

impl AudioChannel {
    fn new(ring_capacity: usize) -> Self {
        Self {
            reserved: false,
            sample_count: 1024,
            format: AudioChannelFormat::Stereo,
            left_vol: PSP_AUDIO_VOLUME_MAX,
            right_vol: PSP_AUDIO_VOLUME_MAX,
            ring: StereoRing::new(ring_capacity),
        }
    }

    /// Number of queued stereo frames remaining to be mixed out.
    #[inline]
    pub fn rest_len(&self) -> usize {
        self.ring.len()
    }

    /// Free capacity in stereo frames remaining in this channel's ring buffer.
    #[inline]
    pub fn free_frames(&self) -> usize {
        self.ring.free_space()
    }
}

/// State of the dedicated `sceAudioSRC` channel with built-in fixed-point sample rate conversion.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SrcAudioChannel {
    pub reserved: bool,
    pub sample_count: u32,
    pub freq_hz: u32,
    pub channels: u8,
    pub volume: i32,
    ring: StereoRing,
    phase_q16: u64,
    prev_l: i16,
    prev_r: i16,
}

impl SrcAudioChannel {
    fn new(ring_capacity: usize) -> Self {
        Self {
            reserved: false,
            sample_count: 1024,
            freq_hz: PSP_AUDIO_SAMPLE_RATE_HZ,
            channels: 2,
            volume: PSP_AUDIO_VOLUME_MAX,
            ring: StereoRing::new(ring_capacity),
            phase_q16: 0,
            prev_l: 0,
            prev_r: 0,
        }
    }

    /// Number of queued 44.1 kHz stereo frames remaining in the SRC ring buffer.
    #[inline]
    pub fn rest_len(&self) -> usize {
        self.ring.len()
    }
}

/// Compact serializable snapshot of a single hardware channel (stores only active queued samples).
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct AudioChannelSnapshot {
    pub reserved: bool,
    pub sample_count: u32,
    pub format: AudioChannelFormat,
    pub left_vol: i32,
    pub right_vol: i32,
    pub queued_stereo: Vec<i16>,
}

/// Compact serializable snapshot of the SRC channel.
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct SrcChannelSnapshot {
    pub reserved: bool,
    pub sample_count: u32,
    pub freq_hz: u32,
    pub channels: u8,
    pub volume: i32,
    pub phase_q16: u64,
    pub prev_l: i16,
    pub prev_r: i16,
    pub queued_stereo: Vec<i16>,
}

/// Compact guest-only SaveState snapshot for [`PspAudioMixer`].
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct PspAudioMixerSnapshot {
    pub channels: [AudioChannelSnapshot; PSP_AUDIO_CHANNELS],
    pub src: SrcChannelSnapshot,
}

/// 8-channel + SRC PSP `sceAudio` mixer producing interleaved stereo `f32` (`[-1.0, 1.0]`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PspAudioMixer {
    channels: Vec<AudioChannel>,
    src: SrcAudioChannel,
    ring_capacity: usize,
}

impl Default for PspAudioMixer {
    fn default() -> Self {
        Self::new()
    }
}

impl PspAudioMixer {
    /// Construct a new mixer with the default 8192-frame ring capacity per channel.
    pub fn new() -> Self {
        Self::with_ring_capacity(DEFAULT_CHANNEL_RING_FRAMES)
    }

    /// Construct a new mixer with a custom per-channel stereo ring capacity (minimum 64 frames).
    pub fn with_ring_capacity(ring_capacity: usize) -> Self {
        let cap = ring_capacity.max(64);
        let mut channels = Vec::with_capacity(PSP_AUDIO_CHANNELS);
        for _ in 0..PSP_AUDIO_CHANNELS {
            channels.push(AudioChannel::new(cap));
        }
        Self {
            channels,
            src: SrcAudioChannel::new(cap),
            ring_capacity: cap,
        }
    }

    /// Reset all 8 channels and the SRC channel to power-on state without reallocating rings.
    pub fn reset(&mut self) {
        for ch in &mut self.channels {
            ch.reserved = false;
            ch.sample_count = 1024;
            ch.format = AudioChannelFormat::Stereo;
            ch.left_vol = PSP_AUDIO_VOLUME_MAX;
            ch.right_vol = PSP_AUDIO_VOLUME_MAX;
            ch.ring.clear();
        }
        self.src.reserved = false;
        self.src.sample_count = 1024;
        self.src.freq_hz = PSP_AUDIO_SAMPLE_RATE_HZ;
        self.src.channels = 2;
        self.src.volume = PSP_AUDIO_VOLUME_MAX;
        self.src.ring.clear();
        self.src.phase_q16 = 0;
        self.src.prev_l = 0;
        self.src.prev_r = 0;
    }

    /// Validate PSP `sceAudio` sample count (`64..=65472`, multiple of 64).
    #[inline]
    pub const fn validate_sample_count(sample_count: u32) -> Result<u32, AudioMixerError> {
        if sample_count < PSP_AUDIO_SAMPLE_MIN
            || sample_count > PSP_AUDIO_SAMPLE_MAX
            || (sample_count & 63) != 0
        {
            return Err(AudioMixerError::InvalidSampleCount(sample_count));
        }
        Ok(sample_count)
    }

    /// Reserve a specific channel (`Some(0..8)`) or the next available channel (`None`),
    /// matching `sceAudioChReserve`.
    pub fn ch_reserve(
        &mut self,
        channel: Option<usize>,
        sample_count: u32,
        format: AudioChannelFormat,
    ) -> Result<usize, AudioMixerError> {
        Self::validate_sample_count(sample_count)?;
        let idx = match channel {
            Some(ch) => {
                if ch >= PSP_AUDIO_CHANNELS {
                    return Err(AudioMixerError::InvalidChannel(ch));
                }
                if self.channels[ch].reserved {
                    return Err(AudioMixerError::ChannelAlreadyReserved(ch));
                }
                ch
            }
            None => self
                .channels
                .iter()
                .position(|c| !c.reserved)
                .ok_or(AudioMixerError::NoFreeChannel)?,
        };

        let ch = &mut self.channels[idx];
        ch.reserved = true;
        ch.sample_count = sample_count;
        ch.format = format;
        ch.left_vol = PSP_AUDIO_VOLUME_MAX;
        ch.right_vol = PSP_AUDIO_VOLUME_MAX;
        ch.ring.clear();
        Ok(idx)
    }

    /// Release a previously reserved channel (`sceAudioChRelease`).
    pub fn ch_release(&mut self, channel: usize) -> Result<(), AudioMixerError> {
        let ch = self
            .channels
            .get_mut(channel)
            .ok_or(AudioMixerError::InvalidChannel(channel))?;
        if !ch.reserved {
            return Err(AudioMixerError::ChannelNotReserved(channel));
        }
        ch.reserved = false;
        ch.ring.clear();
        Ok(())
    }

    /// Update the nominal sample count for a reserved channel (`sceAudioSetChannelDataLen`).
    pub fn set_channel_data_len(
        &mut self,
        channel: usize,
        sample_count: u32,
    ) -> Result<(), AudioMixerError> {
        Self::validate_sample_count(sample_count)?;
        let ch = self
            .channels
            .get_mut(channel)
            .ok_or(AudioMixerError::InvalidChannel(channel))?;
        if !ch.reserved {
            return Err(AudioMixerError::ChannelNotReserved(channel));
        }
        ch.sample_count = sample_count;
        Ok(())
    }

    /// Update the sample format (Stereo or Mono) for a reserved channel (`sceAudioChangeChannelConfig`).
    pub fn set_channel_format(
        &mut self,
        channel: usize,
        format: AudioChannelFormat,
    ) -> Result<(), AudioMixerError> {
        let ch = self
            .channels
            .get_mut(channel)
            .ok_or(AudioMixerError::InvalidChannel(channel))?;
        if !ch.reserved {
            return Err(AudioMixerError::ChannelNotReserved(channel));
        }
        ch.format = format;
        Ok(())
    }

    /// Update left/right panning volumes (`0..=0x8000`; negative values keep previous volume),
    /// matching `sceAudioChangeChannelVolume`.
    pub fn set_channel_volume(
        &mut self,
        channel: usize,
        left_vol: i32,
        right_vol: i32,
    ) -> Result<(), AudioMixerError> {
        let ch = self
            .channels
            .get_mut(channel)
            .ok_or(AudioMixerError::InvalidChannel(channel))?;
        if !ch.reserved {
            return Err(AudioMixerError::ChannelNotReserved(channel));
        }
        if left_vol >= 0 {
            ch.left_vol = left_vol.clamp(0, PSP_AUDIO_VOLUME_MAX);
        }
        if right_vol >= 0 {
            ch.right_vol = right_vol.clamp(0, PSP_AUDIO_VOLUME_MAX);
        }
        Ok(())
    }

    /// Inspect channel state (`0..8`).
    #[inline]
    pub fn channel(&self, channel: usize) -> Option<&AudioChannel> {
        self.channels.get(channel)
    }

    /// Inspect SRC channel state.
    #[inline]
    pub const fn src_channel(&self) -> &SrcAudioChannel {
        &self.src
    }

    /// Return queued samples remaining on `channel` (`sceAudioGetChannelRestLen`).
    #[inline]
    pub fn get_channel_rest_len(&self, channel: usize) -> Result<usize, AudioMixerError> {
        let ch = self
            .channels
            .get(channel)
            .ok_or(AudioMixerError::InvalidChannel(channel))?;
        if !ch.reserved {
            return Err(AudioMixerError::ChannelNotReserved(channel));
        }
        Ok(ch.ring.len())
    }

    /// Return whether `channel` can immediately accept `frames` without blocking.
    #[inline]
    pub fn can_accept_frames(&self, channel: usize, frames: usize) -> bool {
        self.channels
            .get(channel)
            .is_some_and(|ch| ch.reserved && ch.ring.free_space() >= frames)
    }

    /// Submit panned audio samples (`sceAudioOutputPanned`).
    ///
    /// Negative `left_vol`/`right_vol` preserves the channel's existing volume.
    /// Returns the total queued frame count on the channel, or `Err(WouldBlock)` if the channel's
    /// ring buffer does not have sufficient space. Zero heap allocations.
    pub fn output_panned(
        &mut self,
        channel: usize,
        left_vol: i32,
        right_vol: i32,
        samples: &[i16],
    ) -> Result<usize, AudioMixerError> {
        let ch = self
            .channels
            .get_mut(channel)
            .ok_or(AudioMixerError::InvalidChannel(channel))?;
        if !ch.reserved {
            return Err(AudioMixerError::ChannelNotReserved(channel));
        }
        if left_vol >= 0 {
            ch.left_vol = left_vol.clamp(0, PSP_AUDIO_VOLUME_MAX);
        }
        if right_vol >= 0 {
            ch.right_vol = right_vol.clamp(0, PSP_AUDIO_VOLUME_MAX);
        }

        let frames = match ch.format {
            AudioChannelFormat::Stereo => samples.len() / 2,
            AudioChannelFormat::Mono => samples.len(),
        };
        if frames > ch.ring.free_space() {
            return Err(AudioMixerError::WouldBlock);
        }

        match ch.format {
            AudioChannelFormat::Stereo => {
                for pair in samples.chunks_exact(2) {
                    let _ = ch.ring.push(pair[0], pair[1]);
                }
            }
            AudioChannelFormat::Mono => {
                for &s in samples {
                    let _ = ch.ring.push(s, s);
                }
            }
        }
        Ok(ch.ring.len())
    }

    /// Submit equal-volume stereo/mono samples (`sceAudioOutputBlocking`).
    ///
    /// Returns `Err(WouldBlock)` when the HLE kernel should yield the calling thread until frames
    /// drain via [`Self::mix_interleaved_f32`].
    #[inline]
    pub fn output_blocking(
        &mut self,
        channel: usize,
        vol: i32,
        samples: &[i16],
    ) -> Result<usize, AudioMixerError> {
        self.output_panned(channel, vol, vol, samples)
    }

    /// Submit panned samples with blocking semantics (`sceAudioOutputPannedBlocking`).
    #[inline]
    pub fn output_panned_blocking(
        &mut self,
        channel: usize,
        left_vol: i32,
        right_vol: i32,
        samples: &[i16],
    ) -> Result<usize, AudioMixerError> {
        self.output_panned(channel, left_vol, right_vol, samples)
    }

    /// Reserve the dedicated SRC channel (`sceAudioSRCChReserve`).
    ///
    /// Supports input sample rates `8_000..=96_000 Hz` and `1`, `2`, or `4` channels.
    pub fn src_ch_reserve(
        &mut self,
        sample_count: u32,
        freq_hz: u32,
        channels: u8,
    ) -> Result<(), AudioMixerError> {
        if self.src.reserved {
            return Err(AudioMixerError::ChannelAlreadyReserved(PSP_AUDIO_CHANNELS));
        }
        if !(16..=PSP_AUDIO_SAMPLE_MAX).contains(&sample_count) {
            return Err(AudioMixerError::InvalidSampleCount(sample_count));
        }
        if !(8_000..=96_000).contains(&freq_hz) {
            return Err(AudioMixerError::InvalidSampleRate(freq_hz));
        }
        if channels != 1 && channels != 2 && channels != 4 {
            return Err(AudioMixerError::InvalidSrcChannels(channels));
        }

        self.src.reserved = true;
        self.src.sample_count = sample_count;
        self.src.freq_hz = freq_hz;
        self.src.channels = channels;
        self.src.volume = PSP_AUDIO_VOLUME_MAX;
        self.src.ring.clear();
        self.src.phase_q16 = 0;
        self.src.prev_l = 0;
        self.src.prev_r = 0;
        Ok(())
    }

    /// Release the dedicated SRC channel (`sceAudioSRCChRelease`).
    pub fn src_ch_release(&mut self) -> Result<(), AudioMixerError> {
        if !self.src.reserved {
            return Err(AudioMixerError::ChannelNotReserved(PSP_AUDIO_CHANNELS));
        }
        self.src.reserved = false;
        self.src.ring.clear();
        Ok(())
    }

    /// Return remaining queued 44.1 kHz frames on the SRC channel.
    #[inline]
    pub fn src_rest_len(&self) -> usize {
        self.src.ring.len()
    }

    /// Submit samples to the SRC channel (`sceAudioSRCOutputBlocking`), resampling in-place to
    /// 44.1 kHz stereo with zero heap allocations.
    pub fn src_output(&mut self, vol: i32, samples: &[i16]) -> Result<usize, AudioMixerError> {
        if !self.src.reserved {
            return Err(AudioMixerError::ChannelNotReserved(PSP_AUDIO_CHANNELS));
        }
        if vol >= 0 {
            self.src.volume = vol.clamp(0, PSP_AUDIO_VOLUME_MAX);
        }

        let stride = usize::from(self.src.channels);
        let in_frames = samples.len() / stride;
        if in_frames == 0 {
            return Ok(self.src.ring.len());
        }

        // Compute conservative upper bound on output frames produced at 44.1 kHz.
        let est_out_frames = ((in_frames as u64 * u64::from(PSP_AUDIO_SAMPLE_RATE_HZ))
            / u64::from(self.src.freq_hz)) as usize
            + 2;
        if est_out_frames > self.src.ring.free_space() {
            return Err(AudioMixerError::WouldBlock);
        }

        let read_stereo = |idx: usize| -> (i16, i16) {
            let base = idx * stride;
            match stride {
                1 => (samples[base], samples[base]),
                2 => (samples[base], samples[base + 1]),
                4 => {
                    let l = ((i32::from(samples[base]) + i32::from(samples[base + 2])) >> 1) as i16;
                    let r =
                        ((i32::from(samples[base + 1]) + i32::from(samples[base + 3])) >> 1) as i16;
                    (l, r)
                }
                _ => (0, 0),
            }
        };

        if self.src.freq_hz == PSP_AUDIO_SAMPLE_RATE_HZ {
            for i in 0..in_frames {
                let (l, r) = read_stereo(i);
                let _ = self.src.ring.push(l, r);
                self.src.prev_l = l;
                self.src.prev_r = r;
            }
            return Ok(self.src.ring.len());
        }

        // Fixed-point 48.16 linear resampling from `freq_hz` to 44,100 Hz.
        let step_q16 = (u64::from(self.src.freq_hz) << 16) / u64::from(PSP_AUDIO_SAMPLE_RATE_HZ);
        let total_q16 = (in_frames as u64) << 16;
        let mut pos_q16 = self.src.phase_q16;

        while pos_q16 < total_q16 {
            let idx = (pos_q16 >> 16) as usize;
            let frac = (pos_q16 & 0xFFFF) as i32;
            let (s0_l, s0_r) = if idx == 0 {
                (self.src.prev_l, self.src.prev_r)
            } else {
                read_stereo(idx - 1)
            };
            let (s1_l, s1_r) = read_stereo(idx);
            let inv = 65_536 - frac;
            let out_l = ((i32::from(s0_l) * inv + i32::from(s1_l) * frac) >> 16) as i16;
            let out_r = ((i32::from(s0_r) * inv + i32::from(s1_r) * frac) >> 16) as i16;
            if !self.src.ring.push(out_l, out_r) {
                break;
            }
            pos_q16 += step_q16;
        }

        self.src.phase_q16 = pos_q16.saturating_sub(total_q16);
        let (last_l, last_r) = read_stereo(in_frames - 1);
        self.src.prev_l = last_l;
        self.src.prev_r = last_r;
        Ok(self.src.ring.len())
    }

    /// Mix all 8 hardware channels + SRC channel directly into interleaved stereo `f32`
    /// (`[L0, R0, L1, R1, ...]`, strictly clamped to `[-1.0, 1.0]`) ready for `DrcResampler`.
    ///
    /// Performs zero heap allocations. Returns the number of stereo frames written (`out.len() / 2`).
    pub fn mix_interleaved_f32(&mut self, out: &mut [f32]) -> usize {
        const INV_32768: f32 = 1.0 / 32_768.0;
        let frames = out.len() / 2;
        for f in 0..frames {
            let (l, r) = self.mix_one_frame_i16();
            out[f * 2] = f32::from(l) * INV_32768;
            out[f * 2 + 1] = f32::from(r) * INV_32768;
        }
        frames
    }

    /// Mix all 8 hardware channels + SRC channel directly into interleaved stereo `i16`.
    ///
    /// Performs zero heap allocations. Returns the number of stereo frames written.
    pub fn mix_interleaved_i16(&mut self, out: &mut [i16]) -> usize {
        let frames = out.len() / 2;
        for f in 0..frames {
            let (l, r) = self.mix_one_frame_i16();
            out[f * 2] = l;
            out[f * 2 + 1] = r;
        }
        frames
    }

    #[inline]
    fn mix_one_frame_i16(&mut self) -> (i16, i16) {
        let mut acc_l = 0i64;
        let mut acc_r = 0i64;

        for ch in &mut self.channels {
            if !ch.reserved {
                continue;
            }
            if let Some((sl, sr)) = ch.ring.pop() {
                acc_l += (i64::from(sl) * i64::from(ch.left_vol)) >> 15;
                acc_r += (i64::from(sr) * i64::from(ch.right_vol)) >> 15;
            }
        }

        if self.src.reserved {
            if let Some((sl, sr)) = self.src.ring.pop() {
                let vol = i64::from(self.src.volume);
                acc_l += (i64::from(sl) * vol) >> 15;
                acc_r += (i64::from(sr) * vol) >> 15;
            }
        }

        let clamped_l = acc_l.clamp(i64::from(i16::MIN), i64::from(i16::MAX)) as i16;
        let clamped_r = acc_r.clamp(i64::from(i16::MIN), i64::from(i16::MAX)) as i16;
        (clamped_l, clamped_r)
    }

    /// Capture a compact SaveState snapshot containing channel configurations and active queued samples.
    pub fn save_state(&self) -> PspAudioMixerSnapshot {
        let channels = core::array::from_fn(|i| {
            let ch = &self.channels[i];
            AudioChannelSnapshot {
                reserved: ch.reserved,
                sample_count: ch.sample_count,
                format: ch.format,
                left_vol: ch.left_vol,
                right_vol: ch.right_vol,
                queued_stereo: ch.ring.export_interleaved(),
            }
        });

        let src = SrcChannelSnapshot {
            reserved: self.src.reserved,
            sample_count: self.src.sample_count,
            freq_hz: self.src.freq_hz,
            channels: self.src.channels,
            volume: self.src.volume,
            phase_q16: self.src.phase_q16,
            prev_l: self.src.prev_l,
            prev_r: self.src.prev_r,
            queued_stereo: self.src.ring.export_interleaved(),
        };

        PspAudioMixerSnapshot { channels, src }
    }

    /// Restore channel state and queued audio from a [`PspAudioMixerSnapshot`].
    pub fn load_state(&mut self, snap: &PspAudioMixerSnapshot) {
        for (ch, s) in self.channels.iter_mut().zip(snap.channels.iter()) {
            ch.reserved = s.reserved;
            ch.sample_count = s.sample_count;
            ch.format = s.format;
            ch.left_vol = s.left_vol.clamp(0, PSP_AUDIO_VOLUME_MAX);
            ch.right_vol = s.right_vol.clamp(0, PSP_AUDIO_VOLUME_MAX);
            if ch.ring.capacity() < self.ring_capacity {
                ch.ring = StereoRing::new(self.ring_capacity);
            }
            ch.ring.import_interleaved(&s.queued_stereo);
        }

        self.src.reserved = snap.src.reserved;
        self.src.sample_count = snap.src.sample_count;
        self.src.freq_hz = snap.src.freq_hz.clamp(8_000, 96_000);
        self.src.channels = snap.src.channels;
        self.src.volume = snap.src.volume.clamp(0, PSP_AUDIO_VOLUME_MAX);
        self.src.phase_q16 = snap.src.phase_q16;
        self.src.prev_l = snap.src.prev_l;
        self.src.prev_r = snap.src.prev_r;
        self.src.ring.import_interleaved(&snap.src.queued_stereo);
    }
}
