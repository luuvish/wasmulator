// SPDX-License-Identifier: MIT
//! Clean-room HLE `sceAudio`, `sceSasCore`, `sceMpeg`, `sceAtrac3plus`, and `sceMp3` drivers
//! backed by `wasmulator-sound-psp` (MIT pure-Rust audio mixer, 32-voice SasCore synth, MP3,
//! and ATRAC3+ decoders) and non-blocking deterministic H.264 AU progression.

use serde::{Deserialize, Serialize};
use wasmulator_sound_psp::{
    Atrac3PlusDecoder, Atrac3PlusSnapshot, AudioChannelFormat, AudioMixerError, Mp3Decoder,
    Mp3DecoderSnapshot, PspAudioMixer, SasAdsrCurve, SasCore, SasOutputMode, SasRevType,
    ATRAC3PLUS_SAMPLES_PER_FRAME, MP3_MAX_SAMPLES_PER_FRAME, PSP_AUDIO_VOLUME_KEEP,
};

use crate::bus::PspMemory;

/// Maximum concurrent `sceAtrac3plus` decoder slots.
pub const MAX_ATRAC_SLOTS: usize = 6;
/// Maximum concurrent `sceMp3` decoder handles.
pub const MAX_MP3_HANDLES: usize = 4;

/// PSP `sceAudio` error codes.
pub const SCE_AUDIO_ERROR_NOT_INITIALIZED: i32 = 0x8026_0001u32 as i32;
pub const SCE_AUDIO_ERROR_OUTPUT_BUSY: i32 = 0x8026_0002u32 as i32;
pub const SCE_AUDIO_ERROR_INVALID_CH: i32 = 0x8026_0003u32 as i32;
pub const SCE_AUDIO_ERROR_PRIV_REQUIRED: i32 = 0x8026_0004u32 as i32;
pub const SCE_AUDIO_ERROR_NOT_FOUND: i32 = 0x8026_0005u32 as i32;
pub const SCE_AUDIO_ERROR_INVALID_SIZE: i32 = 0x8026_0006u32 as i32;
pub const SCE_AUDIO_ERROR_INVALID_FORMAT: i32 = 0x8026_0007u32 as i32;
pub const SCE_AUDIO_ERROR_NOT_RESERVED: i32 = 0x8026_0008u32 as i32;

/// PSP `sceMpeg` non-blocking decoder instance (WebCodecs prefetch contract / CLI fallback).
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct MpegHleState {
    pub initialized: bool,
    pub mpeg_created: bool,
    pub ringbuffer_packets: u32,
    pub ringbuffer_available: u32,
    pub pixel_mode: u32,
    pub submitted_aus: u64,
    pub decoded_frames: u64,
    pub next_stream_id: u32,
    pub streams: Vec<u32>,
}

/// One active `sceAtrac3plus` guest decoder slot.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct AtracSlot {
    pub id: i32,
    pub data_addr: u32,
    pub data_size: u32,
    pub snap: Atrac3PlusSnapshot,
}

/// One active `sceMp3` guest decoder handle.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Mp3Slot {
    pub handle: i32,
    pub stream_buf_addr: u32,
    pub stream_buf_size: u32,
    pub pcm_buf_addr: u32,
    pub pcm_buf_size: u32,
    pub stream_pos: u32,
    pub stream_valid_bytes: u32,
    pub loop_num: i32,
    pub snap: Mp3DecoderSnapshot,
}

/// Guest-serializable audio/media HLE state (`sceAudio`, `sceSasCore`, `sceMpeg`, `sceAtrac3plus`, `sceMp3`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct AudioMediaHleState {
    pub sas_initialized: bool,
    pub sas_core_addr: u32,
    pub mpeg: MpegHleState,
    pub atrac_slots: Vec<AtracSlot>,
    pub mp3_resource_init: bool,
    pub mp3_slots: Vec<Mp3Slot>,
    #[serde(skip)]
    pcm_scratch: Vec<i16>,
}

impl Default for AudioMediaHleState {
    fn default() -> Self {
        Self::new()
    }
}

impl AudioMediaHleState {
    pub fn new() -> Self {
        Self {
            sas_initialized: false,
            sas_core_addr: 0,
            mpeg: MpegHleState::default(),
            atrac_slots: Vec::with_capacity(MAX_ATRAC_SLOTS),
            mp3_resource_init: false,
            mp3_slots: Vec::with_capacity(MAX_MP3_HANDLES),
            pcm_scratch: Vec::with_capacity(4096 * 2),
        }
    }

    pub fn reset(&mut self) {
        self.sas_initialized = false;
        self.sas_core_addr = 0;
        self.mpeg = MpegHleState::default();
        self.atrac_slots.clear();
        self.mp3_resource_init = false;
        self.mp3_slots.clear();
        self.pcm_scratch.clear();
    }

    // ---- sceAudio ----

    fn map_mixer_err(e: AudioMixerError) -> i32 {
        match e {
            AudioMixerError::InvalidChannel(_) => SCE_AUDIO_ERROR_INVALID_CH,
            AudioMixerError::ChannelNotReserved(_) => SCE_AUDIO_ERROR_NOT_RESERVED,
            AudioMixerError::ChannelAlreadyReserved(_) => SCE_AUDIO_ERROR_PRIV_REQUIRED,
            AudioMixerError::NoFreeChannel => SCE_AUDIO_ERROR_NOT_FOUND,
            AudioMixerError::InvalidSampleCount(_)
            | AudioMixerError::InvalidSampleRate(_)
            | AudioMixerError::InvalidSrcChannels(_) => SCE_AUDIO_ERROR_INVALID_SIZE,
            AudioMixerError::WouldBlock => SCE_AUDIO_ERROR_OUTPUT_BUSY,
        }
    }

    pub fn audio_ch_reserve(
        &mut self,
        mixer: &mut PspAudioMixer,
        ch_arg: i32,
        sample_count: u32,
        format: u32,
    ) -> i32 {
        let Some(fmt) = AudioChannelFormat::from_psp_format(format) else {
            return SCE_AUDIO_ERROR_INVALID_FORMAT;
        };
        let target = if ch_arg < 0 {
            None
        } else {
            Some(ch_arg as usize)
        };
        match mixer.ch_reserve(target, sample_count, fmt) {
            Ok(ch) => ch as i32,
            Err(e) => Self::map_mixer_err(e),
        }
    }

    pub fn audio_ch_release(&mut self, mixer: &mut PspAudioMixer, ch: i32) -> i32 {
        if ch < 0 {
            return SCE_AUDIO_ERROR_INVALID_CH;
        }
        match mixer.ch_release(ch as usize) {
            Ok(()) => 0,
            Err(e) => Self::map_mixer_err(e),
        }
    }

    /// Reads guest PCM16 buffer into reusable `pcm_scratch` and submits to `PspAudioMixer`.
    /// Returns `Ok(queued_frames)` or `Err(psp_error_code)` (`SCE_AUDIO_ERROR_OUTPUT_BUSY` if full).
    pub fn audio_output_panned(
        &mut self,
        mixer: &mut PspAudioMixer,
        ch: i32,
        left_vol: i32,
        right_vol: i32,
        buf_addr: u32,
        mem: &PspMemory,
    ) -> Result<i32, i32> {
        if ch < 0 {
            return Err(SCE_AUDIO_ERROR_INVALID_CH);
        }
        let ch_idx = ch as usize;
        let Some(info) = mixer.channel(ch_idx) else {
            return Err(SCE_AUDIO_ERROR_INVALID_CH);
        };
        if !info.reserved {
            return Err(SCE_AUDIO_ERROR_NOT_RESERVED);
        }
        let frames = info.sample_count as usize;
        let sample_elems = match info.format {
            AudioChannelFormat::Stereo => frames * 2,
            AudioChannelFormat::Mono => frames,
        };
        self.pcm_scratch.resize(sample_elems, 0);
        if buf_addr == 0 {
            self.pcm_scratch.fill(0);
        } else {
            for (i, dst) in self.pcm_scratch.iter_mut().enumerate() {
                *dst = mem.peek16(buf_addr.wrapping_add((i * 2) as u32)) as i16;
            }
        }
        let lv = if left_vol < 0 {
            PSP_AUDIO_VOLUME_KEEP
        } else {
            left_vol
        };
        let rv = if right_vol < 0 {
            PSP_AUDIO_VOLUME_KEEP
        } else {
            right_vol
        };
        mixer
            .output_panned(ch_idx, lv, rv, &self.pcm_scratch)
            .map(|q| q as i32)
            .map_err(Self::map_mixer_err)
    }

    pub fn audio_src_output(
        &mut self,
        mixer: &mut PspAudioMixer,
        vol: i32,
        buf_addr: u32,
        mem: &PspMemory,
    ) -> Result<i32, i32> {
        let src = mixer.src_channel();
        if !src.reserved {
            return Err(SCE_AUDIO_ERROR_NOT_RESERVED);
        }
        let sample_elems = (src.sample_count as usize) * usize::from(src.channels);
        self.pcm_scratch.resize(sample_elems, 0);
        if buf_addr == 0 {
            self.pcm_scratch.fill(0);
        } else {
            for (i, dst) in self.pcm_scratch.iter_mut().enumerate() {
                *dst = mem.peek16(buf_addr.wrapping_add((i * 2) as u32)) as i16;
            }
        }
        mixer
            .src_output(vol, &self.pcm_scratch)
            .map(|q| q as i32)
            .map_err(Self::map_mixer_err)
    }

    // ---- sceSasCore ----

    pub fn sas_init(
        &mut self,
        sas: &mut SasCore,
        core_addr: u32,
        grain: u32,
        output_mode: u32,
    ) -> i32 {
        self.sas_initialized = true;
        self.sas_core_addr = core_addr;
        sas.reset();
        if grain >= 32 {
            sas.set_grain_size(grain as usize);
        }
        sas.set_output_mode(if output_mode == 1 {
            SasOutputMode::Mono
        } else {
            SasOutputMode::Stereo
        });
        0
    }

    pub fn sas_core_mix(
        &mut self,
        sas: &mut SasCore,
        out_buf_addr: u32,
        mix_vols: Option<(i32, i32)>,
        mem: &mut PspMemory,
    ) -> i32 {
        let grain = sas.grain_size();
        let elems = match sas.output_mode() {
            SasOutputMode::Stereo => grain * 2,
            SasOutputMode::Mono => grain,
        };
        self.pcm_scratch.resize(elems, 0);
        if let Some((lv, rv)) = mix_vols {
            for (i, s) in self.pcm_scratch.iter_mut().enumerate() {
                *s = mem.peek16(out_buf_addr.wrapping_add((i * 2) as u32)) as i16;
            }
            sas.mix_grain_additive(&mut self.pcm_scratch, lv, rv, |addr, dst| {
                mem.read_bytes(addr, dst);
            });
        } else {
            sas.mix_grain_with_memory(&mut self.pcm_scratch, |addr, dst| {
                mem.read_bytes(addr, dst);
            });
        }
        if out_buf_addr != 0 {
            for (i, &s) in self.pcm_scratch.iter().enumerate() {
                mem.write16(out_buf_addr.wrapping_add((i * 2) as u32), s as u16);
            }
        }
        0
    }

    pub fn sas_set_adsr_rates(
        sas: &mut SasCore,
        voice: usize,
        flags: u32,
        a: i32,
        d: i32,
        s: i32,
        r: i32,
    ) -> i32 {
        let Some(v) = sas.voice(voice) else {
            return -1;
        };
        let cur = v.adsr;
        let na = if (flags & 1) != 0 { a } else { cur.attack_rate };
        let nd = if (flags & 2) != 0 { d } else { cur.decay_rate };
        let ns = if (flags & 4) != 0 {
            s
        } else {
            cur.sustain_rate
        };
        let nr = if (flags & 8) != 0 {
            r
        } else {
            cur.release_rate
        };
        if sas.set_adsr_rates(voice, na, nd, ns, nr) {
            0
        } else {
            -1
        }
    }

    pub fn sas_set_adsr_mode(
        sas: &mut SasCore,
        voice: usize,
        flags: u32,
        a: u32,
        d: u32,
        s: u32,
        r: u32,
    ) -> i32 {
        let Some(v) = sas.voice(voice) else {
            return -1;
        };
        let cur = v.adsr;
        let na = if (flags & 1) != 0 {
            SasAdsrCurve::from_psp_mode(a)
        } else {
            cur.attack_curve
        };
        let nd = if (flags & 2) != 0 {
            SasAdsrCurve::from_psp_mode(d)
        } else {
            cur.decay_curve
        };
        let ns = if (flags & 4) != 0 {
            SasAdsrCurve::from_psp_mode(s)
        } else {
            cur.sustain_curve
        };
        let nr = if (flags & 8) != 0 {
            SasAdsrCurve::from_psp_mode(r)
        } else {
            cur.release_curve
        };
        if sas.set_adsr_curves(voice, na, nd, ns, nr) {
            0
        } else {
            -1
        }
    }

    pub fn sas_rev_type(sas: &mut SasCore, rev_id: i32) -> i32 {
        if let Some(rt) = SasRevType::from_psp_id(rev_id) {
            sas.set_reverb_type(rt);
            0
        } else {
            -1
        }
    }

    // ---- sceMpeg (Clean-Room Non-Blocking AU Submission + Deterministic Fallback) ----

    pub fn mpeg_avc_decode(
        &mut self,
        buf_ptr_array: u32,
        buf_width: u32,
        num_pics_ptr: u32,
        mem: &mut PspMemory,
    ) -> i32 {
        self.mpeg.submitted_aus = self.mpeg.submitted_aus.saturating_add(1);
        self.mpeg.decoded_frames = self.mpeg.decoded_frames.saturating_add(1);
        if num_pics_ptr != 0 {
            mem.write32(num_pics_ptr, 1);
        }
        // Deterministically advance a subtle frame-indexed scanline marker into guest video buffer
        // if supplied, without blocking `run_frame()`.
        if buf_ptr_array != 0 {
            let dst = mem.read32(buf_ptr_array);
            if dst != 0 {
                let stride = buf_width.clamp(480, 512);
                let phase = (self.mpeg.decoded_frames as u32 & 0xFF) * 0x0101_0101;
                let color = 0xFF18_2438u32 ^ (phase & 0x001F_1F1F);
                let row = ((self.mpeg.decoded_frames as u32) % 272) * stride * 4;
                mem.write32(dst.wrapping_add(row), color);
            }
        }
        0
    }

    // ---- sceAtrac3plus (backed by wasmulator-sound-psp::Atrac3PlusDecoder) ----

    pub fn atrac_set_data_and_get_id(
        &mut self,
        data_addr: u32,
        data_size: u32,
        mem: &PspMemory,
    ) -> i32 {
        if self.atrac_slots.len() >= MAX_ATRAC_SLOTS || data_addr == 0 || data_size < 16 {
            return -1;
        }
        let capped = (data_size as usize).min(4 * 1024 * 1024);
        let mut raw = vec![0u8; capped];
        mem.read_bytes(data_addr, &mut raw);
        let Ok(dec) = Atrac3PlusDecoder::from_container(&raw) else {
            return -1;
        };
        let id = (0..MAX_ATRAC_SLOTS as i32)
            .find(|cand| !self.atrac_slots.iter().any(|s| s.id == *cand))
            .unwrap_or(-1);
        if id < 0 {
            return -1;
        }
        self.atrac_slots.push(AtracSlot {
            id,
            data_addr,
            data_size,
            snap: dec.save_state(),
        });
        id
    }

    pub fn atrac_decode_data(
        &mut self,
        id: i32,
        out_pcm_addr: u32,
        out_samples_ptr: u32,
        out_end_ptr: u32,
        out_remain_ptr: u32,
        mem: &mut PspMemory,
    ) -> i32 {
        let Some(slot) = self.atrac_slots.iter_mut().find(|s| s.id == id) else {
            return -1;
        };
        let capped = (slot.data_size as usize).min(4 * 1024 * 1024);
        let mut raw = vec![0u8; capped];
        mem.read_bytes(slot.data_addr, &mut raw);

        let mut dec = Atrac3PlusDecoder::from_info(slot.snap.info);
        dec.load_state(&slot.snap);

        self.pcm_scratch.resize(ATRAC3PLUS_SAMPLES_PER_FRAME * 2, 0);
        match dec.decode_next_from_container(&raw, &mut self.pcm_scratch) {
            Ok(status) => {
                slot.snap = dec.save_state();
                let stereo_samples = status.samples_written * 2;
                if out_pcm_addr != 0 {
                    for (i, &s) in self.pcm_scratch[..stereo_samples].iter().enumerate() {
                        mem.write16(out_pcm_addr.wrapping_add((i * 2) as u32), s as u16);
                    }
                }
                if out_samples_ptr != 0 {
                    mem.write32(out_samples_ptr, status.samples_written as u32);
                }
                if out_end_ptr != 0 {
                    mem.write32(out_end_ptr, u32::from(status.is_end));
                }
                if out_remain_ptr != 0 {
                    mem.write32(out_remain_ptr, status.remaining_frames);
                }
                0
            }
            Err(_) => {
                if out_samples_ptr != 0 {
                    mem.write32(out_samples_ptr, 0);
                }
                if out_end_ptr != 0 {
                    mem.write32(out_end_ptr, 1);
                }
                if out_remain_ptr != 0 {
                    mem.write32(out_remain_ptr, 0);
                }
                0
            }
        }
    }

    pub fn atrac_release(&mut self, id: i32) -> i32 {
        if let Some(pos) = self.atrac_slots.iter().position(|s| s.id == id) {
            self.atrac_slots.remove(pos);
            0
        } else {
            -1
        }
    }

    pub fn atrac_set_loop_num(&mut self, id: i32, loop_num: i32) -> i32 {
        let Some(slot) = self.atrac_slots.iter_mut().find(|s| s.id == id) else {
            return -1;
        };
        let mut dec = Atrac3PlusDecoder::from_info(slot.snap.info);
        dec.load_state(&slot.snap);
        dec.set_loop_num(loop_num);
        slot.snap = dec.save_state();
        0
    }

    pub fn atrac_get_remain_frame(&self, id: i32, out_ptr: u32, mem: &mut PspMemory) -> i32 {
        let Some(slot) = self.atrac_slots.iter().find(|s| s.id == id) else {
            return -1;
        };
        let mut dec = Atrac3PlusDecoder::from_info(slot.snap.info);
        dec.load_state(&slot.snap);
        let rem = dec.remaining_frames() as i32;
        if out_ptr != 0 {
            mem.write32(out_ptr, rem as u32);
        }
        0
    }

    pub fn atrac_reset_play_position(&mut self, id: i32, sample: u32) -> i32 {
        let Some(slot) = self.atrac_slots.iter_mut().find(|s| s.id == id) else {
            return -1;
        };
        let mut dec = Atrac3PlusDecoder::from_info(slot.snap.info);
        dec.load_state(&slot.snap);
        if dec.seek_sample(sample).is_ok() {
            slot.snap = dec.save_state();
            0
        } else {
            -1
        }
    }

    // ---- sceMp3 (backed by wasmulator-sound-psp::Mp3Decoder) ----

    pub fn mp3_reserve_handle(&mut self, init_arg_addr: u32, mem: &PspMemory) -> i32 {
        if self.mp3_slots.len() >= MAX_MP3_HANDLES {
            return -1;
        }
        let handle = (0..MAX_MP3_HANDLES as i32)
            .find(|h| !self.mp3_slots.iter().any(|s| s.handle == *h))
            .unwrap_or(-1);
        if handle < 0 {
            return -1;
        }
        let (stream_buf, stream_size, pcm_buf, pcm_size) = if init_arg_addr != 0 {
            // SceMp3InitArg layout:
            // +0x00: mp3StreamStart (u64), +0x08: mp3StreamEnd (u64),
            // +0x10: mp3Buf (u32), +0x14: mp3BufSize (u32),
            // +0x18: pcmBuf (u32), +0x1C: pcmBufSize (u32)
            (
                mem.read32(init_arg_addr.wrapping_add(0x10)),
                mem.read32(init_arg_addr.wrapping_add(0x14)),
                mem.read32(init_arg_addr.wrapping_add(0x18)),
                mem.read32(init_arg_addr.wrapping_add(0x1C)),
            )
        } else {
            (0, 0, 0, 0)
        };
        let dec = Mp3Decoder::new();
        self.mp3_slots.push(Mp3Slot {
            handle,
            stream_buf_addr: stream_buf,
            stream_buf_size: stream_size,
            pcm_buf_addr: pcm_buf,
            pcm_buf_size: pcm_size,
            stream_pos: 0,
            stream_valid_bytes: stream_size,
            loop_num: 0,
            snap: dec.save_state(),
        });
        handle
    }

    pub fn mp3_release_handle(&mut self, handle: i32) -> i32 {
        if let Some(pos) = self.mp3_slots.iter().position(|s| s.handle == handle) {
            self.mp3_slots.remove(pos);
            0
        } else {
            -1
        }
    }

    pub fn mp3_init(&mut self, handle: i32, mem: &PspMemory) -> i32 {
        let Some(slot) = self.mp3_slots.iter_mut().find(|s| s.handle == handle) else {
            return -1;
        };
        if slot.stream_buf_addr != 0 && slot.stream_valid_bytes >= 4 {
            let inspect_len = (slot.stream_valid_bytes as usize).min(64 * 1024);
            let mut raw = vec![0u8; inspect_len];
            mem.read_bytes(slot.stream_buf_addr, &mut raw);
            let mut dec = Mp3Decoder::new();
            let mut dummy = vec![0i16; MP3_MAX_SAMPLES_PER_FRAME * 2];
            if let Ok(res) = dec.decode_frame(&raw, &mut dummy) {
                if res.is_metadata_frame {
                    slot.stream_pos = res.bytes_consumed as u32;
                }
                slot.snap = dec.save_state();
            }
        }
        0
    }

    pub fn mp3_decode(&mut self, handle: i32, out_dst_ptr_addr: u32, mem: &mut PspMemory) -> i32 {
        let Some(slot) = self.mp3_slots.iter_mut().find(|s| s.handle == handle) else {
            return -1;
        };
        if slot.stream_buf_addr == 0 || slot.stream_pos >= slot.stream_valid_bytes {
            return 0;
        }
        let rem = (slot.stream_valid_bytes - slot.stream_pos) as usize;
        let read_len = rem.min(64 * 1024);
        let mut raw = vec![0u8; read_len];
        mem.read_bytes(slot.stream_buf_addr.wrapping_add(slot.stream_pos), &mut raw);

        let mut dec = Mp3Decoder::new();
        dec.load_state(&slot.snap);
        self.pcm_scratch.resize(MP3_MAX_SAMPLES_PER_FRAME * 2, 0);

        match dec.decode_frame(&raw, &mut self.pcm_scratch) {
            Ok(res) => {
                slot.stream_pos = slot.stream_pos.saturating_add(res.bytes_consumed as u32);
                slot.snap = dec.save_state();
                let byte_len = res.samples_written * 4; // stereo i16
                if slot.pcm_buf_addr != 0 {
                    let max_samples = (slot.pcm_buf_size as usize / 2).min(res.samples_written * 2);
                    for (i, &s) in self.pcm_scratch[..max_samples].iter().enumerate() {
                        mem.write16(slot.pcm_buf_addr.wrapping_add((i * 2) as u32), s as u16);
                    }
                }
                if out_dst_ptr_addr != 0 {
                    mem.write32(out_dst_ptr_addr, slot.pcm_buf_addr);
                }
                byte_len as i32
            }
            Err(_) => 0,
        }
    }
}
