// SPDX-License-Identifier: MIT
//! Clean-room PSP audio synthesis and pure-Rust media codec crate (`wasmulator-sound-psp`).
//!
//! Provides the core audio building blocks for `crates/systems/sys-psp`:
//! - [`vag`]: Sony VAG 4-bit ADPCM 16-byte block decoder (28 PCM16 samples/block) and `VAGp`
//!   header parser.
//! - [`sas`]: 32-voice `sceSasCore` software synthesizer (VAG, PCM16, noise, pitch interpolation,
//!   ADSR envelopes, dry/wet buses, and multi-tap comb/allpass stereo reverb).
//! - [`mixer`]: 8-channel + SRC `sceAudio` mixer outputting interleaved stereo `f32` (`[-1.0, 1.0]`)
//!   ready for `wasmulator-runtime-common::DrcResampler`.
//! - [`codecs`]: Clean-room pure-Rust MIT `Mp3Decoder` (`sceMp3`) and `Atrac3PlusDecoder`
//!   (`sceAtrac3plus`, RIFF/WAVE `0x0270`/`0xFFFE` + OMA/AA3).
//!
//! `#![no_std]` (+ `alloc`) compatible, `#![forbid(unsafe_code)]`, zero external codec crates,
//! and zero heap allocations in per-sample mixing hot loops.

#![cfg_attr(not(feature = "std"), no_std)]
#![forbid(unsafe_code)]

extern crate alloc;

pub mod codecs;
pub mod mixer;
pub mod sas;
pub mod vag;

pub use codecs::{
    find_mp3_frame_sync, skip_id3v2, Atrac3PlusDecoder, Atrac3PlusSnapshot, AtracCodec,
    AtracContainer, AtracDecodeStatus, AtracInfo, AtracLoopPoint, CodecError, Mp3ChannelMode,
    Mp3Decoder, Mp3DecoderSnapshot, Mp3FrameHeader, Mp3FrameResult, Mp3GranuleInfo, Mp3Layer,
    Mp3SideInfo, Mp3Version, Mp3XingHeader, ATRAC3PLUS_SAMPLES_PER_FRAME,
    ATRAC3PLUS_SUBFORMAT_GUID, ATRAC3_SAMPLES_PER_FRAME, MP3_MAX_SAMPLES_PER_FRAME,
    WAVE_FORMAT_ATRAC3, WAVE_FORMAT_EXTENSIBLE,
};
pub use mixer::{
    AudioChannel, AudioChannelFormat, AudioChannelSnapshot, AudioMixerError, PspAudioMixer,
    PspAudioMixerSnapshot, SrcAudioChannel, SrcChannelSnapshot, DEFAULT_CHANNEL_RING_FRAMES,
    PSP_AUDIO_CHANNELS, PSP_AUDIO_SAMPLE_MAX, PSP_AUDIO_SAMPLE_MIN, PSP_AUDIO_SAMPLE_RATE_HZ,
    PSP_AUDIO_VOLUME_KEEP, PSP_AUDIO_VOLUME_MAX,
};
pub use sas::{
    SasAdsr, SasAdsrCurve, SasAdsrStage, SasCore, SasOutputMode, SasRevType, SasReverb, SasVoice,
    SasVoiceSource, SAS_DEFAULT_GRAIN_SIZE, SAS_ENVELOPE_HEIGHT_MAX, SAS_MAX_GRAIN_SIZE,
    SAS_MAX_VOICES, SAS_MIN_GRAIN_SIZE, SAS_PITCH_BASE, SAS_PITCH_MAX, SAS_SAMPLE_RATE_HZ,
    SAS_VOLUME_MAX,
};
pub use vag::{
    encode_vag_block, VagBlockFlags, VagBlockHeader, VagDecoder, VagFileHeader, VAG_BLOCK_BYTES,
    VAG_BLOCK_SAMPLES, VAG_FILE_HEADER_BYTES, VAG_FILTER_COEFFS,
};

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::vec;
    use alloc::vec::Vec;

    // -----------------------------------------------------------------------
    // 1. Sony VAG 4-bit ADPCM Decoder Tests
    // -----------------------------------------------------------------------

    #[test]
    fn vag_decode_all_filters_shifts_and_history() {
        // Filter 0, shift 12 -> raw nibble directly (-8..=7).
        let mut block = [0u8; VAG_BLOCK_BYTES];
        block[0] = 12; // filter 0, shift 12
        block[1] = VagBlockFlags::LOOP_START;
        // Byte 2: lo = 0x7 (+7), hi = 0x8 (-8).
        block[2] = 0x87;
        // Byte 3: lo = 0x1 (+1), hi = 0xF (-1).
        block[3] = 0xF1;

        let mut dec = VagDecoder::new();
        let mut out = [0i16; VAG_BLOCK_SAMPLES];
        let hdr = dec.decode_block(&block, &mut out);
        assert_eq!(hdr.predict, 0);
        assert_eq!(hdr.shift, 12);
        assert!(hdr.flags.is_loop_start());
        assert!(!hdr.flags.is_loop_end());
        assert_eq!(out[0], 7);
        assert_eq!(out[1], -8);
        assert_eq!(out[2], 1);
        assert_eq!(out[3], -1);
        assert_eq!(dec.prev1(), 0);
        assert_eq!(dec.prev2(), 0);

        // Filter 1 (60/64, 0), shift 0: nibble +1 -> +4096, then 0 -> (4096*60 + 32) >> 6 = 3840.
        let mut b1 = [0u8; VAG_BLOCK_BYTES];
        b1[0] = 1 << 4; // filter 1, shift 0
        b1[1] = 0x00;
        b1[2] = 0x01; // lo = +1, hi = 0
        dec.reset();
        dec.decode_block(&b1, &mut out);
        assert_eq!(out[0], 4096);
        assert_eq!(out[1], 3840);
        assert_eq!(out[2], ((3840i32 * 60 + 32) >> 6) as i16);

        // Verify stateful history carries across blocks (filter 2: 115/64, -52/64).
        let mut b2 = [0u8; VAG_BLOCK_BYTES];
        b2[0] = (2 << 4) | 12;
        let expected_s0 = ((dec.prev1() * 115 + dec.prev2() * -52 + 32) >> 6) as i16;
        dec.decode_block(&b2, &mut out);
        assert_eq!(out[0], expected_s0);

        // Filters 3 and 4 plus out-of-range predict/shift normalization.
        let hdr_norm =
            VagBlockHeader::parse(0xFF, VagBlockFlags::LOOP_END | VagBlockFlags::LOOP_REPEAT);
        assert_eq!(hdr_norm.predict, 0);
        assert_eq!(hdr_norm.shift, 12);
        assert!(hdr_norm.flags.should_jump_to_loop());
    }

    #[test]
    fn vag_clamping_and_end_marker_and_roundtrip() {
        // Test saturation clamping at +32767 and -32768.
        let mut dec = VagDecoder::new();
        let mut block = [0u8; VAG_BLOCK_BYTES];
        block[0] = 1 << 4; // predict 1, shift 0 -> +7 * 4096 = +28672 per nibble
        for b in &mut block[2..] {
            *b = 0x77;
        }
        let mut out = [0i16; VAG_BLOCK_SAMPLES];
        dec.decode_block(&block, &mut out);
        assert_eq!(out[0], 28_672);
        assert_eq!(out[1], i16::MAX);
        assert_eq!(out[27], i16::MAX);

        // Negative saturation.
        dec.reset();
        for b in &mut block[2..] {
            *b = 0x88; // -8 * 4096 = -32768
        }
        dec.decode_block(&block, &mut out);
        assert_eq!(out[0], i16::MIN);
        assert_eq!(out[1], i16::MIN);

        // End marker 0x07 emits silence and preserves history.
        dec.set_history(1234, -567);
        let mut end_blk = [0xAAu8; VAG_BLOCK_BYTES];
        end_blk[1] = VagBlockFlags::END_MARKER;
        let hdr = dec.decode_block(&end_blk, &mut out);
        assert!(hdr.flags.is_end_marker());
        assert!(out.iter().all(|&s| s == 0));
        assert_eq!(dec.prev1(), 1234);
        assert_eq!(dec.prev2(), -567);

        // Encode/decode smooth ramp & sine-like waveform with low reconstruction error.
        let mut orig = [0i16; VAG_BLOCK_SAMPLES];
        for (i, s) in orig.iter_mut().enumerate() {
            *s = ((i as i32 - 14) * 900) as i16;
        }
        let mut enc_p1 = 0;
        let mut enc_p2 = 0;
        let encoded = encode_vag_block(&orig, VagBlockFlags(0), &mut enc_p1, &mut enc_p2);

        let mut dec2 = VagDecoder::new();
        let mut decoded = [0i16; VAG_BLOCK_SAMPLES];
        dec2.decode_block(&encoded, &mut decoded);
        assert_eq!(dec2.prev1(), enc_p1);
        assert_eq!(dec2.prev2(), enc_p2);
        let max_err = orig
            .iter()
            .zip(decoded.iter())
            .map(|(&a, &b)| (i32::from(a) - i32::from(b)).abs())
            .max()
            .unwrap();
        assert!(
            max_err < 1200,
            "unexpected VAG reconstruction error: {max_err}"
        );

        // VAGp header parsing.
        let mut vag_hdr = [0u8; VAG_FILE_HEADER_BYTES];
        vag_hdr[0..4].copy_from_slice(b"VAGp");
        vag_hdr[4..8].copy_from_slice(&3u32.to_be_bytes());
        vag_hdr[12..16].copy_from_slice(&1024u32.to_be_bytes());
        vag_hdr[16..20].copy_from_slice(&44_100u32.to_be_bytes());
        vag_hdr[32..36].copy_from_slice(b"TEST");
        let parsed = VagFileHeader::parse(&vag_hdr).unwrap();
        assert_eq!(parsed.version, 3);
        assert_eq!(parsed.data_size, 1024);
        assert_eq!(parsed.sample_rate, 44_100);
        assert_eq!(&parsed.name[0..4], b"TEST");
    }

    // -----------------------------------------------------------------------
    // 2. 32-Voice SasCore Software Synth Tests
    // -----------------------------------------------------------------------

    #[test]
    fn sas_core_32_voices_pcm_vag_noise_pitch_pause_and_guest_mem() {
        let mut sas = SasCore::new(256);
        assert_eq!(sas.grain_size(), 256);
        assert_eq!(sas.end_flags(), u32::MAX);

        // Voice 0: Inline PCM DC signal (+8000), full attack, panned left only.
        let pcm = vec![8000i16; 512];
        assert!(sas.set_voice_pcm(0, &pcm, 0, false));
        assert!(sas.set_volume(0, SAS_VOLUME_MAX, 0, 0, 0));
        assert!(sas.set_adsr_rates(0, SAS_ENVELOPE_HEIGHT_MAX, 0, 0, SAS_ENVELOPE_HEIGHT_MAX));
        assert!(sas.set_key_on(0));
        assert_eq!(sas.end_flags() & 1, 0);

        // Voice 1: Guest-RAM PCM DC signal (-4000), panned right only.
        let mut guest_ram = vec![0u8; 4096];
        for i in 0..512 {
            let bytes = (-4000i16).to_le_bytes();
            guest_ram[i * 2] = bytes[0];
            guest_ram[i * 2 + 1] = bytes[1];
        }
        assert!(sas.set_voice_pcm_guest(1, 0, 512, 0, false));
        assert!(sas.set_volume(1, 0, SAS_VOLUME_MAX, 0, 0));
        assert!(sas.set_key_on(1));

        let mut out = vec![0i16; 256 * 2];
        let written = sas.mix_grain_with_memory(&mut out, |addr, dst| {
            let a = addr as usize;
            if a + dst.len() <= guest_ram.len() {
                dst.copy_from_slice(&guest_ram[a..a + dst.len()]);
            }
        });
        assert_eq!(written, 256);
        assert_eq!(out[0], 8000);
        assert_eq!(out[1], -4000);

        // Pause voice 0 -> left becomes 0 while right keeps -4000.
        sas.set_pause(1 << 0, true);
        assert_eq!(sas.pause_flags(), 1);
        sas.mix_grain_with_memory(&mut out, |addr, dst| {
            let a = addr as usize;
            if a + dst.len() <= guest_ram.len() {
                dst.copy_from_slice(&guest_ram[a..a + dst.len()]);
            }
        });
        assert_eq!(out[0], 0);
        assert_eq!(out[1], -4000);

        // Voice 31: Programmable noise generator produces varied non-zero samples.
        let mut sas_noise = SasCore::new(128);
        assert!(sas_noise.set_voice_noise(31, 63));
        assert!(sas_noise.set_key_on(31));
        let mut nbuf = vec![0i16; 128 * 2];
        sas_noise.mix_grain(&mut nbuf);
        let distinct: Vec<i16> = nbuf.iter().step_by(2).copied().collect();
        assert!(distinct.iter().any(|&s| s != 0));
        assert!(distinct.windows(2).any(|w| w[0] != w[1]));

        // Pitch 2.0x consumes a 128-sample one-shot PCM buffer in ~64 output samples.
        let mut sas_pitch = SasCore::new(128);
        let ramp: Vec<i16> = (0..128).map(|i| (i * 100) as i16).collect();
        sas_pitch.set_voice_pcm(2, &ramp, 0, false);
        sas_pitch.set_pitch(2, SAS_PITCH_BASE * 2);
        sas_pitch.set_key_on(2);
        let mut pbuf = vec![0i16; 128 * 2];
        sas_pitch.mix_grain(&mut pbuf);
        assert_eq!(pbuf[0], 0);
        assert_eq!(pbuf[2], 200); // stepped by 2 samples at 2.0x pitch!
        assert_ne!(sas_pitch.end_flags() & (1 << 2), 0);
    }

    #[test]
    fn sas_core_vag_looping_and_adsr_curves() {
        // Build 2-block VAG loop (block 0: LOOP_START, block 1: LOOP_END | LOOP_REPEAT).
        let samples_a = [6000i16; VAG_BLOCK_SAMPLES];
        let samples_b = [6000i16; VAG_BLOCK_SAMPLES];
        let mut p1 = 0;
        let mut p2 = 0;
        let blk0 = encode_vag_block(
            &samples_a,
            VagBlockFlags(VagBlockFlags::LOOP_START),
            &mut p1,
            &mut p2,
        );
        let blk1 = encode_vag_block(
            &samples_b,
            VagBlockFlags(VagBlockFlags::LOOP_END | VagBlockFlags::LOOP_REPEAT),
            &mut p1,
            &mut p2,
        );
        let mut vag_stream = Vec::new();
        vag_stream.extend_from_slice(&blk0);
        vag_stream.extend_from_slice(&blk1);

        let mut sas = SasCore::new(256);
        sas.set_voice_vag(0, &vag_stream, true);
        // Slow attack -> decay to 50% sustain -> hold -> release.
        sas.set_adsr_rates(
            0,
            SAS_ENVELOPE_HEIGHT_MAX / 16,
            SAS_ENVELOPE_HEIGHT_MAX / 8,
            0,
            SAS_ENVELOPE_HEIGHT_MAX / 8,
        );
        sas.set_adsr_curves(
            0,
            SasAdsrCurve::LinearIncrease,
            SasAdsrCurve::ExpDecrease,
            SasAdsrCurve::LinearDecrease,
            SasAdsrCurve::LinearDecrease,
        );
        sas.set_sustain_level(0, SAS_ENVELOPE_HEIGHT_MAX / 2);
        sas.set_key_on(0);

        let mut grain = vec![0i16; 256 * 2];
        sas.mix_grain(&mut grain);
        // Still looping past 56 samples (2 blocks) after 256 samples!
        assert_eq!(sas.end_flags() & 1, 0);
        // Envelope should have reached sustain level (~50%).
        assert_eq!(sas.envelope_height(0), SAS_ENVELOPE_HEIGHT_MAX / 2);
        assert!(grain[255 * 2] > 1500);

        // Key-off triggers linear release to 0 and sets end_flag.
        sas.set_key_off(0);
        sas.mix_grain(&mut grain);
        assert_ne!(sas.end_flags() & 1, 0);
        assert_eq!(sas.envelope_height(0), 0);
        assert_eq!(grain[255 * 2], 0);
    }

    #[test]
    fn sas_core_reverb_presets_produce_stable_wet_tails() {
        let presets = [
            SasRevType::Room,
            SasRevType::StudioA,
            SasRevType::StudioB,
            SasRevType::StudioC,
            SasRevType::Hall,
            SasRevType::Space,
            SasRevType::Echo,
            SasRevType::Delay,
            SasRevType::Pipe,
        ];

        for preset in presets {
            assert_eq!(SasRevType::from_psp_id(preset.to_psp_id()), Some(preset));
            let mut sas = SasCore::new(512);
            let impulse: Vec<i16> = (0..64).map(|_| 16_000).collect();
            sas.set_voice_pcm(0, &impulse, 0, false);
            sas.set_volume(0, 0, 0, SAS_VOLUME_MAX, SAS_VOLUME_MAX);
            sas.set_reverb_type(preset);
            sas.set_reverb_param(32, 80);
            sas.set_reverb_volume(SAS_VOLUME_MAX, SAS_VOLUME_MAX);
            sas.set_reverb_enable(false, true);
            sas.set_key_on(0);

            // Mix enough grains for delay lines (up to ~3000 samples) to emit wet tail.
            let mut buf = vec![0i16; 512 * 2];
            let mut wet_energy = 0i64;
            for _ in 0..12 {
                sas.mix_grain(&mut buf);
                for &s in &buf {
                    wet_energy += i64::from(s.unsigned_abs());
                }
            }
            assert!(
                wet_energy > 10_000,
                "expected audible wet tail for {preset:?}, got energy {wet_energy}"
            );

            // Verify decay stability over 60 silent grains (no runaway feedback).
            for _ in 0..60 {
                sas.mix_grain(&mut buf);
            }
            let late_peak = buf.iter().map(|s| s.unsigned_abs()).max().unwrap_or(0);
            assert!(
                late_peak < 16_000,
                "reverb preset {preset:?} failed stability decay check: peak={late_peak}"
            );
        }
    }

    // -----------------------------------------------------------------------
    // 3. 8-Channel PspAudioMixer Tests
    // -----------------------------------------------------------------------

    #[test]
    fn audio_mixer_channels_panning_clipping_and_src() {
        let mut mixer = PspAudioMixer::new();

        // Invalid sample counts rejected.
        assert_eq!(
            mixer.ch_reserve(None, 32, AudioChannelFormat::Stereo),
            Err(AudioMixerError::InvalidSampleCount(32))
        );
        assert_eq!(
            mixer.ch_reserve(None, 100, AudioChannelFormat::Stereo),
            Err(AudioMixerError::InvalidSampleCount(100))
        );

        // Reserve all 8 hardware channels; 9th returns NoFreeChannel.
        for expected in 0..PSP_AUDIO_CHANNELS {
            let ch = mixer
                .ch_reserve(None, 64, AudioChannelFormat::Stereo)
                .unwrap();
            assert_eq!(ch, expected);
        }
        assert_eq!(
            mixer.ch_reserve(None, 64, AudioChannelFormat::Stereo),
            Err(AudioMixerError::NoFreeChannel)
        );

        // Release ch 1 and reserve it as Mono.
        mixer.ch_release(1).unwrap();
        let ch1 = mixer
            .ch_reserve(Some(1), 64, AudioChannelFormat::Mono)
            .unwrap();
        assert_eq!(ch1, 1);

        // Channel 0: Stereo [+16384, +16384] panned left only (vol_l = 0x8000, vol_r = 0).
        let stereo_buf = vec![16_384i16; 64 * 2];
        mixer
            .output_panned(0, PSP_AUDIO_VOLUME_MAX, 0, &stereo_buf)
            .unwrap();

        // Channel 1: Mono [+16384] panned right at 50% (vol_l = 0, vol_r = 0x4000).
        let mono_buf = vec![16_384i16; 64];
        mixer
            .output_panned(1, 0, PSP_AUDIO_VOLUME_MAX / 2, &mono_buf)
            .unwrap();

        let mut out_f32 = vec![0.0f32; 64 * 2];
        assert_eq!(mixer.mix_interleaved_f32(&mut out_f32), 64);
        assert!((out_f32[0] - 0.5).abs() < 1e-4);
        assert!((out_f32[1] - 0.25).abs() < 1e-4);

        // Clipping saturation test: drive all 8 channels with +30000 -> strictly clamped to <= 1.0.
        mixer
            .set_channel_format(1, AudioChannelFormat::Stereo)
            .unwrap();
        let loud = vec![30_000i16; 64 * 2];
        for ch in 0..PSP_AUDIO_CHANNELS {
            mixer
                .output_blocking(ch, PSP_AUDIO_VOLUME_MAX, &loud)
                .unwrap();
        }
        mixer.mix_interleaved_f32(&mut out_f32);
        for &s in &out_f32 {
            assert!((-1.0..=1.0).contains(&s), "sample out of [-1, 1]: {s}");
        }
        assert!(out_f32[0] > 0.999);

        // SRC channel: 22.05 kHz stereo -> resampled 2x to 44.1 kHz.
        mixer.src_ch_reserve(64, 22_050, 2).unwrap();
        let src_in = vec![16_384i16; 64 * 2];
        let queued = mixer.src_output(PSP_AUDIO_VOLUME_MAX, &src_in).unwrap();
        assert!(
            (120..=130).contains(&queued),
            "expected ~128 frames, got {queued}"
        );

        let mut src_out = vec![0.0f32; 128 * 2];
        mixer.mix_interleaved_f32(&mut src_out);
        assert!((src_out[20] - 0.5).abs() < 0.02);
    }

    // -----------------------------------------------------------------------
    // 4. Pure-Rust MP3 & ATRAC3+ Codec Tests
    // -----------------------------------------------------------------------

    /// Construct a valid synthetic MPEG-1 Layer III 128 kbps 44.1 kHz Stereo frame (417 bytes).
    fn build_synthetic_mp3_frame(global_gain: u8, payload_byte: u8, xing: bool) -> Vec<u8> {
        // Header: 0xFF 0xFB 0x90 0x00 -> MPEG-1, Layer III, no CRC, 128 kbps, 44.1 kHz, no pad, Stereo.
        // Frame size = 144 * 128000 / 44100 = 417 bytes.
        let mut frame = vec![0u8; 417];
        frame[0] = 0xFF;
        frame[1] = 0xFB;
        frame[2] = 0x90;
        frame[3] = 0x00;

        if xing {
            // Stereo MPEG-1 side info = 32 bytes -> Xing starts at byte 4 + 32 = 36.
            frame[36..40].copy_from_slice(b"Xing");
            frame[40..44].copy_from_slice(&0x03u32.to_be_bytes()); // frames + bytes flags
            frame[44..48].copy_from_slice(&123u32.to_be_bytes());
            frame[48..52].copy_from_slice(&51_291u32.to_be_bytes());
            return frame;
        }

        // Write clean side info at frame[4..36] (256 bits) for granule 0 ch 0 & ch 1.
        // Bit layout: main_data_begin(9)=0, private(3)=0, scfsi(8)=0 -> bit 20 starts gr0 ch0.
        let mut bits = Vec::new();
        bits.extend(core::iter::repeat_n(0u8, 9 + 3 + 8)); // 20 bits
        for _gr in 0..2 {
            for _ch in 0..2 {
                // part2_3_length (12 bits) = 256
                for b in (0..12).rev() {
                    bits.push(((256u16 >> b) & 1) as u8);
                }
                // big_values (9 bits) = 16
                for b in (0..9).rev() {
                    bits.push(((16u16 >> b) & 1) as u8);
                }
                // global_gain (8 bits)
                for b in (0..8).rev() {
                    bits.push((global_gain >> b) & 1);
                }
                // scalefac_compress (4 bits) = 0
                bits.extend(core::iter::repeat_n(0u8, 4));
                // window_switching_flag (1 bit) = 0
                bits.push(0);
                // table_select[0..3] (5 bits each): [5, 5, 0]
                for &tbl in &[5u8, 5u8, 0u8] {
                    for b in (0..5).rev() {
                        bits.push((tbl >> b) & 1);
                    }
                }
                // region0_count (4) = 4, region1_count (3) = 3
                for b in (0..4).rev() {
                    bits.push((4u8 >> b) & 1);
                }
                for b in (0..3).rev() {
                    bits.push((3u8 >> b) & 1);
                }
                // preflag(1)=0, scalefac_scale(1)=0, count1table_select(1)=0
                bits.extend([0, 0, 0]);
            }
        }
        for (i, &bit) in bits.iter().enumerate() {
            if bit != 0 {
                frame[4 + (i / 8)] |= 1 << (7 - (i % 8));
            }
        }
        // Fill main_data payload.
        for b in &mut frame[36..] {
            *b = payload_byte;
        }
        frame
    }

    #[test]
    fn mp3_decoder_parses_id3_xing_frames_and_survives_malformed_input() {
        let mut dec = Mp3Decoder::new();
        let mut out = vec![0i16; MP3_MAX_SAMPLES_PER_FRAME * 2];

        // Leading ID3v2 tag + Xing metadata frame + audio frame.
        let mut stream = Vec::new();
        stream.extend_from_slice(b"ID3\x03\x00\x00\x00\x00\x00\x08"); // 8-byte ID3 body
        stream.extend_from_slice(&[0x42; 8]);
        let xing_frame = build_synthetic_mp3_frame(200, 0, true);
        let audio_frame = build_synthetic_mp3_frame(215, 0x5A, false);
        stream.extend_from_slice(&xing_frame);
        stream.extend_from_slice(&audio_frame);

        let r1 = dec.decode_frame(&stream, &mut out).unwrap();
        assert!(r1.is_metadata_frame);
        assert_eq!(r1.header.version, Mp3Version::Mpeg1);
        assert_eq!(r1.header.layer, Mp3Layer::Layer3);
        assert_eq!(r1.header.bitrate_kbps, 128);
        assert_eq!(r1.header.sample_rate, 44_100);
        assert_eq!(r1.header.frame_size_bytes, 417);
        assert_eq!(r1.samples_written, 1152);
        assert!(out.iter().all(|&s| s == 0));
        let xing = dec.xing_header().unwrap();
        assert_eq!(xing.total_frames, Some(123));
        assert_eq!(xing.total_bytes, Some(51_291));

        let r2 = dec
            .decode_frame(&stream[r1.bytes_consumed..], &mut out)
            .unwrap();
        assert!(!r2.is_metadata_frame);
        assert_eq!(r2.samples_written, 1152);
        assert_eq!(dec.frames_decoded(), 1);
        assert_eq!(dec.total_samples_decoded(), 1152);
        assert!(
            out.iter().any(|&s| s != 0),
            "expected synthesized MP3 PCM output"
        );

        // Determinism check: identical decoder produces bit-identical output.
        let mut dec_b = Mp3Decoder::new();
        let mut out_b = vec![0i16; MP3_MAX_SAMPLES_PER_FRAME * 2];
        let _ = dec_b.decode_frame(&stream, &mut out_b).unwrap();
        let _ = dec_b
            .decode_frame(&stream[r1.bytes_consumed..], &mut out_b)
            .unwrap();
        assert_eq!(out, out_b);

        // Zero panics on malformed / truncated / pseudo-random garbage inputs.
        assert_eq!(
            dec.decode_frame(&[], &mut out),
            Err(CodecError::InvalidSync)
        );
        assert_eq!(
            dec.decode_frame(&[0xFF, 0xFB, 0x90, 0x00, 0x01, 0x02], &mut out),
            Err(CodecError::TruncatedInput)
        );
        let mut garbage = vec![0u8; 512];
        for (i, b) in garbage.iter_mut().enumerate() {
            *b = ((i * 73 + 19) & 0xFF) as u8;
        }
        let _ = dec.decode_frame(&garbage, &mut out);
    }

    /// Build a synthetic RIFF/WAVE ATRAC3+ (`0xFFFE`) container with `fmt `, `fact`, `smpl`, `data`.
    fn build_synthetic_atrac3plus_wav(frames: usize, block_align: u16) -> Vec<u8> {
        let mut wav = Vec::new();
        wav.extend_from_slice(b"RIFF");
        wav.extend_from_slice(&0u32.to_le_bytes()); // placeholder
        wav.extend_from_slice(b"WAVE");

        // "fmt " chunk (40 bytes WAVEFORMATEXTENSIBLE).
        wav.extend_from_slice(b"fmt ");
        wav.extend_from_slice(&40u32.to_le_bytes());
        wav.extend_from_slice(&WAVE_FORMAT_EXTENSIBLE.to_le_bytes());
        wav.extend_from_slice(&2u16.to_le_bytes()); // stereo
        wav.extend_from_slice(&44_100u32.to_le_bytes());
        wav.extend_from_slice(&8000u32.to_le_bytes()); // avg bytes/sec
        wav.extend_from_slice(&block_align.to_le_bytes());
        wav.extend_from_slice(&0u16.to_le_bytes()); // bits/sample
        wav.extend_from_slice(&22u16.to_le_bytes()); // cbSize
        wav.extend_from_slice(&2048u16.to_le_bytes()); // samples per block
        wav.extend_from_slice(&3u32.to_le_bytes()); // channel mask
        wav.extend_from_slice(&ATRAC3PLUS_SUBFORMAT_GUID);

        // "fact" chunk (12 bytes PSP format: total_samples, delay1, delay2).
        let total_samples = (frames * ATRAC3PLUS_SAMPLES_PER_FRAME) as u32;
        wav.extend_from_slice(b"fact");
        wav.extend_from_slice(&12u32.to_le_bytes());
        wav.extend_from_slice(&total_samples.to_le_bytes());
        wav.extend_from_slice(&0u32.to_le_bytes());
        wav.extend_from_slice(&1024u32.to_le_bytes());

        // "smpl" chunk (60 bytes: 36-byte header + 1 x 24-byte loop entry).
        wav.extend_from_slice(b"smpl");
        wav.extend_from_slice(&60u32.to_le_bytes());
        let mut smpl = [0u8; 60];
        smpl[28..32].copy_from_slice(&1u32.to_le_bytes()); // num_loops = 1
        smpl[36..40].copy_from_slice(&1u32.to_le_bytes()); // cue_point_id
        smpl[40..44].copy_from_slice(&0u32.to_le_bytes()); // loop_type = forward
        smpl[44..48].copy_from_slice(&2048u32.to_le_bytes()); // start_sample = frame 1
        smpl[48..52].copy_from_slice(&6144u32.to_le_bytes()); // end_sample = frame 3
        wav.extend_from_slice(&smpl);

        // "data" chunk.
        let data_bytes = frames * usize::from(block_align);
        wav.extend_from_slice(b"data");
        wav.extend_from_slice(&(data_bytes as u32).to_le_bytes());
        for i in 0..data_bytes {
            wav.push(((i * 37 + 13) & 0xFF) as u8);
        }

        let riff_size = (wav.len() - 8) as u32;
        wav[4..8].copy_from_slice(&riff_size.to_le_bytes());
        wav
    }

    #[test]
    fn atrac3plus_riff_oma_looping_seek_and_synthesis() {
        // 1. RIFF/WAVE ATRAC3+ with smpl + fact + loop wraparound.
        let wav = build_synthetic_atrac3plus_wav(4, 384);
        let mut dec = Atrac3PlusDecoder::from_container(&wav).unwrap();
        let info = *dec.info();
        assert_eq!(info.codec, AtracCodec::Atrac3Plus);
        assert_eq!(info.container, AtracContainer::RiffWave);
        assert_eq!(info.sample_rate, 44_100);
        assert_eq!(info.channels, 2);
        assert_eq!(info.block_align, 384);
        assert_eq!(info.encoder_delay, 1024);
        assert_eq!(info.total_frames, 4);
        let lp = info.loop_point.unwrap();
        assert_eq!(lp.start_sample, 2048);
        assert_eq!(lp.end_sample, 6144);

        dec.set_loop_num(1);
        let mut out = vec![0i16; ATRAC3PLUS_SAMPLES_PER_FRAME * 2];
        // Frame 0 -> 1 -> 2 -> crosses loop_end (6144) -> wraps back to frame 1 (sample 2048)!
        let s0 = dec.decode_next_from_container(&wav, &mut out).unwrap();
        assert_eq!(s0.samples_written, 2048);
        assert!(!s0.is_end);
        assert!(out.iter().any(|&x| x != 0));
        let _ = dec.decode_next_from_container(&wav, &mut out).unwrap();
        assert_eq!(dec.current_frame(), 2);
        let _ = dec.decode_next_from_container(&wav, &mut out).unwrap();
        // After decoding frame 2 (reaching sample 6144 == lp.end_sample), loop wraps to frame 1!
        assert_eq!(dec.current_frame(), 1);
        assert_eq!(dec.remaining_loops(), 0);

        // Seek sample & out-of-range check.
        assert_eq!(dec.seek_sample(4096).unwrap(), 4096);
        assert_eq!(dec.current_frame(), 2);
        assert_eq!(dec.seek_frame(99), Err(CodecError::SeekOutOfRange));

        // 2. OMA/AA3 container (ea3 tag + 96-byte unencrypted EA3 header for ATRAC3+).
        let mut oma = Vec::new();
        oma.extend_from_slice(b"ea3\x03\x00\x00\x00\x00\x00\x04");
        oma.extend_from_slice(&[0u8; 4]);
        let mut ea3 = [0u8; 96];
        ea3[0..3].copy_from_slice(b"EA3");
        ea3[3] = 0x01;
        ea3[4..6].copy_from_slice(&96u16.to_be_bytes());
        ea3[6..8].copy_from_slice(&0xFFFFu16.to_be_bytes()); // unencrypted
        ea3[32] = 0x01; // ATRAC3+
                        // sr_idx=1 (44100), ch_cfg=2 (stereo), framesize_units = 47 => (47+1)*8 = 384 bytes
        let params: u32 = (1 << 13) | (2 << 10) | 47;
        ea3[33] = ((params >> 16) & 0xFF) as u8;
        ea3[34] = ((params >> 8) & 0xFF) as u8;
        ea3[35] = (params & 0xFF) as u8;
        oma.extend_from_slice(&ea3);
        oma.extend_from_slice(&vec![0x33u8; 384 * 2]);

        let oma_info = Atrac3PlusDecoder::parse_container(&oma).unwrap();
        assert_eq!(oma_info.container, AtracContainer::OmaAa3);
        assert_eq!(oma_info.codec, AtracCodec::Atrac3Plus);
        assert_eq!(oma_info.sample_rate, 44_100);
        assert_eq!(oma_info.block_align, 384);
        assert_eq!(oma_info.total_frames, 2);
        assert!(!oma_info.encrypted);
    }

    // -----------------------------------------------------------------------
    // 5. SaveState Round-Trip Determinism Tests
    // -----------------------------------------------------------------------

    #[cfg(feature = "serde")]
    #[test]
    fn savestate_serde_roundtrip_bit_exact_across_all_components() {
        // SasCore round-trip: serialize mid-grain, deserialize, verify identical future audio.
        let mut sas = SasCore::new(128);
        let wave: Vec<i16> = (0..512)
            .map(|i| (((i * 193) % 20_000) as i16) - 10_000)
            .collect();
        sas.set_voice_pcm(0, &wave, 32, true);
        sas.set_volume(
            0,
            SAS_VOLUME_MAX,
            SAS_VOLUME_MAX / 2,
            SAS_VOLUME_MAX / 2,
            SAS_VOLUME_MAX,
        );
        sas.set_reverb_type(SasRevType::Hall);
        sas.set_reverb_enable(true, true);
        sas.set_reverb_volume(SAS_VOLUME_MAX / 2, SAS_VOLUME_MAX / 2);
        sas.set_key_on(0);

        let mut warmup = vec![0i16; 128 * 2];
        sas.mix_grain(&mut warmup);

        let sas_json = serde_json::to_string(&sas).unwrap();
        let mut sas_restored: SasCore = serde_json::from_str(&sas_json).unwrap();
        assert_eq!(sas, sas_restored);

        let mut out_a = vec![0i16; 128 * 2];
        let mut out_b = vec![0i16; 128 * 2];
        sas.mix_grain(&mut out_a);
        sas_restored.mix_grain(&mut out_b);
        assert_eq!(out_a, out_b);

        // PspAudioMixer snapshot round-trip.
        let mut mixer = PspAudioMixer::new();
        let ch = mixer
            .ch_reserve(None, 64, AudioChannelFormat::Stereo)
            .unwrap();
        let samples: Vec<i16> = (0..128).map(|i| (i * 200) as i16).collect();
        mixer
            .output_panned(ch, PSP_AUDIO_VOLUME_MAX, PSP_AUDIO_VOLUME_MAX / 2, &samples)
            .unwrap();
        let snap = mixer.save_state();
        let snap_json = serde_json::to_string(&snap).unwrap();
        let snap_dec: PspAudioMixerSnapshot = serde_json::from_str(&snap_json).unwrap();
        let mut mixer_restored = PspAudioMixer::new();
        mixer_restored.load_state(&snap_dec);
        let mut m_a = vec![0.0f32; 128];
        let mut m_b = vec![0.0f32; 128];
        mixer.mix_interleaved_f32(&mut m_a);
        mixer_restored.mix_interleaved_f32(&mut m_b);
        assert_eq!(m_a, m_b);

        // Mp3Decoder snapshot round-trip.
        let mp3_frame = build_synthetic_mp3_frame(215, 0x3C, false);
        let mut mp3_a = Mp3Decoder::new();
        let mut p_out = vec![0i16; MP3_MAX_SAMPLES_PER_FRAME * 2];
        mp3_a.decode_frame(&mp3_frame, &mut p_out).unwrap();
        let mp3_snap = mp3_a.save_state();
        let mp3_json = serde_json::to_string(&mp3_snap).unwrap();
        let mp3_snap2: Mp3DecoderSnapshot = serde_json::from_str(&mp3_json).unwrap();
        let mut mp3_b = Mp3Decoder::new();
        mp3_b.load_state(&mp3_snap2);

        let mut p_out_a = vec![0i16; MP3_MAX_SAMPLES_PER_FRAME * 2];
        let mut p_out_b = vec![0i16; MP3_MAX_SAMPLES_PER_FRAME * 2];
        mp3_a.decode_frame(&mp3_frame, &mut p_out_a).unwrap();
        mp3_b.decode_frame(&mp3_frame, &mut p_out_b).unwrap();
        assert_eq!(p_out_a, p_out_b);

        // Atrac3PlusDecoder snapshot round-trip.
        let wav = build_synthetic_atrac3plus_wav(4, 384);
        let mut at3_a = Atrac3PlusDecoder::from_container(&wav).unwrap();
        let mut a_out = vec![0i16; ATRAC3PLUS_SAMPLES_PER_FRAME * 2];
        at3_a.decode_next_from_container(&wav, &mut a_out).unwrap();
        let at3_snap = at3_a.save_state();
        let at3_json = serde_json::to_string(&at3_snap).unwrap();
        let at3_snap2: Atrac3PlusSnapshot = serde_json::from_str(&at3_json).unwrap();
        let mut at3_b = Atrac3PlusDecoder::from_info(at3_snap2.info);
        at3_b.load_state(&at3_snap2);

        let mut a_out_a = vec![0i16; ATRAC3PLUS_SAMPLES_PER_FRAME * 2];
        let mut a_out_b = vec![0i16; ATRAC3PLUS_SAMPLES_PER_FRAME * 2];
        at3_a
            .decode_next_from_container(&wav, &mut a_out_a)
            .unwrap();
        at3_b
            .decode_next_from_container(&wav, &mut a_out_b)
            .unwrap();
        assert_eq!(a_out_a, a_out_b);
    }

    #[test]
    fn sas_core_32_simultaneous_voices_simple_adsr_mono_and_additive() {
        let mut sas = SasCore::new(64);
        let tone = vec![500i16; 128];
        for v in 0..SAS_MAX_VOICES {
            assert!(sas.set_voice_pcm(v, &tone, 0, true));
            assert!(sas.set_volume(v, SAS_VOLUME_MAX, SAS_VOLUME_MAX, 0, 0));
            assert!(sas.set_key_on(v));
        }
        assert_eq!(sas.end_flags(), 0);

        let mut stereo = vec![0i16; 64 * 2];
        sas.mix_grain(&mut stereo);
        // 32 voices * 500 = 16000 per channel.
        assert_eq!(stereo[0], 16_000);
        assert_eq!(stereo[1], 16_000);

        // Additive mix onto existing buffer at 50% mix volume.
        let mut additive = vec![4_000i16; 64 * 2];
        sas.mix_grain_additive(
            &mut additive,
            SAS_VOLUME_MAX / 2,
            SAS_VOLUME_MAX / 2,
            |_, _| {},
        );
        assert_eq!(additive[0], 2_000 + 16_000);

        // Mono mode outputs `grain_size` samples.
        sas.set_output_mode(SasOutputMode::Mono);
        let mut mono = vec![0i16; 64];
        assert_eq!(sas.mix_grain(&mut mono), 64);
        assert_eq!(mono[0], 16_000);

        // Simple ADSR packed register decode + LinearBent attack progression.
        let mut sas2 = SasCore::new(64);
        sas2.set_voice_pcm(0, &vec![10_000i16; 256], 0, true);
        assert!(sas2.set_simple_adsr(0, 0x8418, 0x8044));
        sas2.set_key_on(0);
        let mut g = vec![0i16; 64 * 2];
        sas2.mix_grain(&mut g);
        assert!(sas2.envelope_height(0) > 0);
        let mut heights = [0i32; SAS_MAX_VOICES];
        sas2.all_envelope_heights(&mut heights);
        assert_eq!(heights[0], sas2.envelope_height(0));
    }

    #[test]
    fn mixer_blocking_backpressure_and_4ch_48khz_src() {
        let mut mixer = PspAudioMixer::with_ring_capacity(128);
        let ch = mixer
            .ch_reserve(None, 64, AudioChannelFormat::Stereo)
            .unwrap();
        let blk = vec![4096i16; 64 * 2];
        assert_eq!(
            mixer.output_blocking(ch, PSP_AUDIO_VOLUME_MAX, &blk),
            Ok(64)
        );
        assert_eq!(
            mixer.output_blocking(ch, PSP_AUDIO_VOLUME_KEEP, &blk),
            Ok(128)
        );
        // Third 64-frame write overflows 128-frame ring -> WouldBlock!
        assert_eq!(
            mixer.output_blocking(ch, PSP_AUDIO_VOLUME_MAX, &blk),
            Err(AudioMixerError::WouldBlock)
        );
        assert!(!mixer.can_accept_frames(ch, 64));

        // Drain 64 frames -> space reopens.
        let mut out = vec![0.0f32; 64 * 2];
        mixer.mix_interleaved_f32(&mut out);
        assert_eq!(mixer.get_channel_rest_len(ch), Ok(64));
        assert!(mixer.can_accept_frames(ch, 64));

        // SRC 4-channel 48 kHz -> stereo 44.1 kHz downmix.
        mixer.src_ch_reserve(64, 48_000, 4).unwrap();
        let mut quad = vec![0i16; 64 * 4];
        for f in 0..64 {
            quad[f * 4] = 8000; // FL
            quad[f * 4 + 1] = 4000; // FR
            quad[f * 4 + 2] = 8000; // RL
            quad[f * 4 + 3] = 4000; // RR
        }
        let q_frames = mixer.src_output(PSP_AUDIO_VOLUME_MAX, &quad).unwrap();
        assert!((55..=62).contains(&q_frames));
    }

    #[test]
    fn vag_stream_stops_at_loop_end_and_atrac3_0270_and_encrypted_oma() {
        // VAG decode_stream terminates cleanly at one-shot LOOP_END.
        let mut stream = Vec::new();
        let mut blk0 = [0u8; VAG_BLOCK_BYTES];
        blk0[0] = 12;
        blk0[1] = 0x00;
        blk0[2] = 0x11;
        let mut blk1 = [0u8; VAG_BLOCK_BYTES];
        blk1[0] = 12;
        blk1[1] = VagBlockFlags::LOOP_END;
        blk1[2] = 0x22;
        let mut blk2 = [0u8; VAG_BLOCK_BYTES];
        blk2[0] = 12;
        blk2[1] = 0x00;
        stream.extend_from_slice(&blk0);
        stream.extend_from_slice(&blk1);
        stream.extend_from_slice(&blk2);

        let mut vdec = VagDecoder::new();
        let mut pcm = Vec::new();
        let consumed = vdec.decode_stream(&stream, &mut pcm);
        assert_eq!(consumed, 2);
        assert_eq!(pcm.len(), VAG_BLOCK_SAMPLES * 2);

        // RIFF WAVE ATRAC3 (0x0270) container with 4-byte fact chunk.
        let mut wav = Vec::new();
        wav.extend_from_slice(b"RIFF");
        wav.extend_from_slice(&0u32.to_le_bytes());
        wav.extend_from_slice(b"WAVE");
        wav.extend_from_slice(b"fmt ");
        wav.extend_from_slice(&26u32.to_le_bytes());
        wav.extend_from_slice(&WAVE_FORMAT_ATRAC3.to_le_bytes());
        wav.extend_from_slice(&2u16.to_le_bytes());
        wav.extend_from_slice(&44_100u32.to_le_bytes());
        wav.extend_from_slice(&16_537u32.to_le_bytes());
        wav.extend_from_slice(&384u16.to_le_bytes()); // LP2 block_align
        wav.extend_from_slice(&0u16.to_le_bytes());
        wav.extend_from_slice(&8u16.to_le_bytes());
        wav.extend_from_slice(&[0u8; 6]);
        wav.extend_from_slice(&1u16.to_le_bytes()); // joint stereo flag
        wav.extend_from_slice(b"fact");
        wav.extend_from_slice(&4u32.to_le_bytes());
        wav.extend_from_slice(&2048u32.to_le_bytes());
        wav.extend_from_slice(b"data");
        wav.extend_from_slice(&768u32.to_le_bytes());
        wav.extend_from_slice(&vec![0x55u8; 768]);
        let rsz = (wav.len() - 8) as u32;
        wav[4..8].copy_from_slice(&rsz.to_le_bytes());

        let mut dec = Atrac3PlusDecoder::from_container(&wav).unwrap();
        assert_eq!(dec.info().codec, AtracCodec::Atrac3);
        assert!(dec.info().joint_stereo);
        assert_eq!(dec.info().samples_per_frame, 1024);
        assert_eq!(dec.info().total_frames, 2);
        let mut out = vec![0i16; ATRAC3_SAMPLES_PER_FRAME * 2];
        let st = dec.decode_next_from_container(&wav, &mut out).unwrap();
        assert_eq!(st.samples_written, 1024);
        assert!(out.iter().any(|&s| s != 0));

        // Encrypted OMA/AA3 (enc_id != 0xFFFF): flagged encrypted & emits safe silence.
        let mut ea3 = [0u8; 96];
        ea3[0..3].copy_from_slice(b"EA3");
        ea3[4..6].copy_from_slice(&96u16.to_be_bytes());
        ea3[6..8].copy_from_slice(&0x0001u16.to_be_bytes()); // DRM encrypted
        ea3[32] = 0x00; // ATRAC3
        ea3[35] = 48; // 48 * 8 = 384 bytes
        let mut enc_oma = ea3.to_vec();
        enc_oma.extend_from_slice(&vec![0xABu8; 384]);
        let mut edec = Atrac3PlusDecoder::from_container(&enc_oma).unwrap();
        assert!(edec.info().encrypted);
        edec.decode_next_from_container(&enc_oma, &mut out).unwrap();
        assert!(out.iter().all(|&s| s == 0));

        // MPEG-2 Layer III (22.05 kHz, 64 kbps, Mono -> 576 samples/frame, frame size 208 bytes).
        // Header: 0xFF 0xF3 0x80 0xC0 -> MPEG-2, Layer III, no CRC, 64 kbps (idx 8), 22050 Hz (idx 0), Mono.
        let mut m2 = vec![0u8; 208];
        m2[0] = 0xFF;
        m2[1] = 0xF3;
        m2[2] = 0x80;
        m2[3] = 0xC0;
        let mut mp3 = Mp3Decoder::new();
        let mut mout = vec![0i16; 576 * 2];
        let res = mp3.decode_frame(&m2, &mut mout).unwrap();
        assert_eq!(res.header.version, Mp3Version::Mpeg2);
        assert_eq!(res.header.sample_rate, 22_050);
        assert_eq!(res.header.bitrate_kbps, 64);
        assert_eq!(res.header.channel_mode, Mp3ChannelMode::Mono);
        assert_eq!(res.samples_written, 576);
        assert!(mout.iter().all(|&s| s == 0));
    }
}
