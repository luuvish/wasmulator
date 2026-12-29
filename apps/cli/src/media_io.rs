// SPDX-License-Identifier: MIT
//! Clean-room PNG and WAV encoders/decoders for headless dumps and oracle comparison.

use std::fs::{self, File};
use std::io::{BufWriter, Cursor, Read, Write};
use std::path::Path;

use wasmulator_core_api::{OwnedFramebuffer, PixelFormat};
use wasmulator_runtime_common::xxhash64;

use crate::error::CliError;

/// Tightly packed RGBA8888 image in row-major `[R, G, B, A]` byte order.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RgbaImage {
    pub width: u32,
    pub height: u32,
    pub pixels: Vec<u8>,
}

impl RgbaImage {
    pub fn new(width: u32, height: u32, pixels: Vec<u8>) -> Result<Self, CliError> {
        let expected = width as usize * height as usize * 4;
        if pixels.len() != expected {
            return Err(CliError::MediaCodec(format!(
                "RGBA pixel buffer length mismatch: expected {expected} ({width}x{height}x4), got {}",
                pixels.len()
            )));
        }
        Ok(Self {
            width,
            height,
            pixels,
        })
    }
}

/// Converts a raw framebuffer slice (`Rgba8888` or `Rgb565`, possibly strided) into packed RGBA8888.
pub fn surface_to_rgba(
    pixels: &[u8],
    width: u16,
    height: u16,
    stride_bytes: u32,
    format: PixelFormat,
) -> Result<RgbaImage, CliError> {
    let w = width as usize;
    let h = height as usize;
    let stride = stride_bytes as usize;
    let row_bytes = w * format.bytes_per_pixel();
    if stride < row_bytes {
        return Err(CliError::MediaCodec(format!(
            "invalid stride {stride} < row_bytes {row_bytes}"
        )));
    }
    if h > 0 && (h - 1) * stride + row_bytes > pixels.len() {
        return Err(CliError::MediaCodec(format!(
            "pixel slice too small for {width}x{height} stride={stride_bytes} (len={})",
            pixels.len()
        )));
    }

    let mut out = vec![0u8; w * h * 4];
    match format {
        PixelFormat::Rgba8888 => {
            for y in 0..h {
                let src = &pixels[y * stride..y * stride + w * 4];
                let dst = &mut out[y * w * 4..(y + 1) * w * 4];
                dst.copy_from_slice(src);
            }
        }
        PixelFormat::Rgb565 => {
            for y in 0..h {
                let src_row = &pixels[y * stride..y * stride + w * 2];
                let dst_row = &mut out[y * w * 4..(y + 1) * w * 4];
                for x in 0..w {
                    let v = u16::from_le_bytes([src_row[x * 2], src_row[x * 2 + 1]]);
                    let r5 = ((v >> 11) & 0x1F) as u8;
                    let g6 = ((v >> 5) & 0x3F) as u8;
                    let b5 = (v & 0x1F) as u8;
                    let dst = &mut dst_row[x * 4..x * 4 + 4];
                    dst[0] = (r5 << 3) | (r5 >> 2);
                    dst[1] = (g6 << 2) | (g6 >> 4);
                    dst[2] = (b5 << 3) | (b5 >> 2);
                    dst[3] = 0xFF;
                }
            }
        }
    }

    Ok(RgbaImage {
        width: width as u32,
        height: height as u32,
        pixels: out,
    })
}

/// Composites two RGBA8888 surfaces (Display 0 + Display 1, e.g. NDS Top & Bottom `256×192`)
/// into a single image either vertically stacked (`256×384`) or side-by-side (`512×192`).
pub fn composite_dual_rgba(top: &RgbaImage, bottom: &RgbaImage, side_by_side: bool) -> RgbaImage {
    if side_by_side {
        let width = top.width.saturating_add(bottom.width);
        let height = top.height.max(bottom.height);
        let mut pixels = vec![0u8; width as usize * height as usize * 4];
        let top_row_bytes = top.width as usize * 4;
        let bot_row_bytes = bottom.width as usize * 4;
        let dst_stride = width as usize * 4;

        for y in 0..top.height as usize {
            let src = &top.pixels[y * top_row_bytes..(y + 1) * top_row_bytes];
            let dst = &mut pixels[y * dst_stride..y * dst_stride + top_row_bytes];
            dst.copy_from_slice(src);
        }
        for y in 0..bottom.height as usize {
            let src = &bottom.pixels[y * bot_row_bytes..(y + 1) * bot_row_bytes];
            let dst_off = y * dst_stride + top_row_bytes;
            pixels[dst_off..dst_off + bot_row_bytes].copy_from_slice(src);
        }
        RgbaImage {
            width,
            height,
            pixels,
        }
    } else {
        let width = top.width.max(bottom.width);
        let height = top.height.saturating_add(bottom.height);
        let mut pixels = vec![0u8; width as usize * height as usize * 4];
        let top_row_bytes = top.width as usize * 4;
        let bot_row_bytes = bottom.width as usize * 4;
        let dst_stride = width as usize * 4;
        let top_x_off = ((width - top.width) / 2) as usize * 4;
        let bot_x_off = ((width - bottom.width) / 2) as usize * 4;

        for y in 0..top.height as usize {
            let src = &top.pixels[y * top_row_bytes..(y + 1) * top_row_bytes];
            let dst_off = y * dst_stride + top_x_off;
            pixels[dst_off..dst_off + top_row_bytes].copy_from_slice(src);
        }
        for y in 0..bottom.height as usize {
            let src = &bottom.pixels[y * bot_row_bytes..(y + 1) * bot_row_bytes];
            let dst_off = (top.height as usize + y) * dst_stride + bot_x_off;
            pixels[dst_off..dst_off + bot_row_bytes].copy_from_slice(src);
        }
        RgbaImage {
            width,
            height,
            pixels,
        }
    }
}

/// Converts all presented display surfaces in `fb` to a single RGBA8888 image.
///
/// Single-screen systems return Display 0 directly; dual-screen systems (e.g. NDS) composite
/// Display 0 + Display 1 according to `side_by_side` (`false` = stacked `256×384`, `true` = `512×192`).
pub fn framebuffer_to_rgba(
    fb: &OwnedFramebuffer,
    side_by_side: bool,
) -> Result<Option<RgbaImage>, CliError> {
    let (Some(m0), Some(px0)) = (fb.meta(0), fb.presented_pixels(0)) else {
        return Ok(None);
    };
    let img0 = surface_to_rgba(px0, m0.width, m0.height, m0.stride_bytes, m0.format)?;
    if let (Some(m1), Some(px1)) = (fb.meta(1), fb.presented_pixels(1)) {
        if m1.width > 0 && m1.height > 0 && !px1.is_empty() {
            let img1 = surface_to_rgba(px1, m1.width, m1.height, m1.stride_bytes, m1.format)?;
            return Ok(Some(composite_dual_rgba(&img0, &img1, side_by_side)));
        }
    }
    Ok(Some(img0))
}

/// Computes a deterministic `xxHash64` over all presented displays in `fb`.
///
/// For single-screen systems (`display 1` absent), returns `xxhash64(display0, 0)` directly
/// to preserve 100% hash parity with existing NES/MSX/SNES golden hashes.
/// For dual-screen systems (Display 0 + Display 1), deterministically combines both displays.
pub fn hash_framebuffer(fb: &OwnedFramebuffer) -> Option<u64> {
    let px0 = fb.presented_pixels(0)?;
    let h0 = xxhash64(px0, 0);
    if let Some(px1) = fb.presented_pixels(1).filter(|p| !p.is_empty()) {
        let h1 = xxhash64(px1, 0);
        let mut combined = [0u8; 16];
        combined[0..8].copy_from_slice(&h0.to_le_bytes());
        combined[8..16].copy_from_slice(&h1.to_le_bytes());
        Some(xxhash64(&combined, 0))
    } else {
        Some(h0)
    }
}

/// Encodes tightly packed RGBA8888 pixels into an in-memory PNG byte buffer.
pub fn encode_rgba_png_bytes(width: u32, height: u32, rgba: &[u8]) -> Result<Vec<u8>, CliError> {
    let expected = width as usize * height as usize * 4;
    if rgba.len() != expected {
        return Err(CliError::MediaCodec(format!(
            "PNG encode buffer mismatch: expected {expected}, got {}",
            rgba.len()
        )));
    }
    let mut out = Vec::new();
    {
        let mut encoder = png::Encoder::new(&mut out, width, height);
        encoder.set_color(png::ColorType::Rgba);
        encoder.set_depth(png::BitDepth::Eight);
        let mut writer = encoder
            .write_header()
            .map_err(|e| CliError::MediaCodec(format!("PNG header write failed: {e}")))?;
        writer
            .write_image_data(rgba)
            .map_err(|e| CliError::MediaCodec(format!("PNG image write failed: {e}")))?;
    }
    Ok(out)
}

/// Writes tightly packed RGBA8888 pixels as a standard 8-bit RGBA PNG file.
pub fn write_rgba_png(path: &Path, width: u32, height: u32, rgba: &[u8]) -> Result<(), CliError> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)?;
        }
    }
    let bytes = encode_rgba_png_bytes(width, height, rgba)?;
    let file = File::create(path)?;
    let mut writer = BufWriter::new(file);
    writer.write_all(&bytes)?;
    writer.flush()?;
    Ok(())
}

/// Decodes a PNG byte buffer (RGB, RGBA, Grayscale, GrayscaleAlpha, or Indexed) into RGBA8888.
pub fn decode_rgba_png_bytes(bytes: &[u8]) -> Result<RgbaImage, CliError> {
    let mut decoder = png::Decoder::new(Cursor::new(bytes));
    decoder.set_transformations(png::Transformations::EXPAND | png::Transformations::STRIP_16);
    let mut reader = decoder
        .read_info()
        .map_err(|e| CliError::MediaCodec(format!("PNG decode header failed: {e}")))?;
    let mut raw = vec![0u8; reader.output_buffer_size()];
    let info = reader
        .next_frame(&mut raw)
        .map_err(|e| CliError::MediaCodec(format!("PNG decode frame failed: {e}")))?;
    let slice = &raw[..info.buffer_size()];

    let pixel_count = info.width as usize * info.height as usize;
    let pixels = match info.color_type {
        png::ColorType::Rgba => {
            if slice.len() < pixel_count * 4 {
                return Err(CliError::MediaCodec(String::from("truncated RGBA PNG")));
            }
            slice[..pixel_count * 4].to_vec()
        }
        png::ColorType::Rgb => {
            if slice.len() < pixel_count * 3 {
                return Err(CliError::MediaCodec(String::from("truncated RGB PNG")));
            }
            let mut out = Vec::with_capacity(pixel_count * 4);
            for rgb in slice[..pixel_count * 3].chunks_exact(3) {
                out.extend_from_slice(&[rgb[0], rgb[1], rgb[2], 0xFF]);
            }
            out
        }
        png::ColorType::Grayscale => {
            if slice.len() < pixel_count {
                return Err(CliError::MediaCodec(String::from(
                    "truncated Grayscale PNG",
                )));
            }
            let mut out = Vec::with_capacity(pixel_count * 4);
            for &g in &slice[..pixel_count] {
                out.extend_from_slice(&[g, g, g, 0xFF]);
            }
            out
        }
        png::ColorType::GrayscaleAlpha => {
            if slice.len() < pixel_count * 2 {
                return Err(CliError::MediaCodec(String::from(
                    "truncated GrayscaleAlpha PNG",
                )));
            }
            let mut out = Vec::with_capacity(pixel_count * 4);
            for ga in slice[..pixel_count * 2].chunks_exact(2) {
                out.extend_from_slice(&[ga[0], ga[0], ga[0], ga[1]]);
            }
            out
        }
        png::ColorType::Indexed => {
            return Err(CliError::MediaCodec(String::from(
                "unexpected unexpanded indexed PNG",
            )));
        }
    };

    Ok(RgbaImage {
        width: info.width,
        height: info.height,
        pixels,
    })
}

/// Reads and decodes a PNG file into tightly packed RGBA8888.
pub fn read_rgba_png(path: &Path) -> Result<RgbaImage, CliError> {
    let bytes = fs::read(path)?;
    decode_rgba_png_bytes(&bytes)
}

/// Decoded interleaved floating-point PCM audio buffer in `[-1.0, 1.0]`.
#[derive(Clone, Debug, PartialEq)]
pub struct WavAudio {
    pub sample_rate_hz: u32,
    pub channels: u16,
    /// Interleaved samples (`[L0, R0, L1, R1, ...]` when stereo).
    pub samples: Vec<f32>,
}

impl WavAudio {
    pub fn frame_count(&self) -> usize {
        if self.channels == 0 {
            0
        } else {
            self.samples.len() / self.channels as usize
        }
    }

    /// Returns a mono mixdown (`len == frame_count()`).
    pub fn to_mono(&self) -> Vec<f32> {
        let ch = self.channels as usize;
        if ch == 0 {
            return Vec::new();
        }
        if ch == 1 {
            return self.samples.clone();
        }
        let inv = 1.0 / ch as f32;
        self.samples
            .chunks_exact(ch)
            .map(|frame| frame.iter().sum::<f32>() * inv)
            .collect()
    }
}

/// Encodes interleaved stereo `f32` samples as a standard 16-bit PCM RIFF/WAVE byte buffer.
pub fn encode_wav_stereo_pcm16_bytes(
    sample_rate_hz: u32,
    interleaved_stereo_f32: &[f32],
) -> Result<Vec<u8>, CliError> {
    let aligned_samples = interleaved_stereo_f32.len() & !1;
    let num_channels: u16 = 2;
    let bits_per_sample: u16 = 16;
    let block_align: u16 = num_channels * (bits_per_sample / 8);
    let byte_rate: u32 = sample_rate_hz.saturating_mul(block_align as u32);
    let data_bytes: u32 = u32::try_from(aligned_samples * 2).map_err(|_| {
        CliError::MediaCodec(String::from("WAV audio buffer exceeds 4 GiB RIFF limit"))
    })?;
    let riff_size: u32 = 36u32
        .checked_add(data_bytes)
        .ok_or_else(|| CliError::MediaCodec(String::from("WAV RIFF size overflow")))?;

    let mut out = Vec::with_capacity(44 + data_bytes as usize);
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&riff_size.to_le_bytes());
    out.extend_from_slice(b"WAVE");

    // `fmt ` chunk (PCM format = 1)
    out.extend_from_slice(b"fmt ");
    out.extend_from_slice(&16u32.to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes());
    out.extend_from_slice(&num_channels.to_le_bytes());
    out.extend_from_slice(&sample_rate_hz.to_le_bytes());
    out.extend_from_slice(&byte_rate.to_le_bytes());
    out.extend_from_slice(&block_align.to_le_bytes());
    out.extend_from_slice(&bits_per_sample.to_le_bytes());

    // `data` chunk
    out.extend_from_slice(b"data");
    out.extend_from_slice(&data_bytes.to_le_bytes());

    for &sample in &interleaved_stereo_f32[..aligned_samples] {
        let clamped = if sample.is_finite() {
            sample.clamp(-1.0, 1.0)
        } else {
            0.0
        };
        let scaled = (clamped * 32767.0).round() as i16;
        out.extend_from_slice(&scaled.to_le_bytes());
    }

    Ok(out)
}

/// Writes interleaved stereo `f32` audio samples as a 16-bit PCM WAV file.
pub fn write_wav_stereo_pcm16(
    path: &Path,
    sample_rate_hz: u32,
    interleaved_stereo_f32: &[f32],
) -> Result<(), CliError> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)?;
        }
    }
    let bytes = encode_wav_stereo_pcm16_bytes(sample_rate_hz, interleaved_stereo_f32)?;
    let mut file = BufWriter::new(File::create(path)?);
    file.write_all(&bytes)?;
    file.flush()?;
    Ok(())
}

/// Decodes a RIFF/WAVE file (PCM 8/16/24/32-bit or IEEE 32-bit float) into normalized `f32`.
pub fn decode_wav_bytes(bytes: &[u8]) -> Result<WavAudio, CliError> {
    if bytes.len() < 12 || &bytes[0..4] != b"RIFF" || &bytes[8..12] != b"WAVE" {
        return Err(CliError::MediaCodec(String::from(
            "invalid RIFF/WAVE header",
        )));
    }

    let mut cursor = 12usize;
    let mut audio_format: Option<u16> = None;
    let mut channels: u16 = 0;
    let mut sample_rate_hz: u32 = 0;
    let mut bits_per_sample: u16 = 0;
    let mut raw_data: Option<&[u8]> = None;

    while cursor + 8 <= bytes.len() {
        let chunk_id = &bytes[cursor..cursor + 4];
        let chunk_size = u32::from_le_bytes([
            bytes[cursor + 4],
            bytes[cursor + 5],
            bytes[cursor + 6],
            bytes[cursor + 7],
        ]) as usize;
        let payload_start = cursor + 8;
        let payload_end = payload_start.saturating_add(chunk_size).min(bytes.len());
        let payload = &bytes[payload_start..payload_end];

        if chunk_id == b"fmt " {
            if payload.len() < 16 {
                return Err(CliError::MediaCodec(String::from(
                    "truncated WAV fmt chunk",
                )));
            }
            let mut fmt_tag = u16::from_le_bytes([payload[0], payload[1]]);
            channels = u16::from_le_bytes([payload[2], payload[3]]);
            sample_rate_hz = u32::from_le_bytes([payload[4], payload[5], payload[6], payload[7]]);
            bits_per_sample = u16::from_le_bytes([payload[14], payload[15]]);
            // WAVE_FORMAT_EXTENSIBLE (0xFFFE): read SubFormat first u16 tag.
            if fmt_tag == 0xFFFE && payload.len() >= 26 {
                fmt_tag = u16::from_le_bytes([payload[24], payload[25]]);
            }
            audio_format = Some(fmt_tag);
        } else if chunk_id == b"data" {
            raw_data = Some(payload);
        }

        // RIFF chunks are padded to even byte boundaries.
        let padded = chunk_size + (chunk_size & 1);
        cursor = payload_start.saturating_add(padded);
    }

    let fmt_tag =
        audio_format.ok_or_else(|| CliError::MediaCodec(String::from("WAV missing fmt chunk")))?;
    let data =
        raw_data.ok_or_else(|| CliError::MediaCodec(String::from("WAV missing data chunk")))?;
    if channels == 0 || sample_rate_hz == 0 {
        return Err(CliError::MediaCodec(String::from(
            "WAV has zero channels or sample rate",
        )));
    }

    let samples = match (fmt_tag, bits_per_sample) {
        (1, 8) => data
            .iter()
            .map(|&b| ((b as f32) - 128.0) / 128.0)
            .collect::<Vec<f32>>(),
        (1, 16) => data
            .chunks_exact(2)
            .map(|c| i16::from_le_bytes([c[0], c[1]]) as f32 / 32768.0)
            .collect::<Vec<f32>>(),
        (1, 24) => data
            .chunks_exact(3)
            .map(|c| {
                let sign = if (c[2] & 0x80) != 0 { 0xFF } else { 0x00 };
                let v = i32::from_le_bytes([c[0], c[1], c[2], sign]);
                v as f32 / 8_388_608.0
            })
            .collect::<Vec<f32>>(),
        (1, 32) => data
            .chunks_exact(4)
            .map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]) as f32 / 2_147_483_648.0)
            .collect::<Vec<f32>>(),
        (3, 32) => data
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect::<Vec<f32>>(),
        _ => {
            return Err(CliError::MediaCodec(format!(
                "unsupported WAV format tag {fmt_tag} with {bits_per_sample}-bit depth"
            )));
        }
    };

    Ok(WavAudio {
        sample_rate_hz,
        channels,
        samples,
    })
}

/// Reads and decodes a RIFF/WAVE file from disk.
pub fn read_wav(path: &Path) -> Result<WavAudio, CliError> {
    let mut file = File::open(path)?;
    let mut bytes = Vec::new();
    file.read_to_end(&mut bytes)?;
    decode_wav_bytes(&bytes)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn png_rgba_encode_decode_round_trip() {
        let rgba = vec![
            255, 0, 0, 255, 0, 255, 0, 255, 0, 0, 255, 255, 128, 64, 32, 200,
        ];
        let encoded = encode_rgba_png_bytes(2, 2, &rgba).unwrap();
        let decoded = decode_rgba_png_bytes(&encoded).unwrap();
        assert_eq!(decoded.width, 2);
        assert_eq!(decoded.height, 2);
        assert_eq!(decoded.pixels, rgba);
    }

    #[test]
    fn rgb565_surface_conversion_expands_channels() {
        // Pure red (0xF800) and pure green (0x07E0)
        let mut raw = Vec::new();
        raw.extend_from_slice(&0xF800u16.to_le_bytes());
        raw.extend_from_slice(&0x07E0u16.to_le_bytes());
        let img = surface_to_rgba(&raw, 2, 1, 4, PixelFormat::Rgb565).unwrap();
        assert_eq!(img.pixels, vec![255, 0, 0, 255, 0, 255, 0, 255]);
    }

    #[test]
    fn wav_pcm16_encode_decode_round_trip() {
        let input = vec![0.0f32, 0.5, -0.5, 0.99, -0.99, 0.25];
        let encoded = encode_wav_stereo_pcm16_bytes(48_000, &input).unwrap();
        let decoded = decode_wav_bytes(&encoded).unwrap();
        assert_eq!(decoded.sample_rate_hz, 48_000);
        assert_eq!(decoded.channels, 2);
        assert_eq!(decoded.samples.len(), input.len());
        for (a, b) in input.iter().zip(decoded.samples.iter()) {
            assert!((a - b).abs() < 1e-3, "expected ~{a}, got {b}");
        }
    }

    #[test]
    fn composite_dual_rgba_and_hash_framebuffer_handle_single_and_dual() {
        use wasmulator_core_api::{InterlaceField, VideoSink};

        let top = RgbaImage::new(2, 2, [255, 0, 0, 255].repeat(4)).unwrap();
        let bot = RgbaImage::new(2, 2, [0, 255, 0, 255].repeat(4)).unwrap();

        let stacked = composite_dual_rgba(&top, &bot, false);
        assert_eq!((stacked.width, stacked.height), (2, 4));
        assert_eq!(&stacked.pixels[0..4], &[255, 0, 0, 255]);
        assert_eq!(&stacked.pixels[16..20], &[0, 255, 0, 255]);

        let sbs = composite_dual_rgba(&top, &bot, true);
        assert_eq!((sbs.width, sbs.height), (4, 2));
        assert_eq!(&sbs.pixels[0..4], &[255, 0, 0, 255]);
        assert_eq!(&sbs.pixels[8..12], &[0, 255, 0, 255]);

        // Dual OwnedFramebuffer hashes both displays and changes when display 1 changes.
        let mut fb = OwnedFramebuffer::new_dual((2, 2), (2, 2));
        fb.begin_frame();
        if let Some(s0) = fb.surface_mut(0, 2, 2, PixelFormat::Rgba8888) {
            s0.pixels.copy_from_slice(&top.pixels);
        }
        fb.present(0, 2, 2, PixelFormat::Rgba8888, InterlaceField::Progressive);
        let h_single = hash_framebuffer(&fb).unwrap();
        assert_eq!(h_single, xxhash64(&top.pixels, 0));

        if let Some(s1) = fb.surface_mut(1, 2, 2, PixelFormat::Rgba8888) {
            s1.pixels.copy_from_slice(&bot.pixels);
        }
        fb.present(1, 2, 2, PixelFormat::Rgba8888, InterlaceField::Progressive);
        let h_dual = hash_framebuffer(&fb).unwrap();
        assert_ne!(h_dual, h_single);

        let comp = framebuffer_to_rgba(&fb, false).unwrap().unwrap();
        assert_eq!(comp, stacked);
    }
}
