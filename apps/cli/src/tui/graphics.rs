// SPDX-License-Identifier: MIT
//! 3-tier terminal graphics encoders:
//! 1. Kitty Graphics Protocol (`APC G...`, optional zlib compression)
//! 2. Sixel Graphics (`DCS ... q`, 64-color RGB quantization + RLE)
//! 3. Universal 24-bit TrueColor UTF-8 Half-Block (`▀`) Ratatui widget & ANSI fallback

use std::fmt::Write as _;

use ratatui::buffer::Buffer;
use ratatui::layout::Rect;
use ratatui::style::Color;
use ratatui::widgets::Widget;

use crate::cli::GraphicsModeArg;

/// Active terminal graphics rendering tier.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum GraphicsProtocol {
    Kitty,
    Sixel,
    HalfBlock,
}

impl GraphicsProtocol {
    pub const fn label(self) -> &'static str {
        match self {
            Self::Kitty => "Kitty",
            Self::Sixel => "Sixel",
            Self::HalfBlock => "HalfBlock",
        }
    }
}

/// Detects the best supported terminal graphics protocol from process environment variables.
pub fn detect_protocol(requested: GraphicsModeArg) -> GraphicsProtocol {
    detect_protocol_with_env(requested, |k| std::env::var(k).ok())
}

/// Pure testable environment-based graphics protocol detector.
pub fn detect_protocol_with_env<F>(requested: GraphicsModeArg, env_var: F) -> GraphicsProtocol
where
    F: Fn(&str) -> Option<String>,
{
    match requested {
        GraphicsModeArg::Kitty => return GraphicsProtocol::Kitty,
        GraphicsModeArg::Sixel => return GraphicsProtocol::Sixel,
        GraphicsModeArg::Halfblock => return GraphicsProtocol::HalfBlock,
        GraphicsModeArg::Auto => {}
    }

    // Tier 1: Kitty Graphics Protocol (Kitty, Ghostty, WezTerm).
    if env_var("KITTY_WINDOW_ID").is_some()
        || env_var("GHOSTTY_RESOURCES_DIR").is_some()
        || env_var("WEZTERM_EXECUTABLE").is_some()
    {
        return GraphicsProtocol::Kitty;
    }
    if let Some(tp) = env_var("TERM_PROGRAM") {
        let low = tp.to_ascii_lowercase();
        if low.contains("kitty") || low.contains("ghostty") || low.contains("wezterm") {
            return GraphicsProtocol::Kitty;
        }
        if low.contains("iterm") || low.contains("mintty") {
            return GraphicsProtocol::Sixel;
        }
    }
    if let Some(term) = env_var("TERM") {
        let low = term.to_ascii_lowercase();
        if low.contains("kitty") || low.contains("ghostty") {
            return GraphicsProtocol::Kitty;
        }
        if low.contains("foot") || low.contains("mlterm") || low.contains("sixel") {
            return GraphicsProtocol::Sixel;
        }
    }
    if env_var("WASMULATOR_SIXEL").as_deref() == Some("1") {
        return GraphicsProtocol::Sixel;
    }

    // Tier 3: Universal 24-bit TrueColor UTF-8 Half-Block fallback.
    GraphicsProtocol::HalfBlock
}

/// Clean-room RFC 4648 standard Base64 encoder (zero external dependencies).
pub fn base64_encode(input: &[u8]) -> String {
    const TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(input.len().div_ceil(3) * 4);
    for chunk in input.chunks(3) {
        let b0 = chunk[0] as u32;
        let b1 = chunk.get(1).copied().unwrap_or(0) as u32;
        let b2 = chunk.get(2).copied().unwrap_or(0) as u32;
        let triple = (b0 << 16) | (b1 << 8) | b2;
        out.push(TABLE[((triple >> 18) & 0x3F) as usize] as char);
        out.push(TABLE[((triple >> 12) & 0x3F) as usize] as char);
        if chunk.len() > 1 {
            out.push(TABLE[((triple >> 6) & 0x3F) as usize] as char);
        } else {
            out.push('=');
        }
        if chunk.len() > 2 {
            out.push(TABLE[(triple & 0x3F) as usize] as char);
        } else {
            out.push('=');
        }
    }
    out
}

/// Nearest-neighbor RGBA8888 resizer used to match viewport resolution for Kitty/Sixel output.
pub fn resize_rgba_nearest(rgba: &[u8], src_w: u32, src_h: u32, dst_w: u32, dst_h: u32) -> Vec<u8> {
    if src_w == 0 || src_h == 0 || dst_w == 0 || dst_h == 0 {
        return Vec::new();
    }
    if src_w == dst_w && src_h == dst_h && rgba.len() >= (src_w * src_h * 4) as usize {
        return rgba[..(src_w * src_h * 4) as usize].to_vec();
    }
    let mut out = vec![0u8; dst_w as usize * dst_h as usize * 4];
    for dy in 0..dst_h {
        let sy = ((dy as u64 * src_h as u64) / dst_h as u64).min(src_h as u64 - 1) as usize;
        for dx in 0..dst_w {
            let sx = ((dx as u64 * src_w as u64) / dst_w as u64).min(src_w as u64 - 1) as usize;
            let src_off = (sy * src_w as usize + sx) * 4;
            let dst_off = (dy as usize * dst_w as usize + dx as usize) * 4;
            if src_off + 4 <= rgba.len() {
                out[dst_off..dst_off + 4].copy_from_slice(&rgba[src_off..src_off + 4]);
            }
        }
    }
    out
}

/// Sequence clearing previously transmitted Kitty graphics placements.
pub const fn kitty_clear_sequence() -> &'static str {
    "\x1b_Ga=d,d=A,q=2\x1b\\"
}

/// Tier 1: Encodes an RGBA8888 image as chunked Kitty Graphics Protocol (`APC G...`) sequences.
///
/// When `compress` is true, zlib compression (`o=z`) via `miniz_oxide` is used whenever it
/// reduces transmitted byte count.
pub fn encode_kitty_rgba(
    rgba: &[u8],
    width: u32,
    height: u32,
    cols: u16,
    rows: u16,
    compress: bool,
) -> String {
    let expected = width as usize * height as usize * 4;
    if width == 0 || height == 0 || rgba.len() < expected {
        return String::new();
    }
    let raw = &rgba[..expected];
    let compressed_buf;
    let (payload, use_zlib) = if compress {
        compressed_buf = miniz_oxide::deflate::compress_to_vec_zlib(raw, 4);
        if compressed_buf.len() < raw.len() {
            (compressed_buf.as_slice(), true)
        } else {
            (raw, false)
        }
    } else {
        (raw, false)
    };

    let encoded = base64_encode(payload);
    let b64_bytes = encoded.as_bytes();
    const CHUNK_SIZE: usize = 4096;

    let mut out = String::with_capacity(b64_bytes.len() + 256);
    let total_chunks = b64_bytes.len().div_ceil(CHUNK_SIZE).max(1);
    for chunk_idx in 0..total_chunks {
        let start = chunk_idx * CHUNK_SIZE;
        let end = (start + CHUNK_SIZE).min(b64_bytes.len());
        let more = u8::from(chunk_idx + 1 < total_chunks);
        let chunk_str = &encoded[start..end];

        if chunk_idx == 0 {
            let zlib_opt = if use_zlib { ",o=z" } else { "" };
            let _ = write!(
                out,
                "\x1b_Ga=T,f=32,i=1,p=1,s={width},v={height},c={cols},r={rows},C=1,q=2{zlib_opt},m={more};{chunk_str}\x1b\\"
            );
        } else {
            let _ = write!(out, "\x1b_Gm={more};{chunk_str}\x1b\\");
        }
    }
    out
}

/// Quantizes an 8-bit RGB triple into a 64-color 4×4×4 uniform RGB palette index (`0..64`).
#[inline]
fn quantize_rgb444(r: u8, g: u8, b: u8) -> u8 {
    let rq = (r >> 6) & 3;
    let gq = (g >> 6) & 3;
    let bq = (b >> 6) & 3;
    (rq << 4) | (gq << 2) | bq
}

#[inline]
fn rgb444_to_pct(idx: u8) -> (u8, u8, u8) {
    const LEVELS: [u8; 4] = [0, 33, 67, 100];
    let rq = ((idx >> 4) & 3) as usize;
    let gq = ((idx >> 2) & 3) as usize;
    let bq = (idx & 3) as usize;
    (LEVELS[rq], LEVELS[gq], LEVELS[bq])
}

/// Tier 2: Clean-room Sixel Graphics (`DCS ... q`) encoder with 64-color quantization and RLE.
pub fn encode_sixel_rgba(rgba: &[u8], width: u32, height: u32) -> String {
    let w = width as usize;
    let h = height as usize;
    if w == 0 || h == 0 || rgba.len() < w * h * 4 {
        return String::new();
    }

    // Quantize pixels to palette indices 0..64 and track which palette entries are used.
    let mut indices = vec![0u8; w * h];
    let mut used = [false; 64];
    for (i, slot) in indices.iter_mut().enumerate().take(w * h) {
        let base = i * 4;
        let idx = quantize_rgb444(rgba[base], rgba[base + 1], rgba[base + 2]);
        *slot = idx;
        used[idx as usize] = true;
    }

    let mut out = String::with_capacity(w * h / 2 + 256);
    // DCS 0;1;0 q (1:1 aspect, transparent background disabled, raster attrs)
    let _ = write!(out, "\x1bP0;1;0q\"1;1;{width};{height}");

    for (idx, &is_used) in used.iter().enumerate() {
        if is_used {
            let (rp, gp, bp) = rgb444_to_pct(idx as u8);
            let _ = write!(out, "#{idx};2;{rp};{gp};{bp}");
        }
    }

    // Encode 6-pixel-tall horizontal Sixel bands.
    let mut band_masks = vec![0u8; w];
    for band_y in (0..h).step_by(6) {
        let rows_in_band = (h - band_y).min(6);
        let mut band_used = [false; 64];
        for dy in 0..rows_in_band {
            let row = &indices[(band_y + dy) * w..(band_y + dy + 1) * w];
            for &c in row {
                band_used[c as usize] = true;
            }
        }

        let mut first_color = true;
        for (color, &present) in band_used.iter().enumerate() {
            if !present {
                continue;
            }
            if !first_color {
                out.push('$'); // Graphics CR (same band, next color)
            }
            first_color = false;
            let _ = write!(out, "#{color}");

            band_masks.fill(0);
            for dy in 0..rows_in_band {
                let bit = 1u8 << dy;
                let row = &indices[(band_y + dy) * w..(band_y + dy + 1) * w];
                for x in 0..w {
                    if row[x] == color as u8 {
                        band_masks[x] |= bit;
                    }
                }
            }

            // Emit Sixel RLE (`!<count><ch>` for runs >= 4).
            let mut x = 0usize;
            while x < w {
                let m = band_masks[x];
                let mut run = 1usize;
                while x + run < w && band_masks[x + run] == m {
                    run += 1;
                }
                let ch = (m + 63) as char;
                if run >= 4 {
                    let _ = write!(out, "!{run}{ch}");
                } else {
                    for _ in 0..run {
                        out.push(ch);
                    }
                }
                x += run;
            }
        }

        if band_y + 6 < h {
            out.push('-'); // Graphics LF (next 6-row band)
        }
    }

    out.push_str("\x1b\\"); // String Terminator (ST)
    out
}

/// Computes an aspect-preserving centered destination cell rectangle inside `area`, accounting
/// for each terminal cell displaying 2 vertical pixels (`▀` half-block).
pub fn fit_halfblock_rect(area: Rect, src_w: u32, src_h: u32) -> Rect {
    if area.width == 0 || area.height == 0 || src_w == 0 || src_h == 0 {
        return Rect::new(area.x, area.y, 0, 0);
    }
    let avail_px_w = area.width as f64;
    let avail_px_h = (area.height as f64) * 2.0;
    let scale = (avail_px_w / src_w as f64).min(avail_px_h / src_h as f64);
    let dst_w = ((src_w as f64 * scale).round() as u16).clamp(1, area.width);
    let dst_h_rows = (((src_h as f64 * scale) / 2.0).round() as u16).clamp(1, area.height);
    let ox = area.x + (area.width.saturating_sub(dst_w)) / 2;
    let oy = area.y + (area.height.saturating_sub(dst_h_rows)) / 2;
    Rect::new(ox, oy, dst_w, dst_h_rows)
}

/// Tier 3: Universal 24-bit TrueColor UTF-8 Half-Block (`▀`) Ratatui viewport widget.
pub struct HalfBlockViewport<'a> {
    pub rgba: &'a [u8],
    pub width: u32,
    pub height: u32,
}

impl<'a> HalfBlockViewport<'a> {
    pub fn new(rgba: &'a [u8], width: u32, height: u32) -> Self {
        Self {
            rgba,
            width,
            height,
        }
    }

    #[inline]
    fn sample_rgb(&self, sx: usize, sy: usize) -> (u8, u8, u8) {
        let off = (sy * self.width as usize + sx) * 4;
        if off + 3 <= self.rgba.len() {
            (self.rgba[off], self.rgba[off + 1], self.rgba[off + 2])
        } else {
            (0, 0, 0)
        }
    }
}

impl Widget for HalfBlockViewport<'_> {
    fn render(self, area: Rect, buf: &mut Buffer) {
        if area.width == 0
            || area.height == 0
            || self.width == 0
            || self.height == 0
            || self.rgba.len() < (self.width as usize * self.height as usize * 4)
        {
            return;
        }
        let target = fit_halfblock_rect(area, self.width, self.height);
        let dst_px_w = target.width as usize;
        let dst_px_h = (target.height as usize) * 2;
        if dst_px_w == 0 || dst_px_h == 0 {
            return;
        }

        for row in 0..target.height as usize {
            let py_top = row * 2;
            let py_bot = py_top + 1;
            let sy_top = ((py_top * self.height as usize) / dst_px_h).min(self.height as usize - 1);
            let sy_bot = ((py_bot * self.height as usize) / dst_px_h).min(self.height as usize - 1);

            for col in 0..target.width as usize {
                let sx = ((col * self.width as usize) / dst_px_w).min(self.width as usize - 1);
                let (tr, tg, tb) = self.sample_rgb(sx, sy_top);
                let (br, bg, bb) = self.sample_rgb(sx, sy_bot);

                if let Some(cell) = buf.cell_mut((target.x + col as u16, target.y + row as u16)) {
                    cell.set_char('▀')
                        .set_fg(Color::Rgb(tr, tg, tb))
                        .set_bg(Color::Rgb(br, bg, bb));
                }
            }
        }
    }
}

/// Standalone 24-bit ANSI TrueColor Half-Block (`▀`) encoder for direct terminal / test output.
pub fn render_halfblock_ansi(rgba: &[u8], width: u32, height: u32, cols: u16, rows: u16) -> String {
    if width == 0 || height == 0 || cols == 0 || rows == 0 {
        return String::new();
    }
    let dst_px_w = cols as usize;
    let dst_px_h = (rows as usize) * 2;
    let mut out = String::with_capacity(dst_px_w * rows as usize * 24);
    for row in 0..rows as usize {
        let sy_top = (((row * 2) * height as usize) / dst_px_h).min(height as usize - 1);
        let sy_bot = (((row * 2 + 1) * height as usize) / dst_px_h).min(height as usize - 1);
        for col in 0..dst_px_w {
            let sx = ((col * width as usize) / dst_px_w).min(width as usize - 1);
            let ot = (sy_top * width as usize + sx) * 4;
            let ob = (sy_bot * width as usize + sx) * 4;
            let (tr, tg, tb) = (rgba[ot], rgba[ot + 1], rgba[ot + 2]);
            let (br, bg, bb) = (rgba[ob], rgba[ob + 1], rgba[ob + 2]);
            let _ = write!(out, "\x1b[38;2;{tr};{tg};{tb};48;2;{br};{bg};{bb}m▀");
        }
        out.push_str("\x1b[0m\n");
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn detects_kitty_sixel_and_halfblock_tiers() {
        assert_eq!(
            detect_protocol_with_env(GraphicsModeArg::Auto, |k| {
                (k == "KITTY_WINDOW_ID").then(|| String::from("1"))
            }),
            GraphicsProtocol::Kitty
        );
        assert_eq!(
            detect_protocol_with_env(GraphicsModeArg::Auto, |k| {
                (k == "TERM").then(|| String::from("foot"))
            }),
            GraphicsProtocol::Sixel
        );
        assert_eq!(
            detect_protocol_with_env(GraphicsModeArg::Auto, |_| None),
            GraphicsProtocol::HalfBlock
        );
        assert_eq!(
            detect_protocol_with_env(GraphicsModeArg::Kitty, |_| None),
            GraphicsProtocol::Kitty
        );
    }

    #[test]
    fn base64_rfc4648_vectors() {
        assert_eq!(base64_encode(b""), "");
        assert_eq!(base64_encode(b"f"), "Zg==");
        assert_eq!(base64_encode(b"fo"), "Zm8=");
        assert_eq!(base64_encode(b"foo"), "Zm9v");
        assert_eq!(base64_encode(b"foobar"), "Zm9vYmFy");
    }

    #[test]
    fn kitty_encoder_produces_valid_apc_chunks() {
        let rgba = vec![0xAAu8; 16 * 16 * 4];
        let raw_seq = encode_kitty_rgba(&rgba, 16, 16, 16, 8, false);
        assert!(raw_seq.starts_with("\x1b_Ga=T,f=32,i=1,p=1,s=16,v=16,c=16,r=8,C=1,q=2,m="));
        assert!(raw_seq.contains(",i=1,p=1,"));
        assert!(raw_seq.ends_with("\x1b\\"));

        let zlib_seq = encode_kitty_rgba(&rgba, 16, 16, 16, 8, true);
        assert!(zlib_seq.contains(",i=1,p=1,"));
        assert!(zlib_seq.contains(",o=z,"));
        assert!(zlib_seq.len() < raw_seq.len());

        assert_eq!(kitty_clear_sequence(), "\x1b_Ga=d,d=A,q=2\x1b\\");
    }

    #[test]
    fn sixel_encoder_produces_valid_dcs_palette_rle_and_st() {
        let mut rgba = vec![0u8; 8 * 12 * 4];
        for i in 0..(8 * 12) {
            if i < 48 {
                rgba[i * 4] = 255;
            } else {
                rgba[i * 4 + 2] = 255;
            }
            rgba[i * 4 + 3] = 255;
        }
        let sixel = encode_sixel_rgba(&rgba, 8, 12);
        assert!(sixel.starts_with("\x1bP0;1;0q\"1;1;8;12"));
        assert!(sixel.contains(";2;100;0;0"));
        assert!(sixel.contains(";2;0;0;100"));
        assert!(sixel.contains("!8~")); // 8 pixels wide, all 6 rows set = 0x3F + 63 = '~'
        assert!(sixel.contains('-')); // 2 bands separated by graphics newline
        assert!(sixel.ends_with("\x1b\\"));
    }

    #[test]
    fn halfblock_widget_and_ansi_render_truecolor_cells() {
        // 2x2 image: top row red, bottom row blue.
        let rgba = vec![
            255, 0, 0, 255, 255, 0, 0, 255, 0, 0, 255, 255, 0, 0, 255, 255,
        ];
        let mut buf = Buffer::empty(Rect::new(0, 0, 2, 1));
        HalfBlockViewport::new(&rgba, 2, 2).render(Rect::new(0, 0, 2, 1), &mut buf);
        let cell = buf.cell((0, 0)).unwrap();
        assert_eq!(cell.symbol(), "▀");
        assert_eq!(cell.fg, Color::Rgb(255, 0, 0));
        assert_eq!(cell.bg, Color::Rgb(0, 0, 255));

        let ansi = render_halfblock_ansi(&rgba, 2, 2, 2, 1);
        assert!(ansi.contains("\x1b[38;2;255;0;0;48;2;0;0;255m▀"));
    }
}
