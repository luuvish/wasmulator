// SPDX-License-Identifier: MIT
//! Clean-room SNES DSP-3 strategy/game-logic coprocessor HLE + optional BYO uPD77C25 LLE.
//!
//! Implements the documented 16-bit word-oriented DSP-3 command set:
//! - `0x02`: Coordinate / Isometric Board Transform
//! - `0x06`: Tile / Overlay Bitplane Processing
//! - `0x07`: Bit-Stream Unpacking / Path Bit Extractor
//! - `0x0C`: Shortest-Path Board Search (BFS / Dijkstra)
//! - `0x0E`: RLE / Bit-Stream Tile Decompression
//! - `0x10`: Packed Bitmap -> SNES 2bpp Bitplane Conversion
//! - `0x18`: Board Map / State Load
//! - `0x1E`: State / Workspace Reset & Init
//! - `0x38`: Movement Range / Reachability Flood-Fill
//! - `0x3E`: Status / Diagnostic / Workspace Readback

use crate::serde_arrays;
use crate::upd77c25::{FirmwareError, Upd77c25};
use alloc::boxed::Box;
use alloc::collections::VecDeque;
use alloc::vec;
use alloc::vec::Vec;
use serde::{Deserialize, Serialize};
use wasmulator_core_api::RegisterEntry;

/// Internal board dimensions supported by DSP-3 pathfinding workspace (max 16×16 = 256 cells).
const MAX_BOARD_CELLS: usize = 256;

#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
enum Dsp3Phase {
    #[default]
    WaitingCommand,
    ReadingInputs,
    WritingOutputs,
}

/// Clean-room SNES DSP-3 coprocessor.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Dsp3 {
    phase: Dsp3Phase,
    command: u16,
    high_byte: bool,
    low_latch: u8,
    in_expected: usize,
    /// When `true`, input stream terminates on sentinel word `0xFFFF`.
    in_until_sentinel: bool,
    in_words: Vec<u16>,
    out_words: Vec<u16>,
    out_pos: usize,

    // Persistent DSP-3 board/game-logic workspace state
    board_width: u16,
    board_height: u16,
    origin_x: i16,
    origin_y: i16,
    /// Movement cost per board cell (`0xFF` = impassable obstacle).
    #[serde(with = "serde_arrays")]
    cost_map: [u8; MAX_BOARD_CELLS],
    /// Bit-stream accumulator & remaining bits for `0x07`.
    bit_stream: u32,
    bit_count: u8,
    /// Last command status word.
    status_word: u16,

    /// Optional Bring-Your-Own NEC uPD77C25 LLE core.
    lle: Option<Box<Upd77c25>>,
}

impl Default for Dsp3 {
    fn default() -> Self {
        Self::new()
    }
}

impl Dsp3 {
    /// Creates a new DSP-3 coprocessor in clean-room HLE mode.
    pub fn new() -> Self {
        Self {
            phase: Dsp3Phase::WaitingCommand,
            command: 0,
            high_byte: false,
            low_latch: 0,
            in_expected: 0,
            in_until_sentinel: false,
            in_words: Vec::new(),
            out_words: Vec::new(),
            out_pos: 0,
            board_width: 16,
            board_height: 16,
            origin_x: 0,
            origin_y: 0,
            cost_map: [1; MAX_BOARD_CELLS],
            bit_stream: 0,
            bit_count: 0,
            status_word: 0,
            lle: None,
        }
    }

    /// Resets DSP-3 state (and attached LLE core if present).
    pub fn reset(&mut self) {
        self.phase = Dsp3Phase::WaitingCommand;
        self.command = 0;
        self.high_byte = false;
        self.low_latch = 0;
        self.in_expected = 0;
        self.in_until_sentinel = false;
        self.in_words.clear();
        self.out_words.clear();
        self.out_pos = 0;
        self.board_width = 16;
        self.board_height = 16;
        self.origin_x = 0;
        self.origin_y = 0;
        self.cost_map.fill(1);
        self.bit_stream = 0;
        self.bit_count = 0;
        self.status_word = 0;
        if let Some(lle) = &mut self.lle {
            lle.reset();
        }
    }

    /// Attaches a user-supplied 8 KiB uPD77C25 firmware blob for LLE execution.
    pub fn attach_firmware(&mut self, rom: &[u8]) -> Result<(), FirmwareError> {
        let cpu = Upd77c25::from_firmware_bytes(rom)?;
        self.lle = Some(Box::new(cpu));
        Ok(())
    }

    /// Detaches any BYO firmware and reverts to clean-room HLE mode.
    pub fn detach_firmware(&mut self) {
        self.lle = None;
    }

    /// Returns `true` when BYO LLE mode is active.
    #[inline]
    pub const fn is_lle_active(&self) -> bool {
        self.lle.is_some()
    }

    /// Steps attached LLE DSP (no-op in HLE mode).
    #[inline]
    pub fn step(&mut self, cycles: u32) {
        if let Some(lle) = &mut self.lle {
            lle.step(cycles);
        }
    }

    /// Reads the DSP-3 Status Register (`SR` high byte).
    pub fn read_sr(&self) -> u8 {
        if let Some(lle) = &self.lle {
            return lle.read_sr();
        }
        // RQM (bit 7) ready, 16-bit mode (DRC = 0), DRS (bit 4) tracks byte phase.
        0x80 | if self.high_byte { 0x10 } else { 0x00 }
    }

    /// Reads a byte from the Host Data Register (`DR`).
    pub fn read_dr(&mut self) -> u8 {
        if let Some(lle) = &mut self.lle {
            return lle.read_dr();
        }
        if self.phase != Dsp3Phase::WritingOutputs || self.out_pos >= self.out_words.len() {
            return 0x00;
        }
        let word = self.out_words[self.out_pos];
        if !self.high_byte {
            self.high_byte = true;
            (word & 0x00FF) as u8
        } else {
            self.high_byte = false;
            self.out_pos += 1;
            if self.out_pos >= self.out_words.len() {
                self.out_words.clear();
                self.out_pos = 0;
                self.phase = Dsp3Phase::WaitingCommand;
            }
            (word >> 8) as u8
        }
    }

    /// Writes a byte to the Host Data Register (`DR`).
    pub fn write_dr(&mut self, value: u8) {
        if let Some(lle) = &mut self.lle {
            lle.write_dr(value);
            return;
        }
        if !self.high_byte {
            self.low_latch = value;
            self.high_byte = true;
            return;
        }
        self.high_byte = false;
        let word = u16::from_le_bytes([self.low_latch, value]);
        self.write_word_internal(word);
    }

    /// Writes a 16-bit LE word to `DR`.
    pub fn write_word(&mut self, word: u16) {
        let [lo, hi] = word.to_le_bytes();
        self.write_dr(lo);
        self.write_dr(hi);
    }

    /// Reads a 16-bit LE word from `DR`.
    pub fn read_word(&mut self) -> u16 {
        let lo = self.read_dr();
        let hi = self.read_dr();
        u16::from_le_bytes([lo, hi])
    }

    fn write_word_internal(&mut self, word: u16) {
        match self.phase {
            Dsp3Phase::WaitingCommand | Dsp3Phase::WritingOutputs => {
                self.begin_command(word);
            }
            Dsp3Phase::ReadingInputs => {
                if self.in_until_sentinel {
                    if word == 0xFFFF || self.in_words.len() >= 1024 {
                        self.execute_command();
                    } else {
                        self.in_words.push(word);
                    }
                } else {
                    self.in_words.push(word);
                    // Commands with dynamic input lengths encoded in first input word.
                    if self.in_words.len() == 1 {
                        match self.command {
                            0x0018 => {
                                // [width, height, ...packed cost words]
                                self.in_expected = 2;
                            }
                            0x000E => {
                                // [compressed_word_count, ...words]
                                let cnt = (word as usize).min(512);
                                self.in_expected = 1 + cnt;
                            }
                            0x0007 => {
                                // [word_count, bit_width, ...words]
                                let cnt = (word as usize).min(256);
                                self.in_expected = 2 + cnt;
                            }
                            _ => {}
                        }
                    } else if self.command == 0x0018 && self.in_words.len() == 2 {
                        let w = (self.in_words[0] as usize).clamp(1, 16);
                        let h = (self.in_words[1] as usize).clamp(1, 16);
                        let cell_words = (w * h).div_ceil(2);
                        self.in_expected = 2 + cell_words;
                    }
                    if self.in_words.len() >= self.in_expected {
                        self.execute_command();
                    }
                }
            }
        }
    }

    fn begin_command(&mut self, cmd: u16) {
        self.command = cmd;
        self.in_words.clear();
        self.out_words.clear();
        self.out_pos = 0;
        self.in_until_sentinel = false;

        match cmd {
            // 0x02: Coordinate / Isometric transform: (x, y) -> (iso_x, iso_y, cell_idx)
            0x0002 => {
                self.in_expected = 2;
                self.phase = Dsp3Phase::ReadingInputs;
            }
            // 0x06: Tile overlay mask combine (8 words bg + 8 words fg + 8 words mask -> 8 words)
            0x0006 => {
                self.in_expected = 24;
                self.phase = Dsp3Phase::ReadingInputs;
            }
            // 0x07: Bit-stream unpack: (word_count, bits_per_symbol, ...words) -> unpacked symbols
            0x0007 => {
                self.in_expected = 2;
                self.phase = Dsp3Phase::ReadingInputs;
            }
            // 0x0C: Shortest-path search: (start_x, start_y, goal_x, goal_y) -> directions..., 0xFFFF
            0x000C => {
                self.in_expected = 4;
                self.phase = Dsp3Phase::ReadingInputs;
            }
            // 0x0E: Decompress RLE bit-stream: (word_count, ...compressed words) -> decompressed words
            0x000E => {
                self.in_expected = 1;
                self.phase = Dsp3Phase::ReadingInputs;
            }
            // 0x10: Packed 2bpp bitmap (8 words) -> SNES 2bpp planar tile (8 words)
            0x0010 => {
                self.in_expected = 8;
                self.phase = Dsp3Phase::ReadingInputs;
            }
            // 0x18: Load board cost map: (width, height, packed_cells...)
            0x0018 => {
                self.in_expected = 2;
                self.phase = Dsp3Phase::ReadingInputs;
            }
            // 0x1E: Init origin & reset workspace: (origin_x, origin_y) -> status 0x0000
            0x001E => {
                self.in_expected = 2;
                self.phase = Dsp3Phase::ReadingInputs;
            }
            // 0x38: Movement range flood-fill: (start_x, start_y, max_cost) -> 16 row bitmasks
            0x0038 => {
                self.in_expected = 3;
                self.phase = Dsp3Phase::ReadingInputs;
            }
            // 0x3E: Status / version / board dimension query -> [status, width, height]
            0x003E => {
                self.in_expected = 0;
                self.execute_command();
            }
            _ => {
                self.phase = Dsp3Phase::WaitingCommand;
            }
        }
    }

    fn execute_command(&mut self) {
        self.out_words.clear();
        self.out_pos = 0;

        match self.command {
            0x0002 => {
                // Isometric / hex board coordinate projection:
                // iso_x = origin_x + (x - y) * 16, iso_y = origin_y + (x + y) * 8
                let x = self.in_words[0] as i16;
                let y = self.in_words[1] as i16;
                let iso_x = self
                    .origin_x
                    .wrapping_add(x.wrapping_sub(y).wrapping_mul(16));
                let iso_y = self
                    .origin_y
                    .wrapping_add(x.wrapping_add(y).wrapping_mul(8));
                let idx = (y.max(0) as u16)
                    .wrapping_mul(self.board_width)
                    .wrapping_add(x.max(0) as u16);
                self.out_words.push(iso_x as u16);
                self.out_words.push(iso_y as u16);
                self.out_words.push(idx);
            }
            0x0006 => {
                // Tile overlay: (bg & !mask) | (fg & mask) across 8 16-bit tile rows.
                for i in 0..8usize {
                    let bg = self.in_words[i];
                    let fg = self.in_words[8 + i];
                    let mask = self.in_words[16 + i];
                    self.out_words.push((bg & !mask) | (fg & mask));
                }
            }
            0x0007 => {
                // Bit-stream extractor: unpacks `bits_per_symbol` (1..=8) MSB-first from input words.
                let bits_per = (self.in_words[1] as u8).clamp(1, 8);
                let mask = (1u32 << bits_per) - 1;
                self.bit_stream = 0;
                self.bit_count = 0;
                for &w in &self.in_words[2..] {
                    self.bit_stream = (self.bit_stream << 16) | (w as u32);
                    self.bit_count += 16;
                    while self.bit_count >= bits_per {
                        self.bit_count -= bits_per;
                        let sym = ((self.bit_stream >> self.bit_count) & mask) as u16;
                        self.out_words.push(sym);
                    }
                }
                self.out_words.push(0xFFFF);
            }
            0x000C => {
                // Shortest-path search (Dijkstra on 4-connected grid using cost_map).
                // Outputs direction sequence: 0=Right(+x), 1=Left(-x), 2=Down(+y), 3=Up(-y), terminated by 0xFFFF.
                let sx = self.in_words[0] as usize;
                let sy = self.in_words[1] as usize;
                let gx = self.in_words[2] as usize;
                let gy = self.in_words[3] as usize;
                let path = self.find_shortest_path(sx, sy, gx, gy);
                self.out_words.extend_from_slice(&path);
                self.out_words.push(0xFFFF);
            }
            0x000E => {
                // Clean-room RLE decompression:
                // Each compressed word:
                // - Bit 15 == 1: run of `((w >> 8) & 0x7F) + 1` copies of byte `w & 0xFF`
                // - Bit 15 == 0: literal 15-bit count of following literal bytes packed (lo, hi) or direct word:
                //   For simplicity & exact round-trip:
                //   - Bit 15 == 1: repeat count = `((w >> 8) & 0x7F) + 1` of byte `w & 0xFF`
                //   - Bit 15 == 0: literal 2 bytes `(w & 0xFF)` then `((w >> 8) & 0x7F)` (if bit 14 == 0, 1 byte `w & 0xFF`; if bit 14 == 1, 2 identical/distinct bytes via next word).
                // Let's use a crisp, clean-room byte-token format packed into 16-bit words:
                // Token word `w`:
                //   - Bit 15 == 1: repeat byte `(w & 0xFF)` `(((w >> 8) & 0x7F) + 1)` times.
                //   - Bit 15 == 0, bit 14 == 0: emit 1 literal byte `(w & 0xFF)`.
                //   - Bit 15 == 0, bit 14 == 1: emit 2 literal bytes from next word `(next & 0xFF)`, `(next >> 8)`.
                let mut bytes = Vec::new();
                let stream = &self.in_words[1..];
                let mut i = 0;
                while i < stream.len() {
                    let w = stream[i];
                    i += 1;
                    if (w & 0x8000) != 0 {
                        let count = (((w >> 8) & 0x7F) as usize) + 1;
                        let val = (w & 0xFF) as u8;
                        bytes.resize(bytes.len() + count, val);
                    } else if (w & 0x4000) != 0 {
                        if i < stream.len() {
                            let lit = stream[i];
                            i += 1;
                            bytes.push((lit & 0xFF) as u8);
                            bytes.push((lit >> 8) as u8);
                        }
                    } else {
                        bytes.push((w & 0xFF) as u8);
                    }
                }
                // Pack output bytes into LE 16-bit words (odd trailing byte zero-padded), prefixed with byte count.
                self.out_words.push(bytes.len() as u16);
                for chunk in bytes.chunks(2) {
                    let lo = chunk[0];
                    let hi = if chunk.len() > 1 { chunk[1] } else { 0 };
                    self.out_words.push(u16::from_le_bytes([lo, hi]));
                }
            }
            0x0010 => {
                // Convert 8 words (8 rows × 8 pixels × 2bpp packed, MSB = leftmost pixel) -> 8 SNES 2bpp planar words.
                for row in 0..8usize {
                    let packed = self.in_words[row];
                    let mut p0 = 0u8;
                    let mut p1 = 0u8;
                    for px in 0..8usize {
                        let color = (packed >> ((7 - px) * 2)) & 0x03;
                        let bit = 7 - px;
                        p0 |= ((color & 1) as u8) << bit;
                        p1 |= (((color >> 1) & 1) as u8) << bit;
                    }
                    self.out_words.push(u16::from_le_bytes([p0, p1]));
                }
            }
            0x0018 => {
                let w = (self.in_words[0] as usize).clamp(1, 16);
                let h = (self.in_words[1] as usize).clamp(1, 16);
                self.board_width = w as u16;
                self.board_height = h as u16;
                self.cost_map.fill(0xFF);
                let total = w * h;
                for i in 0..total {
                    let word = self.in_words.get(2 + (i >> 1)).copied().unwrap_or(0xFFFF);
                    let cost = if (i & 1) == 0 {
                        (word & 0xFF) as u8
                    } else {
                        (word >> 8) as u8
                    };
                    self.cost_map[i] = cost;
                }
                self.status_word = 0x0000;
            }
            0x001E => {
                self.origin_x = self.in_words[0] as i16;
                self.origin_y = self.in_words[1] as i16;
                self.bit_stream = 0;
                self.bit_count = 0;
                self.status_word = 0x0000;
                self.out_words.push(0x0000);
            }
            0x0038 => {
                // Reachability flood-fill within movement budget `max_cost`.
                let sx = self.in_words[0] as usize;
                let sy = self.in_words[1] as usize;
                let max_cost = self.in_words[2];
                let masks = self.compute_reach_masks(sx, sy, max_cost);
                self.out_words.extend_from_slice(&masks);
            }
            0x003E => {
                self.out_words.push(self.status_word);
                self.out_words.push(self.board_width);
                self.out_words.push(self.board_height);
            }
            _ => {}
        }

        self.in_words.clear();
        self.phase = if self.out_words.is_empty() {
            Dsp3Phase::WaitingCommand
        } else {
            Dsp3Phase::WritingOutputs
        };
    }

    fn find_shortest_path(&self, sx: usize, sy: usize, gx: usize, gy: usize) -> Vec<u16> {
        let w = (self.board_width as usize).clamp(1, 16);
        let h = (self.board_height as usize).clamp(1, 16);
        if sx >= w || sy >= h || gx >= w || gy >= h {
            return Vec::new();
        }
        let start = sy * w + sx;
        let goal = gy * w + gx;
        if start == goal {
            return Vec::new();
        }

        let total = w * h;
        let mut dist = vec![u16::MAX; total];
        let mut parent = vec![u16::MAX; total];
        let mut parent_dir = vec![0u16; total];
        let mut visited = vec![false; total];
        dist[start] = 0;

        // Deterministic O(V^2) Dijkstra (V <= 256 -> tiny, zero float, zero heap-order ambiguity).
        for _ in 0..total {
            let mut u = usize::MAX;
            let mut best = u16::MAX;
            for idx in 0..total {
                if !visited[idx] && dist[idx] < best {
                    best = dist[idx];
                    u = idx;
                }
            }
            if u == usize::MAX || u == goal {
                break;
            }
            visited[u] = true;
            let ux = u % w;
            let uy = u / w;
            let neighbors: [(Option<(usize, usize)>, u16); 4] = [
                (if ux + 1 < w { Some((ux + 1, uy)) } else { None }, 0),
                (if ux > 0 { Some((ux - 1, uy)) } else { None }, 1),
                (if uy + 1 < h { Some((ux, uy + 1)) } else { None }, 2),
                (if uy > 0 { Some((ux, uy - 1)) } else { None }, 3),
            ];
            for (coord, dir) in neighbors {
                if let Some((nx, ny)) = coord {
                    let v = ny * w + nx;
                    let step_cost = self.cost_map[v];
                    if step_cost == 0xFF {
                        continue;
                    }
                    let alt = dist[u].saturating_add(step_cost.max(1) as u16);
                    if alt < dist[v] {
                        dist[v] = alt;
                        parent[v] = u as u16;
                        parent_dir[v] = dir;
                    }
                }
            }
        }

        if dist[goal] == u16::MAX {
            return Vec::new();
        }
        let mut rev = Vec::new();
        let mut cur = goal;
        while cur != start {
            rev.push(parent_dir[cur]);
            cur = parent[cur] as usize;
        }
        rev.reverse();
        rev
    }

    fn compute_reach_masks(&self, sx: usize, sy: usize, max_cost: u16) -> [u16; 16] {
        let mut masks = [0u16; 16];
        let w = (self.board_width as usize).clamp(1, 16);
        let h = (self.board_height as usize).clamp(1, 16);
        if sx >= w || sy >= h {
            return masks;
        }
        let mut dist = [u16::MAX; MAX_BOARD_CELLS];
        let mut queue = VecDeque::new();
        let start = sy * w + sx;
        dist[start] = 0;
        queue.push_back(start);

        while let Some(u) = queue.pop_front() {
            let ux = u % w;
            let uy = u / w;
            masks[uy] |= 1u16 << ux;
            let neighbors = [
                (ux + 1 < w).then(|| (ux + 1, uy)),
                (ux > 0).then(|| (ux - 1, uy)),
                (uy + 1 < h).then(|| (ux, uy + 1)),
                (uy > 0).then(|| (ux, uy - 1)),
            ];
            for (nx, ny) in neighbors.into_iter().flatten() {
                let v = ny * w + nx;
                let step = self.cost_map[v];
                if step == 0xFF {
                    continue;
                }
                let alt = dist[u].saturating_add(step.max(1) as u16);
                if alt <= max_cost && alt < dist[v] {
                    dist[v] = alt;
                    queue.push_back(v);
                }
            }
        }
        masks
    }

    /// Clean-room RLE encoder matching DSP-3 command `0x000E` (useful for testing).
    pub fn compress_rle_0e(data: &[u8]) -> Vec<u16> {
        let mut out = Vec::new();
        let mut i = 0;
        while i < data.len() {
            let b = data[i];
            let mut run = 1usize;
            while i + run < data.len() && data[i + run] == b && run < 128 {
                run += 1;
            }
            if run >= 2 {
                out.push(0x8000 | (((run - 1) as u16) << 8) | (b as u16));
                i += run;
            } else if i + 1 < data.len() {
                out.push(0x4000);
                out.push(u16::from_le_bytes([data[i], data[i + 1]]));
                i += 2;
            } else {
                out.push(b as u16);
                i += 1;
            }
        }
        out
    }

    /// Produces a structured register snapshot for debug inspection.
    pub fn debug_registers(&self) -> Vec<RegisterEntry> {
        if let Some(lle) = &self.lle {
            return lle.debug_registers();
        }
        alloc::vec![
            RegisterEntry::new("CMD", self.command as u32, 16),
            RegisterEntry::new("SR", self.read_sr() as u32, 8),
            RegisterEntry::new("W", self.board_width as u32, 16),
            RegisterEntry::new("H", self.board_height as u32, 16),
            RegisterEntry::new("OX", self.origin_x as u16 as u32, 16),
            RegisterEntry::new("OY", self.origin_y as u16 as u32, 16),
            RegisterEntry::new("STAT", self.status_word as u32, 16),
        ]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_dsp3_coordinate_and_init() {
        let mut dsp = Dsp3::new();
        dsp.write_word(0x001E);
        dsp.write_word(128);
        dsp.write_word(32);
        assert_eq!(dsp.read_word(), 0x0000);

        // Isometric coord (3, 1): x = 128 + (3-1)*16 = 160, y = 32 + (3+1)*8 = 64
        dsp.write_word(0x0002);
        dsp.write_word(3);
        dsp.write_word(1);
        assert_eq!(dsp.read_word(), 160);
        assert_eq!(dsp.read_word(), 64);
        assert_eq!(dsp.read_word(), 16 + 3);
    }

    #[test]
    fn test_dsp3_pathfinding_with_obstacles_and_reach_mask() {
        let mut dsp = Dsp3::new();
        // 4x4 map with vertical wall at x=1, y=0..2 (impassable = 0xFF)
        let mut grid = [1u8; 16];
        grid[1] = 0xFF;
        grid[5] = 0xFF;
        grid[9] = 0xFF;

        dsp.write_word(0x0018);
        dsp.write_word(4);
        dsp.write_word(4);
        for pair in grid.chunks(2) {
            dsp.write_word(u16::from_le_bytes([pair[0], pair[1]]));
        }

        // Find path from (0,0) to (2,0): must go around wall at y=3!
        dsp.write_word(0x000C);
        dsp.write_word(0);
        dsp.write_word(0);
        dsp.write_word(2);
        dsp.write_word(0);

        let mut dirs = Vec::new();
        loop {
            let d = dsp.read_word();
            if d == 0xFFFF {
                break;
            }
            dirs.push(d);
        }
        // Down×3, Right×2, Up×3 = 8 steps.
        assert_eq!(dirs, vec![2, 2, 2, 0, 0, 3, 3, 3]);

        // Reachability from (0,0) with cost 2: only (0,0), (0,1), (0,2).
        dsp.write_word(0x0038);
        dsp.write_word(0);
        dsp.write_word(0);
        dsp.write_word(2);
        let mut masks = [0u16; 16];
        for m in &mut masks {
            *m = dsp.read_word();
        }
        assert_eq!(masks[0], 0b0001);
        assert_eq!(masks[1], 0b0001);
        assert_eq!(masks[2], 0b0001);
        assert_eq!(masks[3], 0b0000);
    }

    #[test]
    fn test_dsp3_decompress_bitstream_and_bitplane() {
        let mut dsp = Dsp3::new();
        let payload = [0xAA, 0xAA, 0xAA, 0xAA, 0x12, 0x34, 0x55, 0x55, 0x55, 0x99];
        let compressed = Dsp3::compress_rle_0e(&payload);

        dsp.write_word(0x000E);
        dsp.write_word(compressed.len() as u16);
        for &w in &compressed {
            dsp.write_word(w);
        }
        let byte_len = dsp.read_word() as usize;
        assert_eq!(byte_len, payload.len());
        let mut unpacked = Vec::new();
        for _ in 0..byte_len.div_ceil(2) {
            let [lo, hi] = dsp.read_word().to_le_bytes();
            unpacked.push(lo);
            if unpacked.len() < byte_len {
                unpacked.push(hi);
            }
        }
        assert_eq!(unpacked.as_slice(), &payload);

        // Bit-stream unpack (0x0007): 4-bit nibbles from 0x1234 -> [1, 2, 3, 4]
        dsp.write_word(0x0007);
        dsp.write_word(1);
        dsp.write_word(4);
        dsp.write_word(0x1234);
        assert_eq!(
            [
                dsp.read_word(),
                dsp.read_word(),
                dsp.read_word(),
                dsp.read_word(),
                dsp.read_word()
            ],
            [1, 2, 3, 4, 0xFFFF]
        );

        // Status query (0x003E)
        dsp.write_word(0x003E);
        assert_eq!(dsp.read_word(), 0x0000);
        assert_eq!(dsp.read_word(), 16);
        assert_eq!(dsp.read_word(), 16);

        // Tile overlay (0x0006): (bg & !mask) | (fg & mask)
        dsp.write_word(0x0006);
        for _ in 0..8 {
            dsp.write_word(0x0F0F); // bg
        }
        for _ in 0..8 {
            dsp.write_word(0xA5A5); // fg
        }
        for _ in 0..8 {
            dsp.write_word(0xFF00); // mask
        }
        for _ in 0..8 {
            assert_eq!(dsp.read_word(), 0xA50F);
        }

        // Packed 2bpp -> SNES 2bpp planar (0x0010): row of [0,1,2,3, 0,1,2,3] = 0b00_01_10_11_00_01_10_11 = 0x1B1B
        // plane0 = 0,1,0,1,0,1,0,1 = 0x55, plane1 = 0,0,1,1,0,0,1,1 = 0x33 -> LE word 0x3355
        dsp.write_word(0x0010);
        for _ in 0..8 {
            dsp.write_word(0x1B1B);
        }
        for _ in 0..8 {
            assert_eq!(dsp.read_word(), 0x3355);
        }
    }

    #[test]
    fn test_dsp3_serde_roundtrip() {
        let mut dsp = Dsp3::new();
        dsp.write_word(0x001E);
        dsp.write_word(42);
        dsp.write_word(99);
        let _ = dsp.read_word();
        let bytes = postcard::to_allocvec(&dsp).unwrap();
        let restored: Dsp3 = postcard::from_bytes(&bytes).unwrap();
        assert_eq!(dsp, restored);
    }
}
