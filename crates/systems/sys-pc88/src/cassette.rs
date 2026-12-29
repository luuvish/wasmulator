// SPDX-License-Identifier: MIT
//! Clean-room NEC PC-8801 cassette deck (`.t88` tag chunks & `.cmt` raw byte stream)
//! interfaced through the μPD8251A USART (`$20` Data, `$21` Status/Control).

use serde::{Deserialize, Serialize};
use wasmulator_core_api::CoreError;
use wasmulator_runtime_common::sha256;

/// Standard 24-byte ASCII signature for PC-8801 `.t88` tape container images.
pub const T88_HEADER_SIGNATURE: &[u8; 24] = b"PC-8801 Tape Image(T88)\0";

/// `.t88` chunk tag constants.
pub mod t88_tags {
    pub const END: u16 = 0x0000;
    pub const VERSION: u16 = 0x0001;
    pub const BLANK: u16 = 0x0100;
    pub const DATA: u16 = 0x0101;
    pub const SPACE: u16 = 0x0102;
    pub const MARK: u16 = 0x0103;
}

/// μPD8251A USART status bits (`$21` read).
pub mod usart_status {
    pub const TXRDY: u8 = 0x01;
    pub const RXRDY: u8 = 0x02;
    pub const TXEMPTY: u8 = 0x04;
    pub const PE: u8 = 0x08;
    pub const OE: u8 = 0x10;
    pub const FE: u8 = 0x20;
    pub const SYNDET: u8 = 0x40;
    pub const DSR: u8 = 0x80;
}

/// Detected PC-8801 cassette image container format.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum TapeFormat {
    #[default]
    Cmt,
    T88,
}

/// Indexed block inside a parsed `.t88` or `.cmt` tape image.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct TapeBlock {
    pub index: usize,
    /// Starting byte index inside the flattened data payload stream.
    pub stream_offset: usize,
    /// Byte length of this block's payload.
    pub byte_len: usize,
    /// Optional decoded 6-byte N88-BASIC tape filename.
    pub name: Option<String>,
}

/// Serializable guest-only SaveState for [`Pc88Cassette`] (excludes raw tape bytes).
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct CassetteSaveState {
    pub stream_pos: usize,
    pub current_block: usize,
    pub motor_on: bool,
    pub rx_enable: bool,
    pub tx_enable: bool,
    pub expect_mode: bool,
    pub mode_reg: u8,
    pub cmd_reg: u8,
    pub rx_byte: u8,
    pub rx_ready: bool,
    pub cycle_accum: u32,
    pub byte_period_cycles: u32,
}

/// PC-8801 Cassette Deck + μPD8251A USART (`$20`/`$21`).
#[derive(Clone, Debug)]
pub struct Pc88Cassette {
    format: TapeFormat,
    fingerprint: [u8; 32],
    /// Flattened chronological payload bytes delivered over USART `$20`.
    stream: Vec<u8>,
    blocks: Vec<TapeBlock>,
    stream_pos: usize,
    current_block: usize,
    motor_on: bool,

    // μPD8251A USART registers
    rx_enable: bool,
    tx_enable: bool,
    expect_mode: bool,
    mode_reg: u8,
    cmd_reg: u8,
    rx_byte: u8,
    rx_ready: bool,
    cycle_accum: u32,
    byte_period_cycles: u32,
}

impl Default for Pc88Cassette {
    fn default() -> Self {
        Self::new()
    }
}

impl Pc88Cassette {
    /// Creates an empty PC-8801 cassette deck with reset μPD8251A USART.
    pub fn new() -> Self {
        Self {
            format: TapeFormat::Cmt,
            fingerprint: [0u8; 32],
            stream: Vec::new(),
            blocks: Vec::new(),
            stream_pos: 0,
            current_block: 0,
            motor_on: false,
            rx_enable: true,
            tx_enable: true,
            expect_mode: true,
            mode_reg: 0x4E, // 8N1 async
            cmd_reg: 0x05,  // TxEN | RxEN
            rx_byte: 0,
            rx_ready: false,
            cycle_accum: 0,
            // ~1200 baud (10 bits/byte -> 120 bytes/s; at 4 MHz ≈ 33,280 cycles, accelerated slightly
            // to 4,096 cycles/byte so interactive BASIC/CLOAD and automated tests stay snappy while
            // still requiring genuine polling/RxRDY handshaking).
            byte_period_cycles: 4_096,
        }
    }

    /// Resets USART registers and stops tape motor (preserving mounted tape image).
    pub fn reset(&mut self, hard: bool) {
        self.motor_on = false;
        self.rx_enable = true;
        self.tx_enable = true;
        self.expect_mode = true;
        self.mode_reg = 0x4E;
        self.cmd_reg = 0x05;
        self.rx_byte = 0;
        self.rx_ready = false;
        self.cycle_accum = 0;
        if hard {
            self.stream_pos = 0;
            self.current_block = 0;
        }
    }

    /// Loads a `.t88` or `.cmt` tape image with automatic format detection.
    pub fn load_bytes(&mut self, data: Vec<u8>) -> Result<(), CoreError> {
        if data.is_empty() {
            return Err(CoreError::InvalidMedia(String::from(
                "PC-8801 cassette image is empty",
            )));
        }

        let fp = sha256(&data);
        let (format, stream, blocks) = if data.len() >= 24 && &data[..24] == T88_HEADER_SIGNATURE {
            let (s, b) = parse_t88(&data)?;
            (TapeFormat::T88, s, b)
        } else {
            let b = index_cmt_blocks(&data);
            (TapeFormat::Cmt, data, b)
        };

        self.format = format;
        self.fingerprint = fp;
        self.stream = stream;
        self.blocks = blocks;
        self.rewind();
        Ok(())
    }

    /// Ejects any mounted cassette tape.
    pub fn eject(&mut self) {
        self.format = TapeFormat::Cmt;
        self.fingerprint = [0u8; 32];
        self.stream.clear();
        self.blocks.clear();
        self.stream_pos = 0;
        self.current_block = 0;
        self.motor_on = false;
        self.rx_ready = false;
        self.rx_byte = 0;
        self.cycle_accum = 0;
    }

    #[inline]
    pub fn is_loaded(&self) -> bool {
        !self.stream.is_empty()
    }

    #[inline]
    pub const fn format(&self) -> TapeFormat {
        self.format
    }

    #[inline]
    pub const fn fingerprint(&self) -> [u8; 32] {
        self.fingerprint
    }

    #[inline]
    pub fn block_count(&self) -> usize {
        self.blocks.len()
    }

    #[inline]
    pub const fn current_block_index(&self) -> usize {
        self.current_block
    }

    #[inline]
    pub const fn byte_offset(&self) -> usize {
        self.stream_pos
    }

    #[inline]
    pub fn byte_length(&self) -> usize {
        self.stream.len()
    }

    #[inline]
    pub const fn motor_on(&self) -> bool {
        self.motor_on
    }

    /// Sets cassette motor relay (`$30` bit 2).
    #[inline]
    pub fn set_motor(&mut self, on: bool) {
        if on && !self.motor_on {
            self.motor_on = true;
            // Arm fast first-byte delivery once motor engages so polling loops receive promptly.
            if !self.rx_ready && self.stream_pos < self.stream.len() {
                self.cycle_accum = self.byte_period_cycles.saturating_sub(64);
            }
        } else if !on {
            self.motor_on = false;
        }
    }

    /// Rewinds tape back to block 0, offset 0.
    pub fn rewind(&mut self) {
        self.stream_pos = 0;
        self.current_block = 0;
        self.rx_ready = false;
        self.rx_byte = 0;
        self.cycle_accum = 0;
    }

    /// Advances tape directly to the next indexed block.
    pub fn fast_forward(&mut self) -> bool {
        if self.blocks.is_empty() {
            return false;
        }
        let next = (self.current_block + 1).min(self.blocks.len() - 1);
        self.seek_block(next)
    }

    /// Seeks tape directly to `block_index`.
    pub fn seek_block(&mut self, block_index: usize) -> bool {
        if let Some(blk) = self.blocks.get(block_index) {
            self.current_block = block_index;
            self.stream_pos = blk.stream_offset.min(self.stream.len());
            self.rx_ready = false;
            self.rx_byte = 0;
            self.cycle_accum = 0;
            true
        } else {
            false
        }
    }

    /// Advances USART cassette byte timing by `cycles` Main CPU T-states.
    #[inline]
    pub fn step_cycles(&mut self, cycles: u32) {
        if !self.motor_on || !self.rx_enable || !self.is_loaded() || self.rx_ready {
            return;
        }
        if self.stream_pos >= self.stream.len() {
            return;
        }
        self.cycle_accum = self.cycle_accum.saturating_add(cycles);
        if self.cycle_accum >= self.byte_period_cycles {
            self.cycle_accum -= self.byte_period_cycles;
            self.latch_next_byte();
        }
    }

    /// Immediately pulls the next byte from tape (used by HLE fast-load or USART clocking).
    pub fn pop_next_byte(&mut self) -> Option<u8> {
        if self.rx_ready {
            self.rx_ready = false;
            return Some(self.rx_byte);
        }
        if self.stream_pos >= self.stream.len() {
            return None;
        }
        let b = self.stream[self.stream_pos];
        self.stream_pos += 1;
        self.sync_current_block();
        Some(b)
    }

    #[inline]
    fn latch_next_byte(&mut self) {
        if self.stream_pos < self.stream.len() {
            self.rx_byte = self.stream[self.stream_pos];
            self.stream_pos += 1;
            self.rx_ready = true;
            self.sync_current_block();
        }
    }

    #[inline]
    fn sync_current_block(&mut self) {
        while self.current_block + 1 < self.blocks.len()
            && self.stream_pos >= self.blocks[self.current_block + 1].stream_offset
        {
            self.current_block += 1;
        }
    }

    /// Returns `true` when USART RxRDY interrupt should be raised on Main CPU level 0.
    #[inline]
    pub const fn rx_irq_pending(&self) -> bool {
        self.rx_ready && self.rx_enable
    }

    /// Reads μPD8251A USART Data Register (`$20`).
    #[inline]
    pub fn usart_read_data(&mut self) -> u8 {
        if self.rx_ready {
            self.rx_ready = false;
            self.rx_byte
        } else if self.motor_on && self.rx_enable && self.stream_pos < self.stream.len() {
            // Allow immediate read fallback if software skips polling $21
            let b = self.stream[self.stream_pos];
            self.stream_pos += 1;
            self.sync_current_block();
            self.rx_byte = b;
            b
        } else {
            self.rx_byte
        }
    }

    /// Writes μPD8251A USART Data Register (`$20`, transmit no-op).
    #[inline]
    pub fn usart_write_data(&mut self, _val: u8) {}

    /// Reads μPD8251A USART Status Register (`$21`).
    #[inline]
    pub const fn usart_read_status(&self) -> u8 {
        let mut st = usart_status::TXRDY | usart_status::TXEMPTY;
        if self.rx_ready {
            st |= usart_status::RXRDY;
        }
        if self.motor_on {
            st |= usart_status::DSR;
        }
        st
    }

    /// Writes μPD8251A USART Mode/Command Register (`$21`).
    pub fn usart_write_ctrl(&mut self, val: u8) {
        if self.expect_mode {
            self.mode_reg = val;
            self.expect_mode = false;
        } else {
            if (val & 0x40) != 0 {
                // Internal Reset
                self.expect_mode = true;
                self.cmd_reg = 0;
                self.rx_ready = false;
                return;
            }
            self.cmd_reg = val;
            self.tx_enable = (val & 0x01) != 0;
            self.rx_enable = (val & 0x04) != 0;
            if !self.rx_enable {
                self.rx_ready = false;
            }
        }
    }

    /// Serializes deck status matching `apps/web/src/abi/types.ts` `CassetteStatus` contract.
    pub fn status_json(&self) -> String {
        let loaded = self.is_loaded();
        let name_json = self
            .blocks
            .get(self.current_block)
            .and_then(|b| b.name.as_deref())
            .or_else(|| self.blocks.iter().find_map(|b| b.name.as_deref()))
            .map_or_else(
                || String::from("null"),
                |n| {
                    let clean: String = n
                        .chars()
                        .filter(|&c| c != '"' && c != '\\' && !c.is_control())
                        .collect();
                    format!("\"{clean}\"")
                },
            );
        format!(
            "{{\"loaded\":{},\"name\":{},\"blockIndex\":{},\"blockCount\":{},\"byteOffset\":{},\"byteLength\":{},\"motorOn\":{}}}",
            loaded,
            name_json,
            self.current_block,
            self.blocks.len(),
            self.stream_pos,
            self.stream.len(),
            self.motor_on
        )
    }

    /// Captures deterministic SaveState (guest position + USART registers only).
    pub fn save_state(&self) -> CassetteSaveState {
        CassetteSaveState {
            stream_pos: self.stream_pos,
            current_block: self.current_block,
            motor_on: self.motor_on,
            rx_enable: self.rx_enable,
            tx_enable: self.tx_enable,
            expect_mode: self.expect_mode,
            mode_reg: self.mode_reg,
            cmd_reg: self.cmd_reg,
            rx_byte: self.rx_byte,
            rx_ready: self.rx_ready,
            cycle_accum: self.cycle_accum,
            byte_period_cycles: self.byte_period_cycles,
        }
    }

    /// Restores deterministic SaveState against the currently mounted tape image.
    pub fn load_state(&mut self, state: &CassetteSaveState) {
        self.stream_pos = state.stream_pos.min(self.stream.len());
        self.current_block = if self.blocks.is_empty() {
            0
        } else {
            state.current_block.min(self.blocks.len() - 1)
        };
        self.motor_on = state.motor_on;
        self.rx_enable = state.rx_enable;
        self.tx_enable = state.tx_enable;
        self.expect_mode = state.expect_mode;
        self.mode_reg = state.mode_reg;
        self.cmd_reg = state.cmd_reg;
        self.rx_byte = state.rx_byte;
        self.rx_ready = state.rx_ready;
        self.cycle_accum = state.cycle_accum;
        self.byte_period_cycles = state.byte_period_cycles.max(64);
    }
}

/// Parses a standard `.t88` container image into flattened data payload bytes and indexed blocks.
fn parse_t88(data: &[u8]) -> Result<(Vec<u8>, Vec<TapeBlock>), CoreError> {
    let mut pos = 24usize;
    let mut stream = Vec::new();
    let mut blocks = Vec::new();

    while pos + 4 <= data.len() {
        let tag = u16::from_le_bytes([data[pos], data[pos + 1]]);
        let len = usize::from(u16::from_le_bytes([data[pos + 2], data[pos + 3]]));
        pos += 4;
        if tag == t88_tags::END {
            break;
        }
        if pos + len > data.len() {
            return Err(CoreError::InvalidMedia(format!(
                "truncated .t88 chunk tag 0x{tag:04X} (declared {len} bytes)"
            )));
        }
        let body = &data[pos..pos + len];
        pos += len;

        if tag == t88_tags::DATA && body.len() >= 12 {
            // .t88 Data tag layout: tick(4B) + length(4B) + data_len(2B) + tag_type(2B) + payload
            let declared_len = usize::from(u16::from_le_bytes([body[8], body[9]]));
            let payload = &body[12..];
            let actual_len = declared_len.min(payload.len());
            if actual_len > 0 {
                let slice = &payload[..actual_len];
                let start = stream.len();
                let name = extract_basic_filename(slice);
                stream.extend_from_slice(slice);
                blocks.push(TapeBlock {
                    index: blocks.len(),
                    stream_offset: start,
                    byte_len: actual_len,
                    name,
                });
            }
        }
    }

    if stream.is_empty() {
        // Valid header-only or silence-only .t88: keep a single empty marker so load succeeds cleanly.
        return Err(CoreError::InvalidMedia(String::from(
            ".t88 tape image contains no 0x0101 data chunks",
        )));
    }
    Ok((stream, blocks))
}

/// Indexes raw `.cmt` tape streams by scanning for PC-8801 10x`0xD3` BASIC header blocks.
fn index_cmt_blocks(data: &[u8]) -> Vec<TapeBlock> {
    let mut starts = Vec::new();
    let mut i = 0usize;
    while i + 16 <= data.len() {
        if data[i..i + 10].iter().all(|&b| b == 0xD3) {
            starts.push(i);
            i += 16;
        } else {
            i += 1;
        }
    }

    if starts.is_empty() {
        return vec![TapeBlock {
            index: 0,
            stream_offset: 0,
            byte_len: data.len(),
            name: None,
        }];
    }
    if starts[0] != 0 {
        starts.insert(0, 0);
    }

    let mut blocks = Vec::with_capacity(starts.len());
    for (idx, &start) in starts.iter().enumerate() {
        let end = starts.get(idx + 1).copied().unwrap_or(data.len());
        let slice = &data[start..end];
        blocks.push(TapeBlock {
            index: idx,
            stream_offset: start,
            byte_len: end - start,
            name: extract_basic_filename(slice),
        });
    }
    blocks
}

fn extract_basic_filename(slice: &[u8]) -> Option<String> {
    if slice.len() >= 16 && slice[..10].iter().all(|&b| b == 0xD3) {
        let s: String = slice[10..16]
            .iter()
            .take_while(|&&b| b != 0)
            .map(|&b| {
                if (0x20..=0x7E).contains(&b) {
                    b as char
                } else {
                    ' '
                }
            })
            .collect::<String>()
            .trim()
            .to_string();
        if !s.is_empty() {
            return Some(s);
        }
    }
    None
}

/// Helper building a valid clean-room `.t88` tape image containing `chunks` of `0x0101` Data tags.
pub fn build_t88_image(chunks: &[&[u8]]) -> Vec<u8> {
    let mut out = Vec::new();
    out.extend_from_slice(T88_HEADER_SIGNATURE);
    // Version chunk (0x0001, len=2, version=0x0100)
    out.extend_from_slice(&t88_tags::VERSION.to_le_bytes());
    out.extend_from_slice(&2u16.to_le_bytes());
    out.extend_from_slice(&0x0100u16.to_le_bytes());

    let mut tick = 0u32;
    for chunk in chunks {
        let body_len = (12 + chunk.len()) as u16;
        out.extend_from_slice(&t88_tags::DATA.to_le_bytes());
        out.extend_from_slice(&body_len.to_le_bytes());
        out.extend_from_slice(&tick.to_le_bytes());
        let dur = (chunk.len() as u32) * 44;
        out.extend_from_slice(&dur.to_le_bytes());
        out.extend_from_slice(&(chunk.len() as u16).to_le_bytes());
        out.extend_from_slice(&0x0100u16.to_le_bytes());
        out.extend_from_slice(chunk);
        tick = tick.wrapping_add(dur);
    }

    // End tag
    out.extend_from_slice(&t88_tags::END.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes());
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn t88_and_cmt_parsing_usart_read_and_controls() {
        let mut hdr = vec![0xD3u8; 10];
        hdr.extend_from_slice(b"DEMO88");
        let payload = [0x3A, 0x10, 0x20, 0x30];
        let t88 = build_t88_image(&[&hdr, &payload]);

        let mut deck = Pc88Cassette::new();
        deck.load_bytes(t88).expect("valid .t88");
        assert_eq!(deck.format(), TapeFormat::T88);
        assert_eq!(deck.block_count(), 2);
        assert!(deck.status_json().contains("\"name\":\"DEMO88\""));
        assert!(deck.status_json().contains("\"blockCount\":2"));

        deck.set_motor(true);
        deck.step_cycles(4_096);
        assert!((deck.usart_read_status() & usart_status::RXRDY) != 0);
        assert_eq!(deck.usart_read_data(), 0xD3);

        assert!(deck.fast_forward());
        assert_eq!(deck.current_block_index(), 1);
        deck.step_cycles(5_000);
        assert_eq!(deck.usart_read_data(), 0x3A);

        deck.rewind();
        assert_eq!(deck.current_block_index(), 0);
        assert_eq!(deck.byte_offset(), 0);

        // Raw .cmt stream
        let mut cmt = hdr.clone();
        cmt.extend_from_slice(&payload);
        deck.load_bytes(cmt).expect("valid .cmt");
        assert_eq!(deck.format(), TapeFormat::Cmt);
        assert_eq!(deck.block_count(), 1);
        assert_eq!(deck.byte_length(), 20);
    }
}
