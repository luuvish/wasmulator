// SPDX-License-Identifier: MIT
//! Clean-room Intel 8255A Programmable Peripheral Interface (`$A8..=$AB`) and MSX 11×8 Keyboard
//! Matrix supporting International (`Intl`), Japanese JIS (`Jis`), and Korean 2-bulsik
//! (`Korean2Bulsik`, 두벌식) layouts.

use serde::{Deserialize, Serialize};
use wasmulator_core_api::{InputFrame, KeyboardLayout};

/// Number of keyboard scan rows wired to MSX PPI Port C (`0..=10`).
pub const MSX_KB_ROWS: usize = 11;
/// Number of keyboard columns read on MSX PPI Port B (`0..=7`, active-low).
pub const MSX_KB_COLS: usize = 8;

/// Logical MSX keyboard keys mapped onto the physical 11×8 keyboard matrix.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum MsxKey {
    // Row 0
    Digit0,
    Digit1,
    Digit2,
    Digit3,
    Digit4,
    Digit5,
    Digit6,
    Digit7,
    // Row 1
    Digit8,
    Digit9,
    Minus,
    Equal,
    Backslash,
    BracketLeft,
    BracketRight,
    Semicolon,
    // Row 2
    Quote,
    Backquote,
    Comma,
    Period,
    Slash,
    /// Layout-specific key at Row 2 Col 5: Dead (Intl), Ro/Underscore (JIS), Won/Dead (Korean).
    DeadOrRo,
    A,
    B,
    // Row 3
    C,
    D,
    E,
    F,
    G,
    H,
    I,
    J,
    // Row 4
    K,
    L,
    M,
    N,
    O,
    P,
    Q,
    R,
    // Row 5
    S,
    T,
    U,
    V,
    W,
    X,
    Y,
    Z,
    // Row 6
    Shift,
    Ctrl,
    /// GRAPH key (Intl/JIS) / Hanja (한자) key on Korean MSX.
    Graph,
    Caps,
    /// CODE (Intl) / KANA (かな, JIS) / Hangul-English toggle (한/영, Korean 2-bulsik).
    CodeKanaHangul,
    F1,
    F2,
    F3,
    // Row 7
    F4,
    F5,
    Esc,
    Tab,
    Stop,
    Backspace,
    Select,
    Return,
    // Row 8
    Space,
    Home,
    Insert,
    Delete,
    Left,
    Up,
    Down,
    Right,
    // Row 9 (Numpad)
    NumMul,
    NumAdd,
    NumDiv,
    Num0,
    Num1,
    Num2,
    Num3,
    Num4,
    // Row 10 (Numpad)
    Num5,
    Num6,
    Num7,
    Num8,
    Num9,
    NumSub,
    NumComma,
    NumDot,
    // Layout-specific convenience aliases
    /// Japanese JIS Yen (`¥`) / Korean Won (`₩`) key (Row 1 Col 4).
    YenOrWon,
    /// Japanese JIS Kana (`かな`) key (Row 6 Col 4).
    JisKana,
    /// Korean Hangul/English toggle (`한/영`) key (Row 6 Col 4).
    KoreanHangul,
    /// Korean Hanja (`한자`) key (Row 6 Col 2).
    KoreanHanja,
}

impl MsxKey {
    /// Returns the MSX matrix `(row, col)` coordinates for this key under `layout`.
    pub const fn matrix_position(self, _layout: KeyboardLayout) -> (u8, u8) {
        match self {
            // Row 0
            Self::Digit0 => (0, 0),
            Self::Digit1 => (0, 1),
            Self::Digit2 => (0, 2),
            Self::Digit3 => (0, 3),
            Self::Digit4 => (0, 4),
            Self::Digit5 => (0, 5),
            Self::Digit6 => (0, 6),
            Self::Digit7 => (0, 7),
            // Row 1
            Self::Digit8 => (1, 0),
            Self::Digit9 => (1, 1),
            Self::Minus => (1, 2),
            Self::Equal => (1, 3),
            Self::Backslash | Self::YenOrWon => (1, 4),
            Self::BracketLeft => (1, 5),
            Self::BracketRight => (1, 6),
            Self::Semicolon => (1, 7),
            // Row 2: Bit 0 = Quote (' / " on Intl/Korean, : / * on JIS), Bit 1 = Backquote (` / ~)
            Self::Quote => (2, 0),
            Self::Backquote => (2, 1),
            Self::Comma => (2, 2),
            Self::Period => (2, 3),
            Self::Slash => (2, 4),
            Self::DeadOrRo => (2, 5),
            Self::A => (2, 6),
            Self::B => (2, 7),
            // Row 3
            Self::C => (3, 0),
            Self::D => (3, 1),
            Self::E => (3, 2),
            Self::F => (3, 3),
            Self::G => (3, 4),
            Self::H => (3, 5),
            Self::I => (3, 6),
            Self::J => (3, 7),
            // Row 4
            Self::K => (4, 0),
            Self::L => (4, 1),
            Self::M => (4, 2),
            Self::N => (4, 3),
            Self::O => (4, 4),
            Self::P => (4, 5),
            Self::Q => (4, 6),
            Self::R => (4, 7),
            // Row 5
            Self::S => (5, 0),
            Self::T => (5, 1),
            Self::U => (5, 2),
            Self::V => (5, 3),
            Self::W => (5, 4),
            Self::X => (5, 5),
            Self::Y => (5, 6),
            Self::Z => (5, 7),
            // Row 6
            Self::Shift => (6, 0),
            Self::Ctrl => (6, 1),
            Self::Graph | Self::KoreanHanja => (6, 2),
            Self::Caps => (6, 3),
            Self::CodeKanaHangul | Self::JisKana | Self::KoreanHangul => (6, 4),
            Self::F1 => (6, 5),
            Self::F2 => (6, 6),
            Self::F3 => (6, 7),
            // Row 7
            Self::F4 => (7, 0),
            Self::F5 => (7, 1),
            Self::Esc => (7, 2),
            Self::Tab => (7, 3),
            Self::Stop => (7, 4),
            Self::Backspace => (7, 5),
            Self::Select => (7, 6),
            Self::Return => (7, 7),
            // Row 8
            Self::Space => (8, 0),
            Self::Home => (8, 1),
            Self::Insert => (8, 2),
            Self::Delete => (8, 3),
            Self::Left => (8, 4),
            Self::Up => (8, 5),
            Self::Down => (8, 6),
            Self::Right => (8, 7),
            // Row 9
            Self::NumMul => (9, 0),
            Self::NumAdd => (9, 1),
            Self::NumDiv => (9, 2),
            Self::Num0 => (9, 3),
            Self::Num1 => (9, 4),
            Self::Num2 => (9, 5),
            Self::Num3 => (9, 6),
            Self::Num4 => (9, 7),
            // Row 10
            Self::Num5 => (10, 0),
            Self::Num6 => (10, 1),
            Self::Num7 => (10, 2),
            Self::Num8 => (10, 3),
            Self::Num9 => (10, 4),
            Self::NumSub => (10, 5),
            Self::NumComma => (10, 6),
            Self::NumDot => (10, 7),
        }
    }
}

/// Returns the Korean 2-bulsik (KS X 5002 두벌식) Hangul Jamo character corresponding to MSX
/// keyboard matrix `(row, col)` and `shift` state, if that key produces a Hangul Jamo.
pub const fn korean_2bulsik_jamo(row: u8, col: u8, shift: bool) -> Option<char> {
    match (row, col, shift) {
        // Row 2: A=ㅁ, B=ㅠ
        (2, 6, _) => Some('ㅁ'),
        (2, 7, _) => Some('ㅠ'),
        // Row 3: C=ㅊ, D=ㅇ, E=ㄷ/ㄸ, F=ㄹ, G=ㅎ, H=ㅗ, I=ㅑ, J=ㅓ
        (3, 0, _) => Some('ㅊ'),
        (3, 1, _) => Some('ㅇ'),
        (3, 2, false) => Some('ㄷ'),
        (3, 2, true) => Some('ㄸ'),
        (3, 3, _) => Some('ㄹ'),
        (3, 4, _) => Some('ㅎ'),
        (3, 5, _) => Some('ㅗ'),
        (3, 6, _) => Some('ㅑ'),
        (3, 7, _) => Some('ㅓ'),
        // Row 4: K=ㅏ, L=ㅣ, M=ㅡ, N=ㅜ, O=ㅐ/ㅒ, P=ㅔ/ㅖ, Q=ㅂ/ㅃ, R=ㄱ/ㄲ
        (4, 0, _) => Some('ㅏ'),
        (4, 1, _) => Some('ㅣ'),
        (4, 2, _) => Some('ㅡ'),
        (4, 3, _) => Some('ㅜ'),
        (4, 4, false) => Some('ㅐ'),
        (4, 4, true) => Some('ㅒ'),
        (4, 5, false) => Some('ㅔ'),
        (4, 5, true) => Some('ㅖ'),
        (4, 6, false) => Some('ㅂ'),
        (4, 6, true) => Some('ㅃ'),
        (4, 7, false) => Some('ㄱ'),
        (4, 7, true) => Some('ㄲ'),
        // Row 5: S=ㄴ, T=ㅅ/ㅆ, U=ㅕ, V=ㅍ, W=ㅈ/ㅉ, X=ㅌ, Y=ㅛ, Z=ㅋ
        (5, 0, _) => Some('ㄴ'),
        (5, 1, false) => Some('ㅅ'),
        (5, 1, true) => Some('ㅆ'),
        (5, 2, _) => Some('ㅕ'),
        (5, 3, _) => Some('ㅍ'),
        (5, 4, false) => Some('ㅈ'),
        (5, 4, true) => Some('ㅉ'),
        (5, 5, _) => Some('ㅌ'),
        (5, 6, _) => Some('ㅛ'),
        (5, 7, _) => Some('ㅋ'),
        _ => None,
    }
}

/// Intel 8255A PPI state mapped at MSX I/O ports `$A8..=$AB`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Ppi8255 {
    /// Port A (`$A8`): primary slot select register (`p0 | (p1<<2) | (p2<<4) | (p3<<6)`).
    port_a: u8,
    /// Port C (`$AA`): bits 0..3 = KB row, bit 4 = cassette motor (active-low), bit 5 = CASOUT,
    /// bit 6 = CAPS LED (active-low), bit 7 = key click 1-bit audio.
    port_c: u8,
    /// Control word (`$AB`, MSX standard `0x82`: Port A out, Port B in, Port C out).
    control: u8,
    /// Host-pressed keyboard matrix bits (`1` = pressed; Port B returns inverted active-low).
    keyboard_matrix: [u8; MSX_KB_ROWS],
    /// Active physical keyboard layout (`Intl`, `Jis`, or `Korean2Bulsik`).
    layout: KeyboardLayout,
}

impl Default for Ppi8255 {
    fn default() -> Self {
        Self::new(KeyboardLayout::Intl)
    }
}

impl Ppi8255 {
    /// Creates a new PPI initialized to standard MSX power-on defaults (motor OFF, LEDs OFF).
    pub const fn new(layout: KeyboardLayout) -> Self {
        Self {
            port_a: 0x00,
            // Motor off (bit 4 = 1), CAPS LED off (bit 6 = 1), row 0 selected.
            port_c: 0x50,
            control: 0x82,
            keyboard_matrix: [0u8; MSX_KB_ROWS],
            layout,
        }
    }

    /// Resets the PPI registers (preserves configured keyboard layout).
    pub fn reset(&mut self) {
        self.port_a = 0x00;
        self.port_c = 0x50;
        self.control = 0x82;
        self.keyboard_matrix = [0u8; MSX_KB_ROWS];
    }

    /// Reads an 8255 PPI port (`port & 0x03`: `0=$A8`, `1=$A9`, `2=$AA`, `3=$AB`).
    #[inline]
    pub fn read_port(&self, port: u8) -> u8 {
        match port & 0x03 {
            0 => self.port_a,
            1 => self.read_keyboard_row(),
            2 => self.port_c,
            3 => self.control,
            _ => 0xFF,
        }
    }

    /// Writes an 8255 PPI port (`port & 0x03`: `0=$A8`, `1=$A9`, `2=$AA`, `3=$AB`).
    ///
    /// Returns `true` if Port A (`$A8`, primary slot register) changed.
    #[inline]
    pub fn write_port(&mut self, port: u8, value: u8) -> bool {
        match port & 0x03 {
            0 => {
                let changed = self.port_a != value;
                self.port_a = value;
                changed
            }
            // Port B is input-only on MSX.
            1 => false,
            2 => {
                self.port_c = value;
                false
            }
            3 => {
                if (value & 0x80) != 0 {
                    // Mode Set command: updates control word and resets output latches on 8255.
                    let changed = self.port_a != 0;
                    self.control = value;
                    self.port_a = 0x00;
                    self.port_c = 0x00;
                    changed
                } else {
                    // Bit Set/Reset (BSR) mode on Port C: bits 3..1 select bit, bit 0 sets value.
                    let bit = (value >> 1) & 0x07;
                    let mask = 1u8 << bit;
                    if (value & 0x01) != 0 {
                        self.port_c |= mask;
                    } else {
                        self.port_c &= !mask;
                    }
                    false
                }
            }
            _ => false,
        }
    }

    /// Reads the currently selected keyboard matrix row (active-low: `0` = pressed, `1` = released).
    #[inline]
    pub fn read_keyboard_row(&self) -> u8 {
        let row = (self.port_c & 0x0F) as usize;
        if row < MSX_KB_ROWS {
            !self.keyboard_matrix[row]
        } else {
            0xFF
        }
    }

    /// Updates keyboard matrix state and layout from a host [`InputFrame`].
    #[inline]
    pub fn update_from_input_frame(&mut self, input: &InputFrame) {
        self.keyboard_matrix
            .copy_from_slice(&input.keyboard_matrix[..MSX_KB_ROWS]);
        self.layout = input.layout();
    }

    /// Sets or clears a raw keyboard matrix cell `(row, col)` (`row < 11`, `col < 8`).
    #[inline]
    pub fn set_matrix_key(&mut self, row: u8, col: u8, pressed: bool) {
        if (row as usize) < MSX_KB_ROWS && col < MSX_KB_COLS as u8 {
            let mask = 1u8 << col;
            if pressed {
                self.keyboard_matrix[row as usize] |= mask;
            } else {
                self.keyboard_matrix[row as usize] &= !mask;
            }
        }
    }

    /// Sets or clears a logical [`MsxKey`] using the active [`KeyboardLayout`].
    #[inline]
    pub fn set_key(&mut self, key: MsxKey, pressed: bool) {
        let (row, col) = key.matrix_position(self.layout);
        self.set_matrix_key(row, col, pressed);
    }

    /// Clears all pressed keys.
    #[inline]
    pub fn clear_keys(&mut self) {
        self.keyboard_matrix = [0u8; MSX_KB_ROWS];
    }

    #[inline]
    pub const fn layout(&self) -> KeyboardLayout {
        self.layout
    }

    #[inline]
    pub fn set_layout(&mut self, layout: KeyboardLayout) {
        self.layout = layout;
    }

    /// Primary slot register value (`$A8`).
    #[inline]
    pub const fn primary_slot_reg(&self) -> u8 {
        self.port_a
    }

    /// Currently selected keyboard row (`Port C & 0x0F`).
    #[inline]
    pub const fn selected_keyboard_row(&self) -> u8 {
        self.port_c & 0x0F
    }

    /// Returns `true` when the cassette motor relay is energized (Port C bit 4 active-low: `0` = ON).
    #[inline]
    pub const fn cassette_motor_on(&self) -> bool {
        (self.port_c & (1 << 4)) == 0
    }

    /// Current cassette write signal level (Port C bit 5, `CASOUT`).
    #[inline]
    pub const fn cassette_out(&self) -> bool {
        (self.port_c & (1 << 5)) != 0
    }

    /// Returns `true` when the CAPS LOCK LED is lit (Port C bit 6 active-low: `0` = ON).
    #[inline]
    pub const fn caps_led_on(&self) -> bool {
        (self.port_c & (1 << 6)) == 0
    }

    /// Current 1-bit key-click DAC level (Port C bit 7).
    #[inline]
    pub const fn key_click_bit(&self) -> bool {
        (self.port_c & (1 << 7)) != 0
    }

    /// Key-click audio contribution in `f32` (`0.0` or `+0.25`).
    #[inline]
    pub const fn key_click_sample(&self) -> f32 {
        if self.key_click_bit() {
            0.25
        } else {
            0.0
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ppi_slot_select_bsr_and_leds() {
        let mut ppi = Ppi8255::new(KeyboardLayout::Intl);
        assert!(!ppi.cassette_motor_on());
        assert!(!ppi.caps_led_on());

        // Port A ($A8) primary slot select
        assert!(ppi.write_port(0xA8, 0xE4));
        assert_eq!(ppi.read_port(0xA8), 0xE4);
        assert_eq!(ppi.primary_slot_reg(), 0xE4);

        // BSR bit 4 = 0 -> motor ON
        ppi.write_port(0xAB, 4 << 1);
        assert!(ppi.cassette_motor_on());
        // BSR bit 6 = 0 -> CAPS LED ON
        ppi.write_port(0xAB, 6 << 1);
        assert!(ppi.caps_led_on());
        // BSR bit 7 = 1 -> key click high
        ppi.write_port(0xAB, (7 << 1) | 1);
        assert!(ppi.key_click_bit());
        assert!(ppi.key_click_sample() > 0.0);

        // BSR bit 4 = 1 -> motor OFF
        ppi.write_port(0xAB, (4 << 1) | 1);
        assert!(!ppi.cassette_motor_on());
    }

    #[test]
    fn ppi_keyboard_matrix_intl_jis_and_korean_2bulsik() {
        let mut ppi = Ppi8255::new(KeyboardLayout::Korean2Bulsik);
        // Press Korean Hangul toggle (한/영 -> Row 6 Col 4) and Hanja (한자 -> Row 6 Col 2)
        ppi.set_key(MsxKey::KoreanHangul, true);
        ppi.set_key(MsxKey::KoreanHanja, true);
        ppi.write_port(0xAA, 0x50 | 6); // select row 6
        let row6 = ppi.read_port(0xA9);
        assert_eq!(row6, !(1u8 << 4 | 1u8 << 2));

        // Verify Korean 2-bulsik Jamo mapping (e.g., Q=ㅂ/ㅃ, K=ㅏ, R=ㄱ/ㄲ)
        let (q_r, q_c) = MsxKey::Q.matrix_position(KeyboardLayout::Korean2Bulsik);
        assert_eq!(korean_2bulsik_jamo(q_r, q_c, false), Some('ㅂ'));
        assert_eq!(korean_2bulsik_jamo(q_r, q_c, true), Some('ㅃ'));
        let (k_r, k_c) = MsxKey::K.matrix_position(KeyboardLayout::Korean2Bulsik);
        assert_eq!(korean_2bulsik_jamo(k_r, k_c, false), Some('ㅏ'));

        // Verify Row 2 Col 0 = Quote ('/") and Row 2 Col 1 = Backquote (`/~) across all layouts
        for layout in [
            KeyboardLayout::Intl,
            KeyboardLayout::Jis,
            KeyboardLayout::Korean2Bulsik,
        ] {
            assert_eq!(MsxKey::Quote.matrix_position(layout), (2, 0));
            assert_eq!(MsxKey::Backquote.matrix_position(layout), (2, 1));
        }
        ppi.set_layout(KeyboardLayout::Intl);
        ppi.set_key(MsxKey::Quote, true);
        ppi.write_port(0xAA, 0x50 | 2);
        assert_eq!(ppi.read_port(0xA9), !(1u8 << 0));
        ppi.set_key(MsxKey::Quote, false);
        ppi.set_key(MsxKey::Backquote, true);
        assert_eq!(ppi.read_port(0xA9), !(1u8 << 1));

        // Verify InputFrame ingestion + JIS layout switch
        let mut frame = InputFrame::neutral();
        frame.keyboard_layout = KeyboardLayout::Jis as u8;
        frame.set_matrix_key(8, 0, true); // Space
        ppi.update_from_input_frame(&frame);
        assert_eq!(ppi.layout(), KeyboardLayout::Jis);
        ppi.write_port(0xAA, 0x50 | 8);
        assert_eq!(ppi.read_port(0xA9), !(1u8 << 0));

        // Out-of-range row (>= 11) reads 0xFF
        ppi.write_port(0xAA, 0x50 | 12);
        assert_eq!(ppi.read_port(0xA9), 0xFF);

        let bytes = postcard::to_allocvec(&ppi).expect("serialize PPI");
        let restored: Ppi8255 = postcard::from_bytes(&bytes).expect("deserialize PPI");
        assert_eq!(restored, ppi);
    }
}
