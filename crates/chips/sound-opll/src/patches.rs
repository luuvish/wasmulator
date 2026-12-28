// SPDX-License-Identifier: MIT
//! Clean-room YM2413 (OPLL) and Konami VRC7 8-byte instrument patch definitions.
//!
//! Each patch uses the exact 8-byte YM2413 hardware register layout (`$00..=$07`):
//! - `[0]`: Modulator AM(7) VIB(6) EG(5) KSR(4) MULT(3..0)
//! - `[1]`: Carrier   AM(7) VIB(6) EG(5) KSR(4) MULT(3..0)
//! - `[2]`: Modulator KSL(7..6) TL(5..0)
//! - `[3]`: Carrier   KSL(7..6) WF_C(4) WF_M(3) FB(2..0)
//! - `[4]`: Modulator AR(7..4) DR(3..0)
//! - `[5]`: Carrier   AR(7..4) DR(3..0)
//! - `[6]`: Modulator SL(7..4) RR(3..0)
//! - `[7]`: Carrier   SL(7..4) RR(3..0)

/// Decoded operator parameters extracted from an 8-byte OPLL patch.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct OperatorParams {
    pub am: bool,
    pub vib: bool,
    pub sustained: bool,
    pub ksr: bool,
    pub mult: u8,
    pub ksl: u8,
    pub tl: u8,
    pub half_wave: bool,
    pub fb: u8,
    pub ar: u8,
    pub dr: u8,
    pub sl: u8,
    pub rr: u8,
}

/// Decoded 2-operator patch (modulator + carrier).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct PatchParams {
    pub modulator: OperatorParams,
    pub carrier: OperatorParams,
}

impl PatchParams {
    /// Decode an 8-byte hardware patch (`$00..=$07`) into modulator & carrier parameters.
    #[inline]
    pub const fn from_bytes(b: [u8; 8]) -> Self {
        Self {
            modulator: OperatorParams {
                am: (b[0] & 0x80) != 0,
                vib: (b[0] & 0x40) != 0,
                sustained: (b[0] & 0x20) != 0,
                ksr: (b[0] & 0x10) != 0,
                mult: b[0] & 0x0F,
                ksl: (b[2] >> 6) & 0x03,
                tl: b[2] & 0x3F,
                half_wave: (b[3] & 0x08) != 0,
                fb: b[3] & 0x07,
                ar: (b[4] >> 4) & 0x0F,
                dr: b[4] & 0x0F,
                sl: (b[6] >> 4) & 0x0F,
                rr: b[6] & 0x0F,
            },
            carrier: OperatorParams {
                am: (b[1] & 0x80) != 0,
                vib: (b[1] & 0x40) != 0,
                sustained: (b[1] & 0x20) != 0,
                ksr: (b[1] & 0x10) != 0,
                mult: b[1] & 0x0F,
                ksl: (b[3] >> 6) & 0x03,
                tl: 0,
                half_wave: (b[3] & 0x10) != 0,
                fb: 0,
                ar: (b[5] >> 4) & 0x0F,
                dr: b[5] & 0x0F,
                sl: (b[7] >> 4) & 0x0F,
                rr: b[7] & 0x0F,
            },
        }
    }
}

/// Built-in 15 melody instrument patches for YM2413 (MSX-MUSIC / FM-PAC).
///
/// Indexed `0..15` corresponding to instrument numbers `1..=15`:
/// 1: Violin, 2: Guitar, 3: Piano, 4: Flute, 5: Clarinet, 6: Oboe,
/// 7: Trumpet, 8: Organ, 9: Horn, 10: Synthesizer, 11: Harpsichord,
/// 12: Vibraphone, 13: Synth Bass, 14: Acoustic Bass, 15: Electric Guitar.
pub const YM2413_MELODY_PATCHES: [[u8; 8]; 15] = [
    [0x71, 0x61, 0x1E, 0x17, 0xD0, 0x78, 0x00, 0x17], // 1: Violin
    [0x13, 0x41, 0x1A, 0x0D, 0xD8, 0xF7, 0x23, 0x13], // 2: Guitar
    [0x13, 0x01, 0x99, 0x00, 0xF2, 0xC4, 0x21, 0x23], // 3: Piano
    [0x11, 0x61, 0x0E, 0x07, 0x8D, 0x64, 0x70, 0x27], // 4: Flute
    [0x32, 0x21, 0x1E, 0x06, 0xE1, 0x76, 0x01, 0x28], // 5: Clarinet
    [0x31, 0x22, 0x16, 0x05, 0xE0, 0x71, 0x00, 0x18], // 6: Oboe
    [0x21, 0x61, 0x1D, 0x07, 0x82, 0x81, 0x11, 0x07], // 7: Trumpet
    [0x33, 0x21, 0x2D, 0x13, 0xB0, 0x70, 0x00, 0x07], // 8: Organ
    [0x61, 0x61, 0x1B, 0x06, 0x64, 0x65, 0x10, 0x17], // 9: Horn
    [0x41, 0x61, 0x0B, 0x18, 0x85, 0xF7, 0x71, 0x07], // 10: Synthesizer
    [0x33, 0x01, 0x83, 0x11, 0xEA, 0xEF, 0x10, 0x04], // 11: Harpsichord
    [0x17, 0xC1, 0x24, 0x07, 0xF8, 0xF8, 0x22, 0x12], // 12: Vibraphone
    [0x61, 0x50, 0x0C, 0x05, 0xC2, 0xF5, 0x20, 0x42], // 13: Synthesizer Bass
    [0x01, 0x01, 0x55, 0x03, 0xC9, 0x95, 0x03, 0x02], // 14: Acoustic Bass
    [0x61, 0x41, 0x89, 0x03, 0xF1, 0xE4, 0x40, 0x13], // 15: Electric Guitar
];

/// Built-in 3 rhythm channel patch pairs for YM2413 (channels 6, 7, 8 in rhythm mode):
/// - `[0]`: Bass Drum (ch 6 mod+car)
/// - `[1]`: Hi-Hat (ch 7 mod) + Snare Drum (ch 7 car)
/// - `[2]`: Tom-Tom (ch 8 mod) + Top Cymbal (ch 8 car)
pub const YM2413_RHYTHM_PATCHES: [[u8; 8]; 3] = [
    [0x01, 0x01, 0x18, 0x0F, 0xDF, 0xF8, 0x6A, 0x6D], // BD
    [0x01, 0x01, 0x00, 0x00, 0xC8, 0xD8, 0xA7, 0x68], // HH / SD
    [0x05, 0x01, 0x00, 0x00, 0xF8, 0xAA, 0x59, 0x55], // TOM / TC
];

/// Built-in 15 melody instrument patches for Konami VRC7 (NES mapper 85).
///
/// Indexed `0..15` corresponding to instrument numbers `1..=15`:
/// 1: Bell, 2: Guitar, 3: Piano, 4: Flute, 5: Clarinet, 6: Rattling Bell,
/// 7: Trumpet, 8: Reed Organ, 9: Soft Bell, 10: Xylophone, 11: Vibraphone,
/// 12: Brass, 13: Bass Guitar, 14: Synthesizer, 15: Chorus.
pub const VRC7_MELODY_PATCHES: [[u8; 8]; 15] = [
    [0x03, 0x21, 0x05, 0x06, 0xE8, 0x81, 0x42, 0x27], // 1: Bell
    [0x13, 0x41, 0x14, 0x0D, 0xD8, 0xF6, 0x23, 0x12], // 2: Guitar
    [0x11, 0x11, 0x08, 0x08, 0xFA, 0xB2, 0x20, 0x12], // 3: Piano
    [0x31, 0x61, 0x0C, 0x07, 0xA8, 0x64, 0x61, 0x27], // 4: Flute
    [0x32, 0x21, 0x1E, 0x06, 0xE1, 0x76, 0x01, 0x28], // 5: Clarinet
    [0x02, 0x01, 0x06, 0x00, 0xA3, 0xE2, 0xF4, 0xF4], // 6: Rattling Bell
    [0x21, 0x61, 0x1D, 0x07, 0x82, 0x81, 0x11, 0x07], // 7: Trumpet
    [0x23, 0x21, 0x22, 0x17, 0xA2, 0x72, 0x01, 0x17], // 8: Reed Organ
    [0x35, 0x11, 0x25, 0x00, 0x40, 0x73, 0x72, 0x01], // 9: Soft Bell
    [0xB5, 0x01, 0x0F, 0x0F, 0xA8, 0xA5, 0x51, 0x02], // 10: Xylophone
    [0x17, 0xC1, 0x24, 0x07, 0xF8, 0xF8, 0x22, 0x12], // 11: Vibraphone
    [0x71, 0x23, 0x11, 0x06, 0x65, 0x74, 0x18, 0x16], // 12: Brass
    [0x01, 0x02, 0xD3, 0x05, 0xC9, 0x95, 0x03, 0x02], // 13: Bass Guitar
    [0x61, 0x63, 0x0C, 0x00, 0x94, 0xC0, 0x33, 0xF6], // 14: Synthesizer
    [0x21, 0x72, 0x0D, 0x00, 0xC1, 0xD5, 0x56, 0x06], // 15: Chorus
];
