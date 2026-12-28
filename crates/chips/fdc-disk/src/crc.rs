// SPDX-License-Identifier: MIT
//! IBM System 34 / MFM CRC-16-CCITT helper (polynomial `0x1021`, init `0xFFFF`).

/// Initial CRC-16-CCITT seed before any bytes.
pub const CRC16_INIT: u16 = 0xFFFF;

/// CRC-16-CCITT state after shifting three `0xA1` MFM sync marks (`0xCDB4`).
pub const CRC16_POST_3XA1: u16 = 0xCDB4;

/// Compile-time generated 256-entry CRC-16-CCITT lookup table (polynomial `0x1021`).
const CRC16_TABLE: [u16; 256] = {
    let mut table = [0u16; 256];
    let mut i = 0usize;
    while i < 256 {
        let mut crc = (i as u16) << 8;
        let mut bit = 0;
        while bit < 8 {
            if (crc & 0x8000) != 0 {
                crc = (crc << 1) ^ 0x1021;
            } else {
                crc <<= 1;
            }
            bit += 1;
        }
        table[i] = crc;
        i += 1;
    }
    table
};

/// Updates a running CRC-16-CCITT accumulator with one byte.
#[inline]
pub const fn crc16_byte(crc: u16, byte: u8) -> u16 {
    let idx = ((crc >> 8) as u8 ^ byte) as usize;
    (crc << 8) ^ CRC16_TABLE[idx]
}

/// Updates a running CRC-16-CCITT accumulator across a byte slice.
#[inline]
pub fn crc16_update(mut crc: u16, bytes: &[u8]) -> u16 {
    for &b in bytes {
        crc = crc16_byte(crc, b);
    }
    crc
}

/// Computes the MFM CRC-16-CCITT for an ID or Data field preceded by three `0xA1` sync marks.
#[inline]
pub fn crc16_mfm_field(address_mark: u8, payload: &[u8]) -> u16 {
    let crc = crc16_byte(CRC16_POST_3XA1, address_mark);
    crc16_update(crc, payload)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn post_3xa1_constant_matches_runtime() {
        let computed = crc16_update(CRC16_INIT, &[0xA1, 0xA1, 0xA1]);
        assert_eq!(computed, CRC16_POST_3XA1);
    }

    #[test]
    fn standard_check_vector() {
        // CRC-16/CCITT-FALSE of "123456789" is 0x29B1.
        assert_eq!(crc16_update(CRC16_INIT, b"123456789"), 0x29B1);
    }
}
