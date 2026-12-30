// SPDX-License-Identifier: MIT
//! Shared WebAssembly 1.0 MVP binary format constants and LEB128 helpers.

use alloc::vec::Vec;

use crate::validate::WasmValidateError;

/// WebAssembly 1.0 binary magic (`\0asm`).
pub const WASM_MAGIC: [u8; 4] = [0x00, 0x61, 0x73, 0x6D];

/// WebAssembly 1.0 binary version (`1`).
pub const WASM_VERSION: [u8; 4] = [0x01, 0x00, 0x00, 0x00];

/// WebAssembly 1.0 value type encodings.
pub mod valtype {
    pub const EMPTY: u8 = 0x40;
    pub const I32: u8 = 0x7F;
    pub const I64: u8 = 0x7E;
    pub const F32: u8 = 0x7D;
    pub const F64: u8 = 0x7C;
}

/// WebAssembly 1.0 MVP opcode bytes.
pub mod op {
    // Control instructions
    pub const UNREACHABLE: u8 = 0x00;
    pub const NOP: u8 = 0x01;
    pub const BLOCK: u8 = 0x02;
    pub const LOOP: u8 = 0x03;
    pub const IF: u8 = 0x04;
    pub const ELSE: u8 = 0x05;
    pub const END: u8 = 0x0B;
    pub const BR: u8 = 0x0C;
    pub const BR_IF: u8 = 0x0D;
    pub const BR_TABLE: u8 = 0x0E;
    pub const RETURN: u8 = 0x0F;
    pub const CALL: u8 = 0x10;

    // Parametric instructions
    pub const DROP: u8 = 0x1A;
    pub const SELECT: u8 = 0x1B;

    // Variable instructions
    pub const LOCAL_GET: u8 = 0x20;
    pub const LOCAL_SET: u8 = 0x21;
    pub const LOCAL_TEE: u8 = 0x22;

    // Memory instructions
    pub const I32_LOAD: u8 = 0x28;
    pub const I64_LOAD: u8 = 0x29;
    pub const I32_LOAD8_S: u8 = 0x2C;
    pub const I32_LOAD8_U: u8 = 0x2D;
    pub const I32_LOAD16_S: u8 = 0x2E;
    pub const I32_LOAD16_U: u8 = 0x2F;
    pub const I64_LOAD8_S: u8 = 0x30;
    pub const I64_LOAD8_U: u8 = 0x31;
    pub const I64_LOAD16_S: u8 = 0x32;
    pub const I64_LOAD16_U: u8 = 0x33;
    pub const I64_LOAD32_S: u8 = 0x34;
    pub const I64_LOAD32_U: u8 = 0x35;
    pub const I32_STORE: u8 = 0x36;
    pub const I64_STORE: u8 = 0x37;
    pub const I32_STORE8: u8 = 0x3A;
    pub const I32_STORE16: u8 = 0x3B;
    pub const I64_STORE8: u8 = 0x3C;
    pub const I64_STORE16: u8 = 0x3D;
    pub const I64_STORE32: u8 = 0x3E;

    // Constants
    pub const I32_CONST: u8 = 0x41;
    pub const I64_CONST: u8 = 0x42;

    // i32 comparisons
    pub const I32_EQZ: u8 = 0x45;
    pub const I32_EQ: u8 = 0x46;
    pub const I32_NE: u8 = 0x47;
    pub const I32_LT_S: u8 = 0x48;
    pub const I32_LT_U: u8 = 0x49;
    pub const I32_GT_S: u8 = 0x4A;
    pub const I32_GT_U: u8 = 0x4B;
    pub const I32_LE_S: u8 = 0x4C;
    pub const I32_LE_U: u8 = 0x4D;
    pub const I32_GE_S: u8 = 0x4E;
    pub const I32_GE_U: u8 = 0x4F;

    // i64 comparisons
    pub const I64_EQZ: u8 = 0x50;
    pub const I64_EQ: u8 = 0x51;
    pub const I64_NE: u8 = 0x52;
    pub const I64_LT_S: u8 = 0x53;
    pub const I64_LT_U: u8 = 0x54;
    pub const I64_GT_S: u8 = 0x55;
    pub const I64_GT_U: u8 = 0x56;
    pub const I64_LE_S: u8 = 0x57;
    pub const I64_LE_U: u8 = 0x58;
    pub const I64_GE_S: u8 = 0x59;
    pub const I64_GE_U: u8 = 0x5A;

    // i32 numeric ops
    pub const I32_CLZ: u8 = 0x67;
    pub const I32_CTZ: u8 = 0x68;
    pub const I32_POPCNT: u8 = 0x69;
    pub const I32_ADD: u8 = 0x6A;
    pub const I32_SUB: u8 = 0x6B;
    pub const I32_MUL: u8 = 0x6C;
    pub const I32_DIV_S: u8 = 0x6D;
    pub const I32_DIV_U: u8 = 0x6E;
    pub const I32_REM_S: u8 = 0x6F;
    pub const I32_REM_U: u8 = 0x70;
    pub const I32_AND: u8 = 0x71;
    pub const I32_OR: u8 = 0x72;
    pub const I32_XOR: u8 = 0x73;
    pub const I32_SHL: u8 = 0x74;
    pub const I32_SHR_S: u8 = 0x75;
    pub const I32_SHR_U: u8 = 0x76;
    pub const I32_ROTL: u8 = 0x77;
    pub const I32_ROTR: u8 = 0x78;

    // i64 numeric ops
    pub const I64_CLZ: u8 = 0x79;
    pub const I64_CTZ: u8 = 0x7A;
    pub const I64_POPCNT: u8 = 0x7B;
    pub const I64_ADD: u8 = 0x7C;
    pub const I64_SUB: u8 = 0x7D;
    pub const I64_MUL: u8 = 0x7E;
    pub const I64_DIV_S: u8 = 0x7F;
    pub const I64_DIV_U: u8 = 0x80;
    pub const I64_REM_S: u8 = 0x81;
    pub const I64_REM_U: u8 = 0x82;
    pub const I64_AND: u8 = 0x83;
    pub const I64_OR: u8 = 0x84;
    pub const I64_XOR: u8 = 0x85;
    pub const I64_SHL: u8 = 0x86;
    pub const I64_SHR_S: u8 = 0x87;
    pub const I64_SHR_U: u8 = 0x88;
    pub const I64_ROTL: u8 = 0x89;
    pub const I64_ROTR: u8 = 0x8A;

    // Conversions
    pub const I32_WRAP_I64: u8 = 0xA7;
    pub const I64_EXTEND_I32_S: u8 = 0xAC;
    pub const I64_EXTEND_I32_U: u8 = 0xAD;
}

/// Encodes an unsigned 32-bit integer as canonical LEB128.
#[inline]
pub fn push_u32_leb(out: &mut Vec<u8>, mut val: u32) {
    loop {
        let mut byte = (val & 0x7F) as u8;
        val >>= 7;
        if val != 0 {
            byte |= 0x80;
        }
        out.push(byte);
        if val == 0 {
            break;
        }
    }
}

/// Encodes a signed 32-bit integer as canonical SLEB128.
#[inline]
pub fn push_i32_leb(out: &mut Vec<u8>, mut val: i32) {
    loop {
        let byte = (val & 0x7F) as u8;
        val >>= 7;
        let done = (val == 0 && (byte & 0x40) == 0) || (val == -1 && (byte & 0x40) != 0);
        if done {
            out.push(byte);
            break;
        }
        out.push(byte | 0x80);
    }
}

/// Encodes a signed 64-bit integer as canonical SLEB128.
#[inline]
pub fn push_i64_leb(out: &mut Vec<u8>, mut val: i64) {
    loop {
        let byte = (val & 0x7F) as u8;
        val >>= 7;
        let done = (val == 0 && (byte & 0x40) == 0) || (val == -1 && (byte & 0x40) != 0);
        if done {
            out.push(byte);
            break;
        }
        out.push(byte | 0x80);
    }
}

/// Encodes a length-prefixed UTF-8 WebAssembly name.
#[inline]
pub fn push_str(out: &mut Vec<u8>, s: &str) {
    push_u32_leb(out, s.len() as u32);
    out.extend_from_slice(s.as_bytes());
}

/// Appends a WebAssembly section (`id || u32_leb(len) || payload`).
#[inline]
pub fn push_section(out: &mut Vec<u8>, id: u8, payload: &[u8]) {
    out.push(id);
    push_u32_leb(out, payload.len() as u32);
    out.extend_from_slice(payload);
}

/// Zero-copy binary reader over a WebAssembly 1.0 byte slice.
pub struct Reader<'a> {
    pub bytes: &'a [u8],
    pub pos: usize,
}

impl<'a> Reader<'a> {
    #[inline]
    pub const fn new(bytes: &'a [u8]) -> Self {
        Self { bytes, pos: 0 }
    }

    #[inline]
    pub const fn remaining(&self) -> usize {
        self.bytes.len().saturating_sub(self.pos)
    }

    #[inline]
    pub fn read_u8(&mut self) -> Result<u8, WasmValidateError> {
        let b = *self
            .bytes
            .get(self.pos)
            .ok_or(WasmValidateError::UnexpectedEof)?;
        self.pos += 1;
        Ok(b)
    }

    #[inline]
    pub fn read_bytes(&mut self, n: usize) -> Result<&'a [u8], WasmValidateError> {
        let end = self
            .pos
            .checked_add(n)
            .ok_or(WasmValidateError::UnexpectedEof)?;
        if end > self.bytes.len() {
            return Err(WasmValidateError::UnexpectedEof);
        }
        let slice = &self.bytes[self.pos..end];
        self.pos = end;
        Ok(slice)
    }

    pub fn read_u32_leb(&mut self) -> Result<u32, WasmValidateError> {
        let mut result = 0u32;
        let mut shift = 0u32;
        for _ in 0..5 {
            let b = self.read_u8()?;
            if shift == 28 && (b & 0xF0) != 0 {
                return Err(WasmValidateError::InvalidLeb128);
            }
            result |= u32::from(b & 0x7F) << shift;
            if (b & 0x80) == 0 {
                return Ok(result);
            }
            shift += 7;
        }
        Err(WasmValidateError::InvalidLeb128)
    }

    pub fn read_i32_leb(&mut self) -> Result<i32, WasmValidateError> {
        let mut result = 0i32;
        let mut shift = 0u32;
        for _ in 0..5 {
            let b = self.read_u8()?;
            if shift == 28 {
                let sign_ok = (b & 0x78) == 0 || (b & 0x78) == 0x78;
                if (b & 0x80) != 0 || !sign_ok {
                    return Err(WasmValidateError::InvalidLeb128);
                }
            }
            result |= i32::from(b & 0x7F).wrapping_shl(shift);
            shift += 7;
            if (b & 0x80) == 0 {
                if shift < 32 && (b & 0x40) != 0 {
                    result |= !0i32 << shift;
                }
                return Ok(result);
            }
        }
        Err(WasmValidateError::InvalidLeb128)
    }

    pub fn read_i64_leb(&mut self) -> Result<i64, WasmValidateError> {
        let mut result = 0i64;
        let mut shift = 0u32;
        for _ in 0..10 {
            let b = self.read_u8()?;
            if shift == 63 && b != 0x00 && b != 0x7F {
                return Err(WasmValidateError::InvalidLeb128);
            }
            result |= i64::from(b & 0x7F).wrapping_shl(shift);
            shift += 7;
            if (b & 0x80) == 0 {
                if shift < 64 && (b & 0x40) != 0 {
                    result |= !0i64 << shift;
                }
                return Ok(result);
            }
        }
        Err(WasmValidateError::InvalidLeb128)
    }

    pub fn read_str(&mut self) -> Result<&'a str, WasmValidateError> {
        let len = self.read_u32_leb()? as usize;
        let bytes = self.read_bytes(len)?;
        core::str::from_utf8(bytes).map_err(|_| WasmValidateError::InvalidUtf8)
    }
}

/// Validates a WebAssembly 1.0 value type byte (`i32`, `i64`, `f32`, `f64`).
#[inline]
pub const fn check_valtype(b: u8) -> Result<u8, WasmValidateError> {
    match b {
        valtype::I32 | valtype::I64 | valtype::F32 | valtype::F64 => Ok(b),
        _ => Err(WasmValidateError::InvalidValType),
    }
}

/// Validates a WebAssembly 1.0 MVP block type (`0x40` empty or a single value type).
#[inline]
pub const fn check_blocktype(b: u8) -> Result<Option<u8>, WasmValidateError> {
    if b == valtype::EMPTY {
        Ok(None)
    } else {
        match check_valtype(b) {
            Ok(vt) => Ok(Some(vt)),
            Err(e) => Err(e),
        }
    }
}
