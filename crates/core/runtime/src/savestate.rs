// SPDX-License-Identifier: MIT
//! `WMLT` binary SaveState container (52-byte header + CRC32C + optional `lz4_flex` compression).

use wasmulator_core_api::{
    CoreError, Machine, SaveStateError, SaveStateReader, SaveStateWriter, SystemId,
};

use crate::hash::crc32c;

/// 4-byte container magic (`0x57, 0x4D, 0x4C, 0x54`).
pub const WMLT_MAGIC: [u8; 4] = *b"WMLT";
/// Current `WMLT` container format version.
pub const WMLT_CONTAINER_VERSION: u16 = 1;
/// Exact fixed `WMLT` binary header length in bytes.
pub const WMLT_HEADER_LEN: usize = 52;
/// Header flag bit 0: payload is compressed with `lz4_flex` raw block compression.
pub const WMLT_FLAG_LZ4_COMPRESSED: u16 = 1 << 0;
/// Hard safety cap on uncompressed SaveState payload (128 MiB) to guard against corrupt files.
pub const WMLT_MAX_UNCOMPRESSED_BYTES: usize = 128 * 1024 * 1024;

/// Parsed 52-byte `WMLT` SaveState container header.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct WmltHeader {
    pub container_version: u16,
    pub flags: u16,
    pub system_id: SystemId,
    pub system_schema_version: u16,
    pub uncompressed_len: u32,
    pub payload_crc32c: u32,
    pub media_fingerprint: [u8; 32],
}

impl WmltHeader {
    #[inline]
    pub const fn is_compressed(&self) -> bool {
        (self.flags & WMLT_FLAG_LZ4_COMPRESSED) != 0
    }

    pub fn to_bytes(&self) -> [u8; WMLT_HEADER_LEN] {
        let mut out = [0u8; WMLT_HEADER_LEN];
        out[0..4].copy_from_slice(&WMLT_MAGIC);
        out[4..6].copy_from_slice(&self.container_version.to_le_bytes());
        out[6..8].copy_from_slice(&self.flags.to_le_bytes());
        out[8..10].copy_from_slice(&(self.system_id as u16).to_le_bytes());
        out[10..12].copy_from_slice(&self.system_schema_version.to_le_bytes());
        out[12..16].copy_from_slice(&self.uncompressed_len.to_le_bytes());
        out[16..20].copy_from_slice(&self.payload_crc32c.to_le_bytes());
        out[20..52].copy_from_slice(&self.media_fingerprint);
        out
    }

    pub fn from_bytes(raw: &[u8]) -> Result<Self, SaveStateError> {
        if raw.len() < WMLT_HEADER_LEN {
            return Err(SaveStateError::TruncatedData);
        }
        if raw[0..4] != WMLT_MAGIC {
            return Err(SaveStateError::InvalidMagic);
        }
        let container_version = u16::from_le_bytes([raw[4], raw[5]]);
        if container_version != WMLT_CONTAINER_VERSION {
            return Err(SaveStateError::UnsupportedContainerVersion(
                container_version,
            ));
        }
        let flags = u16::from_le_bytes([raw[6], raw[7]]);
        let raw_sys = u16::from_le_bytes([raw[8], raw[9]]);
        let system_id =
            SystemId::from_u16(raw_sys).ok_or(SaveStateError::UnknownSystemId(raw_sys))?;
        let system_schema_version = u16::from_le_bytes([raw[10], raw[11]]);
        let uncompressed_len = u32::from_le_bytes([raw[12], raw[13], raw[14], raw[15]]);
        let payload_crc32c = u32::from_le_bytes([raw[16], raw[17], raw[18], raw[19]]);
        let mut media_fingerprint = [0u8; 32];
        media_fingerprint.copy_from_slice(&raw[20..52]);
        Ok(Self {
            container_version,
            flags,
            system_id,
            system_schema_version,
            uncompressed_len,
            payload_crc32c,
            media_fingerprint,
        })
    }
}

/// Options controlling `WMLT` SaveState container encoding.
#[derive(Copy, Clone, Debug)]
pub struct WmltOptions {
    pub compress: bool,
    pub media_fingerprint: [u8; 32],
}

impl Default for WmltOptions {
    fn default() -> Self {
        Self {
            compress: true,
            media_fingerprint: [0u8; 32],
        }
    }
}

/// Schema compatibility enforcement policy during SaveState loading.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum SchemaPolicy {
    /// Pre-v1.0 policy: reject any schema version mismatch cleanly.
    StrictExact,
    /// Post-v1.0 policy: accept schemas in `[min_version, current_version]` for section migration.
    AllowBackwardCompatible { min_version: u16 },
}

/// Wraps a populated [`SaveStateWriter`] into a complete `WMLT` container byte vector.
pub fn encode_wmlt(
    writer: &SaveStateWriter,
    options: WmltOptions,
) -> Result<Vec<u8>, SaveStateError> {
    let raw = writer.payload();
    if raw.len() > WMLT_MAX_UNCOMPRESSED_BYTES {
        return Err(SaveStateError::PayloadTooLarge(raw.len()));
    }
    let uncompressed_len =
        u32::try_from(raw.len()).map_err(|_| SaveStateError::PayloadTooLarge(raw.len()))?;
    let checksum = crc32c(raw);

    let (flags, body) = if options.compress {
        (WMLT_FLAG_LZ4_COMPRESSED, lz4_flex::block::compress(raw))
    } else {
        (0u16, raw.to_vec())
    };

    let header = WmltHeader {
        container_version: WMLT_CONTAINER_VERSION,
        flags,
        system_id: writer.system_id(),
        system_schema_version: writer.schema_version(),
        uncompressed_len,
        payload_crc32c: checksum,
        media_fingerprint: options.media_fingerprint,
    };

    let mut out = Vec::with_capacity(WMLT_HEADER_LEN + body.len());
    out.extend_from_slice(&header.to_bytes());
    out.extend_from_slice(&body);
    Ok(out)
}

/// Validates a `WMLT` container (magic, version, system, schema, fingerprint, CRC32C) and returns
/// `(WmltHeader, SaveStateReader)`.
pub fn decode_wmlt(
    bytes: &[u8],
    expected_system: Option<SystemId>,
    expected_schema: Option<(u16, SchemaPolicy)>,
    expected_fingerprint: Option<[u8; 32]>,
) -> Result<(WmltHeader, SaveStateReader), SaveStateError> {
    let header = WmltHeader::from_bytes(bytes)?;

    if let Some(sys) = expected_system {
        if header.system_id != sys {
            return Err(SaveStateError::SystemMismatch {
                expected: sys,
                actual: header.system_id,
            });
        }
    }

    if let Some((current_schema, policy)) = expected_schema {
        let ok = match policy {
            SchemaPolicy::StrictExact => header.system_schema_version == current_schema,
            SchemaPolicy::AllowBackwardCompatible { min_version } => {
                header.system_schema_version >= min_version
                    && header.system_schema_version <= current_schema
            }
        };
        if !ok {
            return Err(SaveStateError::SchemaVersionMismatch {
                expected: current_schema,
                actual: header.system_schema_version,
            });
        }
    }

    if let Some(fp) = expected_fingerprint {
        if fp != [0u8; 32]
            && header.media_fingerprint != [0u8; 32]
            && header.media_fingerprint != fp
        {
            return Err(SaveStateError::FingerprintMismatch);
        }
    }

    let expected_len = header.uncompressed_len as usize;
    if expected_len > WMLT_MAX_UNCOMPRESSED_BYTES {
        return Err(SaveStateError::PayloadTooLarge(expected_len));
    }

    let body = &bytes[WMLT_HEADER_LEN..];
    let payload = if header.is_compressed() {
        lz4_flex::block::decompress(body, expected_len)
            .map_err(|e| SaveStateError::CompressionError(e.to_string()))?
    } else {
        if body.len() != expected_len {
            return Err(SaveStateError::TruncatedData);
        }
        body.to_vec()
    };

    if payload.len() != expected_len {
        return Err(SaveStateError::TruncatedData);
    }

    let actual_crc = crc32c(&payload);
    if actual_crc != header.payload_crc32c {
        return Err(SaveStateError::ChecksumMismatch {
            expected: header.payload_crc32c,
            actual: actual_crc,
        });
    }

    let reader =
        SaveStateReader::from_payload(header.system_id, header.system_schema_version, payload)?;
    Ok((header, reader))
}

/// High-level helper that serializes a [`Machine`] into a `WMLT` container byte vector.
pub fn save_machine_state(
    machine: &dyn Machine,
    schema_version: u16,
    compress: bool,
) -> Result<Vec<u8>, CoreError> {
    let sys_id = machine.descriptor().id;
    let mut writer = SaveStateWriter::new(sys_id, schema_version);
    machine.save_state(&mut writer)?;
    let bytes = encode_wmlt(
        &writer,
        WmltOptions {
            compress,
            media_fingerprint: machine.media_fingerprint(),
        },
    )?;
    Ok(bytes)
}

/// High-level helper that verifies a `WMLT` container and restores state into `machine`.
pub fn load_machine_state(
    machine: &mut dyn Machine,
    bytes: &[u8],
    expected_schema: u16,
    policy: SchemaPolicy,
    verify_fingerprint: bool,
) -> Result<WmltHeader, CoreError> {
    let sys_id = machine.descriptor().id;
    let fp = if verify_fingerprint {
        Some(machine.media_fingerprint())
    } else {
        None
    };
    let (header, mut reader) =
        decode_wmlt(bytes, Some(sys_id), Some((expected_schema, policy)), fp)?;
    machine.load_state(&mut reader)?;
    Ok(header)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wmlt_round_trip_compressed_and_uncompressed() {
        let mut writer = SaveStateWriter::new(SystemId::Nes, 3);
        let ram = vec![0x42u8; 4096];
        writer.write_section_bytes("WRAM", 1, &ram).unwrap();
        writer.write_section_bytes("PPU", 1, &[1, 2, 3, 4]).unwrap();

        let fp = [0xABu8; 32];
        let compressed = encode_wmlt(
            &writer,
            WmltOptions {
                compress: true,
                media_fingerprint: fp,
            },
        )
        .unwrap();
        let uncompressed = encode_wmlt(
            &writer,
            WmltOptions {
                compress: false,
                media_fingerprint: fp,
            },
        )
        .unwrap();
        assert!(compressed.len() < uncompressed.len());

        let (hdr, reader) = decode_wmlt(
            &compressed,
            Some(SystemId::Nes),
            Some((3, SchemaPolicy::StrictExact)),
            Some(fp),
        )
        .unwrap();
        assert!(hdr.is_compressed());
        assert_eq!(hdr.media_fingerprint, fp);
        assert_eq!(reader.read_section_bytes("WRAM").unwrap().1, &ram[..]);
        assert_eq!(reader.read_section_bytes("PPU").unwrap().1, &[1, 2, 3, 4]);

        // Uncompressed decode works identically.
        let (hdr2, reader2) = decode_wmlt(
            &uncompressed,
            Some(SystemId::Nes),
            Some((3, SchemaPolicy::StrictExact)),
            Some(fp),
        )
        .unwrap();
        assert!(!hdr2.is_compressed());
        assert_eq!(reader2.read_section_bytes("PPU").unwrap().1, &[1, 2, 3, 4]);
    }

    #[test]
    fn wmlt_rejects_corrupt_crc_and_schema_mismatch() {
        let mut writer = SaveStateWriter::new(SystemId::Snes, 2);
        writer
            .write_section_bytes("CPU_65816", 1, &[9, 8, 7, 6])
            .unwrap();
        let mut bytes = encode_wmlt(&writer, WmltOptions::default()).unwrap();

        // Schema mismatch under StrictExact.
        let err = decode_wmlt(
            &bytes,
            Some(SystemId::Snes),
            Some((3, SchemaPolicy::StrictExact)),
            None,
        )
        .unwrap_err();
        assert_eq!(
            err,
            SaveStateError::SchemaVersionMismatch {
                expected: 3,
                actual: 2
            }
        );

        // Allowed under backward-compatible migration range [1..=3].
        assert!(decode_wmlt(
            &bytes,
            Some(SystemId::Snes),
            Some((3, SchemaPolicy::AllowBackwardCompatible { min_version: 1 })),
            None,
        )
        .is_ok());

        // Corrupt a byte in the compressed body -> checksum or decompression failure.
        let last = bytes.len() - 1;
        bytes[last] ^= 0xFF;
        let corrupt = decode_wmlt(&bytes, Some(SystemId::Snes), None, None).unwrap_err();
        assert!(matches!(
            corrupt,
            SaveStateError::ChecksumMismatch { .. }
                | SaveStateError::CompressionError(_)
                | SaveStateError::TruncatedData
        ));
    }

    #[test]
    fn wmlt_round_trip_for_gb_and_rejects_reserved_system_ids() {
        let mut writer = SaveStateWriter::new(SystemId::Gb, 1);
        let wram = vec![0xA5u8; 8 * 4096];
        writer
            .write_section_bytes("CPU_SM83", 1, &[0x01, 0xB0, 0x00, 0x13])
            .unwrap();
        writer.write_section_bytes("WRAM", 1, &wram).unwrap();

        let fp = [0x77u8; 32];
        let encoded = encode_wmlt(
            &writer,
            WmltOptions {
                compress: true,
                media_fingerprint: fp,
            },
        )
        .unwrap();
        // Wire discriminant 7 (LE) stored at header offset 8..10.
        assert_eq!(u16::from_le_bytes([encoded[8], encoded[9]]), 7);

        let (hdr, reader) = decode_wmlt(
            &encoded,
            Some(SystemId::Gb),
            Some((1, SchemaPolicy::StrictExact)),
            Some(fp),
        )
        .unwrap();
        assert_eq!(hdr.system_id, SystemId::Gb);
        assert_eq!(reader.read_section_bytes("WRAM").unwrap().1, &wram[..]);
        assert_eq!(
            reader.read_section_bytes("CPU_SM83").unwrap().1,
            &[0x01, 0xB0, 0x00, 0x13]
        );

        // Cross-system mismatch rejected cleanly.
        assert_eq!(
            decode_wmlt(&encoded, Some(SystemId::Nes), None, None).unwrap_err(),
            SaveStateError::SystemMismatch {
                expected: SystemId::Nes,
                actual: SystemId::Gb,
            }
        );

        // SystemId::Psx = 8, SystemId::Pce = 9, SystemId::Pc88 = 10, SystemId::Md = 11,
        // SystemId::Sms = 12, SystemId::X68k = 13, SystemId::Pc98 = 14, SystemId::N64 = 15,
        // SystemId::Dc = 16, SystemId::Saturn = 17, SystemId::NeoGeo = 18, SystemId::Cps = 19,
        // SystemId::Ws = 20, SystemId::Ngp = 21, SystemId::Vb = 22, SystemId::Dos = 23,
        // SystemId::FmTowns = 24, SystemId::C64 = 25, SystemId::Amiga = 26,
        // SystemId::Coleco = 27, SystemId::Atari = 28, SystemId::Lynx = 29,
        // SystemId::Sega32x = 30, and SystemId::Mcd = 31 are active in
        // WMLT headers.
        for (raw_id, expected) in [
            (8u16, SystemId::Psx),
            (11u16, SystemId::Md),
            (12u16, SystemId::Sms),
            (13u16, SystemId::X68k),
            (14u16, SystemId::Pc98),
            (15u16, SystemId::N64),
            (16u16, SystemId::Dc),
            (17u16, SystemId::Saturn),
            (18u16, SystemId::NeoGeo),
            (19u16, SystemId::Cps),
            (20u16, SystemId::Ws),
            (21u16, SystemId::Ngp),
            (22u16, SystemId::Vb),
            (23u16, SystemId::Dos),
            (24u16, SystemId::FmTowns),
            (25u16, SystemId::C64),
            (26u16, SystemId::Amiga),
            (27u16, SystemId::Coleco),
            (28u16, SystemId::Atari),
            (29u16, SystemId::Lynx),
            (30u16, SystemId::Sega32x),
            (31u16, SystemId::Mcd),
        ] {
            let mut active_raw = encoded.clone();
            active_raw[8..10].copy_from_slice(&raw_id.to_le_bytes());
            assert_eq!(
                WmltHeader::from_bytes(&active_raw).unwrap().system_id,
                expected
            );
        }

        // Reserved discriminants (`32..=35`) remain rejected as UnknownSystemId.
        for reserved in [32u16, 33, 34, 35] {
            let mut raw = encoded.clone();
            raw[8..10].copy_from_slice(&reserved.to_le_bytes());
            assert_eq!(
                WmltHeader::from_bytes(&raw).unwrap_err(),
                SaveStateError::UnknownSystemId(reserved)
            );
        }
    }

    #[test]
    fn wmlt_round_trip_for_pce_and_rejects_reserved_system_ids() {
        let mut writer = SaveStateWriter::new(SystemId::Pce, 1);
        let wram = vec![0x5Au8; 8 * 1024];
        let arcade_ram = vec![0xC3u8; 2 * 1024 * 1024];
        writer
            .write_section_bytes("CPU_HUC6280", 1, &[0xE0, 0x00, 0xFF, 0xF8])
            .unwrap();
        writer
            .write_section_bytes("VDC_VCE", 1, &[0x01, 0x55, 0xAA, 0x02])
            .unwrap();
        writer.write_section_bytes("WRAM", 1, &wram).unwrap();
        writer
            .write_section_bytes("MAIN_RAM", 1, &arcade_ram)
            .unwrap();

        let fp = [0x99u8; 32];
        let compressed = encode_wmlt(
            &writer,
            WmltOptions {
                compress: true,
                media_fingerprint: fp,
            },
        )
        .unwrap();
        let uncompressed = encode_wmlt(
            &writer,
            WmltOptions {
                compress: false,
                media_fingerprint: fp,
            },
        )
        .unwrap();
        assert!(compressed.len() < uncompressed.len());
        // Wire discriminant 9 (LE) stored at header offset 8..10.
        assert_eq!(u16::from_le_bytes([compressed[8], compressed[9]]), 9);

        let (hdr, reader) = decode_wmlt(
            &compressed,
            Some(SystemId::Pce),
            Some((1, SchemaPolicy::StrictExact)),
            Some(fp),
        )
        .unwrap();
        assert!(hdr.is_compressed());
        assert_eq!(hdr.system_id, SystemId::Pce);
        assert_eq!(
            reader.read_section_bytes("CPU_HUC6280").unwrap().1,
            &[0xE0, 0x00, 0xFF, 0xF8]
        );
        assert_eq!(reader.read_section_bytes("WRAM").unwrap().1, &wram[..]);
        assert_eq!(
            reader.read_section_bytes("MAIN_RAM").unwrap().1,
            &arcade_ram[..]
        );

        let (hdr_raw, reader_raw) = decode_wmlt(
            &uncompressed,
            Some(SystemId::Pce),
            Some((1, SchemaPolicy::StrictExact)),
            Some(fp),
        )
        .unwrap();
        assert!(!hdr_raw.is_compressed());
        assert_eq!(hdr_raw.system_id, SystemId::Pce);
        assert_eq!(
            reader_raw.read_section_bytes("VDC_VCE").unwrap().1,
            &[0x01, 0x55, 0xAA, 0x02]
        );

        // Cross-system mismatch rejected cleanly.
        assert_eq!(
            decode_wmlt(&compressed, Some(SystemId::Gb), None, None).unwrap_err(),
            SaveStateError::SystemMismatch {
                expected: SystemId::Gb,
                actual: SystemId::Pce,
            }
        );

        // Reserved discriminants (`32..=35`) remain rejected as UnknownSystemId.
        for reserved in [32u16, 33, 34, 35] {
            let mut raw = compressed.clone();
            raw[8..10].copy_from_slice(&reserved.to_le_bytes());
            assert_eq!(
                WmltHeader::from_bytes(&raw).unwrap_err(),
                SaveStateError::UnknownSystemId(reserved)
            );
        }
    }

    #[test]
    fn wmlt_round_trip_for_x68k_and_rejects_reserved_system_ids() {
        let mut writer = SaveStateWriter::new(SystemId::X68k, 1);
        let main_ram = vec![0x68u8; 2 * 1024 * 1024];
        let tvram = vec![0x5Au8; 64 * 1024];
        writer
            .write_section_bytes("CPU_M68K", 1, &[0x00, 0xFF, 0x00, 0x00])
            .unwrap();
        writer
            .write_section_bytes("CRTC_VICON", 1, &[0x02, 0x00, 0x02, 0x00])
            .unwrap();
        writer
            .write_section_bytes("MAIN_RAM", 1, &main_ram)
            .unwrap();
        writer.write_section_bytes("TVRAM", 1, &tvram).unwrap();

        let fp = [0x68u8; 32];
        let compressed = encode_wmlt(
            &writer,
            WmltOptions {
                compress: true,
                media_fingerprint: fp,
            },
        )
        .unwrap();
        let uncompressed = encode_wmlt(
            &writer,
            WmltOptions {
                compress: false,
                media_fingerprint: fp,
            },
        )
        .unwrap();
        assert!(compressed.len() < uncompressed.len());
        // Wire discriminant 13 (LE) stored at header offset 8..10.
        assert_eq!(u16::from_le_bytes([compressed[8], compressed[9]]), 13);

        let (hdr, reader) = decode_wmlt(
            &compressed,
            Some(SystemId::X68k),
            Some((1, SchemaPolicy::StrictExact)),
            Some(fp),
        )
        .unwrap();
        assert!(hdr.is_compressed());
        assert_eq!(hdr.system_id, SystemId::X68k);
        assert_eq!(
            reader.read_section_bytes("CPU_M68K").unwrap().1,
            &[0x00, 0xFF, 0x00, 0x00]
        );
        assert_eq!(
            reader.read_section_bytes("MAIN_RAM").unwrap().1,
            &main_ram[..]
        );
        assert_eq!(reader.read_section_bytes("TVRAM").unwrap().1, &tvram[..]);

        // Cross-system mismatch rejected cleanly.
        assert_eq!(
            decode_wmlt(&compressed, Some(SystemId::Pc88), None, None).unwrap_err(),
            SaveStateError::SystemMismatch {
                expected: SystemId::Pc88,
                actual: SystemId::X68k,
            }
        );

        // Reserved discriminants (`32..=35`) remain rejected as UnknownSystemId.
        for reserved in [32u16, 33, 34, 35] {
            let mut raw = compressed.clone();
            raw[8..10].copy_from_slice(&reserved.to_le_bytes());
            assert_eq!(
                WmltHeader::from_bytes(&raw).unwrap_err(),
                SaveStateError::UnknownSystemId(reserved)
            );
        }
    }

    #[test]
    fn wmlt_round_trip_for_n64_and_rejects_reserved_system_ids() {
        let mut writer = SaveStateWriter::new(SystemId::N64, 1);
        let rdram = vec![0x64u8; 4 * 1024 * 1024];
        writer
            .write_section_bytes("CPU", 1, &[0x80, 0x00, 0x04, 0x00])
            .unwrap();
        writer
            .write_section_bytes("RCP", 1, &[0x02, 0x02, 0x01, 0x02])
            .unwrap();
        writer.write_section_bytes("MAIN_RAM", 1, &rdram).unwrap();

        let fp = [0x64u8; 32];
        let compressed = encode_wmlt(
            &writer,
            WmltOptions {
                compress: true,
                media_fingerprint: fp,
            },
        )
        .unwrap();
        let uncompressed = encode_wmlt(
            &writer,
            WmltOptions {
                compress: false,
                media_fingerprint: fp,
            },
        )
        .unwrap();
        assert!(compressed.len() < uncompressed.len());
        // Wire discriminant 15 (LE) stored at header offset 8..10.
        assert_eq!(u16::from_le_bytes([compressed[8], compressed[9]]), 15);

        let (hdr, reader) = decode_wmlt(
            &compressed,
            Some(SystemId::N64),
            Some((1, SchemaPolicy::StrictExact)),
            Some(fp),
        )
        .unwrap();
        assert!(hdr.is_compressed());
        assert_eq!(hdr.system_id, SystemId::N64);
        assert_eq!(
            reader.read_section_bytes("CPU").unwrap().1,
            &[0x80, 0x00, 0x04, 0x00]
        );
        assert_eq!(reader.read_section_bytes("MAIN_RAM").unwrap().1, &rdram[..]);

        // Cross-system mismatch rejected cleanly.
        assert_eq!(
            decode_wmlt(&compressed, Some(SystemId::Psx), None, None).unwrap_err(),
            SaveStateError::SystemMismatch {
                expected: SystemId::Psx,
                actual: SystemId::N64,
            }
        );

        // Reserved discriminants (`32..=35`) remain rejected as UnknownSystemId.
        for reserved in [32u16, 33, 34, 35] {
            let mut raw = compressed.clone();
            raw[8..10].copy_from_slice(&reserved.to_le_bytes());
            assert_eq!(
                WmltHeader::from_bytes(&raw).unwrap_err(),
                SaveStateError::UnknownSystemId(reserved)
            );
        }
    }

    #[test]
    fn wmlt_round_trip_for_dc_and_rejects_reserved_system_ids() {
        let mut writer = SaveStateWriter::new(SystemId::Dc, 1);
        let main_ram = vec![0xDCu8; 256 * 1024];
        writer
            .write_section_bytes("CPU_SH4", 1, &[0x00, 0x00, 0x01, 0x8C])
            .unwrap();
        writer
            .write_section_bytes("PVR2", 1, &[0xDB, 0x11, 0xFD, 0x17])
            .unwrap();
        writer
            .write_section_bytes("MAIN_RAM", 1, &main_ram)
            .unwrap();

        let fp = [0xDCu8; 32];
        let compressed = encode_wmlt(
            &writer,
            WmltOptions {
                compress: true,
                media_fingerprint: fp,
            },
        )
        .unwrap();
        let uncompressed = encode_wmlt(
            &writer,
            WmltOptions {
                compress: false,
                media_fingerprint: fp,
            },
        )
        .unwrap();
        assert!(compressed.len() < uncompressed.len());
        // Wire discriminant 16 (LE) stored at header offset 8..10.
        assert_eq!(u16::from_le_bytes([compressed[8], compressed[9]]), 16);

        let (hdr, reader) = decode_wmlt(
            &compressed,
            Some(SystemId::Dc),
            Some((1, SchemaPolicy::StrictExact)),
            Some(fp),
        )
        .unwrap();
        assert!(hdr.is_compressed());
        assert_eq!(hdr.system_id, SystemId::Dc);
        assert_eq!(
            reader.read_section_bytes("CPU_SH4").unwrap().1,
            &[0x00, 0x00, 0x01, 0x8C]
        );
        assert_eq!(
            reader.read_section_bytes("MAIN_RAM").unwrap().1,
            &main_ram[..]
        );

        let (hdr_raw, reader_raw) = decode_wmlt(
            &uncompressed,
            Some(SystemId::Dc),
            Some((1, SchemaPolicy::StrictExact)),
            Some(fp),
        )
        .unwrap();
        assert!(!hdr_raw.is_compressed());
        assert_eq!(hdr_raw.system_id, SystemId::Dc);
        assert_eq!(
            reader_raw.read_section_bytes("PVR2").unwrap().1,
            &[0xDB, 0x11, 0xFD, 0x17]
        );

        // Cross-system mismatch rejected cleanly.
        assert_eq!(
            decode_wmlt(&compressed, Some(SystemId::N64), None, None).unwrap_err(),
            SaveStateError::SystemMismatch {
                expected: SystemId::N64,
                actual: SystemId::Dc,
            }
        );

        // Reserved discriminants (`32..=35`) remain rejected as UnknownSystemId.
        for reserved in [32u16, 33, 34, 35] {
            let mut raw = compressed.clone();
            raw[8..10].copy_from_slice(&reserved.to_le_bytes());
            assert_eq!(
                WmltHeader::from_bytes(&raw).unwrap_err(),
                SaveStateError::UnknownSystemId(reserved)
            );
        }
    }

    #[test]
    fn wmlt_round_trip_for_saturn_and_rejects_reserved_system_ids() {
        let mut writer = SaveStateWriter::new(SystemId::Saturn, 1);
        let wram_h = vec![0x5Au8; 64 * 1024];
        let wram_l = vec![0xA5u8; 64 * 1024];
        writer
            .write_section_bytes("CPU_SH2_M", 1, &[0x06, 0x00, 0x40, 0x00])
            .unwrap();
        writer
            .write_section_bytes("VDP1_VDP2", 1, &[0x00, 0x01, 0x02, 0x03])
            .unwrap();
        writer.write_section_bytes("WRAM_H", 1, &wram_h).unwrap();
        writer.write_section_bytes("WRAM_L", 1, &wram_l).unwrap();

        let fp = [0x5Au8; 32];
        let compressed = encode_wmlt(
            &writer,
            WmltOptions {
                compress: true,
                media_fingerprint: fp,
            },
        )
        .unwrap();
        let uncompressed = encode_wmlt(
            &writer,
            WmltOptions {
                compress: false,
                media_fingerprint: fp,
            },
        )
        .unwrap();
        assert!(compressed.len() < uncompressed.len());
        // Wire discriminant 17 (LE) stored at header offset 8..10.
        assert_eq!(u16::from_le_bytes([compressed[8], compressed[9]]), 17);

        let (hdr, reader) = decode_wmlt(
            &compressed,
            Some(SystemId::Saturn),
            Some((1, SchemaPolicy::StrictExact)),
            Some(fp),
        )
        .unwrap();
        assert!(hdr.is_compressed());
        assert_eq!(hdr.system_id, SystemId::Saturn);
        assert_eq!(reader.read_section_bytes("WRAM_H").unwrap().1, &wram_h[..]);
        assert_eq!(reader.read_section_bytes("WRAM_L").unwrap().1, &wram_l[..]);

        // Cross-system mismatch rejected cleanly.
        assert_eq!(
            decode_wmlt(&compressed, Some(SystemId::Dc), None, None).unwrap_err(),
            SaveStateError::SystemMismatch {
                expected: SystemId::Dc,
                actual: SystemId::Saturn,
            }
        );

        // Reserved discriminants (`32..=35`) remain rejected as UnknownSystemId.
        for reserved in [32u16, 33, 34, 35] {
            let mut raw = compressed.clone();
            raw[8..10].copy_from_slice(&reserved.to_le_bytes());
            assert_eq!(
                WmltHeader::from_bytes(&raw).unwrap_err(),
                SaveStateError::UnknownSystemId(reserved)
            );
        }
    }

    #[test]
    fn wmlt_round_trip_for_sega32x_and_rejects_reserved_system_ids() {
        let mut writer = SaveStateWriter::new(SystemId::Sega32x, 1);
        let m68k_wram = vec![0x68u8; 64 * 1024];
        let sdram = vec![0x32u8; 256 * 1024];
        writer
            .write_section_bytes("MARS_SYS", 1, &[0x4D, 0x41, 0x52, 0x53])
            .unwrap();
        writer
            .write_section_bytes("M68K_WRAM", 1, &m68k_wram)
            .unwrap();
        writer.write_section_bytes("SDRAM", 1, &sdram).unwrap();

        let fp = [0x32u8; 32];
        let compressed = encode_wmlt(
            &writer,
            WmltOptions {
                compress: true,
                media_fingerprint: fp,
            },
        )
        .unwrap();
        let uncompressed = encode_wmlt(
            &writer,
            WmltOptions {
                compress: false,
                media_fingerprint: fp,
            },
        )
        .unwrap();
        assert!(compressed.len() < uncompressed.len());
        // Wire discriminant 30 (LE) stored at header offset 8..10.
        assert_eq!(u16::from_le_bytes([compressed[8], compressed[9]]), 30);

        let (hdr, reader) = decode_wmlt(
            &compressed,
            Some(SystemId::Sega32x),
            Some((1, SchemaPolicy::StrictExact)),
            Some(fp),
        )
        .unwrap();
        assert!(hdr.is_compressed());
        assert_eq!(hdr.system_id, SystemId::Sega32x);
        assert_eq!(
            reader.read_section_bytes("M68K_WRAM").unwrap().1,
            &m68k_wram[..]
        );
        assert_eq!(reader.read_section_bytes("SDRAM").unwrap().1, &sdram[..]);

        // Cross-system mismatch rejected cleanly.
        assert_eq!(
            decode_wmlt(&compressed, Some(SystemId::Md), None, None).unwrap_err(),
            SaveStateError::SystemMismatch {
                expected: SystemId::Md,
                actual: SystemId::Sega32x,
            }
        );

        // Reserved discriminants (`32..=35`) remain rejected as UnknownSystemId.
        for reserved in [32u16, 33, 34, 35] {
            let mut raw = compressed.clone();
            raw[8..10].copy_from_slice(&reserved.to_le_bytes());
            assert_eq!(
                WmltHeader::from_bytes(&raw).unwrap_err(),
                SaveStateError::UnknownSystemId(reserved)
            );
        }
    }

    #[test]
    fn wmlt_round_trip_for_neogeo_and_rejects_reserved_system_ids() {
        let mut writer = SaveStateWriter::new(SystemId::NeoGeo, 1);
        let m68k_wram = vec![0x18u8; 64 * 1024];
        let z80_ram = vec![0x80u8; 2 * 1024];
        writer
            .write_section_bytes("CPU_M68K", 1, &[0x00, 0x10, 0x00, 0x00])
            .unwrap();
        writer
            .write_section_bytes("LSPC2", 1, &[0x01, 0x40, 0x00, 0xE0])
            .unwrap();
        writer
            .write_section_bytes("M68K_WRAM", 1, &m68k_wram)
            .unwrap();
        writer.write_section_bytes("Z80_RAM", 1, &z80_ram).unwrap();

        let fp = [0x18u8; 32];
        let compressed = encode_wmlt(
            &writer,
            WmltOptions {
                compress: true,
                media_fingerprint: fp,
            },
        )
        .unwrap();
        let uncompressed = encode_wmlt(
            &writer,
            WmltOptions {
                compress: false,
                media_fingerprint: fp,
            },
        )
        .unwrap();
        assert!(compressed.len() < uncompressed.len());
        // Wire discriminant 18 (LE) stored at header offset 8..10.
        assert_eq!(u16::from_le_bytes([compressed[8], compressed[9]]), 18);

        let (hdr, reader) = decode_wmlt(
            &compressed,
            Some(SystemId::NeoGeo),
            Some((1, SchemaPolicy::StrictExact)),
            Some(fp),
        )
        .unwrap();
        assert!(hdr.is_compressed());
        assert_eq!(hdr.system_id, SystemId::NeoGeo);
        assert_eq!(
            reader.read_section_bytes("M68K_WRAM").unwrap().1,
            &m68k_wram[..]
        );
        assert_eq!(
            reader.read_section_bytes("Z80_RAM").unwrap().1,
            &z80_ram[..]
        );

        let (hdr_raw, reader_raw) = decode_wmlt(
            &uncompressed,
            Some(SystemId::NeoGeo),
            Some((1, SchemaPolicy::StrictExact)),
            Some(fp),
        )
        .unwrap();
        assert!(!hdr_raw.is_compressed());
        assert_eq!(hdr_raw.system_id, SystemId::NeoGeo);
        assert_eq!(
            reader_raw.read_section_bytes("LSPC2").unwrap().1,
            &[0x01, 0x40, 0x00, 0xE0]
        );

        // Cross-system mismatch rejected cleanly.
        assert_eq!(
            decode_wmlt(&compressed, Some(SystemId::Cps), None, None).unwrap_err(),
            SaveStateError::SystemMismatch {
                expected: SystemId::Cps,
                actual: SystemId::NeoGeo,
            }
        );

        // Reserved discriminants (`32..=35`) remain rejected as UnknownSystemId.
        for reserved in [32u16, 33, 34, 35] {
            let mut raw = compressed.clone();
            raw[8..10].copy_from_slice(&reserved.to_le_bytes());
            assert_eq!(
                WmltHeader::from_bytes(&raw).unwrap_err(),
                SaveStateError::UnknownSystemId(reserved)
            );
        }
    }

    #[test]
    fn wmlt_round_trip_for_cps_and_rejects_reserved_system_ids() {
        let mut writer = SaveStateWriter::new(SystemId::Cps, 1);
        let m68k_wram = vec![0x19u8; 64 * 1024];
        let gfx_ram = vec![0x5Au8; 192 * 1024];
        let z80_ram = vec![0xA5u8; 4 * 1024];
        writer
            .write_section_bytes("CPU_M68K", 1, &[0x00, 0xFF, 0x00, 0x00])
            .unwrap();
        writer
            .write_section_bytes("CPS_PPU", 1, &[0x01, 0x80, 0x00, 0xE0])
            .unwrap();
        writer
            .write_section_bytes("M68K_WRAM", 1, &m68k_wram)
            .unwrap();
        writer.write_section_bytes("GFX_RAM", 1, &gfx_ram).unwrap();
        writer.write_section_bytes("Z80_RAM", 1, &z80_ram).unwrap();

        let fp = [0x19u8; 32];
        let compressed = encode_wmlt(
            &writer,
            WmltOptions {
                compress: true,
                media_fingerprint: fp,
            },
        )
        .unwrap();
        let uncompressed = encode_wmlt(
            &writer,
            WmltOptions {
                compress: false,
                media_fingerprint: fp,
            },
        )
        .unwrap();
        assert!(compressed.len() < uncompressed.len());
        // Wire discriminant 19 (LE) stored at header offset 8..10.
        assert_eq!(u16::from_le_bytes([compressed[8], compressed[9]]), 19);

        let (hdr, reader) = decode_wmlt(
            &compressed,
            Some(SystemId::Cps),
            Some((1, SchemaPolicy::StrictExact)),
            Some(fp),
        )
        .unwrap();
        assert!(hdr.is_compressed());
        assert_eq!(hdr.system_id, SystemId::Cps);
        assert_eq!(
            reader.read_section_bytes("M68K_WRAM").unwrap().1,
            &m68k_wram[..]
        );
        assert_eq!(
            reader.read_section_bytes("GFX_RAM").unwrap().1,
            &gfx_ram[..]
        );
        assert_eq!(
            reader.read_section_bytes("Z80_RAM").unwrap().1,
            &z80_ram[..]
        );

        let (hdr_raw, reader_raw) = decode_wmlt(
            &uncompressed,
            Some(SystemId::Cps),
            Some((1, SchemaPolicy::StrictExact)),
            Some(fp),
        )
        .unwrap();
        assert!(!hdr_raw.is_compressed());
        assert_eq!(hdr_raw.system_id, SystemId::Cps);
        assert_eq!(
            reader_raw.read_section_bytes("CPS_PPU").unwrap().1,
            &[0x01, 0x80, 0x00, 0xE0]
        );

        // Cross-system mismatch rejected cleanly.
        assert_eq!(
            decode_wmlt(&compressed, Some(SystemId::NeoGeo), None, None).unwrap_err(),
            SaveStateError::SystemMismatch {
                expected: SystemId::NeoGeo,
                actual: SystemId::Cps,
            }
        );

        // Reserved discriminants (`32..=35`) remain rejected as UnknownSystemId.
        for reserved in [32u16, 33, 34, 35] {
            let mut raw = compressed.clone();
            raw[8..10].copy_from_slice(&reserved.to_le_bytes());
            assert_eq!(
                WmltHeader::from_bytes(&raw).unwrap_err(),
                SaveStateError::UnknownSystemId(reserved)
            );
        }
    }

    #[test]
    fn wmlt_round_trip_for_ws_and_rejects_reserved_system_ids() {
        let mut writer = SaveStateWriter::new(SystemId::Ws, 1);
        let iram = vec![0x20u8; 64 * 1024];
        let sram = vec![0x5Au8; 32 * 1024];
        writer
            .write_section_bytes("CPU_V30MZ", 1, &[0xFF, 0xFF, 0x00, 0x00])
            .unwrap();
        writer
            .write_section_bytes("PPU_WS", 1, &[0xE0, 0x90, 0x01, 0x00])
            .unwrap();
        writer.write_section_bytes("IRAM", 1, &iram).unwrap();
        writer.write_section_bytes("SRAM", 1, &sram).unwrap();

        let fp = [0x20u8; 32];
        let compressed = encode_wmlt(
            &writer,
            WmltOptions {
                compress: true,
                media_fingerprint: fp,
            },
        )
        .unwrap();
        let uncompressed = encode_wmlt(
            &writer,
            WmltOptions {
                compress: false,
                media_fingerprint: fp,
            },
        )
        .unwrap();
        assert!(compressed.len() < uncompressed.len());
        // Wire discriminant 20 (LE) stored at header offset 8..10.
        assert_eq!(u16::from_le_bytes([compressed[8], compressed[9]]), 20);

        let (hdr, reader) = decode_wmlt(
            &compressed,
            Some(SystemId::Ws),
            Some((1, SchemaPolicy::StrictExact)),
            Some(fp),
        )
        .unwrap();
        assert!(hdr.is_compressed());
        assert_eq!(hdr.system_id, SystemId::Ws);
        assert_eq!(reader.read_section_bytes("IRAM").unwrap().1, &iram[..]);
        assert_eq!(reader.read_section_bytes("SRAM").unwrap().1, &sram[..]);

        let (hdr_raw, reader_raw) = decode_wmlt(
            &uncompressed,
            Some(SystemId::Ws),
            Some((1, SchemaPolicy::StrictExact)),
            Some(fp),
        )
        .unwrap();
        assert!(!hdr_raw.is_compressed());
        assert_eq!(hdr_raw.system_id, SystemId::Ws);
        assert_eq!(
            reader_raw.read_section_bytes("PPU_WS").unwrap().1,
            &[0xE0, 0x90, 0x01, 0x00]
        );

        // Cross-system mismatch rejected cleanly.
        assert_eq!(
            decode_wmlt(&compressed, Some(SystemId::Ngp), None, None).unwrap_err(),
            SaveStateError::SystemMismatch {
                expected: SystemId::Ngp,
                actual: SystemId::Ws,
            }
        );

        // Reserved discriminants (`32..=35`) remain rejected as UnknownSystemId.
        for reserved in [32u16, 33, 34, 35] {
            let mut raw = compressed.clone();
            raw[8..10].copy_from_slice(&reserved.to_le_bytes());
            assert_eq!(
                WmltHeader::from_bytes(&raw).unwrap_err(),
                SaveStateError::UnknownSystemId(reserved)
            );
        }
    }

    #[test]
    fn wmlt_round_trip_for_ngp_and_rejects_reserved_system_ids() {
        let mut writer = SaveStateWriter::new(SystemId::Ngp, 1);
        let main_ram = vec![0x21u8; 12 * 1024];
        let z80_ram = vec![0xA5u8; 4 * 1024];
        writer
            .write_section_bytes("CPU_TLCS900H", 1, &[0x00, 0x20, 0x00, 0x00])
            .unwrap();
        writer
            .write_section_bytes("K2GE", 1, &[0xA0, 0x98, 0x02, 0x00])
            .unwrap();
        writer
            .write_section_bytes("MAIN_RAM", 1, &main_ram)
            .unwrap();
        writer.write_section_bytes("Z80_RAM", 1, &z80_ram).unwrap();

        let fp = [0x21u8; 32];
        let compressed = encode_wmlt(
            &writer,
            WmltOptions {
                compress: true,
                media_fingerprint: fp,
            },
        )
        .unwrap();
        let uncompressed = encode_wmlt(
            &writer,
            WmltOptions {
                compress: false,
                media_fingerprint: fp,
            },
        )
        .unwrap();
        assert!(compressed.len() < uncompressed.len());
        // Wire discriminant 21 (LE) stored at header offset 8..10.
        assert_eq!(u16::from_le_bytes([compressed[8], compressed[9]]), 21);

        let (hdr, reader) = decode_wmlt(
            &compressed,
            Some(SystemId::Ngp),
            Some((1, SchemaPolicy::StrictExact)),
            Some(fp),
        )
        .unwrap();
        assert!(hdr.is_compressed());
        assert_eq!(hdr.system_id, SystemId::Ngp);
        assert_eq!(
            reader.read_section_bytes("MAIN_RAM").unwrap().1,
            &main_ram[..]
        );
        assert_eq!(
            reader.read_section_bytes("Z80_RAM").unwrap().1,
            &z80_ram[..]
        );

        let (hdr_raw, reader_raw) = decode_wmlt(
            &uncompressed,
            Some(SystemId::Ngp),
            Some((1, SchemaPolicy::StrictExact)),
            Some(fp),
        )
        .unwrap();
        assert!(!hdr_raw.is_compressed());
        assert_eq!(hdr_raw.system_id, SystemId::Ngp);
        assert_eq!(
            reader_raw.read_section_bytes("K2GE").unwrap().1,
            &[0xA0, 0x98, 0x02, 0x00]
        );

        // Cross-system mismatch rejected cleanly.
        assert_eq!(
            decode_wmlt(&compressed, Some(SystemId::Vb), None, None).unwrap_err(),
            SaveStateError::SystemMismatch {
                expected: SystemId::Vb,
                actual: SystemId::Ngp,
            }
        );

        // Reserved discriminants (`32..=35`) remain rejected as UnknownSystemId.
        for reserved in [32u16, 33, 34, 35] {
            let mut raw = compressed.clone();
            raw[8..10].copy_from_slice(&reserved.to_le_bytes());
            assert_eq!(
                WmltHeader::from_bytes(&raw).unwrap_err(),
                SaveStateError::UnknownSystemId(reserved)
            );
        }
    }

    #[test]
    fn wmlt_round_trip_for_vb_and_rejects_reserved_system_ids() {
        let mut writer = SaveStateWriter::new(SystemId::Vb, 1);
        let wram = vec![0x22u8; 64 * 1024];
        let sram = vec![0xC3u8; 8 * 1024];
        writer
            .write_section_bytes("CPU_V810", 1, &[0xFF, 0xFF, 0xFF, 0xF0])
            .unwrap();
        writer
            .write_section_bytes("VIP_VSU", 1, &[0x80, 0x01, 0xE0, 0x00])
            .unwrap();
        writer.write_section_bytes("WRAM", 1, &wram).unwrap();
        writer.write_section_bytes("SRAM", 1, &sram).unwrap();

        let fp = [0x22u8; 32];
        let compressed = encode_wmlt(
            &writer,
            WmltOptions {
                compress: true,
                media_fingerprint: fp,
            },
        )
        .unwrap();
        let uncompressed = encode_wmlt(
            &writer,
            WmltOptions {
                compress: false,
                media_fingerprint: fp,
            },
        )
        .unwrap();
        assert!(compressed.len() < uncompressed.len());
        // Wire discriminant 22 (LE) stored at header offset 8..10.
        assert_eq!(u16::from_le_bytes([compressed[8], compressed[9]]), 22);

        let (hdr, reader) = decode_wmlt(
            &compressed,
            Some(SystemId::Vb),
            Some((1, SchemaPolicy::StrictExact)),
            Some(fp),
        )
        .unwrap();
        assert!(hdr.is_compressed());
        assert_eq!(hdr.system_id, SystemId::Vb);
        assert_eq!(reader.read_section_bytes("WRAM").unwrap().1, &wram[..]);
        assert_eq!(reader.read_section_bytes("SRAM").unwrap().1, &sram[..]);

        let (hdr_raw, reader_raw) = decode_wmlt(
            &uncompressed,
            Some(SystemId::Vb),
            Some((1, SchemaPolicy::StrictExact)),
            Some(fp),
        )
        .unwrap();
        assert!(!hdr_raw.is_compressed());
        assert_eq!(hdr_raw.system_id, SystemId::Vb);
        assert_eq!(
            reader_raw.read_section_bytes("VIP_VSU").unwrap().1,
            &[0x80, 0x01, 0xE0, 0x00]
        );

        // Cross-system mismatch rejected cleanly.
        assert_eq!(
            decode_wmlt(&compressed, Some(SystemId::Ws), None, None).unwrap_err(),
            SaveStateError::SystemMismatch {
                expected: SystemId::Ws,
                actual: SystemId::Vb,
            }
        );

        // Reserved discriminants (`32..=35`) remain rejected as UnknownSystemId.
        for reserved in [32u16, 33, 34, 35] {
            let mut raw = compressed.clone();
            raw[8..10].copy_from_slice(&reserved.to_le_bytes());
            assert_eq!(
                WmltHeader::from_bytes(&raw).unwrap_err(),
                SaveStateError::UnknownSystemId(reserved)
            );
        }
    }

    #[test]
    fn wmlt_round_trip_for_dos_and_rejects_reserved_system_ids() {
        let mut writer = SaveStateWriter::new(SystemId::Dos, 1);
        let main_ram = vec![0x23u8; 256 * 1024];
        let vga_vram = vec![0x13u8; 64 * 1024];
        writer
            .write_section_bytes("CPU_X86", 1, &[0x00, 0x7C, 0x00, 0x00])
            .unwrap();
        writer
            .write_section_bytes("VGA_SVGA", 1, &[0x13, 0x40, 0x01, 0x00])
            .unwrap();
        writer
            .write_section_bytes("MAIN_RAM", 1, &main_ram)
            .unwrap();
        writer
            .write_section_bytes("VGA_VRAM", 1, &vga_vram)
            .unwrap();

        let fp = [0x23u8; 32];
        let compressed = encode_wmlt(
            &writer,
            WmltOptions {
                compress: true,
                media_fingerprint: fp,
            },
        )
        .unwrap();
        let uncompressed = encode_wmlt(
            &writer,
            WmltOptions {
                compress: false,
                media_fingerprint: fp,
            },
        )
        .unwrap();
        assert!(compressed.len() < uncompressed.len());
        // Wire discriminant 23 (LE) stored at header offset 8..10.
        assert_eq!(u16::from_le_bytes([compressed[8], compressed[9]]), 23);

        let (hdr, reader) = decode_wmlt(
            &compressed,
            Some(SystemId::Dos),
            Some((1, SchemaPolicy::StrictExact)),
            Some(fp),
        )
        .unwrap();
        assert!(hdr.is_compressed());
        assert_eq!(hdr.system_id, SystemId::Dos);
        assert_eq!(
            reader.read_section_bytes("MAIN_RAM").unwrap().1,
            &main_ram[..]
        );
        assert_eq!(
            reader.read_section_bytes("VGA_VRAM").unwrap().1,
            &vga_vram[..]
        );

        let (hdr_raw, reader_raw) = decode_wmlt(
            &uncompressed,
            Some(SystemId::Dos),
            Some((1, SchemaPolicy::StrictExact)),
            Some(fp),
        )
        .unwrap();
        assert!(!hdr_raw.is_compressed());
        assert_eq!(hdr_raw.system_id, SystemId::Dos);
        assert_eq!(
            reader_raw.read_section_bytes("VGA_SVGA").unwrap().1,
            &[0x13, 0x40, 0x01, 0x00]
        );

        // Cross-system mismatch rejected cleanly.
        assert_eq!(
            decode_wmlt(&compressed, Some(SystemId::FmTowns), None, None).unwrap_err(),
            SaveStateError::SystemMismatch {
                expected: SystemId::FmTowns,
                actual: SystemId::Dos,
            }
        );

        // Reserved discriminants (`32..=35`) remain rejected as UnknownSystemId.
        for reserved in [32u16, 33, 34, 35] {
            let mut raw = compressed.clone();
            raw[8..10].copy_from_slice(&reserved.to_le_bytes());
            assert_eq!(
                WmltHeader::from_bytes(&raw).unwrap_err(),
                SaveStateError::UnknownSystemId(reserved)
            );
        }
    }

    #[test]
    fn wmlt_round_trip_for_fmtowns_and_rejects_reserved_system_ids() {
        let mut writer = SaveStateWriter::new(SystemId::FmTowns, 1);
        let main_ram = vec![0x24u8; 256 * 1024];
        let vram = vec![0x5Au8; 128 * 1024];
        let pcm_ram = vec![0x80u8; 64 * 1024];
        writer
            .write_section_bytes("CPU_386DX", 1, &[0xF0, 0xFF, 0xFC, 0xFF])
            .unwrap();
        writer
            .write_section_bytes("TOWNS_CRTC", 1, &[0x80, 0x02, 0xE0, 0x01])
            .unwrap();
        writer
            .write_section_bytes("MAIN_RAM", 1, &main_ram)
            .unwrap();
        writer.write_section_bytes("VRAM", 1, &vram).unwrap();
        writer.write_section_bytes("PCM_RAM", 1, &pcm_ram).unwrap();

        let fp = [0x24u8; 32];
        let compressed = encode_wmlt(
            &writer,
            WmltOptions {
                compress: true,
                media_fingerprint: fp,
            },
        )
        .unwrap();
        let uncompressed = encode_wmlt(
            &writer,
            WmltOptions {
                compress: false,
                media_fingerprint: fp,
            },
        )
        .unwrap();
        assert!(compressed.len() < uncompressed.len());
        // Wire discriminant 24 (LE) stored at header offset 8..10.
        assert_eq!(u16::from_le_bytes([compressed[8], compressed[9]]), 24);

        let (hdr, reader) = decode_wmlt(
            &compressed,
            Some(SystemId::FmTowns),
            Some((1, SchemaPolicy::StrictExact)),
            Some(fp),
        )
        .unwrap();
        assert!(hdr.is_compressed());
        assert_eq!(hdr.system_id, SystemId::FmTowns);
        assert_eq!(
            reader.read_section_bytes("MAIN_RAM").unwrap().1,
            &main_ram[..]
        );
        assert_eq!(reader.read_section_bytes("VRAM").unwrap().1, &vram[..]);
        assert_eq!(
            reader.read_section_bytes("PCM_RAM").unwrap().1,
            &pcm_ram[..]
        );

        let (hdr_raw, reader_raw) = decode_wmlt(
            &uncompressed,
            Some(SystemId::FmTowns),
            Some((1, SchemaPolicy::StrictExact)),
            Some(fp),
        )
        .unwrap();
        assert!(!hdr_raw.is_compressed());
        assert_eq!(hdr_raw.system_id, SystemId::FmTowns);
        assert_eq!(
            reader_raw.read_section_bytes("TOWNS_CRTC").unwrap().1,
            &[0x80, 0x02, 0xE0, 0x01]
        );

        // Cross-system mismatch rejected cleanly.
        assert_eq!(
            decode_wmlt(&compressed, Some(SystemId::Dos), None, None).unwrap_err(),
            SaveStateError::SystemMismatch {
                expected: SystemId::Dos,
                actual: SystemId::FmTowns,
            }
        );

        // Reserved discriminants (`32..=35`) remain rejected as UnknownSystemId.
        for reserved in [32u16, 33, 34, 35] {
            let mut raw = compressed.clone();
            raw[8..10].copy_from_slice(&reserved.to_le_bytes());
            assert_eq!(
                WmltHeader::from_bytes(&raw).unwrap_err(),
                SaveStateError::UnknownSystemId(reserved)
            );
        }
    }

    #[test]
    fn wmlt_round_trip_for_mcd_and_rejects_reserved_system_ids() {
        let mut writer = SaveStateWriter::new(SystemId::Mcd, 1);
        let main_wram = vec![0x31u8; 64 * 1024];
        let prg_ram = vec![0x55u8; 512 * 1024];
        let word_ram = vec![0xAAu8; 256 * 1024];
        let pcm_ram = vec![0x80u8; 64 * 1024];
        writer
            .write_section_bytes("MAIN_68K", 1, &[0x00, 0x00, 0x02, 0x00])
            .unwrap();
        writer
            .write_section_bytes("SUB_68K", 1, &[0x00, 0x00, 0x60, 0x00])
            .unwrap();
        writer
            .write_section_bytes("MAIN_WRAM", 1, &main_wram)
            .unwrap();
        writer.write_section_bytes("PRG_RAM", 1, &prg_ram).unwrap();
        writer
            .write_section_bytes("WORD_RAM", 1, &word_ram)
            .unwrap();
        writer.write_section_bytes("PCM_RAM", 1, &pcm_ram).unwrap();

        let fp = [0x31u8; 32];
        let compressed = encode_wmlt(
            &writer,
            WmltOptions {
                compress: true,
                media_fingerprint: fp,
            },
        )
        .unwrap();
        let uncompressed = encode_wmlt(
            &writer,
            WmltOptions {
                compress: false,
                media_fingerprint: fp,
            },
        )
        .unwrap();
        assert!(compressed.len() < uncompressed.len());
        // Wire discriminant 31 (LE) stored at header offset 8..10.
        assert_eq!(u16::from_le_bytes([compressed[8], compressed[9]]), 31);

        let (hdr, reader) = decode_wmlt(
            &compressed,
            Some(SystemId::Mcd),
            Some((1, SchemaPolicy::StrictExact)),
            Some(fp),
        )
        .unwrap();
        assert!(hdr.is_compressed());
        assert_eq!(hdr.system_id, SystemId::Mcd);
        assert_eq!(
            reader.read_section_bytes("MAIN_WRAM").unwrap().1,
            &main_wram[..]
        );
        assert_eq!(
            reader.read_section_bytes("PRG_RAM").unwrap().1,
            &prg_ram[..]
        );
        assert_eq!(
            reader.read_section_bytes("WORD_RAM").unwrap().1,
            &word_ram[..]
        );
        assert_eq!(
            reader.read_section_bytes("PCM_RAM").unwrap().1,
            &pcm_ram[..]
        );

        let (hdr_raw, reader_raw) = decode_wmlt(
            &uncompressed,
            Some(SystemId::Mcd),
            Some((1, SchemaPolicy::StrictExact)),
            Some(fp),
        )
        .unwrap();
        assert!(!hdr_raw.is_compressed());
        assert_eq!(hdr_raw.system_id, SystemId::Mcd);
        assert_eq!(
            reader_raw.read_section_bytes("SUB_68K").unwrap().1,
            &[0x00, 0x00, 0x60, 0x00]
        );

        // Cross-system mismatch rejected cleanly.
        assert_eq!(
            decode_wmlt(&compressed, Some(SystemId::Md), None, None).unwrap_err(),
            SaveStateError::SystemMismatch {
                expected: SystemId::Md,
                actual: SystemId::Mcd,
            }
        );

        // Reserved discriminants (`32..=35`) remain rejected as UnknownSystemId.
        for reserved in [32u16, 33, 34, 35] {
            let mut raw = compressed.clone();
            raw[8..10].copy_from_slice(&reserved.to_le_bytes());
            assert_eq!(
                WmltHeader::from_bytes(&raw).unwrap_err(),
                SaveStateError::UnknownSystemId(reserved)
            );
        }
    }

    #[test]
    fn wmlt_round_trip_for_c64_and_rejects_reserved_system_ids() {
        let mut writer = SaveStateWriter::new(SystemId::C64, 1);
        let main_ram = vec![0x64u8; 64 * 1024];
        let color_ram = vec![0x0Eu8; 1024];
        writer
            .write_section_bytes("CPU_6510", 1, &[0x2F, 0x37, 0x00, 0xFC])
            .unwrap();
        writer
            .write_section_bytes("MAIN_RAM", 1, &main_ram)
            .unwrap();
        writer
            .write_section_bytes("COLOR_RAM", 1, &color_ram)
            .unwrap();
        writer
            .write_section_bytes("VIC_II", 1, &[0x1B, 0x00, 0x08, 0x14])
            .unwrap();
        writer
            .write_section_bytes("SID", 1, &[0x00, 0x10, 0x0F, 0x81])
            .unwrap();

        let fp = [0x64u8; 32];
        let compressed = encode_wmlt(
            &writer,
            WmltOptions {
                compress: true,
                media_fingerprint: fp,
            },
        )
        .unwrap();
        let uncompressed = encode_wmlt(
            &writer,
            WmltOptions {
                compress: false,
                media_fingerprint: fp,
            },
        )
        .unwrap();
        assert!(compressed.len() < uncompressed.len());
        // Wire discriminant 25 (LE) stored at header offset 8..10.
        assert_eq!(u16::from_le_bytes([compressed[8], compressed[9]]), 25);

        let (hdr, reader) = decode_wmlt(
            &compressed,
            Some(SystemId::C64),
            Some((1, SchemaPolicy::StrictExact)),
            Some(fp),
        )
        .unwrap();
        assert!(hdr.is_compressed());
        assert_eq!(hdr.system_id, SystemId::C64);
        assert_eq!(
            reader.read_section_bytes("MAIN_RAM").unwrap().1,
            &main_ram[..]
        );
        assert_eq!(
            reader.read_section_bytes("COLOR_RAM").unwrap().1,
            &color_ram[..]
        );
        assert_eq!(
            reader.read_section_bytes("SID").unwrap().1,
            &[0x00, 0x10, 0x0F, 0x81]
        );

        let (hdr_raw, reader_raw) = decode_wmlt(
            &uncompressed,
            Some(SystemId::C64),
            Some((1, SchemaPolicy::StrictExact)),
            Some(fp),
        )
        .unwrap();
        assert!(!hdr_raw.is_compressed());
        assert_eq!(hdr_raw.system_id, SystemId::C64);
        assert_eq!(
            reader_raw.read_section_bytes("VIC_II").unwrap().1,
            &[0x1B, 0x00, 0x08, 0x14]
        );

        // Cross-system mismatch rejected cleanly.
        assert_eq!(
            decode_wmlt(&compressed, Some(SystemId::Amiga), None, None).unwrap_err(),
            SaveStateError::SystemMismatch {
                expected: SystemId::Amiga,
                actual: SystemId::C64,
            }
        );

        // Reserved discriminants (`32..=35`) remain rejected as UnknownSystemId.
        for reserved in [32u16, 33, 34, 35] {
            let mut raw = compressed.clone();
            raw[8..10].copy_from_slice(&reserved.to_le_bytes());
            assert_eq!(
                WmltHeader::from_bytes(&raw).unwrap_err(),
                SaveStateError::UnknownSystemId(reserved)
            );
        }
    }

    #[test]
    fn wmlt_round_trip_for_amiga_and_rejects_reserved_system_ids() {
        let mut writer = SaveStateWriter::new(SystemId::Amiga, 1);
        let chip_ram = vec![0xA5u8; 512 * 1024];
        let fast_ram = vec![0x5Au8; 256 * 1024];
        let slow_ram = vec![0xC0u8; 128 * 1024];
        writer
            .write_section_bytes("CPU_M68K", 1, &[0x00, 0xFC, 0x00, 0x02])
            .unwrap();
        writer
            .write_section_bytes("CHIP_RAM", 1, &chip_ram)
            .unwrap();
        writer
            .write_section_bytes("FAST_RAM", 1, &fast_ram)
            .unwrap();
        writer
            .write_section_bytes("SLOW_RAM", 1, &slow_ram)
            .unwrap();
        writer
            .write_section_bytes("CUSTOM_AGA", 1, &[0x83, 0xE0, 0x00, 0x0F])
            .unwrap();

        let fp = [0xA5u8; 32];
        let compressed = encode_wmlt(
            &writer,
            WmltOptions {
                compress: true,
                media_fingerprint: fp,
            },
        )
        .unwrap();
        let uncompressed = encode_wmlt(
            &writer,
            WmltOptions {
                compress: false,
                media_fingerprint: fp,
            },
        )
        .unwrap();
        assert!(compressed.len() < uncompressed.len());
        // Wire discriminant 26 (LE) stored at header offset 8..10.
        assert_eq!(u16::from_le_bytes([compressed[8], compressed[9]]), 26);

        let (hdr, reader) = decode_wmlt(
            &compressed,
            Some(SystemId::Amiga),
            Some((1, SchemaPolicy::StrictExact)),
            Some(fp),
        )
        .unwrap();
        assert!(hdr.is_compressed());
        assert_eq!(hdr.system_id, SystemId::Amiga);
        assert_eq!(
            reader.read_section_bytes("CHIP_RAM").unwrap().1,
            &chip_ram[..]
        );
        assert_eq!(
            reader.read_section_bytes("FAST_RAM").unwrap().1,
            &fast_ram[..]
        );
        assert_eq!(
            reader.read_section_bytes("SLOW_RAM").unwrap().1,
            &slow_ram[..]
        );

        let (hdr_raw, reader_raw) = decode_wmlt(
            &uncompressed,
            Some(SystemId::Amiga),
            Some((1, SchemaPolicy::StrictExact)),
            Some(fp),
        )
        .unwrap();
        assert!(!hdr_raw.is_compressed());
        assert_eq!(hdr_raw.system_id, SystemId::Amiga);
        assert_eq!(
            reader_raw.read_section_bytes("CUSTOM_AGA").unwrap().1,
            &[0x83, 0xE0, 0x00, 0x0F]
        );

        // Cross-system mismatch rejected cleanly.
        assert_eq!(
            decode_wmlt(&compressed, Some(SystemId::C64), None, None).unwrap_err(),
            SaveStateError::SystemMismatch {
                expected: SystemId::C64,
                actual: SystemId::Amiga,
            }
        );

        // Reserved discriminants (`32..=35`) remain rejected as UnknownSystemId.
        for reserved in [32u16, 33, 34, 35] {
            let mut raw = compressed.clone();
            raw[8..10].copy_from_slice(&reserved.to_le_bytes());
            assert_eq!(
                WmltHeader::from_bytes(&raw).unwrap_err(),
                SaveStateError::UnknownSystemId(reserved)
            );
        }
    }

    #[test]
    fn wmlt_round_trip_for_coleco_and_rejects_reserved_system_ids() {
        let mut writer = SaveStateWriter::new(SystemId::Coleco, 1);
        let sgm_ram = vec![0x27u8; 32 * 1024];
        let vram = vec![0x99u8; 16 * 1024];
        writer
            .write_section_bytes("CPU_Z80", 1, &[0x00, 0x80, 0xFF, 0x73])
            .unwrap();
        writer
            .write_section_bytes("TMS9918A", 1, &[0x02, 0xE0, 0x06, 0x80])
            .unwrap();
        writer.write_section_bytes("VRAM", 1, &vram).unwrap();
        writer.write_section_bytes("SGM_RAM", 1, &sgm_ram).unwrap();
        writer
            .write_section_bytes("SN76489_AY", 1, &[0x9F, 0xBF, 0xDF, 0xFF])
            .unwrap();

        let fp = [0x27u8; 32];
        let compressed = encode_wmlt(
            &writer,
            WmltOptions {
                compress: true,
                media_fingerprint: fp,
            },
        )
        .unwrap();
        let uncompressed = encode_wmlt(
            &writer,
            WmltOptions {
                compress: false,
                media_fingerprint: fp,
            },
        )
        .unwrap();
        assert!(compressed.len() < uncompressed.len());
        // Wire discriminant 27 (LE) stored at header offset 8..10.
        assert_eq!(u16::from_le_bytes([compressed[8], compressed[9]]), 27);

        let (hdr, reader) = decode_wmlt(
            &compressed,
            Some(SystemId::Coleco),
            Some((1, SchemaPolicy::StrictExact)),
            Some(fp),
        )
        .unwrap();
        assert!(hdr.is_compressed());
        assert_eq!(hdr.system_id, SystemId::Coleco);
        assert_eq!(reader.read_section_bytes("VRAM").unwrap().1, &vram[..]);
        assert_eq!(
            reader.read_section_bytes("SGM_RAM").unwrap().1,
            &sgm_ram[..]
        );

        let (hdr_raw, reader_raw) = decode_wmlt(
            &uncompressed,
            Some(SystemId::Coleco),
            Some((1, SchemaPolicy::StrictExact)),
            Some(fp),
        )
        .unwrap();
        assert!(!hdr_raw.is_compressed());
        assert_eq!(hdr_raw.system_id, SystemId::Coleco);
        assert_eq!(
            reader_raw.read_section_bytes("TMS9918A").unwrap().1,
            &[0x02, 0xE0, 0x06, 0x80]
        );

        // Cross-system mismatch rejected cleanly.
        assert_eq!(
            decode_wmlt(&compressed, Some(SystemId::Atari), None, None).unwrap_err(),
            SaveStateError::SystemMismatch {
                expected: SystemId::Atari,
                actual: SystemId::Coleco,
            }
        );

        // Reserved discriminants (`32..=35`) remain rejected as UnknownSystemId.
        for reserved in [32u16, 33, 34, 35] {
            let mut raw = compressed.clone();
            raw[8..10].copy_from_slice(&reserved.to_le_bytes());
            assert_eq!(
                WmltHeader::from_bytes(&raw).unwrap_err(),
                SaveStateError::UnknownSystemId(reserved)
            );
        }
    }

    #[test]
    fn wmlt_round_trip_for_atari_and_rejects_reserved_system_ids() {
        let mut writer = SaveStateWriter::new(SystemId::Atari, 1);
        let work_ram = vec![0x78u8; 4 * 1024];
        let exram = vec![0x26u8; 16 * 1024];
        writer
            .write_section_bytes("CPU_6502", 1, &[0x00, 0xF0, 0xFD, 0x24])
            .unwrap();
        writer
            .write_section_bytes("TIA_RIOT", 1, &[0x00, 0x02, 0x80, 0xFF])
            .unwrap();
        writer
            .write_section_bytes("MARIA_POKEY", 1, &[0x40, 0x20, 0x00, 0x0F])
            .unwrap();
        writer
            .write_section_bytes("WORK_RAM", 1, &work_ram)
            .unwrap();
        writer.write_section_bytes("EXRAM", 1, &exram).unwrap();

        let fp = [0x28u8; 32];
        let compressed = encode_wmlt(
            &writer,
            WmltOptions {
                compress: true,
                media_fingerprint: fp,
            },
        )
        .unwrap();
        let uncompressed = encode_wmlt(
            &writer,
            WmltOptions {
                compress: false,
                media_fingerprint: fp,
            },
        )
        .unwrap();
        assert!(compressed.len() < uncompressed.len());
        // Wire discriminant 28 (LE) stored at header offset 8..10.
        assert_eq!(u16::from_le_bytes([compressed[8], compressed[9]]), 28);

        let (hdr, reader) = decode_wmlt(
            &compressed,
            Some(SystemId::Atari),
            Some((1, SchemaPolicy::StrictExact)),
            Some(fp),
        )
        .unwrap();
        assert!(hdr.is_compressed());
        assert_eq!(hdr.system_id, SystemId::Atari);
        assert_eq!(
            reader.read_section_bytes("WORK_RAM").unwrap().1,
            &work_ram[..]
        );
        assert_eq!(reader.read_section_bytes("EXRAM").unwrap().1, &exram[..]);

        let (hdr_raw, reader_raw) = decode_wmlt(
            &uncompressed,
            Some(SystemId::Atari),
            Some((1, SchemaPolicy::StrictExact)),
            Some(fp),
        )
        .unwrap();
        assert!(!hdr_raw.is_compressed());
        assert_eq!(hdr_raw.system_id, SystemId::Atari);
        assert_eq!(
            reader_raw.read_section_bytes("MARIA_POKEY").unwrap().1,
            &[0x40, 0x20, 0x00, 0x0F]
        );

        // Cross-system mismatch rejected cleanly.
        assert_eq!(
            decode_wmlt(&compressed, Some(SystemId::Lynx), None, None).unwrap_err(),
            SaveStateError::SystemMismatch {
                expected: SystemId::Lynx,
                actual: SystemId::Atari,
            }
        );

        // Reserved discriminants (`32..=35`) remain rejected as UnknownSystemId.
        for reserved in [32u16, 33, 34, 35] {
            let mut raw = compressed.clone();
            raw[8..10].copy_from_slice(&reserved.to_le_bytes());
            assert_eq!(
                WmltHeader::from_bytes(&raw).unwrap_err(),
                SaveStateError::UnknownSystemId(reserved)
            );
        }
    }

    #[test]
    fn wmlt_round_trip_for_lynx_and_rejects_reserved_system_ids() {
        let mut writer = SaveStateWriter::new(SystemId::Lynx, 1);
        let main_ram = vec![0x65u8; 64 * 1024];
        writer
            .write_section_bytes("CPU_65SC02", 1, &[0x00, 0x02, 0xFF, 0x24])
            .unwrap();
        writer
            .write_section_bytes("MAIN_RAM", 1, &main_ram)
            .unwrap();
        writer
            .write_section_bytes("SUZY", 1, &[0x01, 0x00, 0xFC, 0x90])
            .unwrap();
        writer
            .write_section_bytes("MIKEY", 1, &[0x9E, 0xFD, 0x0F, 0xFF])
            .unwrap();

        let fp = [0x29u8; 32];
        let compressed = encode_wmlt(
            &writer,
            WmltOptions {
                compress: true,
                media_fingerprint: fp,
            },
        )
        .unwrap();
        let uncompressed = encode_wmlt(
            &writer,
            WmltOptions {
                compress: false,
                media_fingerprint: fp,
            },
        )
        .unwrap();
        assert!(compressed.len() < uncompressed.len());
        // Wire discriminant 29 (LE) stored at header offset 8..10.
        assert_eq!(u16::from_le_bytes([compressed[8], compressed[9]]), 29);

        let (hdr, reader) = decode_wmlt(
            &compressed,
            Some(SystemId::Lynx),
            Some((1, SchemaPolicy::StrictExact)),
            Some(fp),
        )
        .unwrap();
        assert!(hdr.is_compressed());
        assert_eq!(hdr.system_id, SystemId::Lynx);
        assert_eq!(
            reader.read_section_bytes("MAIN_RAM").unwrap().1,
            &main_ram[..]
        );
        assert_eq!(
            reader.read_section_bytes("SUZY").unwrap().1,
            &[0x01, 0x00, 0xFC, 0x90]
        );

        let (hdr_raw, reader_raw) = decode_wmlt(
            &uncompressed,
            Some(SystemId::Lynx),
            Some((1, SchemaPolicy::StrictExact)),
            Some(fp),
        )
        .unwrap();
        assert!(!hdr_raw.is_compressed());
        assert_eq!(hdr_raw.system_id, SystemId::Lynx);
        assert_eq!(
            reader_raw.read_section_bytes("MIKEY").unwrap().1,
            &[0x9E, 0xFD, 0x0F, 0xFF]
        );

        // Cross-system mismatch rejected cleanly.
        assert_eq!(
            decode_wmlt(&compressed, Some(SystemId::Coleco), None, None).unwrap_err(),
            SaveStateError::SystemMismatch {
                expected: SystemId::Coleco,
                actual: SystemId::Lynx,
            }
        );

        // Reserved discriminants (`32..=35`) remain rejected as UnknownSystemId.
        for reserved in [32u16, 33, 34, 35] {
            let mut raw = compressed.clone();
            raw[8..10].copy_from_slice(&reserved.to_le_bytes());
            assert_eq!(
                WmltHeader::from_bytes(&raw).unwrap_err(),
                SaveStateError::UnknownSystemId(reserved)
            );
        }
    }
}
