#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Offline unit tests for clean-room Sharp X68000 / X68030 open test image generator."""

from __future__ import annotations

import hashlib
import importlib.util
import struct
import sys
import tempfile
import unittest
from pathlib import Path

MODULE_PATH = Path(__file__).resolve().parent / "generate.py"
SPEC = importlib.util.spec_from_file_location("x68k_open_tests_generate", MODULE_PATH)
assert SPEC is not None and SPEC.loader is not None
gen = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = gen
SPEC.loader.exec_module(gen)


def _contains_words(payload: bytes, *words: int) -> bool:
    """Return True if the big-endian 16-bit word sequence appears at an even offset in `payload`."""
    needle = b"".join(struct.pack(">H", w & 0xFFFF) for w in words)
    idx = payload.find(needle)
    while idx != -1:
        if (idx & 1) == 0:
            return True
        idx = payload.find(needle, idx + 1)
    return False


def _contains_u32(payload: bytes, val: int) -> bool:
    """Return True if the big-endian 32-bit value appears at an even offset in `payload`."""
    return _contains_words(payload, (val >> 16) & 0xFFFF, val & 0xFFFF)


class GenerateX68kTestsUnitTests(unittest.TestCase):
    def test_deterministic_byte_output_and_pinned_sha256(self) -> None:
        images_a = gen.generate_all_images()
        images_b = gen.generate_all_images()
        self.assertEqual(list(images_a.keys()), [s.filename for s in gen.IMAGE_SPECS])
        self.assertEqual(len(images_a), 6)
        self.assertEqual(images_a, images_b)

        digests = gen.compute_expected_sha256()
        self.assertEqual(set(digests.keys()), set(gen.EXPECTED_SHA256.keys()))
        for spec in gen.IMAGE_SPECS:
            raw = images_a[spec.filename]
            self.assertEqual(len(raw), spec.expected_size)
            expected_sha = gen.EXPECTED_SHA256[spec.filename]
            self.assertEqual(digests[spec.filename], expected_sha)
            self.assertEqual(hashlib.sha256(raw).hexdigest(), expected_sha)

    def test_xdf_container_geometry_and_boot_header(self) -> None:
        images = gen.generate_all_images()
        for spec in gen.IMAGE_SPECS:
            if spec.kind != "xdf":
                continue
            raw = images[spec.filename]
            self.assertEqual(len(raw), gen.XDF_IMAGE_SIZE)  # 77 x 2 x 8 x 1024 = 1,261,568 B
            # Boot sector must start with BRA.S +$3C (0x60 0x3C) and valid 2HD Human68k BPB
            self.assertEqual(raw[0], 0x60)
            self.assertEqual(raw[1], gen.BOOT_CODE_OFFSET - 2)
            self.assertEqual(struct.unpack_from(">H", raw, 0x12)[0], 1024)
            self.assertEqual(struct.unpack_from(">H", raw, 0x1A)[0], 1232)
            self.assertEqual(raw[0x1C], 0xFE)

    def test_dim_container_256b_difc_header_and_track_payload(self) -> None:
        images = gen.generate_all_images()
        dim = images["x68k-hle-iocs-kanji-fdd.dim"]
        xdf = images["x68k-hle-iocs-kanji-fdd.xdf"]

        self.assertEqual(len(dim), gen.DIM_IMAGE_SIZE_2HD)  # 256 + 1,261,568 = 1,261,824 B
        self.assertEqual(dim[0x00], gen.DIM_MEDIA_2HD)
        # All 154 2HD tracks marked present; remaining 6 track slots (0x9B..0xA0) zero
        self.assertEqual(dim[0x01 : 0x01 + gen.XDF_TRACKS], b"\x01" * gen.XDF_TRACKS)
        self.assertEqual(dim[0x01 + gen.XDF_TRACKS : 0xAB], b"\x00" * (0xAB - 0x01 - gen.XDF_TRACKS))
        # Exact 13-byte ASCII DIFC signature at 0xAB..0xB7
        self.assertEqual(dim[0xAB : 0xAB + len(gen.DIM_SIGNATURE)], gen.DIM_SIGNATURE)
        self.assertEqual(dim[0xFE:0x100], b"\x00\x16")
        # Track data payload after 256-byte header matches raw 2HD `.xdf` byte-for-byte
        self.assertEqual(dim[gen.DIM_HEADER_SIZE :], xdf)

    def test_hdf_container_sasi_scsi_header_ipl_partition_and_cow_seeds(self) -> None:
        images = gen.generate_all_images()
        hdf = images["x68k-hle-iocs-cow-hdd.hdf"]

        self.assertEqual(len(hdf), gen.HDF_IMAGE_SIZE)  # 2,097,152 B (2 MiB)
        # Record 0 (0x0000): "X68SCSI1" header + 256 B/sec + 8192 sectors
        self.assertEqual(hdf[0x00:0x08], b"X68SCSI1")
        self.assertEqual(struct.unpack_from(">H", hdf, 0x08)[0], gen.HDF_SECTOR_SIZE)
        self.assertEqual(struct.unpack_from(">I", hdf, 0x0A)[0], gen.HDF_TOTAL_SECTORS)
        # Record 1 (0x0400): HD IPL boot code with BRA.S +$3C
        self.assertEqual(hdf[gen.HDF_IPL_OFFSET], 0x60)
        self.assertEqual(hdf[gen.HDF_IPL_OFFSET + 1], gen.BOOT_CODE_OFFSET - 2)
        # Record 2 (0x0800): "X68K" partition table with Human68k partition 0
        self.assertEqual(hdf[gen.HDF_PART_OFFSET : gen.HDF_PART_OFFSET + 4], b"X68K")
        self.assertEqual(hdf[gen.HDF_PART_OFFSET + 0x10 : gen.HDF_PART_OFFSET + 0x18], b"Human68k")
        # Pre-seeded CoW test blocks at LBA 32 (0x2000) and LBA 48 (0x3000)
        self.assertTrue(hdf[gen.HDF_DATA_OFFSET_A :].startswith(b"COWH-X68K-SASI-COW-BLOCK-A"))
        self.assertTrue(hdf[gen.HDF_DATA_OFFSET_B :].startswith(b"COW2-X68K-SASI-COW-BLOCK-B"))

    def test_image1_video_opcodes_and_hardware_registers(self) -> None:
        boot = gen.generate_all_images()["x68k-video-crtc-cynthia-vicon.xdf"][: gen.XDF_SECTOR_SIZE]
        # Must program CRTC, Vicon R0/R1/R2 & palettes, GVRAM, 4 TVRAM planes, Cynthia 128 sprites + BG0/BG1, MFP R09 IRQ
        for addr in (
            gen.CRTC_BASE,
            gen.CRTC_R20,
            gen.VICON_GPAL,
            gen.VICON_TPAL,
            gen.VICON_R0,
            gen.VICON_R1,
            gen.VICON_R2,
            gen.GVRAM_BASE,
            gen.TVRAM_P0,
            gen.TVRAM_P1 + 0x0800,
            gen.TVRAM_P2 + 0x1000,
            gen.TVRAM_P3 + 0x1800,
            gen.CYNTHIA_SPRITES,
            gen.CYNTHIA_PCG + 128,
            gen.CYNTHIA_PCG + 256,
            gen.CYNTHIA_BG0_MAP,
            gen.CYNTHIA_BG1_MAP,
            gen.CYNTHIA_BG_CTRL,
            gen.MFP_VR,
            gen.MFP_IERA,
            gen.MFP_IMRA,
            0x00000138,  # MFP GPIP6 (CRTC R09) vector $4E
        ):
            self.assertTrue(_contains_u32(boot, addr), f"Missing MMIO/vector address {addr:#010x}")

        # Must exercise 16c ($0015), 256c ($0115), 65536c ($0315) CRTC R20 modes, STOP #$2000, and RTE
        self.assertTrue(_contains_words(boot, 0x33FC, 0x0015))
        self.assertTrue(_contains_words(boot, 0x33FC, 0x0115))
        self.assertTrue(_contains_words(boot, 0x33FC, 0x0315))
        self.assertTrue(_contains_words(boot, 0x4E72, 0x2000))  # STOP #$2000
        self.assertTrue(_contains_words(boot, 0x4E73))  # RTE

    def test_image2_x68030_isa_pmmu_fpu_machine_code_encodings(self) -> None:
        boot = gen.generate_all_images()["x68030-isa-pmmu-fpu.xdf"][: gen.XDF_SECTOR_SIZE]

        # MC68020/MC68030 32-bit ISA opcodes
        self.assertTrue(_contains_words(boot, 0x4C01, 0x0C02))  # MULS.L D1, D2:D0 (64-bit)
        self.assertTrue(_contains_words(boot, 0x4C01, 0x3800))  # MULS.L D1, D3 (32-bit)
        self.assertTrue(_contains_words(boot, 0x4C41, 0x0802))  # DIVSL.L D1, D2:D0
        self.assertTrue(_contains_words(boot, 0x49C0))  # EXTB.L D0
        self.assertTrue(_contains_words(boot, 0xE9C0, 0x110C))  # BFEXTU D0{4:12}, D1
        self.assertTrue(_contains_words(boot, 0xEFC0, 0x220C))  # BFINS D2, D0{8:12}
        self.assertTrue(_contains_words(boot, 0x0EF9, 0x0040))  # CAS.L D0, D1, (abs32).L
        self.assertTrue(_contains_words(boot, 0x4E7A, 0x4801))  # MOVEC VBR, D4
        self.assertTrue(_contains_words(boot, 0x4E7B, 0x5801))  # MOVEC D5, VBR
        self.assertTrue(_contains_words(boot, 0x2030, 0x0170, 0x0001, 0x0004))  # MOVE.L ($10004,A0), D0

        # MC68030 On-Chip PMMU opcodes (Cp-ID = 0, 0xF0xx)
        self.assertTrue(_contains_words(boot, 0xF039, 0x4C00))  # PMOVE (abs32).L, CRP
        self.assertTrue(_contains_words(boot, 0xF039, 0x4000))  # PMOVE (abs32).L, TC
        self.assertTrue(_contains_words(boot, 0xF039, 0x4200))  # PMOVE TC, (abs32).L
        self.assertTrue(_contains_words(boot, 0xF000, 0x2400))  # PFLUSHA
        self.assertTrue(_contains_u32(boot, 0x80C84800))  # TC = E=1, PS=12, IS=8, TIA=4, TIB=8

        # MC68881/68882 FPU Line-F opcodes (Cp-ID = 1, 0xF2xx)
        self.assertTrue(_contains_words(boot, 0xF200, 0x4000))  # FMOVE.L D0, FP0
        self.assertTrue(_contains_words(boot, 0xF203, 0x6000))  # FMOVE.L FP0, D3
        self.assertTrue(_contains_words(boot, 0xF239, 0x7400))  # FMOVE.D FP0, (abs32).L
        self.assertTrue(_contains_words(boot, 0xF239, 0x5500))  # FMOVE.D (abs32).L, FP2
        self.assertTrue(_contains_words(boot, 0xF200, 0x0422))  # FADD.X FP1, FP0
        self.assertTrue(_contains_words(boot, 0xF200, 0x0023))  # FMUL.X FP0, FP0
        self.assertTrue(_contains_words(boot, 0xF200, 0x0004))  # FSQRT.X FP0, FP0
        self.assertTrue(_contains_words(boot, 0xF200, 0x0C38))  # FCMP.X FP3, FP0
        self.assertTrue(_contains_words(boot, 0xF281))  # FBEQ.W
        self.assertTrue(_contains_words(boot, 0xF28E))  # FBNE.W

    def test_image3_audio_opm_mfp_dmac_adpcm_registers(self) -> None:
        boot = gen.generate_all_images()["x68k-audio-opm-mfp-dmac-adpcm.xdf"][: gen.XDF_SECTOR_SIZE]
        for addr in (
            gen.OPM_REG,
            gen.OPM_DATA,
            gen.MFP_VR,
            gen.MFP_TCDR,
            gen.MFP_TCDCR,
            gen.MFP_IERB,
            gen.MFP_IMRB,
            gen.ADPCM_CMD,
            gen.ADPCM_DATA,
            gen.PPI_PORTC,
            gen.DMAC_CH3_CSR,
            gen.DMAC_CH3_DCR,
            gen.DMAC_CH3_OCR,
            gen.DMAC_CH3_SCR,
            gen.DMAC_CH3_CCR,
            gen.DMAC_CH3_MTC,
            gen.DMAC_CH3_MAR,
            gen.DMAC_CH3_DAR,
            0x0000010C,  # MFP GPIP3 (OPM IRQ) vector $43
            0x00000114,  # MFP Timer C vector $45
        ):
            self.assertTrue(_contains_u32(boot, addr), f"Missing audio MMIO/vector {addr:#010x}")
        self.assertTrue(_contains_words(boot, 0x4E73))  # RTE
        # Verify YM2151 OPM Ch1 KC=E5 (0x29, 0x54) and M1+C1 Key-On (0x08, 0x19)
        self.assertIn(bytes([0x29, 0x54]), boot)
        self.assertIn(bytes([0x08, 0x78, 0x08, 0x19]), boot)

    def test_images4_5_6_hle_iocs_trap15_kanji_and_disk_io(self) -> None:
        images = gen.generate_all_images()
        fdd_boot = images["x68k-hle-iocs-kanji-fdd.xdf"][: gen.XDF_SECTOR_SIZE]
        hdd_boot = images["x68k-hle-iocs-cow-hdd.hdf"][
            gen.HDF_IPL_OFFSET : gen.HDF_IPL_OFFSET + gen.HDF_IPL_MAX_BYTES
        ]

        for label, boot, expected_pda in (
            ("FDD", fdd_boot, 0x9070),
            ("HDD", hdd_boot, 0x8000),
        ):
            # Must contain TRAP #15 (0x4E4F) calls
            self.assertGreaterEqual(boot.count(b"\x4e\x4f"), 12, f"{label} missing TRAP #15 calls")
            # Must invoke documented IOCS call numbers
            for call_no in (
                gen.IOCS_CRTMOD,
                gen.IOCS_TPALET,
                gen.IOCS_FNTGET,
                gen.IOCS_B_PUTC,
                gen.IOCS_B_PRINT,
                gen.IOCS_B_COLOR,
                gen.IOCS_B_LOCATE,
                gen.IOCS_JOYGET,
                gen.IOCS_B_WRITE,
                gen.IOCS_B_READ,
                gen.IOCS_MS_GETDT,
            ):
                self.assertTrue(
                    _contains_words(boot, 0x7000 | call_no),
                    f"{label} missing MOVEQ #${call_no:02X}, D0 IOCS call",
                )
            self.assertTrue(_contains_u32(boot, gen.IOCS_GPALET))
            # Must contain Shift-JIS Kanji bytes (漢字 = 8A BF 8E 9A) and _FNTGET (0x00088ABF)
            self.assertIn(b"\x8a\xbf\x8e\x9a", boot)
            self.assertTrue(_contains_u32(boot, 0x00088ABF))
            # Must specify expected FDD ($9070) or SASI HDD ($8000) PDA
            self.assertTrue(_contains_words(boot, 0x323C, expected_pda))

        # Verify pre-seeded FDD sectors on Cyl 1 & Cyl 2
        xdf = images["x68k-hle-iocs-kanji-fdd.xdf"]
        cyl1_off = (1 * gen.XDF_HEADS + 0) * gen.XDF_TRACK_BYTES
        cyl2_off = (2 * gen.XDF_HEADS + 0) * gen.XDF_TRACK_BYTES
        self.assertTrue(xdf[cyl1_off:].startswith(b"WMUL-X68K-FDD-SECTOR-A"))
        self.assertTrue(xdf[cyl2_off:].startswith(b"FDD2-X68K-FDD-SECTOR-B"))

    def test_assembler_validation_errors(self) -> None:
        a = gen.M68kAssembler(0x2000)
        with self.assertRaises(ValueError):
            a.moveq(0x94, 0)  # Unsigned byte > 127 would sign-extend!
        with self.assertRaises(ValueError):
            a.addq_w_dn(0, 0)  # Immediate 0 is illegal for ADDQ
        with self.assertRaises(ValueError):
            a.lsl_w_imm(9, 0)  # Shift count > 8
        with self.assertRaises(ValueError):
            a.trap(16)
        a.bra_w("missing_label")
        with self.assertRaises(ValueError):
            a.finalize()

    def test_cli_generate_verify_and_tamper_detection(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_str:
            out_dir = Path(tmp_str) / "open"

            # --verify before generation must fail
            self.assertEqual(gen.main(["--output-dir", str(out_dir), "--verify"]), 1)

            # Generate all 6 images and verify
            self.assertEqual(gen.main(["--output-dir", str(out_dir)]), 0)
            for spec in gen.IMAGE_SPECS:
                p = out_dir / spec.filename
                self.assertTrue(p.is_file())
                self.assertEqual(p.stat().st_size, spec.expected_size)
            self.assertEqual(gen.main(["--output-dir", str(out_dir), "--verify"]), 0)

            # Tampering a single bit in `.dim` or `.hdf` must fail --verify
            for target_name, flip_offset in (
                ("x68k-hle-iocs-kanji-fdd.dim", gen.DIM_HEADER_SIZE + 64),
                ("x68k-hle-iocs-cow-hdd.hdf", gen.HDF_IPL_OFFSET + 64),
            ):
                target = out_dir / target_name
                tampered = bytearray(target.read_bytes())
                tampered[flip_offset] ^= 0x01
                target.write_bytes(bytes(tampered))
                self.assertEqual(gen.main(["--output-dir", str(out_dir), "--verify"]), 1)
                self.assertEqual(gen.main(["--output-dir", str(out_dir)]), 0)
                self.assertEqual(gen.main(["--output-dir", str(out_dir), "--verify"]), 0)

            # Removing one image must fail --verify
            (out_dir / "x68030-isa-pmmu-fpu.xdf").unlink()
            self.assertEqual(gen.main(["--output-dir", str(out_dir), "--verify"]), 1)

            # --print-sha256 succeeds without creating output directory
            empty_dir = Path(tmp_str) / "never-created"
            self.assertEqual(gen.main(["--output-dir", str(empty_dir), "--print-sha256"]), 0)
            self.assertFalse(empty_dir.exists())


if __name__ == "__main__":
    unittest.main()
