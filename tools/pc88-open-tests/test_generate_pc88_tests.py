#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Offline unit tests for clean-room NEC PC-8801 open `.d88` test disk generator."""

from __future__ import annotations

import hashlib
import importlib.util
import struct
import sys
import tempfile
import unittest
from pathlib import Path

MODULE_PATH = Path(__file__).resolve().parent / "generate_pc88_tests.py"
SPEC = importlib.util.spec_from_file_location("generate_pc88_tests", MODULE_PATH)
assert SPEC is not None and SPEC.loader is not None
gen = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = gen
SPEC.loader.exec_module(gen)


class GeneratePc88TestsUnitTests(unittest.TestCase):
    def test_deterministic_byte_output_and_pinned_sha256(self) -> None:
        disks_a = gen.generate_all_disks()
        disks_b = gen.generate_all_disks()
        self.assertEqual(list(disks_a.keys()), [s.filename for s in gen.DISK_SPECS])
        self.assertEqual(len(disks_a), 5)
        self.assertEqual(disks_a, disks_b)

        digests = gen.compute_expected_sha256()
        self.assertEqual(set(digests.keys()), set(gen.EXPECTED_SHA256.keys()))
        for name, expected_sha in gen.EXPECTED_SHA256.items():
            self.assertEqual(digests[name], expected_sha, f"Pinned SHA-256 mismatch for {name}")
            self.assertEqual(
                hashlib.sha256(disks_a[name]).hexdigest(),
                expected_sha,
            )

    def test_d88_header_track_table_and_sector_structure(self) -> None:
        disks = gen.generate_all_disks()
        for spec in gen.DISK_SPECS:
            raw = disks[spec.filename]
            self.assertEqual(
                len(raw),
                gen.D88_IMAGE_SIZE_2D,
                f"{spec.filename} size must be exact 2D 348,848 bytes",
            )

            # Disk name (17 B), reserved (9 B), write protect (0x00), media type (0x00 = 2D), size
            name_field = raw[0x00:0x11]
            decoded_name = name_field.split(b"\x00", 1)[0].decode("ascii")
            self.assertEqual(decoded_name, spec.disk_name)
            self.assertEqual(raw[0x11:0x1A], b"\x00" * 9)
            self.assertEqual(raw[0x1A], 0x00)  # Writable 2D image
            self.assertEqual(raw[0x1B], gen.D88_MEDIA_2D)
            declared_size = struct.unpack_from("<I", raw, 0x1C)[0]
            self.assertEqual(declared_size, len(raw))

            # Track offset table: 80 formatted tracks + 84 empty entries (164 total -> 688 B header)
            for tidx in range(gen.D88_MAX_TRACKS):
                off = struct.unpack_from("<I", raw, 0x20 + tidx * 4)[0]
                if tidx < gen.D88_TRACKS_2D:
                    expected_off = gen.D88_HEADER_SIZE + tidx * gen.D88_TRACK_BYTES
                    self.assertEqual(off, expected_off)
                else:
                    self.assertEqual(off, 0)

            # Verify every sector header on Track 0 and Track 2/79 matches 40x2x16x256 geometry
            for tidx in (0, 1, 2, 3, 79):
                t_off = struct.unpack_from("<I", raw, 0x20 + tidx * 4)[0]
                cyl = tidx // 2
                head = tidx & 1
                for s_idx in range(gen.D88_SECTORS_PER_TRACK):
                    s_off = t_off + s_idx * (gen.D88_SECTOR_HEADER_SIZE + gen.D88_SECTOR_SIZE)
                    c, h, r, n, sec_cnt, dens, deleted, status, reserved, data_len = (
                        struct.unpack_from("<BBBBHBBB5sH", raw, s_off)
                    )
                    self.assertEqual((c, h, r, n), (cyl, head, s_idx + 1, 1))
                    self.assertEqual(sec_cnt, 16)
                    self.assertEqual(dens, gen.D88_DENSITY_MFM)
                    self.assertEqual(deleted, 0)
                    self.assertEqual(status, 0)
                    self.assertEqual(reserved, b"\x00" * 5)
                    self.assertEqual(data_len, 256)

            # Verify IPL Sector 1 (Track 0, Head 0, Sector 1) passes sys-pc88 HLE IPL executable probe
            ipl_data = raw[
                gen.D88_HEADER_SIZE + gen.D88_SECTOR_HEADER_SIZE : gen.D88_HEADER_SIZE
                + gen.D88_SECTOR_HEADER_SIZE
                + gen.D88_SECTOR_SIZE
            ]
            self.assertEqual(ipl_data[0], 0xF3, f"{spec.filename} IPL must start with DI (0xF3)")
            self.assertNotIn(ipl_data[0], (0x00, 0xFF, 0xE5))
            self.assertTrue(any(b != ipl_data[0] for b in ipl_data))

    def test_jis_rom_addr_mapping_matches_jis_font_crate(self) -> None:
        # Half-width ANK, Non-Kanji, Level 1 Kanji, and Level 2 Kanji Part 1 & Part 2
        self.assertEqual(gen.pc88_jis_to_rom_addr(0x0041), (False, 0x0208))
        self.assertEqual(gen.pc88_jis_to_rom_addr(0x2121), (False, 0x1210))
        self.assertEqual(gen.pc88_jis_to_rom_addr(0x467C), (False, 0xCDC0))
        self.assertEqual(gen.pc88_jis_to_rom_addr(0x5021), (True, 0x4010))
        self.assertEqual(gen.pc88_jis_to_rom_addr(0x6021), (True, 0x6010))
        self.assertEqual(gen.pc88_jis_to_rom_addr(0x7021), (True, 0x1010))

    def test_cli_generate_verify_and_tamper_detection(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_str:
            out_dir = Path(tmp_str) / "open-tests"

            # --verify before generation must fail
            self.assertEqual(gen.main(["--output-dir", str(out_dir), "--verify"]), 1)

            # Generate all 5 disks and verify
            self.assertEqual(gen.main(["--output-dir", str(out_dir)]), 0)
            for spec in gen.DISK_SPECS:
                self.assertTrue((out_dir / spec.filename).is_file())
            self.assertEqual(gen.main(["--output-dir", str(out_dir), "--verify"]), 0)

            # Tampering a single bit in any disk must fail --verify
            target = out_dir / "pc88-gvram-alu-palette.d88"
            tampered = bytearray(target.read_bytes())
            tampered[gen.D88_HEADER_SIZE + 32] ^= 0x01
            target.write_bytes(bytes(tampered))
            self.assertEqual(gen.main(["--output-dir", str(out_dir), "--verify"]), 1)

            # Re-generating restores bit-exact output and --verify passes again
            self.assertEqual(gen.main(["--output-dir", str(out_dir)]), 0)
            self.assertEqual(gen.main(["--output-dir", str(out_dir), "--verify"]), 0)

            # Removing one disk must fail --verify
            (out_dir / "pc88-fdd-subcpu-rw.d88").unlink()
            self.assertEqual(gen.main(["--output-dir", str(out_dir), "--verify"]), 1)

            # --print-sha256 succeeds without writing files
            empty_dir = Path(tmp_str) / "never-created"
            self.assertEqual(gen.main(["--output-dir", str(empty_dir), "--print-sha256"]), 0)
            self.assertFalse(empty_dir.exists())


if __name__ == "__main__":
    unittest.main()
