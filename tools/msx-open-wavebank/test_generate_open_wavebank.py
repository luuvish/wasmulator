#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Unit tests for clean-room procedural YMF278B (OPL4) open wavebank generator."""

from __future__ import annotations

import hashlib
import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path

MODULE_PATH = Path(__file__).resolve().parent / "generate_open_wavebank.py"
SPEC = importlib.util.spec_from_file_location("generate_open_wavebank", MODULE_PATH)
assert SPEC is not None and SPEC.loader is not None
gen = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = gen
SPEC.loader.exec_module(gen)


EXPECTED_SHA256 = "ba381148af686d8eaf18c1cee0a6b6429ab3a897e5d5b35cc1bbda68334f3329"
EXPECTED_SIZE_BYTES = 39088


class GenerateOpenWavebankTests(unittest.TestCase):
    def test_deterministic_sha256_across_repeated_runs(self) -> None:
        rom_a = gen.generate_wavebank()
        rom_b = gen.generate_wavebank()
        self.assertEqual(rom_a, rom_b)
        sha_a = hashlib.sha256(rom_a).hexdigest()
        sha_b = hashlib.sha256(rom_b).hexdigest()
        self.assertEqual(sha_a, sha_b)
        self.assertEqual(sha_a, EXPECTED_SHA256)
        self.assertEqual(len(rom_a), EXPECTED_SIZE_BYTES)
        self.assertGreater(len(rom_a), gen.HEADER_TABLE_BYTES)
        self.assertLessEqual(len(rom_a), gen.WAVE_ROM_WINDOW)

    def test_header_encode_parse_round_trip_matches_ymf278b_layout(self) -> None:
        sample = gen.WaveHeader(
            fmt=gen.FORMAT_PCM12,
            start_addr=0x12_3456,
            loop_addr=0x0123,
            end_addr=0x0456,
            lfo_freq=5,
            vib_depth=3,
            ar=14,
            d1r=6,
            dl=9,
            d2r=2,
            rc=15,
            rr=11,
            am_depth=4,
        )
        raw = sample.encode()
        self.assertEqual(len(raw), 12)
        # Verify inverted end_addr storage in bytes 5..6 per YMF278B hardware spec.
        raw_end = (raw[5] << 8) | raw[6]
        self.assertEqual(raw_end, (~0x0456) & 0xFFFF)
        # Verify format bits in byte 0 bits 7..6.
        self.assertEqual((raw[0] >> 6) & 0x03, gen.FORMAT_PCM12)
        self.assertEqual(gen.WaveHeader.parse(raw), sample)

    def test_all_512_headers_valid_bounds_formats_and_non_silent_waveforms(self) -> None:
        rom = gen.generate_wavebank()
        seen_formats: set[int] = set()
        seen_starts: set[int] = set()

        for slot in range(gen.WAVE_SLOT_COUNT):
            off = slot * gen.HEADER_BYTES
            hdr = gen.WaveHeader.parse(rom[off : off + gen.HEADER_BYTES])

            self.assertIn(hdr.fmt, (gen.FORMAT_PCM8, gen.FORMAT_PCM12, gen.FORMAT_PCM16))
            seen_formats.add(hdr.fmt)
            seen_starts.add(hdr.start_addr)

            # PCM payload must lie strictly after the 512-entry header table and inside ROM bounds.
            self.assertGreaterEqual(hdr.start_addr, gen.HEADER_TABLE_BYTES)
            self.assertLessEqual(hdr.loop_addr, hdr.end_addr)
            self.assertGreater(hdr.end_addr, 0)

            sample_count = hdr.end_addr + 1
            byte_len = gen.sample_byte_length(hdr.fmt, sample_count)
            self.assertLessEqual(
                hdr.start_addr + byte_len,
                len(rom),
                f"Slot {slot} PCM data overflows wavebank length",
            )

            # Verify valid YMF278B field ranges.
            self.assertLessEqual(hdr.ar, 15)
            self.assertGreater(hdr.ar, 0)
            self.assertLessEqual(hdr.d1r, 15)
            self.assertLessEqual(hdr.dl, 15)
            self.assertLessEqual(hdr.d2r, 15)
            self.assertLessEqual(hdr.rc, 15)
            self.assertLessEqual(hdr.rr, 15)
            self.assertLessEqual(hdr.lfo_freq, 7)
            self.assertLessEqual(hdr.vib_depth, 7)
            self.assertLessEqual(hdr.am_depth, 7)

        # Ensure all 3 YMF278B linear PCM formats (8-bit, 12-bit, 16-bit) are represented.
        self.assertEqual(seen_formats, {gen.FORMAT_PCM8, gen.FORMAT_PCM12, gen.FORMAT_PCM16})
        # Ensure distinct waveforms exist across melodic + percussion families.
        self.assertGreaterEqual(len(seen_starts), 20)

        # Verify every unique waveform blob is genuinely non-silent and bipolar (both + and - samples).
        checked_starts: set[int] = set()
        for slot in range(gen.WAVE_SLOT_COUNT):
            off = slot * gen.HEADER_BYTES
            hdr = gen.WaveHeader.parse(rom[off : off + gen.HEADER_BYTES])
            if hdr.start_addr in checked_starts:
                continue
            checked_starts.add(hdr.start_addr)

            samples = gen.decode_pcm_samples(rom, hdr)
            self.assertEqual(len(samples), hdr.end_addr + 1)
            peak_pos = max(samples)
            peak_neg = min(samples)
            self.assertGreater(peak_pos, 4_000, f"Slot {slot} waveform lacks positive excursion")
            self.assertLess(peak_neg, -4_000, f"Slot {slot} waveform lacks negative excursion")

    def test_pcm12_packing_matches_sound_opl4_wave_rs_bit_layout(self) -> None:
        # Mirrors crates/chips/sound-opl4/tests/opl4_tests.rs Wave 1 bit-exact layout.
        samples = [1500, 1200, -1500, -1200]
        encoded = gen.encode_pcm12(samples)
        self.assertEqual(len(encoded), 6)

        hdr = gen.WaveHeader(
            fmt=gen.FORMAT_PCM12,
            start_addr=0,
            loop_addr=0,
            end_addr=3,
        )
        decoded = gen.decode_pcm_samples(encoded, hdr)
        self.assertEqual(decoded, [1500 << 4, 1200 << 4, -1500 << 4, -1200 << 4])

    def test_sin_q15_cardinal_points(self) -> None:
        self.assertEqual(gen.sin_q15(0), 0)
        self.assertEqual(gen.sin_q15(16_384), 32_767)
        self.assertEqual(gen.sin_q15(32_768), 0)
        self.assertEqual(gen.sin_q15(49_152), -32_767)
        self.assertAlmostEqual(gen.sin_q15(8_192), 23_170, delta=2)

    def test_cli_generates_and_verifies_in_temp_dir(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_str:
            out_path = Path(tmp_str) / "nested" / "open-opl4-gm.bin"
            self.assertEqual(gen.main(["--out", str(out_path)]), 0)
            self.assertTrue(out_path.is_file())
            self.assertEqual(gen.main(["--out", str(out_path), "--verify"]), 0)

            # Tampering must fail --verify.
            raw = bytearray(out_path.read_bytes())
            raw[-1] ^= 0xFF
            out_path.write_bytes(bytes(raw))
            self.assertEqual(gen.main(["--out", str(out_path), "--verify"]), 1)

            # --print-sha256 without --out succeeds without writing.
            self.assertEqual(gen.main(["--print-sha256"]), 0)


if __name__ == "__main__":
    unittest.main()
