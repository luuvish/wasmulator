#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Offline unit tests for clean-room NEC PC-9801 / PC-9821 open `.fdi`/`.hdi` test generator."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import struct
import sys
import tempfile
import unittest
from pathlib import Path

MODULE_PATH = Path(__file__).resolve().parent / "generate_pc98_tests.py"
SPEC = importlib.util.spec_from_file_location("generate_pc98_tests", MODULE_PATH)
assert SPEC is not None and SPEC.loader is not None
gen = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = gen
SPEC.loader.exec_module(gen)


class GeneratePc98TestsUnitTests(unittest.TestCase):
    def test_deterministic_byte_output_and_pinned_sha256(self) -> None:
        disks_a = gen.generate_all_disks()
        disks_b = gen.generate_all_disks()
        self.assertEqual(list(disks_a.keys()), [s.filename for s in gen.DISK_SPECS])
        self.assertEqual(len(disks_a), 6)
        self.assertEqual(disks_a, disks_b)

        digests = gen.compute_expected_sha256()
        self.assertEqual(set(digests.keys()), set(gen.EXPECTED_SHA256.keys()))
        for name, expected_sha in gen.EXPECTED_SHA256.items():
            self.assertEqual(digests[name], expected_sha, f"Pinned SHA-256 mismatch for {name}")
            self.assertEqual(hashlib.sha256(disks_a[name]).hexdigest(), expected_sha)

    def test_anex86_fdi_headers_geometry_and_ipl_signature(self) -> None:
        disks = gen.generate_all_disks()
        fdi_specs = [s for s in gen.DISK_SPECS if s.kind == "fdi"]
        self.assertEqual(len(fdi_specs), 5)

        for spec in fdi_specs:
            raw = disks[spec.filename]
            self.assertEqual(len(raw), gen.FDI_IMAGE_SIZE)

            dummy, fddtype, hdr_sz, fdd_sz, sec_sz, secs, surfs, cyls = struct.unpack_from("<8I", raw, 0)
            self.assertEqual(dummy, 0)
            self.assertEqual(fddtype, gen.FDI_FDDTYPE_2HD)
            self.assertEqual(hdr_sz, gen.ANEX86_HEADER_SIZE)
            self.assertEqual(fdd_sz, gen.FDI_DATA_SIZE)
            self.assertEqual(sec_sz, gen.FDI_SECTOR_SIZE)
            self.assertEqual(secs, gen.FDI_SECTORS_PER_TRACK)
            self.assertEqual(surfs, gen.FDI_SURFACES)
            self.assertEqual(cyls, gen.FDI_CYLINDERS)
            self.assertEqual(raw[0x20 : gen.ANEX86_HEADER_SIZE], b"\x00" * (gen.ANEX86_HEADER_SIZE - 0x20))

            # Verify C=0/H=0/R=1 IPL starts with JMP SHORT + NOP + "IPL1" at +4
            ipl = raw[gen.ANEX86_HEADER_SIZE : gen.ANEX86_HEADER_SIZE + gen.FDI_SECTOR_SIZE]
            self.assertEqual(ipl[0], 0xEB, f"{spec.filename} IPL must start with JMP SHORT")
            self.assertEqual(ipl[2], 0x90, f"{spec.filename} IPL must have NOP at +2")
            self.assertEqual(ipl[4:8], b"IPL1", f"{spec.filename} IPL must carry 'IPL1' at +4")
            # Uses [0000:0584], INT 1Bh (CD 1B), and jumps to 0800:0000 (EA 00 00 00 08)
            self.assertIn(b"\xa0\x84\x05", ipl)
            self.assertIn(b"\xcd\x1b", ipl)
            self.assertIn(b"\xea\x00\x00\x00\x08", ipl)

            # Stage 2 at C=0/H=0/R=2 begins with CLI; CLD (FA FC)
            st2 = raw[gen.ANEX86_HEADER_SIZE + gen.FDI_SECTOR_SIZE : gen.ANEX86_HEADER_SIZE + 2 * gen.FDI_SECTOR_SIZE]
            self.assertEqual(st2[:2], b"\xfa\xfc")

        # Verify Disk 5 pre-populated writable FDD scratch sector at C=1/H=0/R=1
        d5 = disks["pc98-fdd-hdd-cow.fdi"]
        c1_off = gen.ANEX86_HEADER_SIZE + (1 * 2 * 8) * gen.FDI_SECTOR_SIZE
        self.assertEqual(d5[c1_off : c1_off + 16], b"PC98-FDD-BASE-01")

    def test_anex86_hdi_header_ipl_partition_table_and_stage2(self) -> None:
        disks = gen.generate_all_disks()
        raw = disks["pc98-hdd-boot.hdi"]
        self.assertEqual(len(raw), gen.HDI_IMAGE_SIZE)

        dummy, hddtype, hdr_sz, hdd_sz, sec_sz, secs, surfs, cyls = struct.unpack_from("<8I", raw, 0)
        self.assertEqual(dummy, 0)
        self.assertEqual(hddtype, gen.HDI_HDDTYPE_DEFAULT)
        self.assertEqual(hdr_sz, gen.ANEX86_HEADER_SIZE)
        self.assertEqual(hdd_sz, gen.HDI_DATA_SIZE)
        self.assertEqual(sec_sz, gen.HDI_SECTOR_SIZE)
        self.assertEqual(secs, gen.HDI_SECTORS_PER_TRACK)
        self.assertEqual(surfs, gen.HDI_SURFACES)
        self.assertEqual(cyls, gen.HDI_CYLINDERS)
        self.assertEqual(raw[0x20 : gen.ANEX86_HEADER_SIZE], b"\x00" * (gen.ANEX86_HEADER_SIZE - 0x20))

        # LBA 0: Standalone position-independent HDD IPL
        ipl = raw[gen.ANEX86_HEADER_SIZE : gen.ANEX86_HEADER_SIZE + gen.HDI_SECTOR_SIZE]
        self.assertEqual(ipl[0], 0xEB)
        self.assertEqual(ipl[2], 0x90)
        self.assertEqual(ipl[4:8], b"IPL1")
        self.assertEqual(ipl[510:512], b"\x55\xaa")
        self.assertIn(b"\xa0\x84\x05", ipl)
        self.assertIn(b"\xcd\x1b", ipl)
        self.assertIn(b"\xea\x00\x00\x00\x08", ipl)

        # LBA 1: Authentic NEC PC-98 partition table (1 active entry starting at LBA 32)
        pt_off = gen.ANEX86_HEADER_SIZE + gen.HDI_PART_TABLE_LBA * gen.HDI_SECTOR_SIZE
        mid, sid, rsv, isec, ihead, icyl, ssec, shead, scyl, esec, ehead, ecyl, pname = struct.unpack_from(
            "<BBHBBHBBHBBH16s", raw, pt_off
        )
        self.assertEqual((mid, sid, rsv), (0x81, 0x81, 0))
        self.assertEqual((icyl, ihead, isec), (0, 1, 0))
        self.assertEqual((scyl, shead, ssec), (0, 1, 0))
        self.assertEqual((ecyl, ehead, esec), (15, 3, 31))
        self.assertEqual(pname.decode("ascii").strip(), "PC98-OPEN-HDD")
        # Entries 1..15 zeroed
        self.assertEqual(raw[pt_off + 32 : pt_off + gen.HDI_SECTOR_SIZE], b"\x00" * (gen.HDI_SECTOR_SIZE - 32))

        # LBA 32: Stage 2 payload starts with CLI; CLD
        st2_off = gen.ANEX86_HEADER_SIZE + gen.HDI_STAGE2_LBA * gen.HDI_SECTOR_SIZE
        self.assertEqual(raw[st2_off : st2_off + 2], b"\xfa\xfc")

        # LBA 64: Base CoW scratch sector
        cow_off = gen.ANEX86_HEADER_SIZE + gen.HDI_COW_TEST_LBA * gen.HDI_SECTOR_SIZE
        self.assertEqual(raw[cow_off : cow_off + 16], b"PC98-HDD-BASE-S0")

    def test_x86_assembler_16_32_descriptors_and_x87(self) -> None:
        # GDT / IDT / GDTR / PTE builders
        self.assertEqual(gen.make_gdt_entry(0, 0xFFFFF, 0x9A, 0xC), bytes([0xFF, 0xFF, 0x00, 0x00, 0x00, 0x9A, 0xCF, 0x00]))
        self.assertEqual(gen.make_gdt_entry(0, 0xFFFFF, 0x92, 0xC), bytes([0xFF, 0xFF, 0x00, 0x00, 0x00, 0x92, 0xCF, 0x00]))
        self.assertEqual(gen.make_idt_gate32(0x0008, 0x00123456, 0x8E), struct.pack("<HHBBH", 0x3456, 0x0008, 0, 0x8E, 0x0012))
        self.assertEqual(gen.make_gdtr_idtr(23, 0x000084C0), struct.pack("<HI", 23, 0x000084C0))
        self.assertEqual(gen.make_pte(0x00030000, 0x03), 0x00030003)

        # 16-bit -> 32-bit PM + x87 FPU encoding check
        a = gen.X86Assembler(org=0x0000, linear_base=0x00008000, bits=16)
        a.lgdt_m16_o32("gdtr")
        a.mov_cr_r32(3, gen.EAX)
        a.jmp_far16_to_32(0x0008, "pm32")
        a.use32()
        a.label("pm32")
        a.fninit()
        a.fldpi()
        a.fsincos()
        a.fsqrt()
        a.fistp_m32int("slot")
        a.label("gdtr")
        a.emit_gdtr_desc(23, "pm32")
        a.label("slot")
        a.emit_u32(0)
        code = a.finalize()
        self.assertEqual(code[0:4], bytes([0x66, 0x0F, 0x01, 0x16]))  # o32 lgdt [disp16]
        self.assertEqual(code[6:9], bytes([0x0F, 0x22, 0xD8]))  # mov cr3, eax
        self.assertEqual(code[9:11], bytes([0x66, 0xEA]))  # o32 jmp far
        pm32_off = a.labels["pm32"]
        self.assertEqual(struct.unpack_from("<IH", code, 11), (0x00008000 + pm32_off, 0x0008))
        self.assertEqual(code[pm32_off : pm32_off + 8], bytes([0xDB, 0xE3, 0xD9, 0xEB, 0xD9, 0xFB, 0xD9, 0xFA]))

        # Kanji TVRAM & CG port mapping consistency with real PC-98 hardware & `jis-font`
        self.assertEqual(gen.pc98_cg_ports_for_jis(ord("A")), (0x00, 0x41))
        self.assertEqual(gen.pc98_cg_ports_for_jis(0x467C), (0x7C, 0x26))
        self.assertEqual(gen.pc98_tvram_kanji_words(0x467C), (0x7C26, 0xFC26))

        # Undefined label error handling
        bad = gen.X86Assembler()
        bad.jmp_short("missing_label")
        with self.assertRaises(ValueError):
            bad.finalize()

    def test_cli_generate_verify_and_tamper_detection(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_str:
            out_dir = Path(tmp_str) / "open-tests"

            # --verify before generation must fail
            self.assertEqual(gen.main(["--output-dir", str(out_dir), "--verify"]), 1)

            # Generate all 6 images and verify
            self.assertEqual(gen.main(["--output-dir", str(out_dir)]), 0)
            for spec in gen.DISK_SPECS:
                self.assertTrue((out_dir / spec.filename).is_file())
            self.assertEqual(gen.main(["--output-dir", str(out_dir), "--verify"]), 0)

            # Tampering a single bit in an .fdi image must fail --verify
            fdi_target = out_dir / "pc98-grcg-egc-16col.fdi"
            tampered = bytearray(fdi_target.read_bytes())
            tampered[gen.ANEX86_HEADER_SIZE + 16] ^= 0x01
            fdi_target.write_bytes(bytes(tampered))
            self.assertEqual(gen.main(["--output-dir", str(out_dir), "--verify"]), 1)

            # Re-generating restores bit-exact output
            self.assertEqual(gen.main(["--output-dir", str(out_dir)]), 0)
            self.assertEqual(gen.main(["--output-dir", str(out_dir), "--verify"]), 0)

            # Tampering a single bit in the .hdi image must fail --verify
            hdi_target = out_dir / "pc98-hdd-boot.hdi"
            tampered_hdi = bytearray(hdi_target.read_bytes())
            tampered_hdi[gen.ANEX86_HEADER_SIZE + 512] ^= 0x80
            hdi_target.write_bytes(bytes(tampered_hdi))
            self.assertEqual(gen.main(["--output-dir", str(out_dir), "--verify"]), 1)

            # Re-generating restores bit-exact output; deleting one image fails --verify
            self.assertEqual(gen.main(["--output-dir", str(out_dir)]), 0)
            (out_dir / "pc98-opn-86-cs4231.fdi").unlink()
            self.assertEqual(gen.main(["--output-dir", str(out_dir), "--verify"]), 1)

            # --print-sha256 succeeds without creating output directory
            empty_dir = Path(tmp_str) / "never-created"
            self.assertEqual(gen.main(["--output-dir", str(empty_dir), "--print-sha256"]), 0)
            self.assertFalse(empty_dir.exists())

    def test_pc98_smoke_wmov_jsonl_schema_and_fingerprint(self) -> None:
        repo_root = Path(__file__).resolve().parents[2]
        movie_path = repo_root / "tests" / "movies" / "pc98-smoke.wmov.jsonl"
        self.assertTrue(movie_path.is_file(), f"Missing WMOV v2 smoke movie: {movie_path}")

        lines = [ln for ln in movie_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        self.assertGreaterEqual(len(lines), 10)

        header = json.loads(lines[0])
        self.assertEqual(header["type"], "header")
        self.assertEqual(header["version"], 2)
        self.assertEqual(header["system"], "pc98")
        self.assertEqual(header["media_fingerprint"], gen.EXPECTED_SHA256["pc98-grcg-egc-16col.fdi"])
        self.assertEqual(header["total_frames"], 120)

        expected_frame = 0
        kbd_rows_covered = [0] * 16
        layouts_seen: set[int] = set()
        pad0_seen = 0
        pad1_seen = 0
        mouse_dx_neg = False
        mouse_dx_pos = False
        mouse_buttons = 0

        for raw_line in lines[1:]:
            row = json.loads(raw_line)
            self.assertEqual(row["frame"], expected_frame)
            repeat = row.get("repeat", 1)
            self.assertGreater(repeat, 0)
            expected_frame += repeat

            if "keyboard_matrix" in row:
                mat = row["keyboard_matrix"]
                self.assertEqual(len(mat), 16)
                for idx, val in enumerate(mat):
                    self.assertTrue(0 <= val <= 255)
                    kbd_rows_covered[idx] |= val
                layouts_seen.add(row.get("keyboard_layout", 0))

            pad0_seen |= row.get("pad0", 0)
            pad1_seen |= row.get("pad1", 0)

            if row.get("pointer_flags", 0) == 3:
                px = row.get("pointer_x", 0)
                if px > 0:
                    mouse_dx_pos = True
                if px < 0:
                    mouse_dx_neg = True
                mouse_buttons |= row.get("pointer_buttons", 0)

        self.assertEqual(expected_frame, 120)
        # All 16 rows of 16x8 keyboard matrix exercised + both Intl (0) and JIS (1) layouts
        self.assertTrue(all(v != 0 for v in kbd_rows_covered), f"Uncovered kbd rows: {kbd_rows_covered}")
        self.assertEqual(layouts_seen, {0, 1})
        # Both P1 and P2 joypads exercised (all 6 Atari/OPN buttons)
        self.assertEqual(pad0_seen & 0x3F, 0x3F)
        self.assertEqual(pad1_seen & 0x3F, 0x3F)
        # Relative Bus Mouse positive/negative deltas + Left/Right clicks
        self.assertTrue(mouse_dx_pos and mouse_dx_neg)
        self.assertEqual(mouse_buttons, 3)


if __name__ == "__main__":
    unittest.main()
