#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Offline unit tests for tools/test-fetch/fetch-suites.py using local fixtures."""

from __future__ import annotations

import hashlib
import importlib.util
import io
import json
import sys
import tarfile
import tempfile
import unittest
import zipfile
from pathlib import Path

MODULE_PATH = Path(__file__).resolve().parent / "fetch-suites.py"
SPEC = importlib.util.spec_from_file_location("fetch_suites", MODULE_PATH)
assert SPEC is not None and SPEC.loader is not None
fetch_suites = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(fetch_suites)


def _sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


class FetchSuitesTests(unittest.TestCase):
    def test_repo_manifest_validates_and_dry_run_succeeds(self) -> None:
        repo_root = Path(__file__).resolve().parents[2]
        manifest_path = repo_root / "tests" / "fetch-suites.toml"
        manifest, output_root = fetch_suites.load_and_validate_manifest(
            manifest_path,
            repo_root=repo_root,
        )
        self.assertEqual(manifest["schema_version"], 1)
        self.assertEqual(output_root, (repo_root / "local" / "test-suites").resolve())
        # Verify fallback TOML parser produces the exact same structure as tomllib.
        fallback_manifest = fetch_suites._loads_toml_fallback(
            manifest_path.read_text(encoding="utf-8")
        )
        self.assertEqual(fallback_manifest, manifest)
        rc = fetch_suites.main(["--manifest", str(manifest_path), "--dry-run"])
        self.assertEqual(rc, 0)
        rc_list = fetch_suites.main(["--manifest", str(manifest_path), "--list"])
        self.assertEqual(rc_list, 0)

        # Ensure every committed asset in tests/fetch-suites.toml has a real pinned 64-hex SHA-256.
        all_dests: set[str] = set()
        asset_sha_by_dest: dict[str, str] = {}
        suite_ids: set[str] = set()
        for suite in manifest["suites"]:
            suite_ids.add(suite["id"])
            for asset in suite["assets"]:
                self.assertTrue(
                    fetch_suites.is_valid_sha256(asset["sha256"]),
                    f"Asset {suite['id']}/{asset['id']} is missing a verified SHA-256 pin",
                )
                dest = asset["dest"]
                all_dests.add(dest)
                asset_sha_by_dest[dest] = asset["sha256"]
                if asset.get("kind") == "archive":
                    prefix = dest.rstrip("/")
                    for rel in asset.get("expected_files", []):
                        all_dests.add(f"{prefix}/{rel}")

        # Verify expected Phase 1 NES, Phase 2 MSX, Phase 5 PSP, Phase 6 GBA, Phase 7 GB/GBC, and Phase 9 PCE suites are declared.
        for required_suite in (
            "single-step-65x02-nes",
            "nes-nestest",
            "single-step-z80",
            "z80test",
            "msx-cbios",
            "msx-diagnostics-v2",
            "msx-vdpcmd",
            "psp-graphicsdemo",
            "psp-pspbench",
            "psp-pspdx-demo",
            "gba-jsmolka-tests",
            "single-step-sm83",
            "gb-blargg-cpu",
            "gb-blargg-sound",
            "gb-mooneye",
            "gb-samesuite",
            "gb-dmg-acid2",
            "gb-cgb-acid2",
            "single-step-65x02-wdc65c02",
            "single-step-huc6280",
            "pce-vdc-tests",
            "pce-sgx-tests",
            "pce-soundtest",
            "pce-mouse-test",
            "pce-joypad-tester",
            "pce-cd-seek",
            "pce-keyboard-test",
            "x68k-single-step-m68000",
            "x68k-testipl",
            "n64-hash-bench",
            "n64-small64",
            "n64-controller-test",
            "n64-peterlemon",
            "dc-single-step-sh4",
            "dc-joypad-tester",
            "dc-openmenu",
            "saturn-disasteroids",
            "saturn-joengine",
            "32x-barebones",
            "32x-noudar",
            "32x-tideline-gt",
        ):
            self.assertIn(required_suite, suite_ids)

        suites_by_id = {suite["id"]: suite for suite in manifest["suites"]}
        for psp_suite_id in ("psp-graphicsdemo", "psp-pspbench", "psp-pspdx-demo"):
            psp_entry = suites_by_id[psp_suite_id]
            self.assertEqual(psp_entry["system"], "psp")
            self.assertEqual(psp_entry["tier"], 2)
            self.assertIn(psp_entry["license"], fetch_suites.ALLOWED_LICENSES)

        # Cross-validate tests/suites/nes.toml against tests/fetch-suites.toml and smoke movie.
        nes_suite_path = repo_root / "tests" / "suites" / "nes.toml"
        nes_suite = fetch_suites.loads_toml(nes_suite_path.read_text(encoding="utf-8"))
        self.assertEqual(nes_suite["schema_version"], 1)
        self.assertEqual(nes_suite["system"], "nes")
        self.assertIn(nes_suite["determinism"]["smoke_rom"], all_dests)
        for case in nes_suite["cases"]:
            self.assertIn(
                case["rom"],
                all_dests,
                f"Test case {case['name']} references unprocured ROM {case['rom']}",
            )
            pass_cfg = case["pass"]
            if pass_cfg.get("kind") == "nestest_log":
                self.assertIn(pass_cfg["golden_log"], all_dests)

        movie_path = repo_root / nes_suite["determinism"]["smoke_movie"]
        self.assertTrue(movie_path.is_file())
        movie_lines = [
            json.loads(line)
            for line in movie_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        self.assertEqual(movie_lines[0]["type"], "header")
        self.assertEqual(movie_lines[0]["system"], "nes")
        self.assertEqual(movie_lines[0]["total_frames"], nes_suite["determinism"]["total_frames"])
        summed_frames = sum(entry.get("repeat", 1) for entry in movie_lines[1:])
        self.assertEqual(summed_frames, movie_lines[0]["total_frames"])

        # Cross-validate tests/suites/msx.toml against tests/fetch-suites.toml and smoke movie.
        valid_msx_profiles = {"msx1", "msx2", "msx2plus", "korean-msx2", "korean-msx2plus"}
        msx_suite_path = repo_root / "tests" / "suites" / "msx.toml"
        msx_suite = fetch_suites.loads_toml(msx_suite_path.read_text(encoding="utf-8"))
        self.assertEqual(msx_suite["schema_version"], 1)
        self.assertEqual(msx_suite["system"], "msx")
        msx_det = msx_suite["determinism"]
        self.assertIn(msx_det["profile"], valid_msx_profiles)
        self.assertIn(msx_det["smoke_rom"], all_dests)
        self.assertIn("cbios_main", msx_det["bios"])
        for slot_id, bios_rel in msx_det["bios"].items():
            self.assertIn(
                bios_rel,
                all_dests,
                f"MSX determinism BIOS slot {slot_id} references unprocured asset {bios_rel}",
            )

        covered_profiles: set[str] = set()
        for case in msx_suite["cases"]:
            self.assertIn(case["profile"], valid_msx_profiles)
            covered_profiles.add(case["profile"])
            self.assertIn(
                case["rom"],
                all_dests,
                f"MSX test case {case['name']} references unprocured ROM {case['rom']}",
            )
            for slot_id, bios_rel in case.get("bios", {}).items():
                self.assertIn(
                    bios_rel,
                    all_dests,
                    f"MSX case {case['name']} BIOS slot {slot_id} references unprocured asset {bios_rel}",
                )
        self.assertEqual(covered_profiles, valid_msx_profiles)

        msx_movie_path = repo_root / msx_det["smoke_movie"]
        self.assertTrue(msx_movie_path.is_file())
        msx_movie_lines = [
            json.loads(line)
            for line in msx_movie_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        self.assertEqual(msx_movie_lines[0]["type"], "header")
        self.assertEqual(msx_movie_lines[0]["system"], "msx")
        self.assertEqual(msx_movie_lines[0]["total_frames"], msx_det["total_frames"])
        self.assertEqual(
            msx_movie_lines[0]["media_fingerprint"],
            asset_sha_by_dest[msx_det["smoke_rom"]],
        )
        msx_summed = sum(entry.get("repeat", 1) for entry in msx_movie_lines[1:])
        self.assertEqual(msx_summed, msx_movie_lines[0]["total_frames"])
        # Ensure MSX smoke movie exercises gamepad, keyboard matrix, and relative mouse inputs.
        runs = msx_movie_lines[1:]
        self.assertTrue(any(r.get("pad0", 0) or r.get("pad1", 0) for r in runs))
        self.assertTrue(any(r.get("keyboard_matrix") for r in runs))
        self.assertTrue(any(r.get("pointer_x", 0) or r.get("pointer_y", 0) for r in runs))

        # Cross-validate tests/suites/psp.toml against tests/fetch-suites.toml and smoke movie.
        psp_suite_path = repo_root / "tests" / "suites" / "psp.toml"
        self.assertTrue(psp_suite_path.is_file())
        psp_suite_text = psp_suite_path.read_text(encoding="utf-8")
        psp_suite = fetch_suites.loads_toml(psp_suite_text)
        self.assertEqual(fetch_suites._loads_toml_fallback(psp_suite_text), psp_suite)
        self.assertEqual(psp_suite["schema_version"], 1)
        self.assertEqual(psp_suite["system"], "psp")

        psp_det = psp_suite["determinism"]
        self.assertEqual(psp_det["total_frames"], 120)
        self.assertEqual(psp_det["save_state_split_frame"], 60)
        self.assertEqual(psp_det["rewind_frames"], 30)
        self.assertIn(
            psp_det["smoke_rom"],
            all_dests,
            f"PSP determinism smoke_rom references unprocured asset {psp_det['smoke_rom']}",
        )

        psp_case_suites: set[str] = set()
        for case in psp_suite["cases"]:
            self.assertIn(case["suite"], suite_ids)
            self.assertIn(
                case["rom"],
                all_dests,
                f"PSP test case {case['name']} references unprocured ROM {case['rom']}",
            )
            if case.get("required", True):
                psp_case_suites.add(case["suite"])
        self.assertTrue(
            {"psp-pspdx-demo", "psp-graphicsdemo", "psp-pspbench"}.issubset(psp_case_suites),
            f"Expected required PSP cases for all 3 suites, got {sorted(psp_case_suites)}",
        )

        psp_movie_path = repo_root / psp_det["smoke_movie"]
        self.assertTrue(psp_movie_path.is_file())
        psp_movie_lines = [
            json.loads(line)
            for line in psp_movie_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        psp_hdr = psp_movie_lines[0]
        self.assertEqual(psp_hdr["type"], "header")
        self.assertIn(psp_hdr["version"], (1, 2))
        self.assertEqual(psp_hdr["system"], "psp")
        self.assertEqual(psp_hdr["total_frames"], psp_det["total_frames"])
        for fp_key in ("media_fingerprint", "firmware_fingerprint", "cheat_table_hash"):
            self.assertTrue(
                fetch_suites.is_valid_sha256(psp_hdr[fp_key]),
                f"PSP smoke movie header {fp_key} must be 64 lowercase hex chars",
            )

        psp_runs = psp_movie_lines[1:]
        cursor = 0
        union_pad0 = 0
        lx_values: list[int] = []
        ly_values: list[int] = []
        for entry in psp_runs:
            self.assertEqual(entry["frame"], cursor)
            repeat = entry.get("repeat", 1)
            self.assertIsInstance(repeat, int)
            self.assertGreater(repeat, 0)
            cursor += repeat
            union_pad0 |= int(entry.get("pad0", 0))
            if "pad0_axes" in entry:
                axes = entry["pad0_axes"]
                self.assertIsInstance(axes, list)
                self.assertIn(len(axes), (4, 6))
                for val in axes:
                    self.assertIsInstance(val, int)
                    self.assertGreaterEqual(val, -32768)
                    self.assertLessEqual(val, 32767)
                lx_values.append(axes[0])
                ly_values.append(axes[1])
        self.assertEqual(cursor, psp_hdr["total_frames"])
        # All 13 PSP neutral digital buttons (up/down/left/right/e/s/w/n/l/r/select/start/home)
        self.assertEqual(
            union_pad0 & 0x1FFF,
            0x1FFF,
            f"PSP smoke movie must exercise all 13 digital buttons (0x1FFF), got 0x{union_pad0:04X}",
        )
        # 2-axis analog stick exercises both positive and negative deflections on LX and LY.
        self.assertTrue(any(v > 0 for v in lx_values) and any(v < 0 for v in lx_values))
        self.assertTrue(any(v > 0 for v in ly_values) and any(v < 0 for v in ly_values))

        # Cross-validate tests/suites/gb.toml against tests/fetch-suites.toml.
        gb_suite_path = repo_root / "tests" / "suites" / "gb.toml"
        gb_suite = fetch_suites.loads_toml(gb_suite_path.read_text(encoding="utf-8"))
        self.assertEqual(gb_suite["schema_version"], 1)
        self.assertEqual(gb_suite["system"], "gb")
        self.assertEqual(gb_suite["asset_root"], "local/test-suites")
        valid_gb_profiles = {"auto", "dmg", "cgb"}
        valid_pass_kinds = {"nestest_log", "blargg_6000", "framebuffer_hash"}
        gb_suites_covered: set[str] = set()
        seen_gb_case_names: set[str] = set()
        for case in gb_suite["cases"]:
            self.assertNotIn(case["name"], seen_gb_case_names)
            seen_gb_case_names.add(case["name"])
            gb_suites_covered.add(case["suite"])
            if "profile" in case:
                self.assertIn(case["profile"], valid_gb_profiles)
            self.assertIn(
                case["rom"],
                all_dests,
                f"GB test case {case['name']} references unprocured ROM {case['rom']}",
            )
            self.assertIn(case["pass"]["kind"], valid_pass_kinds)
        for expected_suite in (
            "gb-blargg-cpu",
            "gb-blargg-sound",
            "gb-mooneye",
            "gb-samesuite",
            "gb-dmg-acid2",
            "gb-cgb-acid2",
        ):
            self.assertIn(expected_suite, gb_suites_covered)

        # Cross-validate tests/suites/pce.toml against tests/fetch-suites.toml.
        pce_suite_path = repo_root / "tests" / "suites" / "pce.toml"
        self.assertTrue(pce_suite_path.is_file())
        pce_suite_text = pce_suite_path.read_text(encoding="utf-8")
        pce_suite = fetch_suites.loads_toml(pce_suite_text)
        self.assertEqual(fetch_suites._loads_toml_fallback(pce_suite_text), pce_suite)
        self.assertEqual(pce_suite["schema_version"], 1)
        self.assertEqual(pce_suite["system"], "pce")
        self.assertEqual(pce_suite["asset_root"], "local/test-suites")
        self.assertEqual(pce_suite["fetch_manifest"], "tests/fetch-suites.toml")

        valid_pce_profiles = {"pce", "supergrafx", "cdrom2"}
        pce_det = pce_suite["determinism"]
        self.assertIn(pce_det["profile"], valid_pce_profiles)
        self.assertEqual(pce_det["total_frames"], 120)
        self.assertEqual(pce_det["save_state_split_frame"], 60)
        self.assertEqual(pce_det["rewind_frames"], 30)
        self.assertIn(
            pce_det["smoke_rom"],
            all_dests,
            f"PCE determinism smoke_rom references unprocured asset {pce_det['smoke_rom']}",
        )

        pce_suites_covered: set[str] = set()
        seen_pce_case_names: set[str] = set()
        for case in pce_suite["cases"]:
            self.assertNotIn(case["name"], seen_pce_case_names)
            seen_pce_case_names.add(case["name"])
            self.assertIn(case["suite"], suite_ids)
            self.assertEqual(suites_by_id[case["suite"]]["system"], "pce")
            self.assertIn(suites_by_id[case["suite"]]["license"], fetch_suites.ALLOWED_LICENSES)
            pce_suites_covered.add(case["suite"])
            if "profile" in case:
                self.assertIn(case["profile"], valid_pce_profiles)
            self.assertIn(
                case["rom"],
                all_dests,
                f"PCE test case {case['name']} references unprocured ROM {case['rom']}",
            )
            self.assertIn(case["pass"]["kind"], valid_pass_kinds)
        for expected_suite in (
            "pce-vdc-tests",
            "pce-sgx-tests",
            "pce-soundtest",
            "pce-mouse-test",
            "pce-joypad-tester",
            "pce-cd-seek",
            "pce-keyboard-test",
        ):
            self.assertIn(expected_suite, pce_suites_covered)

        # Cross-validate tests/suites/psx.toml and WMOV v2 DualShock smoke movie.
        psx_suite_path = repo_root / "tests" / "suites" / "psx.toml"
        self.assertTrue(psx_suite_path.is_file())
        psx_suite_text = psx_suite_path.read_text(encoding="utf-8")
        psx_suite = fetch_suites.loads_toml(psx_suite_text)
        self.assertEqual(fetch_suites._loads_toml_fallback(psx_suite_text), psx_suite)
        self.assertEqual(psx_suite["schema_version"], 1)
        self.assertEqual(psx_suite["system"], "psx")
        self.assertEqual(psx_suite["asset_root"], "local/test-suites")

        psx_det = psx_suite["determinism"]
        self.assertEqual(psx_det["total_frames"], 120)
        self.assertEqual(psx_det["save_state_split_frame"], 60)
        self.assertEqual(psx_det["rewind_frames"], 30)
        if psx_det.get("smoke_rom"):
            self.assertIn(psx_det["smoke_rom"], all_dests)

        seen_psx_cases: set[str] = set()
        self.assertGreaterEqual(len(psx_suite["cases"]), 4)
        for case in psx_suite["cases"]:
            self.assertNotIn(case["name"], seen_psx_cases)
            seen_psx_cases.add(case["name"])
            if case.get("rom"):
                self.assertIn(case["rom"], all_dests)
            self.assertIn(case["pass"]["kind"], valid_pass_kinds)

        psx_movie_path = repo_root / psx_det["smoke_movie"]
        self.assertTrue(psx_movie_path.is_file())
        psx_movie_lines = [
            json.loads(line)
            for line in psx_movie_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        psx_hdr = psx_movie_lines[0]
        self.assertEqual(psx_hdr["type"], "header")
        self.assertEqual(psx_hdr["version"], 2)
        self.assertEqual(psx_hdr["system"], "psx")
        self.assertEqual(psx_hdr["total_frames"], psx_det["total_frames"])
        for fp_key in ("media_fingerprint", "firmware_fingerprint", "cheat_table_hash"):
            self.assertTrue(fetch_suites.is_valid_sha256(psx_hdr[fp_key]))

        psx_cursor = 0
        psx_pad0 = 0
        psx_axes: list[list[int]] = [[], [], [], []]
        for entry in psx_movie_lines[1:]:
            self.assertEqual(entry["frame"], psx_cursor)
            repeat = entry.get("repeat", 1)
            self.assertIsInstance(repeat, int)
            self.assertGreater(repeat, 0)
            psx_cursor += repeat
            psx_pad0 |= int(entry.get("pad0", 0))
            if "pad0_axes" in entry:
                axes = entry["pad0_axes"]
                self.assertEqual(len(axes), 6)
                for idx in range(4):
                    self.assertGreaterEqual(axes[idx], -32768)
                    self.assertLessEqual(axes[idx], 32767)
                    psx_axes[idx].append(axes[idx])
        self.assertEqual(psx_cursor, psx_hdr["total_frames"])
        # All 16 PSX DualShock buttons: D-Pad + N/S/E/W + L1/R1 + Select/Start + L2/R2/L3/R3
        self.assertEqual(
            psx_pad0 & 0x78FFF,
            0x78FFF,
            f"PSX smoke movie must exercise all 16 DualShock buttons (0x78FFF), got 0x{psx_pad0:05X}",
        )
        for idx, axis_vals in enumerate(psx_axes):
            self.assertTrue(
                any(v > 0 for v in axis_vals) and any(v < 0 for v in axis_vals),
                f"PSX smoke movie axis {idx} must exercise both positive and negative deflections",
            )

        # Cross-validate tests/suites/pc88.toml, tests/movies/pc88-smoke.wmov.jsonl,
        # and clean-room tools/pc88-open-tests/generate_pc88_tests.py output paths.
        pc88_gen_path = repo_root / "tools" / "pc88-open-tests" / "generate_pc88_tests.py"
        self.assertTrue(pc88_gen_path.is_file())
        pc88_spec = importlib.util.spec_from_file_location("generate_pc88_tests", pc88_gen_path)
        assert pc88_spec is not None and pc88_spec.loader is not None
        pc88_gen = importlib.util.module_from_spec(pc88_spec)
        sys.modules[pc88_spec.name] = pc88_gen
        pc88_spec.loader.exec_module(pc88_gen)

        pc88_generated_rels = {
            f"pc88/open-tests/{spec.filename}" for spec in pc88_gen.DISK_SPECS
        }
        self.assertEqual(len(pc88_generated_rels), 5)
        pc88_expected_shas = {
            f"pc88/open-tests/{name}": sha for name, sha in pc88_gen.EXPECTED_SHA256.items()
        }
        self.assertEqual(set(pc88_expected_shas.keys()), pc88_generated_rels)

        pc88_suite_path = repo_root / "tests" / "suites" / "pc88.toml"
        self.assertTrue(pc88_suite_path.is_file())
        pc88_suite_text = pc88_suite_path.read_text(encoding="utf-8")
        pc88_suite = fetch_suites.loads_toml(pc88_suite_text)
        self.assertEqual(fetch_suites._loads_toml_fallback(pc88_suite_text), pc88_suite)
        self.assertEqual(pc88_suite["schema_version"], 1)
        self.assertEqual(pc88_suite["system"], "pc88")
        self.assertEqual(pc88_suite["asset_root"], "local/test-suites")
        self.assertEqual(pc88_suite["fetch_manifest"], "tests/fetch-suites.toml")

        valid_pc88_profiles = {"pc8801mk2sr", "pc8801ma"}
        pc88_det = pc88_suite["determinism"]
        self.assertEqual(pc88_det["profile"], "pc8801ma")
        self.assertIn(pc88_det["smoke_rom"], pc88_generated_rels)
        self.assertEqual(pc88_det["smoke_rom"], "pc88/open-tests/pc88-gvram-alu-palette.d88")
        self.assertEqual(pc88_det["total_frames"], 120)
        self.assertEqual(pc88_det["save_state_split_frame"], 60)
        self.assertEqual(pc88_det["rewind_frames"], 30)

        seen_pc88_cases: set[str] = set()
        covered_pc88_disks: set[str] = set()
        covered_pc88_profiles: set[str] = set()
        for case in pc88_suite["cases"]:
            self.assertNotIn(case["name"], seen_pc88_cases)
            seen_pc88_cases.add(case["name"])
            self.assertIn(case["profile"], valid_pc88_profiles)
            covered_pc88_profiles.add(case["profile"])
            self.assertIn(
                case["rom"],
                pc88_generated_rels,
                f"PC-88 case {case['name']} references unknown disk {case['rom']}",
            )
            if case.get("required", True):
                covered_pc88_disks.add(case["rom"])
            self.assertEqual(case["pass"]["kind"], "framebuffer_hash")
            self.assertEqual(case["pass"]["hash_algo"], "xxhash64")
        self.assertEqual(covered_pc88_disks, pc88_generated_rels)
        self.assertEqual(covered_pc88_profiles, valid_pc88_profiles)

        pc88_movie_path = repo_root / pc88_det["smoke_movie"]
        self.assertTrue(pc88_movie_path.is_file())
        pc88_movie_lines = [
            json.loads(line)
            for line in pc88_movie_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        pc88_hdr = pc88_movie_lines[0]
        self.assertEqual(pc88_hdr["type"], "header")
        self.assertEqual(pc88_hdr["version"], 2)
        self.assertEqual(pc88_hdr["system"], "pc88")
        self.assertEqual(pc88_hdr["total_frames"], pc88_det["total_frames"])
        for fp_key in ("media_fingerprint", "firmware_fingerprint", "cheat_table_hash"):
            self.assertTrue(fetch_suites.is_valid_sha256(pc88_hdr[fp_key]))
        self.assertEqual(
            pc88_hdr["media_fingerprint"],
            pc88_expected_shas[pc88_det["smoke_rom"]],
        )

        pc88_cursor = 0
        pc88_pad0 = 0
        pc88_kbd_rows_hit = [0] * 12
        pc88_mouse_dx: list[int] = []
        pc88_mouse_dy: list[int] = []
        pc88_mouse_btns = 0
        for entry in pc88_movie_lines[1:]:
            self.assertEqual(entry["frame"], pc88_cursor)
            repeat = entry.get("repeat", 1)
            self.assertIsInstance(repeat, int)
            self.assertGreater(repeat, 0)
            pc88_cursor += repeat
            pc88_pad0 |= int(entry.get("pad0", 0))
            if "keyboard_matrix" in entry:
                mat = entry["keyboard_matrix"]
                self.assertEqual(len(mat), 16)
                for row_idx in range(12):
                    pc88_kbd_rows_hit[row_idx] |= int(mat[row_idx])
            if entry.get("pointer_flags", 0) & 0x03:
                pc88_mouse_dx.append(int(entry.get("pointer_x", 0)))
                pc88_mouse_dy.append(int(entry.get("pointer_y", 0)))
                pc88_mouse_btns |= int(entry.get("pointer_buttons", 0))
        self.assertEqual(pc88_cursor, pc88_hdr["total_frames"])
        # All 12 rows (0..11) of the 12x8 PC-88 keyboard matrix exercised.
        for row_idx, bits in enumerate(pc88_kbd_rows_hit):
            self.assertNotEqual(
                bits,
                0,
                f"PC-88 smoke movie must exercise keyboard row {row_idx}",
            )
        # All 6 OPN joypad buttons (UP/DOWN/LEFT/RIGHT/A/B = 0x3F) exercised.
        self.assertEqual(
            pc88_pad0 & 0x3F,
            0x3F,
            f"PC-88 smoke movie must exercise all 6 OPN joypad buttons (0x3F), got 0x{pc88_pad0:02X}",
        )
        # Relative bus mouse exercises +/- dx, +/- dy, and both L/R buttons.
        self.assertTrue(any(v > 0 for v in pc88_mouse_dx) and any(v < 0 for v in pc88_mouse_dx))
        self.assertTrue(any(v > 0 for v in pc88_mouse_dy) and any(v < 0 for v in pc88_mouse_dy))
        self.assertEqual(pc88_mouse_btns & 0x03, 0x03)

        # Phase 11 Mega Drive & Independent SMS/GG declarative manifests & WMOV v2 smoke movies.
        for sys_id, min_cases, required_pad0 in (
            ("md", 4, 0x0180_0AFF),  # UP|DOWN|LEFT|RIGHT|A|B|X|Y|C(R)|START|Z|MODE
            ("sms", 6, 0x083F),      # UP|DOWN|LEFT|RIGHT|1(A)|2(B)|PAUSE(START)
        ):
            suite_path = repo_root / "tests" / "suites" / f"{sys_id}.toml"
            self.assertTrue(suite_path.is_file(), f"missing {suite_path}")
            suite_text = suite_path.read_text(encoding="utf-8")
            suite_doc = fetch_suites.loads_toml(suite_text)
            self.assertEqual(fetch_suites._loads_toml_fallback(suite_text), suite_doc)
            self.assertEqual(suite_doc["schema_version"], 1)
            self.assertEqual(suite_doc["system"], sys_id)
            self.assertGreaterEqual(len(suite_doc["cases"]), min_cases)
            det = suite_doc["determinism"]
            self.assertEqual(det["total_frames"], 120)
            self.assertEqual(det["save_state_split_frame"], 60)
            self.assertEqual(det["rewind_frames"], 30)
            movie_path = repo_root / det["smoke_movie"]
            self.assertTrue(movie_path.is_file(), f"missing {movie_path}")
            movie_lines = [
                json.loads(line)
                for line in movie_path.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            hdr = movie_lines[0]
            self.assertEqual(hdr["type"], "header")
            self.assertEqual(hdr["version"], 2)
            self.assertEqual(hdr["system"], sys_id)
            self.assertEqual(hdr["total_frames"], det["total_frames"])
            cursor = 0
            pad0_bits = 0
            for entry in movie_lines[1:]:
                self.assertEqual(entry["frame"], cursor)
                rep = int(entry.get("repeat", 1))
                self.assertGreater(rep, 0)
                cursor += rep
                pad0_bits |= int(entry.get("pad0", 0))
            self.assertEqual(cursor, hdr["total_frames"])
            self.assertEqual(
                pad0_bits & required_pad0,
                required_pad0,
                f"{sys_id} smoke movie must exercise buttons 0x{required_pad0:08X}, got 0x{pad0_bits:08X}",
            )

        # Cross-validate tests/suites/x68k.toml, Phase 12 fetch-suites pins, and
        # clean-room tools/x68k-open-tests/generate.py output paths.
        x68k_gen_path = repo_root / "tools" / "x68k-open-tests" / "generate.py"
        self.assertTrue(x68k_gen_path.is_file())
        x68k_spec = importlib.util.spec_from_file_location("x68k_open_tests_generate", x68k_gen_path)
        assert x68k_spec is not None and x68k_spec.loader is not None
        x68k_gen = importlib.util.module_from_spec(x68k_spec)
        sys.modules[x68k_spec.name] = x68k_gen
        x68k_spec.loader.exec_module(x68k_gen)

        x68k_generated_rels = {f"x68k/open/{spec.filename}" for spec in x68k_gen.IMAGE_SPECS}
        self.assertEqual(len(x68k_generated_rels), 6)
        x68k_expected_shas = {
            f"x68k/open/{name}": sha for name, sha in x68k_gen.EXPECTED_SHA256.items()
        }
        self.assertEqual(set(x68k_expected_shas.keys()), x68k_generated_rels)

        for x68k_suite_id, expected_tier in (
            ("x68k-single-step-m68000", 1),
            ("x68k-testipl", 2),
        ):
            entry = suites_by_id[x68k_suite_id]
            self.assertEqual(entry["system"], "x68k")
            self.assertEqual(entry["tier"], expected_tier)
            self.assertIn(entry["license"], fetch_suites.ALLOWED_LICENSES)

        x68k_suite_path = repo_root / "tests" / "suites" / "x68k.toml"
        self.assertTrue(x68k_suite_path.is_file())
        x68k_suite_text = x68k_suite_path.read_text(encoding="utf-8")
        x68k_suite = fetch_suites.loads_toml(x68k_suite_text)
        self.assertEqual(fetch_suites._loads_toml_fallback(x68k_suite_text), x68k_suite)
        self.assertEqual(x68k_suite["schema_version"], 1)
        self.assertEqual(x68k_suite["system"], "x68k")
        self.assertEqual(x68k_suite["asset_root"], "local/test-suites")
        self.assertEqual(x68k_suite["fetch_manifest"], "tests/fetch-suites.toml")

        valid_x68k_profiles = {"x68000-ace", "x68000-xvi", "x68030"}
        x68k_det = x68k_suite["determinism"]
        self.assertIn(x68k_det["profile"], valid_x68k_profiles)
        self.assertIn(x68k_det["smoke_rom"], x68k_generated_rels)
        self.assertEqual(x68k_det["total_frames"], 120)
        self.assertEqual(x68k_det["save_state_split_frame"], 60)
        self.assertEqual(x68k_det["rewind_frames"], 30)

        seen_x68k_cases: set[str] = set()
        covered_x68k_images: set[str] = set()
        covered_x68k_profiles: set[str] = set()
        for case in x68k_suite["cases"]:
            self.assertNotIn(case["name"], seen_x68k_cases)
            seen_x68k_cases.add(case["name"])
            self.assertIn(case["profile"], valid_x68k_profiles)
            covered_x68k_profiles.add(case["profile"])
            rom_rel = case.get("rom", "")
            if rom_rel:
                self.assertIn(
                    rom_rel,
                    x68k_generated_rels | all_dests,
                    f"X68k case {case['name']} references unknown image {rom_rel}",
                )
                if rom_rel in x68k_generated_rels and case.get("required", True):
                    covered_x68k_images.add(rom_rel)
            for slot_id, bios_rel in case.get("bios", {}).items():
                self.assertIn(
                    bios_rel,
                    all_dests,
                    f"X68k case {case['name']} BIOS slot {slot_id} references unprocured asset {bios_rel}",
                )
            self.assertEqual(case["pass"]["kind"], "framebuffer_hash")
            self.assertEqual(case["pass"]["hash_algo"], "xxhash64")
        self.assertEqual(covered_x68k_images, x68k_generated_rels)
        self.assertEqual(covered_x68k_profiles, valid_x68k_profiles)

        # Cross-validate Phase 14 N64 fetch-suites pins, tests/suites/n64.toml, and WMOV v2 smoke movie.
        pinned_n64_suites = (
            "n64-hash-bench",
            "n64-small64",
            "n64-controller-test",
            "n64-peterlemon",
        )
        for n64_suite_id in pinned_n64_suites:
            entry = suites_by_id[n64_suite_id]
            self.assertEqual(entry["system"], "n64")
            self.assertEqual(entry["tier"], 2)
            self.assertIn(entry["license"], fetch_suites.ALLOWED_LICENSES)
            self.assertTrue(entry["assets"], f"N64 suite {n64_suite_id} must declare assets")
            for asset in entry["assets"]:
                self.assertTrue(
                    fetch_suites.is_valid_sha256(asset["sha256"]),
                    f"N64 asset {n64_suite_id}/{asset['id']} missing valid SHA-256 pin",
                )

        n64_suite_path = repo_root / "tests" / "suites" / "n64.toml"
        self.assertTrue(n64_suite_path.is_file())
        n64_suite_text = n64_suite_path.read_text(encoding="utf-8")
        n64_suite = fetch_suites.loads_toml(n64_suite_text)
        self.assertEqual(fetch_suites._loads_toml_fallback(n64_suite_text), n64_suite)
        self.assertEqual(n64_suite["schema_version"], 1)
        self.assertEqual(n64_suite["system"], "n64")
        self.assertEqual(n64_suite["asset_root"], "local/test-suites")
        self.assertEqual(n64_suite["fetch_manifest"], "tests/fetch-suites.toml")

        n64_det = n64_suite["determinism"]
        self.assertEqual(n64_det["total_frames"], 120)
        self.assertEqual(n64_det["save_state_split_frame"], 60)
        self.assertEqual(n64_det["rewind_frames"], 30)

        seen_n64_cases: set[str] = set()
        covered_n64_pinned_suites: set[str] = set()
        required_n64_cases = 0
        for case in n64_suite["cases"]:
            self.assertNotIn(case["name"], seen_n64_cases)
            seen_n64_cases.add(case["name"])
            if case.get("required", True):
                required_n64_cases += 1
            case_suite = case["suite"]
            if case_suite in suites_by_id:
                self.assertEqual(suites_by_id[case_suite]["system"], "n64")
                covered_n64_pinned_suites.add(case_suite)
                rom_rel = case.get("rom", "")
                self.assertTrue(rom_rel, f"N64 pinned case {case['name']} missing rom path")
                self.assertIn(
                    rom_rel,
                    all_dests,
                    f"N64 case {case['name']} references unprocured ROM {rom_rel}",
                )
            self.assertEqual(case["pass"]["kind"], "framebuffer_hash")
            self.assertEqual(case["pass"]["hash_algo"], "xxhash64")
        self.assertGreaterEqual(required_n64_cases, 3)
        self.assertEqual(covered_n64_pinned_suites, set(pinned_n64_suites))

        n64_movie_path = repo_root / n64_det["smoke_movie"]
        self.assertTrue(n64_movie_path.is_file())
        n64_movie_lines = [
            json.loads(line)
            for line in n64_movie_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        n64_hdr = n64_movie_lines[0]
        self.assertEqual(n64_hdr["type"], "header")
        self.assertEqual(n64_hdr["version"], 2)
        self.assertEqual(n64_hdr["system"], "n64")
        self.assertEqual(n64_hdr["total_frames"], n64_det["total_frames"])
        for fp_key in ("media_fingerprint", "firmware_fingerprint", "cheat_table_hash"):
            self.assertTrue(fetch_suites.is_valid_sha256(n64_hdr[fp_key]))

        n64_cursor = 0
        n64_pad_union = 0
        n64_axes_seen: list[list[int]] = [[], [], [], []]
        for entry in n64_movie_lines[1:]:
            self.assertEqual(entry["frame"], n64_cursor)
            rep = int(entry.get("repeat", 1))
            self.assertGreater(rep, 0)
            n64_cursor += rep
            for port_idx in range(4):
                n64_pad_union |= int(entry.get(f"pad{port_idx}", 0))
                axes_key = f"pad{port_idx}_axes"
                if axes_key in entry:
                    axes = entry[axes_key]
                    self.assertEqual(len(axes), 6)
                    for val in axes[:2]:
                        self.assertGreaterEqual(val, -32768)
                        self.assertLessEqual(val, 32767)
                    n64_axes_seen[port_idx].extend(axes[:2])
        self.assertEqual(n64_cursor, n64_hdr["total_frames"])
        # All 14 N64 neutral digital buttons (D-Pad + A/B + L/R + Start + Z + C-Up/Down/Left/Right)
        expected_n64_buttons = 0x00F8_0B3F
        self.assertEqual(
            n64_pad_union & expected_n64_buttons,
            expected_n64_buttons,
            f"N64 smoke movie must exercise all 14 buttons (0x{expected_n64_buttons:08X}), got 0x{n64_pad_union:08X}",
        )
        for port_idx, vals in enumerate(n64_axes_seen):
            self.assertTrue(
                any(v > 0 for v in vals) and any(v < 0 for v in vals),
                f"N64 smoke movie must exercise +/- analog stick deflections on port {port_idx}",
            )

        # Cross-validate Phase 15 Dreamcast fetch-suites pins, tests/suites/dc.toml, and WMOV v2 smoke movie.
        dc_pinned_specs = (
            ("dc-single-step-sh4", 1, "MIT"),
            ("dc-joypad-tester", 2, "MIT"),
            ("dc-openmenu", 2, "BSD-3-Clause"),
        )
        for dc_suite_id, expected_tier, expected_license in dc_pinned_specs:
            entry = suites_by_id[dc_suite_id]
            self.assertEqual(entry["system"], "dc")
            self.assertEqual(entry["tier"], expected_tier)
            self.assertEqual(entry["license"], expected_license)
            self.assertIn(entry["license"], fetch_suites.ALLOWED_LICENSES)
            self.assertTrue(entry["assets"], f"DC suite {dc_suite_id} must declare assets")
            for asset in entry["assets"]:
                self.assertTrue(
                    fetch_suites.is_valid_sha256(asset["sha256"]),
                    f"DC asset {dc_suite_id}/{asset['id']} missing valid SHA-256 pin",
                )
                # Ensure no mutable rolling GitHub tag URL is ever pinned for Dreamcast.
                self.assertNotIn("/releases/download/continuous/", asset["url"])
                self.assertNotIn("richstokes/dreamcast-homebrew", asset["url"])

        sh4_assets = suites_by_id["dc-single-step-sh4"]["assets"]
        self.assertEqual(len(sh4_assets), 43)
        sh4_dests = {a["dest"] for a in sh4_assets}
        self.assertTrue(
            {
                "single-step-sh4/LICENSE",
                "single-step-sh4/README.md",
                "single-step-sh4/transcode_json.py",
            }.issubset(sh4_dests)
        )
        self.assertEqual(
            sum(1 for d in sh4_dests if d.endswith(".json.bin")),
            40,
            "dc-single-step-sh4 must pin all 40 .json.bin opcode vectors",
        )
        for asset in sh4_assets:
            self.assertIn(
                "/48975cb1a9569abb5a0cba587013ea54edf79100/",
                asset["url"],
                f"dc-single-step-sh4 asset {asset['id']} must pin immutable commit SHA",
            )

        self.assertIn("dc/joypad-tester/joypad_tester_dc_v1.1.0.cdi", all_dests)
        self.assertIn("dc/openmenu/1ST_READ.BIN", all_dests)

        dc_suite_path = repo_root / "tests" / "suites" / "dc.toml"
        self.assertTrue(dc_suite_path.is_file())
        dc_suite_text = dc_suite_path.read_text(encoding="utf-8")
        dc_suite = fetch_suites.loads_toml(dc_suite_text)
        self.assertEqual(fetch_suites._loads_toml_fallback(dc_suite_text), dc_suite)
        self.assertEqual(dc_suite["schema_version"], 1)
        self.assertEqual(dc_suite["system"], "dc")
        self.assertEqual(dc_suite["asset_root"], "local/test-suites")
        self.assertEqual(dc_suite["fetch_manifest"], "tests/fetch-suites.toml")

        dc_det = dc_suite["determinism"]
        self.assertEqual(dc_det["total_frames"], 120)
        self.assertEqual(dc_det["save_state_split_frame"], 60)
        self.assertEqual(dc_det["rewind_frames"], 30)

        seen_dc_cases: set[str] = set()
        covered_dc_pinned_tier2: set[str] = set()
        required_dc_cases = 0
        for case in dc_suite["cases"]:
            self.assertNotIn(case["name"], seen_dc_cases)
            seen_dc_cases.add(case["name"])
            if case.get("required", True):
                required_dc_cases += 1
            case_suite = case["suite"]
            if case_suite in suites_by_id:
                self.assertEqual(suites_by_id[case_suite]["system"], "dc")
                covered_dc_pinned_tier2.add(case_suite)
                rom_rel = case.get("rom", "")
                self.assertTrue(rom_rel, f"DC pinned case {case['name']} missing rom path")
                self.assertIn(
                    rom_rel,
                    all_dests,
                    f"DC case {case['name']} references unprocured ROM {rom_rel}",
                )
            self.assertEqual(case["pass"]["kind"], "framebuffer_hash")
            self.assertEqual(case["pass"]["hash_algo"], "xxhash64")
        self.assertGreaterEqual(required_dc_cases, 4)
        self.assertEqual(covered_dc_pinned_tier2, {"dc-joypad-tester", "dc-openmenu"})

        dc_movie_path = repo_root / dc_det["smoke_movie"]
        self.assertTrue(dc_movie_path.is_file())
        dc_movie_lines = [
            json.loads(line)
            for line in dc_movie_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        dc_hdr = dc_movie_lines[0]
        self.assertEqual(dc_hdr["type"], "header")
        self.assertEqual(dc_hdr["version"], 2)
        self.assertEqual(dc_hdr["system"], "dc")
        self.assertEqual(dc_hdr["total_frames"], dc_det["total_frames"])
        for fp_key in ("media_fingerprint", "firmware_fingerprint", "cheat_table_hash"):
            self.assertTrue(fetch_suites.is_valid_sha256(dc_hdr[fp_key]))

        dc_cursor = 0
        dc_pad_union = 0
        dc_stick_seen: list[list[int]] = [[], [], [], []]
        dc_lt_seen: list[list[int]] = [[], [], [], []]
        dc_rt_seen: list[list[int]] = [[], [], [], []]
        for entry in dc_movie_lines[1:]:
            self.assertEqual(entry["frame"], dc_cursor)
            rep = int(entry.get("repeat", 1))
            self.assertGreater(rep, 0)
            dc_cursor += rep
            for port_idx in range(4):
                dc_pad_union |= int(entry.get(f"pad{port_idx}", 0))
                axes_key = f"pad{port_idx}_axes"
                if axes_key in entry:
                    axes = entry[axes_key]
                    self.assertEqual(len(axes), 6)
                    for val in axes[:2]:
                        self.assertGreaterEqual(val, -32768)
                        self.assertLessEqual(val, 32767)
                    dc_stick_seen[port_idx].extend(axes[:2])
                    dc_lt_seen[port_idx].append(axes[4])
                    dc_rt_seen[port_idx].append(axes[5])
        self.assertEqual(dc_cursor, dc_hdr["total_frames"])
        # All 9 Dreamcast neutral digital buttons (D-Pad + A/B/X/Y + Start)
        expected_dc_buttons = 0x08FF
        self.assertEqual(
            dc_pad_union & expected_dc_buttons,
            expected_dc_buttons,
            f"DC smoke movie must exercise all 9 buttons (0x{expected_dc_buttons:04X}), got 0x{dc_pad_union:04X}",
        )
        for port_idx in range(4):
            self.assertTrue(
                any(v > 0 for v in dc_stick_seen[port_idx])
                and any(v < 0 for v in dc_stick_seen[port_idx]),
                f"DC smoke movie must exercise +/- analog stick deflections on port {port_idx}",
            )
            self.assertTrue(
                any(v > 0 for v in dc_lt_seen[port_idx])
                and any(v > 0 for v in dc_rt_seen[port_idx]),
                f"DC smoke movie must exercise analog LT/RT triggers on port {port_idx}",
            )

        # Ensure no suite anywhere in tests/fetch-suites.toml pins mutable rolling release tags.
        for suite in manifest["suites"]:
            for asset in suite["assets"]:
                self.assertNotIn("/releases/download/continuous/", asset["url"])
                self.assertNotIn("/releases/download/latest/", asset["url"])

        # Verify Phase 16 permissive metadata/audit notes exist in tests/fetch-suites.toml
        # without introducing any unverified/placeholder SHA-256 sentinels.
        fetch_manifest_text = manifest_path.read_text(encoding="utf-8")
        self.assertIn("Phase 16", fetch_manifest_text)
        self.assertIn("ijacquez/libyaul", fetch_manifest_text)
        self.assertIn("johannes-fetz/joengine", fetch_manifest_text)
        self.assertIn("andwn/marsdev", fetch_manifest_text)

        # Cross-validate Phase 16 pinned MIT/BSD Saturn & 32X fetch-suites entries.
        saturn_pinned_specs = (
            ("saturn-disasteroids", 2, "MIT"),
            ("saturn-joengine", 2, "MIT"),
        )
        for sat_suite_id, expected_tier, expected_license in saturn_pinned_specs:
            entry = suites_by_id[sat_suite_id]
            self.assertEqual(entry["system"], "saturn")
            self.assertEqual(entry["tier"], expected_tier)
            self.assertEqual(entry["license"], expected_license)
            self.assertIn(entry["license"], fetch_suites.ALLOWED_LICENSES)
            self.assertTrue(entry["assets"], f"Saturn suite {sat_suite_id} must declare assets")
            for asset in entry["assets"]:
                self.assertTrue(
                    fetch_suites.is_valid_sha256(asset["sha256"]),
                    f"Saturn asset {sat_suite_id}/{asset['id']} missing valid SHA-256 pin",
                )

        joengine_assets = suites_by_id["saturn-joengine"]["assets"]
        self.assertEqual(len(joengine_assets), 28)
        for asset in joengine_assets:
            self.assertIn(
                "/2d6ae044fddf13ae3a1a3f44e3badb2df79e50ae/",
                asset["url"],
                f"saturn-joengine asset {asset['id']} must pin immutable commit SHA",
            )
        self.assertIn("saturn/disasteroids/game.cue", all_dests)
        self.assertIn("saturn/disasteroids/game.iso", all_dests)
        for slug in (
            "analog",
            "audio",
            "backup",
            "benchmark",
            "demo_3d",
            "display_modes",
            "gamepad",
            "gouraud",
            "line_scroll",
            "minimal",
            "mode7",
            "render_to_image",
            "transparency",
            "vdp2_plane",
        ):
            self.assertIn(f"saturn/joengine/{slug}/game.cue", all_dests)
            self.assertIn(f"saturn/joengine/{slug}/game.bin", all_dests)

        sega32x_pinned_specs = (
            ("32x-barebones", 2, "MIT"),
            ("32x-noudar", 2, "BSD-2-Clause"),
            ("32x-tideline-gt", 2, "MIT"),
        )
        for s32x_suite_id, expected_tier, expected_license in sega32x_pinned_specs:
            entry = suites_by_id[s32x_suite_id]
            self.assertEqual(entry["system"], "32x")
            self.assertEqual(entry["tier"], expected_tier)
            self.assertEqual(entry["license"], expected_license)
            self.assertIn(entry["license"], fetch_suites.ALLOWED_LICENSES)
            self.assertTrue(entry["assets"], f"32X suite {s32x_suite_id} must declare assets")
            for asset in entry["assets"]:
                self.assertTrue(
                    fetch_suites.is_valid_sha256(asset["sha256"]),
                    f"32X asset {s32x_suite_id}/{asset['id']} missing valid SHA-256 pin",
                )
        self.assertIn("32x/barebones/project.32x", all_dests)
        self.assertIn("32x/noudar/noudar.v0.1.0.32x", all_dests)
        self.assertIn("32x/tideline-gt/TidelineGT v0.2.0.32x", all_dests)

        # Cross-validate Phase 16 tests/suites/saturn.toml and WMOV v2 3D Control Pad smoke movie.
        saturn_suite_path = repo_root / "tests" / "suites" / "saturn.toml"
        self.assertTrue(saturn_suite_path.is_file())
        saturn_suite_text = saturn_suite_path.read_text(encoding="utf-8")
        saturn_suite = fetch_suites.loads_toml(saturn_suite_text)
        self.assertEqual(fetch_suites._loads_toml_fallback(saturn_suite_text), saturn_suite)
        self.assertEqual(saturn_suite["schema_version"], 1)
        self.assertEqual(saturn_suite["system"], "saturn")
        self.assertEqual(saturn_suite["asset_root"], "local/test-suites")
        self.assertEqual(saturn_suite["fetch_manifest"], "tests/fetch-suites.toml")

        saturn_det = saturn_suite["determinism"]
        self.assertEqual(saturn_det["total_frames"], 120)
        self.assertEqual(saturn_det["save_state_split_frame"], 60)
        self.assertEqual(saturn_det["rewind_frames"], 30)
        self.assertEqual(saturn_det["smoke_movie"], "tests/movies/saturn-smoke.wmov.jsonl")

        seen_saturn_cases: set[str] = set()
        required_saturn_cases = 0
        required_saturn_regions: set[str] = set()
        optional_saturn_suites: set[str] = set()
        covered_saturn_pinned: set[str] = set()
        for case in saturn_suite["cases"]:
            self.assertNotIn(case["name"], seen_saturn_cases)
            seen_saturn_cases.add(case["name"])
            if case.get("required", True):
                required_saturn_cases += 1
                required_saturn_regions.add(case.get("region", ""))
            else:
                optional_saturn_suites.add(case["suite"])
                rom_rel = case.get("rom", "")
                self.assertTrue(
                    rom_rel.startswith("saturn/"),
                    f"Optional Saturn case {case['name']} must target saturn/ subpath, got {rom_rel!r}",
                )
                if case["suite"] in suites_by_id:
                    self.assertEqual(suites_by_id[case["suite"]]["system"], "saturn")
                    covered_saturn_pinned.add(case["suite"])
                    self.assertIn(
                        rom_rel,
                        all_dests,
                        f"Saturn pinned case {case['name']} references unprocured asset {rom_rel}",
                    )
            self.assertEqual(case["pass"]["kind"], "framebuffer_hash")
            self.assertEqual(case["pass"]["hash_algo"], "xxhash64")
        self.assertGreaterEqual(required_saturn_cases, 4)
        self.assertTrue({"ntsc", "pal"}.issubset(required_saturn_regions))
        self.assertTrue(
            {"saturn-libyaul", "saturn-joengine", "saturn-disasteroids"}.issubset(
                optional_saturn_suites
            )
        )
        self.assertEqual(covered_saturn_pinned, {"saturn-disasteroids", "saturn-joengine"})

        saturn_movie_path = repo_root / saturn_det["smoke_movie"]
        self.assertTrue(saturn_movie_path.is_file())
        saturn_movie_lines = [
            json.loads(line)
            for line in saturn_movie_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        saturn_hdr = saturn_movie_lines[0]
        self.assertEqual(saturn_hdr["type"], "header")
        self.assertEqual(saturn_hdr["version"], 2)
        self.assertEqual(saturn_hdr["system"], "saturn")
        self.assertEqual(saturn_hdr["total_frames"], saturn_det["total_frames"])
        for fp_key in ("media_fingerprint", "firmware_fingerprint", "cheat_table_hash"):
            self.assertTrue(fetch_suites.is_valid_sha256(saturn_hdr[fp_key]))

        saturn_cursor = 0
        saturn_pad_unions = [0, 0]
        saturn_lx: list[list[int]] = [[], []]
        saturn_ly: list[list[int]] = [[], []]
        saturn_lt: list[list[int]] = [[], []]
        saturn_rt: list[list[int]] = [[], []]
        for entry in saturn_movie_lines[1:]:
            self.assertEqual(entry["frame"], saturn_cursor)
            rep = int(entry.get("repeat", 1))
            self.assertGreater(rep, 0)
            saturn_cursor += rep
            for port_idx in range(2):
                saturn_pad_unions[port_idx] |= int(entry.get(f"pad{port_idx}", 0))
                axes_key = f"pad{port_idx}_axes"
                if axes_key in entry:
                    axes = entry[axes_key]
                    self.assertEqual(len(axes), 6)
                    for val in axes:
                        self.assertIsInstance(val, int)
                        self.assertGreaterEqual(val, -32768)
                        self.assertLessEqual(val, 32767)
                    saturn_lx[port_idx].append(axes[0])
                    saturn_ly[port_idx].append(axes[1])
                    saturn_lt[port_idx].append(axes[4])
                    saturn_rt[port_idx].append(axes[5])
        self.assertEqual(saturn_cursor, saturn_hdr["total_frames"])
        # All 13 distinct Saturn 6-button Control Pad bits:
        # UP..RIGHT (0..3), A/B/X/Y (4..7), L (8), R (9), START (11), C -> C_RIGHT (22), Z (23)
        expected_saturn_buttons = 0x00C0_0BFF
        for port_idx in range(2):
            self.assertEqual(
                saturn_pad_unions[port_idx] & expected_saturn_buttons,
                expected_saturn_buttons,
                f"Saturn smoke movie port {port_idx} must exercise all 13 buttons "
                f"(0x{expected_saturn_buttons:08X}), got 0x{saturn_pad_unions[port_idx]:08X}",
            )
            self.assertTrue(
                any(v > 0 for v in saturn_lx[port_idx])
                and any(v < 0 for v in saturn_lx[port_idx]),
                f"Saturn smoke movie must exercise +/- LX analog stick on port {port_idx}",
            )
            self.assertTrue(
                any(v > 0 for v in saturn_ly[port_idx])
                and any(v < 0 for v in saturn_ly[port_idx]),
                f"Saturn smoke movie must exercise +/- LY analog stick on port {port_idx}",
            )
            self.assertTrue(
                any(v > 0 for v in saturn_lt[port_idx])
                and any(v > 0 for v in saturn_rt[port_idx]),
                f"Saturn smoke movie must exercise analog LT/RT triggers on port {port_idx}",
            )

        # Cross-validate Phase 16 tests/suites/32x.toml and WMOV v2 6-button smoke movie.
        s32x_suite_path = repo_root / "tests" / "suites" / "32x.toml"
        self.assertTrue(s32x_suite_path.is_file())
        s32x_suite_text = s32x_suite_path.read_text(encoding="utf-8")
        s32x_suite = fetch_suites.loads_toml(s32x_suite_text)
        self.assertEqual(fetch_suites._loads_toml_fallback(s32x_suite_text), s32x_suite)
        self.assertEqual(s32x_suite["schema_version"], 1)
        self.assertEqual(s32x_suite["system"], "32x")
        self.assertEqual(s32x_suite["asset_root"], "local/test-suites")
        self.assertEqual(s32x_suite["fetch_manifest"], "tests/fetch-suites.toml")

        s32x_det = s32x_suite["determinism"]
        self.assertEqual(s32x_det["total_frames"], 120)
        self.assertEqual(s32x_det["save_state_split_frame"], 60)
        self.assertEqual(s32x_det["rewind_frames"], 30)
        self.assertEqual(s32x_det["smoke_movie"], "tests/movies/32x-smoke.wmov.jsonl")

        seen_32x_cases: set[str] = set()
        required_32x_cases = 0
        required_32x_regions: set[str] = set()
        optional_32x_cases = 0
        covered_32x_pinned: set[str] = set()
        for case in s32x_suite["cases"]:
            self.assertNotIn(case["name"], seen_32x_cases)
            seen_32x_cases.add(case["name"])
            if case.get("required", True):
                required_32x_cases += 1
                required_32x_regions.add(case.get("region", ""))
            else:
                optional_32x_cases += 1
                rom_rel = case.get("rom", "")
                self.assertTrue(
                    rom_rel.startswith("32x/"),
                    f"Optional 32X case {case['name']} must target 32x/ subpath, got {rom_rel!r}",
                )
                if case["suite"] in suites_by_id:
                    self.assertEqual(suites_by_id[case["suite"]]["system"], "32x")
                    covered_32x_pinned.add(case["suite"])
                    self.assertIn(
                        rom_rel,
                        all_dests,
                        f"32X pinned case {case['name']} references unprocured asset {rom_rel}",
                    )
            self.assertEqual(case["pass"]["kind"], "framebuffer_hash")
            self.assertEqual(case["pass"]["hash_algo"], "xxhash64")
        self.assertGreaterEqual(required_32x_cases, 4)
        self.assertTrue({"ntsc-u", "ntsc-j", "pal"}.issubset(required_32x_regions))
        self.assertGreaterEqual(optional_32x_cases, 6)
        self.assertEqual(
            covered_32x_pinned,
            {"32x-barebones", "32x-noudar", "32x-tideline-gt"},
        )

        s32x_movie_path = repo_root / s32x_det["smoke_movie"]
        self.assertTrue(s32x_movie_path.is_file())
        s32x_movie_lines = [
            json.loads(line)
            for line in s32x_movie_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        s32x_hdr = s32x_movie_lines[0]
        self.assertEqual(s32x_hdr["type"], "header")
        self.assertEqual(s32x_hdr["version"], 2)
        self.assertEqual(s32x_hdr["system"], "32x")
        self.assertEqual(s32x_hdr["total_frames"], s32x_det["total_frames"])
        for fp_key in ("media_fingerprint", "firmware_fingerprint", "cheat_table_hash"):
            self.assertTrue(fetch_suites.is_valid_sha256(s32x_hdr[fp_key]))

        s32x_cursor = 0
        s32x_pad_unions = [0, 0]
        for entry in s32x_movie_lines[1:]:
            self.assertEqual(entry["frame"], s32x_cursor)
            rep = int(entry.get("repeat", 1))
            self.assertGreater(rep, 0)
            s32x_cursor += rep
            for port_idx in range(2):
                s32x_pad_unions[port_idx] |= int(entry.get(f"pad{port_idx}", 0))
        self.assertEqual(s32x_cursor, s32x_hdr["total_frames"])
        # All 12 Mega Drive / 32X 6-button pad bits:
        # UP..RIGHT (0..3), A/B/X/Y (4..7), C -> R (9), START (11), Z (23), MODE (24)
        expected_32x_buttons = 0x0180_0AFF
        for port_idx in range(2):
            self.assertEqual(
                s32x_pad_unions[port_idx] & expected_32x_buttons,
                expected_32x_buttons,
                f"32X smoke movie port {port_idx} must exercise all 12 buttons "
                f"(0x{expected_32x_buttons:08X}), got 0x{s32x_pad_unions[port_idx]:08X}",
            )

        # Verify Phase 17 permissive metadata/audit notes exist in tests/fetch-suites.toml
        # without introducing any unverified/placeholder SHA-256 asset entries.
        self.assertIn("Phase 17", fetch_manifest_text)
        self.assertIn("eaglesoftware777/neogeosdk", fetch_manifest_text)
        self.assertIn("fabiensanglard/ccps", fetch_manifest_text)
        self.assertNotIn(f'"{fetch_suites.UNVERIFIED_SENTINEL}"', fetch_manifest_text)

        # Cross-validate Phase 17 tests/suites/neogeo.toml and WMOV v2 2P arcade smoke movie.
        neogeo_suite_path = repo_root / "tests" / "suites" / "neogeo.toml"
        self.assertTrue(neogeo_suite_path.is_file())
        neogeo_suite_text = neogeo_suite_path.read_text(encoding="utf-8")
        neogeo_suite = fetch_suites.loads_toml(neogeo_suite_text)
        self.assertEqual(fetch_suites._loads_toml_fallback(neogeo_suite_text), neogeo_suite)
        self.assertEqual(neogeo_suite["schema_version"], 1)
        self.assertEqual(neogeo_suite["system"], "neogeo")
        self.assertEqual(neogeo_suite["asset_root"], "local/test-suites")
        self.assertEqual(neogeo_suite["fetch_manifest"], "tests/fetch-suites.toml")

        valid_neogeo_profiles = {"aes", "mvs"}
        valid_neogeo_regions = {"us", "jp", "eu"}
        valid_neogeo_bios_modes = {"auto", "hle", "bios"}
        neogeo_det = neogeo_suite["determinism"]
        self.assertEqual(neogeo_det["smoke_rom"], "")
        self.assertEqual(neogeo_det["smoke_movie"], "tests/movies/neogeo-smoke.wmov.jsonl")
        self.assertIn(neogeo_det["profile"], valid_neogeo_profiles)
        self.assertIn(neogeo_det["region"], valid_neogeo_regions)
        self.assertEqual(neogeo_det["total_frames"], 120)
        self.assertEqual(neogeo_det["save_state_split_frame"], 60)
        self.assertEqual(neogeo_det["rewind_frames"], 30)

        seen_neogeo_cases: set[str] = set()
        required_neogeo_cases = 0
        required_neogeo_profiles: set[str] = set()
        required_neogeo_regions: set[str] = set()
        required_neogeo_crop: set[bool] = set()
        required_neogeo_sprite_limit: set[bool] = set()
        optional_neogeo_cases = 0
        for case in neogeo_suite["cases"]:
            self.assertNotIn(case["name"], seen_neogeo_cases)
            seen_neogeo_cases.add(case["name"])
            self.assertIn(case.get("profile", ""), valid_neogeo_profiles)
            self.assertIn(case.get("region", ""), valid_neogeo_regions)
            if "neogeo_bios_mode" in case:
                self.assertIn(case["neogeo_bios_mode"], valid_neogeo_bios_modes)
            if "neogeo_dip_switches" in case:
                dip = case["neogeo_dip_switches"]
                self.assertIsInstance(dip, int)
                self.assertGreaterEqual(dip, 0)
                self.assertLessEqual(dip, 255)
            if case.get("required", True):
                required_neogeo_cases += 1
                required_neogeo_profiles.add(case["profile"])
                required_neogeo_regions.add(case["region"])
                required_neogeo_crop.add(bool(case.get("neogeo_crop_overscan", False)))
                required_neogeo_sprite_limit.add(bool(case.get("neogeo_sprite_limit", True)))
            else:
                optional_neogeo_cases += 1
                rom_rel = case.get("rom", "")
                self.assertTrue(
                    rom_rel.startswith("neogeo/"),
                    f"Optional Neo Geo case {case['name']} must target neogeo/ subpath, got {rom_rel!r}",
                )
            self.assertEqual(case["pass"]["kind"], "framebuffer_hash")
            self.assertEqual(case["pass"]["hash_algo"], "xxhash64")
        self.assertGreaterEqual(required_neogeo_cases, 3)
        self.assertEqual(required_neogeo_profiles, {"aes", "mvs"})
        self.assertEqual(required_neogeo_regions, {"us", "jp", "eu"})
        self.assertEqual(required_neogeo_crop, {False, True})
        self.assertEqual(required_neogeo_sprite_limit, {False, True})
        self.assertGreaterEqual(optional_neogeo_cases, 6)

        neogeo_movie_path = repo_root / neogeo_det["smoke_movie"]
        self.assertTrue(neogeo_movie_path.is_file())
        neogeo_movie_lines = [
            json.loads(line)
            for line in neogeo_movie_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        neogeo_hdr = neogeo_movie_lines[0]
        self.assertEqual(neogeo_hdr["type"], "header")
        self.assertEqual(neogeo_hdr["version"], 2)
        self.assertEqual(neogeo_hdr["system"], "neogeo")
        self.assertEqual(neogeo_hdr["total_frames"], neogeo_det["total_frames"])
        for fp_key in ("media_fingerprint", "firmware_fingerprint", "cheat_table_hash"):
            self.assertTrue(fetch_suites.is_valid_sha256(neogeo_hdr[fp_key]))

        neogeo_cursor = 0
        neogeo_pad_unions = [0, 0]
        for entry in neogeo_movie_lines[1:]:
            self.assertEqual(entry["frame"], neogeo_cursor)
            rep = int(entry.get("repeat", 1))
            self.assertGreater(rep, 0)
            neogeo_cursor += rep
            for port_idx in range(2):
                neogeo_pad_unions[port_idx] |= int(entry.get(f"pad{port_idx}", 0))
        self.assertEqual(neogeo_cursor, neogeo_hdr["total_frames"])
        # Locked Neo Geo button_bits:
        # P1 bits 0..12 (0x1FFF): up/down/left/right/a/b/c/d/start/select/coin/service/test
        # P2 bits 0..10 (0x07FF): up/down/left/right/a/b/c/d/start/select/coin
        self.assertEqual(
            neogeo_pad_unions[0],
            0x1FFF,
            f"Neo Geo smoke movie P1 must exercise exact bits 0..12 (0x1FFF), got 0x{neogeo_pad_unions[0]:04X}",
        )
        self.assertEqual(
            neogeo_pad_unions[1],
            0x07FF,
            f"Neo Geo smoke movie P2 must exercise exact bits 0..10 (0x07FF), got 0x{neogeo_pad_unions[1]:04X}",
        )

        # Cross-validate Phase 17 tests/suites/cps.toml and WMOV v2 4P 6-button arcade smoke movie.
        cps_suite_path = repo_root / "tests" / "suites" / "cps.toml"
        self.assertTrue(cps_suite_path.is_file())
        cps_suite_text = cps_suite_path.read_text(encoding="utf-8")
        cps_suite = fetch_suites.loads_toml(cps_suite_text)
        self.assertEqual(fetch_suites._loads_toml_fallback(cps_suite_text), cps_suite)
        self.assertEqual(cps_suite["schema_version"], 1)
        self.assertEqual(cps_suite["system"], "cps")
        self.assertEqual(cps_suite["asset_root"], "local/test-suites")
        self.assertEqual(cps_suite["fetch_manifest"], "tests/fetch-suites.toml")

        valid_cps_profiles = {"cps1", "cps1-qsound", "cps2"}
        valid_cps_rotations = {"normal", "tate-cw", "tate-ccw"}
        valid_cps_regions = {"us", "jp", "eu"}
        cps_det = cps_suite["determinism"]
        self.assertEqual(cps_det["smoke_rom"], "")
        self.assertEqual(cps_det["smoke_movie"], "tests/movies/cps-smoke.wmov.jsonl")
        self.assertIn(cps_det["profile"], valid_cps_profiles)
        self.assertIn(cps_det["region"], valid_cps_regions)
        self.assertEqual(cps_det["cps_rotation"], "normal")
        self.assertEqual(cps_det["total_frames"], 120)
        self.assertEqual(cps_det["save_state_split_frame"], 60)
        self.assertEqual(cps_det["rewind_frames"], 30)

        seen_cps_cases: set[str] = set()
        required_cps_cases = 0
        required_cps_profiles: set[str] = set()
        required_cps_rotations: set[str] = set()
        required_cps_players: set[int] = set()
        required_cps_regions: set[str] = set()
        optional_cps_cases = 0
        for case in cps_suite["cases"]:
            self.assertNotIn(case["name"], seen_cps_cases)
            seen_cps_cases.add(case["name"])
            self.assertIn(case.get("profile", ""), valid_cps_profiles)
            self.assertIn(case.get("region", ""), valid_cps_regions)
            self.assertIn(case.get("cps_rotation", "normal"), valid_cps_rotations)
            self.assertIn(case.get("cps_players", 2), (2, 4))
            if case.get("required", True):
                required_cps_cases += 1
                required_cps_profiles.add(case["profile"])
                required_cps_rotations.add(case.get("cps_rotation", "normal"))
                required_cps_players.add(int(case.get("cps_players", 2)))
                required_cps_regions.add(case["region"])
            else:
                optional_cps_cases += 1
                rom_rel = case.get("rom", "")
                self.assertTrue(
                    rom_rel.startswith("cps/"),
                    f"Optional CPS case {case['name']} must target cps/ subpath, got {rom_rel!r}",
                )
            self.assertEqual(case["pass"]["kind"], "framebuffer_hash")
            self.assertEqual(case["pass"]["hash_algo"], "xxhash64")
        self.assertGreaterEqual(required_cps_cases, 5)
        self.assertEqual(required_cps_profiles, {"cps1", "cps1-qsound", "cps2"})
        self.assertEqual(required_cps_rotations, {"normal", "tate-cw", "tate-ccw"})
        self.assertEqual(required_cps_players, {2, 4})
        self.assertEqual(required_cps_regions, {"us", "jp", "eu"})
        self.assertGreaterEqual(optional_cps_cases, 6)

        cps_movie_path = repo_root / cps_det["smoke_movie"]
        self.assertTrue(cps_movie_path.is_file())
        cps_movie_lines = [
            json.loads(line)
            for line in cps_movie_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        cps_hdr = cps_movie_lines[0]
        self.assertEqual(cps_hdr["type"], "header")
        self.assertEqual(cps_hdr["version"], 2)
        self.assertEqual(cps_hdr["system"], "cps")
        self.assertEqual(cps_hdr["total_frames"], cps_det["total_frames"])
        for fp_key in ("media_fingerprint", "firmware_fingerprint", "cheat_table_hash"):
            self.assertTrue(fetch_suites.is_valid_sha256(cps_hdr[fp_key]))

        cps_cursor = 0
        cps_pad_unions = [0, 0, 0, 0]
        for entry in cps_movie_lines[1:]:
            self.assertEqual(entry["frame"], cps_cursor)
            rep = int(entry.get("repeat", 1))
            self.assertGreater(rep, 0)
            cps_cursor += rep
            for port_idx in range(4):
                cps_pad_unions[port_idx] |= int(entry.get(f"pad{port_idx}", 0))
        self.assertEqual(cps_cursor, cps_hdr["total_frames"])
        # Locked CPS button_bits:
        # P1 bits 0..13 (0x3FFF): up/down/left/right/lp/mp/hp/lk/mk/hk/start/coin/service/test
        # P2..P4 bits 0..11 (0x0FFF): up/down/left/right/lp/mp/hp/lk/mk/hk/start/coin
        self.assertEqual(
            cps_pad_unions[0],
            0x3FFF,
            f"CPS smoke movie P1 must exercise exact bits 0..13 (0x3FFF), got 0x{cps_pad_unions[0]:04X}",
        )
        for port_idx in (1, 2, 3):
            self.assertEqual(
                cps_pad_unions[port_idx],
                0x0FFF,
                f"CPS smoke movie P{port_idx + 1} must exercise exact bits 0..11 (0x0FFF), got 0x{cps_pad_unions[port_idx]:04X}",
            )

        # Verify Phase 18 permissive metadata/audit notes exist in tests/fetch-suites.toml
        # without introducing any unverified/placeholder SHA-256 asset entries.
        self.assertIn("Phase 18", fetch_manifest_text)
        self.assertIn("WonderfulToolchain/wonderful-i8086", fetch_manifest_text)
        self.assertIn("Tixul/NgpCraft_Toolchain", fetch_manifest_text)
        self.assertIn("VUEngine/libgccvb", fetch_manifest_text)
        self.assertNotIn(f'"{fetch_suites.UNVERIFIED_SENTINEL}"', fetch_manifest_text)

        # Cross-validate Phase 18 tests/suites/ws.toml and WMOV v2 dual-D-pad smoke movie.
        ws_suite_path = repo_root / "tests" / "suites" / "ws.toml"
        self.assertTrue(ws_suite_path.is_file())
        ws_suite_text = ws_suite_path.read_text(encoding="utf-8")
        ws_suite = fetch_suites.loads_toml(ws_suite_text)
        self.assertEqual(fetch_suites._loads_toml_fallback(ws_suite_text), ws_suite)
        self.assertEqual(ws_suite["schema_version"], 1)
        self.assertEqual(ws_suite["system"], "ws")
        self.assertEqual(ws_suite["asset_root"], "local/test-suites")
        self.assertEqual(ws_suite["fetch_manifest"], "tests/fetch-suites.toml")

        valid_ws_profiles = {"auto", "mono", "color", "swancrystal"}
        valid_ws_orientations = {"auto", "horizontal", "vertical"}
        valid_ws_mono_palettes = {"classic", "grayscale", "amber"}
        ws_det = ws_suite["determinism"]
        self.assertEqual(ws_det["smoke_rom"], "")
        self.assertEqual(ws_det["smoke_movie"], "tests/movies/ws-smoke.wmov.jsonl")
        self.assertIn(ws_det["profile"], valid_ws_profiles)
        self.assertIn(ws_det["ws_orientation"], valid_ws_orientations)
        self.assertIsInstance(ws_det["ws_auto_rotate_controls"], bool)
        self.assertIsInstance(ws_det["ws_lcd_color_correction"], bool)
        self.assertIsInstance(ws_det["ws_lcd_persistence"], bool)
        self.assertIn(ws_det["ws_mono_palette"], valid_ws_mono_palettes)
        self.assertEqual(ws_det["total_frames"], 120)
        self.assertEqual(ws_det["save_state_split_frame"], 60)
        self.assertEqual(ws_det["rewind_frames"], 30)

        seen_ws_cases: set[str] = set()
        required_ws_cases = 0
        required_ws_profiles: set[str] = set()
        required_ws_orientations: set[str] = set()
        required_ws_lcd_cc: set[bool] = set()
        required_ws_lcd_persist: set[bool] = set()
        required_ws_mono_palettes: set[str] = set()
        optional_ws_cases = 0
        for case in ws_suite["cases"]:
            self.assertNotIn(case["name"], seen_ws_cases)
            seen_ws_cases.add(case["name"])
            self.assertIn(case.get("profile", ""), valid_ws_profiles)
            self.assertIn(case.get("ws_orientation", "horizontal"), valid_ws_orientations)
            self.assertIsInstance(case.get("ws_auto_rotate_controls", True), bool)
            self.assertIsInstance(case.get("ws_lcd_color_correction", True), bool)
            self.assertIsInstance(case.get("ws_lcd_persistence", False), bool)
            self.assertIn(case.get("ws_mono_palette", "classic"), valid_ws_mono_palettes)
            if case.get("required", True):
                required_ws_cases += 1
                required_ws_profiles.add(case["profile"])
                required_ws_orientations.add(case.get("ws_orientation", "horizontal"))
                required_ws_lcd_cc.add(bool(case.get("ws_lcd_color_correction", True)))
                required_ws_lcd_persist.add(bool(case.get("ws_lcd_persistence", False)))
                required_ws_mono_palettes.add(case.get("ws_mono_palette", "classic"))
            else:
                optional_ws_cases += 1
                rom_rel = case.get("rom", "")
                self.assertTrue(
                    rom_rel.startswith("ws/") and rom_rel.endswith((".ws", ".wsc")),
                    f"Optional WS case {case['name']} must target ws/*.ws(c), got {rom_rel!r}",
                )
            self.assertEqual(case["pass"]["kind"], "framebuffer_hash")
            self.assertEqual(case["pass"]["hash_algo"], "xxhash64")
        self.assertGreaterEqual(required_ws_cases, 4)
        self.assertEqual(required_ws_profiles, {"mono", "color", "swancrystal"})
        self.assertEqual(required_ws_orientations, {"horizontal", "vertical"})
        self.assertEqual(required_ws_lcd_cc, {False, True})
        self.assertEqual(required_ws_lcd_persist, {False, True})
        self.assertEqual(required_ws_mono_palettes, {"classic", "grayscale", "amber"})
        self.assertGreaterEqual(optional_ws_cases, 6)

        ws_movie_path = repo_root / ws_det["smoke_movie"]
        self.assertTrue(ws_movie_path.is_file())
        ws_movie_lines = [
            json.loads(line)
            for line in ws_movie_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        ws_hdr = ws_movie_lines[0]
        self.assertEqual(ws_hdr["type"], "header")
        self.assertEqual(ws_hdr["version"], 2)
        self.assertEqual(ws_hdr["system"], "ws")
        self.assertEqual(ws_hdr["total_frames"], ws_det["total_frames"])
        for fp_key in ("media_fingerprint", "firmware_fingerprint", "cheat_table_hash"):
            self.assertTrue(fetch_suites.is_valid_sha256(ws_hdr[fp_key]))

        ws_cursor = 0
        ws_pad0_union = 0
        for entry in ws_movie_lines[1:]:
            self.assertEqual(entry["frame"], ws_cursor)
            rep = int(entry.get("repeat", 1))
            self.assertGreater(rep, 0)
            ws_cursor += rep
            ws_pad0_union |= int(entry.get("pad0", 0))
            for port_idx in (1, 2, 3):
                self.assertEqual(int(entry.get(f"pad{port_idx}", 0)), 0)
        self.assertEqual(ws_cursor, ws_hdr["total_frames"])
        # Locked WonderSwan button_bits on pad0 (bits 0..10 = 0x07FF):
        # x1..x4 (0..3), y1..y4 (4..7), a (8), b (9), start (10).
        self.assertEqual(
            ws_pad0_union,
            0x07FF,
            f"WS smoke movie pad0 must exercise exact bits 0..10 (0x07FF), got 0x{ws_pad0_union:04X}",
        )

        # Cross-validate Phase 18 tests/suites/ngp.toml and WMOV v2 smoke movie.
        ngp_suite_path = repo_root / "tests" / "suites" / "ngp.toml"
        self.assertTrue(ngp_suite_path.is_file())
        ngp_suite_text = ngp_suite_path.read_text(encoding="utf-8")
        ngp_suite = fetch_suites.loads_toml(ngp_suite_text)
        self.assertEqual(fetch_suites._loads_toml_fallback(ngp_suite_text), ngp_suite)
        self.assertEqual(ngp_suite["schema_version"], 1)
        self.assertEqual(ngp_suite["system"], "ngp")
        self.assertEqual(ngp_suite["asset_root"], "local/test-suites")
        self.assertEqual(ngp_suite["fetch_manifest"], "tests/fetch-suites.toml")

        valid_ngp_profiles = {"auto", "mono", "color"}
        valid_ngp_languages = {"en", "jp"}
        valid_ngp_mono_palettes = {"grayscale", "k1ge-green", "k1ge-amber", "k1ge-red"}
        valid_ngp_bios_modes = {"auto", "hle", "bios"}
        ngp_det = ngp_suite["determinism"]
        self.assertEqual(ngp_det["smoke_rom"], "")
        self.assertEqual(ngp_det["smoke_movie"], "tests/movies/ngp-smoke.wmov.jsonl")
        self.assertIn(ngp_det["profile"], valid_ngp_profiles)
        self.assertIn(ngp_det["ngp_language"], valid_ngp_languages)
        self.assertIsInstance(ngp_det["ngp_lcd_color_correction"], bool)
        self.assertIn(ngp_det["ngp_mono_palette"], valid_ngp_mono_palettes)
        self.assertIn(ngp_det["ngp_bios_mode"], valid_ngp_bios_modes)
        self.assertEqual(ngp_det["total_frames"], 120)
        self.assertEqual(ngp_det["save_state_split_frame"], 60)
        self.assertEqual(ngp_det["rewind_frames"], 30)

        seen_ngp_cases: set[str] = set()
        required_ngp_cases = 0
        required_ngp_profiles: set[str] = set()
        required_ngp_languages: set[str] = set()
        required_ngp_lcd_cc: set[bool] = set()
        optional_ngp_cases = 0
        for case in ngp_suite["cases"]:
            self.assertNotIn(case["name"], seen_ngp_cases)
            seen_ngp_cases.add(case["name"])
            self.assertIn(case.get("profile", ""), valid_ngp_profiles)
            self.assertIn(case.get("ngp_language", "en"), valid_ngp_languages)
            self.assertIsInstance(case.get("ngp_lcd_color_correction", True), bool)
            self.assertIn(case.get("ngp_mono_palette", "grayscale"), valid_ngp_mono_palettes)
            self.assertIn(case.get("ngp_bios_mode", "hle"), valid_ngp_bios_modes)
            if case.get("required", True):
                required_ngp_cases += 1
                required_ngp_profiles.add(case["profile"])
                required_ngp_languages.add(case.get("ngp_language", "en"))
                required_ngp_lcd_cc.add(bool(case.get("ngp_lcd_color_correction", True)))
            else:
                optional_ngp_cases += 1
                rom_rel = case.get("rom", "")
                self.assertTrue(
                    rom_rel.startswith("ngp/") and rom_rel.endswith((".ngp", ".ngc")),
                    f"Optional NGP case {case['name']} must target ngp/*.ngp|ngc, got {rom_rel!r}",
                )
            self.assertEqual(case["pass"]["kind"], "framebuffer_hash")
            self.assertEqual(case["pass"]["hash_algo"], "xxhash64")
        self.assertGreaterEqual(required_ngp_cases, 3)
        self.assertEqual(required_ngp_profiles, {"mono", "color"})
        self.assertEqual(required_ngp_languages, {"en", "jp"})
        self.assertEqual(required_ngp_lcd_cc, {False, True})
        self.assertGreaterEqual(optional_ngp_cases, 6)

        ngp_movie_path = repo_root / ngp_det["smoke_movie"]
        self.assertTrue(ngp_movie_path.is_file())
        ngp_movie_lines = [
            json.loads(line)
            for line in ngp_movie_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        ngp_hdr = ngp_movie_lines[0]
        self.assertEqual(ngp_hdr["type"], "header")
        self.assertEqual(ngp_hdr["version"], 2)
        self.assertEqual(ngp_hdr["system"], "ngp")
        self.assertEqual(ngp_hdr["total_frames"], ngp_det["total_frames"])
        for fp_key in ("media_fingerprint", "firmware_fingerprint", "cheat_table_hash"):
            self.assertTrue(fetch_suites.is_valid_sha256(ngp_hdr[fp_key]))

        ngp_cursor = 0
        ngp_pad0_union = 0
        for entry in ngp_movie_lines[1:]:
            self.assertEqual(entry["frame"], ngp_cursor)
            rep = int(entry.get("repeat", 1))
            self.assertGreater(rep, 0)
            ngp_cursor += rep
            ngp_pad0_union |= int(entry.get("pad0", 0))
            for port_idx in (1, 2, 3):
                self.assertEqual(int(entry.get(f"pad{port_idx}", 0)), 0)
        self.assertEqual(ngp_cursor, ngp_hdr["total_frames"])
        # Locked Neo Geo Pocket button_bits on pad0 (bits 0..6 = 0x007F):
        # up (0), down (1), left (2), right (3), a (4), b (5), option (6).
        self.assertEqual(
            ngp_pad0_union,
            0x007F,
            f"NGP smoke movie pad0 must exercise exact bits 0..6 (0x007F), got 0x{ngp_pad0_union:04X}",
        )

        # Cross-validate Phase 18 tests/suites/vb.toml and WMOV v2 Dual-D-Pad smoke movie.
        vb_suite_path = repo_root / "tests" / "suites" / "vb.toml"
        self.assertTrue(vb_suite_path.is_file())
        vb_suite_text = vb_suite_path.read_text(encoding="utf-8")
        vb_suite = fetch_suites.loads_toml(vb_suite_text)
        self.assertEqual(fetch_suites._loads_toml_fallback(vb_suite_text), vb_suite)
        self.assertEqual(vb_suite["schema_version"], 1)
        self.assertEqual(vb_suite["system"], "vb")
        self.assertEqual(vb_suite["asset_root"], "local/test-suites")
        self.assertEqual(vb_suite["fetch_manifest"], "tests/fetch-suites.toml")

        valid_vb_stereo_modes = {
            "anaglyph-red-cyan",
            "2d-red",
            "2d-grayscale",
            "sbs-3d",
            "anaglyph-red-blue",
        }
        valid_vb_eye_selects = {"left", "right"}
        vb_det = vb_suite["determinism"]
        self.assertEqual(vb_det["smoke_rom"], "")
        self.assertEqual(vb_det["smoke_movie"], "tests/movies/vb-smoke.wmov.jsonl")
        self.assertIn(vb_det["vb_stereo_mode"], valid_vb_stereo_modes)
        self.assertIn(vb_det["vb_eye_select"], valid_vb_eye_selects)
        self.assertIsInstance(vb_det["vb_anaglyph_ghosting"], int)
        self.assertGreaterEqual(vb_det["vb_anaglyph_ghosting"], 0)
        self.assertLessEqual(vb_det["vb_anaglyph_ghosting"], 100)
        self.assertIsInstance(vb_det["vb_parallax_scale"], int)
        self.assertGreaterEqual(vb_det["vb_parallax_scale"], 0)
        self.assertLessEqual(vb_det["vb_parallax_scale"], 200)
        self.assertEqual(vb_det["total_frames"], 120)
        self.assertEqual(vb_det["save_state_split_frame"], 60)
        self.assertEqual(vb_det["rewind_frames"], 30)

        seen_vb_cases: set[str] = set()
        required_vb_cases = 0
        required_vb_stereo_modes: set[str] = set()
        required_vb_eye_selects: set[str] = set()
        optional_vb_cases = 0
        for case in vb_suite["cases"]:
            self.assertNotIn(case["name"], seen_vb_cases)
            seen_vb_cases.add(case["name"])
            self.assertIn(case.get("vb_stereo_mode", "anaglyph-red-cyan"), valid_vb_stereo_modes)
            self.assertIn(case.get("vb_eye_select", "left"), valid_vb_eye_selects)
            ghosting = case.get("vb_anaglyph_ghosting", 0)
            self.assertIsInstance(ghosting, int)
            self.assertGreaterEqual(ghosting, 0)
            self.assertLessEqual(ghosting, 100)
            parallax = case.get("vb_parallax_scale", 100)
            self.assertIsInstance(parallax, int)
            self.assertGreaterEqual(parallax, 0)
            self.assertLessEqual(parallax, 200)
            if case.get("required", True):
                required_vb_cases += 1
                required_vb_stereo_modes.add(case.get("vb_stereo_mode", "anaglyph-red-cyan"))
                required_vb_eye_selects.add(case.get("vb_eye_select", "left"))
            else:
                optional_vb_cases += 1
                rom_rel = case.get("rom", "")
                self.assertTrue(
                    rom_rel.startswith("vb/") and rom_rel.endswith(".vb"),
                    f"Optional VB case {case['name']} must target vb/*.vb, got {rom_rel!r}",
                )
            self.assertEqual(case["pass"]["kind"], "framebuffer_hash")
            self.assertEqual(case["pass"]["hash_algo"], "xxhash64")
        self.assertGreaterEqual(required_vb_cases, 4)
        self.assertTrue(
            {"anaglyph-red-cyan", "2d-red", "2d-grayscale", "sbs-3d"}.issubset(
                required_vb_stereo_modes
            )
        )
        self.assertEqual(required_vb_eye_selects, {"left", "right"})
        self.assertGreaterEqual(optional_vb_cases, 6)

        vb_movie_path = repo_root / vb_det["smoke_movie"]
        self.assertTrue(vb_movie_path.is_file())
        vb_movie_lines = [
            json.loads(line)
            for line in vb_movie_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        vb_hdr = vb_movie_lines[0]
        self.assertEqual(vb_hdr["type"], "header")
        self.assertEqual(vb_hdr["version"], 2)
        self.assertEqual(vb_hdr["system"], "vb")
        self.assertEqual(vb_hdr["total_frames"], vb_det["total_frames"])
        for fp_key in ("media_fingerprint", "firmware_fingerprint", "cheat_table_hash"):
            self.assertTrue(fetch_suites.is_valid_sha256(vb_hdr[fp_key]))

        vb_cursor = 0
        vb_pad0_union = 0
        for entry in vb_movie_lines[1:]:
            self.assertEqual(entry["frame"], vb_cursor)
            rep = int(entry.get("repeat", 1))
            self.assertGreater(rep, 0)
            vb_cursor += rep
            vb_pad0_union |= int(entry.get("pad0", 0))
            for port_idx in (1, 2, 3):
                self.assertEqual(int(entry.get(f"pad{port_idx}", 0)), 0)
        self.assertEqual(vb_cursor, vb_hdr["total_frames"])
        # Locked Virtual Boy button_bits on pad0 (bits 0..13 = 0x3FFF):
        # l_up..l_right (0..3), r_up..r_right (4..7), a (8), b (9), l (10), r (11),
        # start (12), select (13).
        self.assertEqual(
            vb_pad0_union,
            0x3FFF,
            f"VB smoke movie pad0 must exercise exact bits 0..13 (0x3FFF), got 0x{vb_pad0_union:04X}",
        )

        # Verify Phase 19 permissive metadata/audit notes exist in tests/fetch-suites.toml
        # without introducing any unverified/placeholder SHA-256 asset entries.
        self.assertIn("Phase 19", fetch_manifest_text)
        self.assertIn("netwide-assembler/nasm", fetch_manifest_text)
        self.assertIn("captainys/FreeTOWNSOS", fetch_manifest_text)
        self.assertIn("drojaazu/megadev", fetch_manifest_text)
        self.assertIn("jvisser/md-mode1-mcd-asic-test", fetch_manifest_text)
        self.assertNotIn(f'"{fetch_suites.UNVERIFIED_SENTINEL}"', fetch_manifest_text)

        # Cross-validate Phase 19 tests/suites/dos.toml and WMOV v2 keyboard/mouse/2P-gameport smoke movie.
        dos_suite_path = repo_root / "tests" / "suites" / "dos.toml"
        self.assertTrue(dos_suite_path.is_file())
        dos_suite_text = dos_suite_path.read_text(encoding="utf-8")
        dos_suite = fetch_suites.loads_toml(dos_suite_text)
        self.assertEqual(fetch_suites._loads_toml_fallback(dos_suite_text), dos_suite)
        self.assertEqual(dos_suite["schema_version"], 1)
        self.assertEqual(dos_suite["system"], "dos")
        self.assertEqual(dos_suite["asset_root"], "local/test-suites")
        self.assertEqual(dos_suite["fetch_manifest"], "tests/fetch-suites.toml")

        valid_dos_profiles = {"pcxt8086", "pcat286", "pc386dx"}
        valid_dos_ram_mb = {1, 4, 16, 32, 64}
        dos_det = dos_suite["determinism"]
        self.assertEqual(dos_det["smoke_rom"], "")
        self.assertEqual(dos_det["smoke_movie"], "tests/movies/dos-smoke.wmov.jsonl")
        self.assertIn(dos_det["profile"], valid_dos_profiles)
        self.assertIn(dos_det["dos_ram_mb"], valid_dos_ram_mb)
        self.assertIsInstance(dos_det["dos_cga_composite"], bool)
        self.assertIs(dos_det["dos_wasm_jit"], False)
        self.assertEqual(dos_det["total_frames"], 120)
        self.assertEqual(dos_det["save_state_split_frame"], 60)
        self.assertEqual(dos_det["rewind_frames"], 30)

        seen_dos_cases: set[str] = set()
        required_dos_cases = 0
        required_dos_profiles: set[str] = set()
        required_dos_cga_composite: set[bool] = set()
        required_dos_categories: set[str] = set()
        optional_dos_cases = 0
        for case in dos_suite["cases"]:
            self.assertNotIn(case["name"], seen_dos_cases)
            seen_dos_cases.add(case["name"])
            self.assertIn(case.get("profile", ""), valid_dos_profiles)
            self.assertIn(case.get("dos_ram_mb", 16), valid_dos_ram_mb)
            self.assertIsInstance(case.get("dos_cga_composite", False), bool)
            self.assertIs(case.get("dos_wasm_jit", False), False)
            if case.get("required", True):
                required_dos_cases += 1
                required_dos_profiles.add(case["profile"])
                required_dos_cga_composite.add(bool(case.get("dos_cga_composite", False)))
                required_dos_categories.add(case["category"])
                self.assertNotIn("rom", case)
            else:
                optional_dos_cases += 1
                rom_rel = case.get("rom", "")
                self.assertTrue(
                    rom_rel.startswith("dos/open-tests/")
                    and rom_rel.endswith((".img", ".com", ".exe")),
                    f"Optional DOS case {case['name']} must target dos/open-tests/*.img|com|exe, got {rom_rel!r}",
                )
                self.assertIn(f"local/test-suites/{rom_rel}", fetch_manifest_text)
            self.assertEqual(case["pass"]["kind"], "framebuffer_hash")
            self.assertEqual(case["pass"]["hash_algo"], "xxhash64")
        self.assertGreaterEqual(required_dos_cases, 5)
        self.assertEqual(required_dos_profiles, valid_dos_profiles)
        self.assertEqual(required_dos_cga_composite, {False, True})
        self.assertIn("storage-cow", required_dos_categories)
        self.assertGreaterEqual(optional_dos_cases, 6)

        dos_movie_path = repo_root / dos_det["smoke_movie"]
        self.assertTrue(dos_movie_path.is_file())
        dos_movie_lines = [
            json.loads(line)
            for line in dos_movie_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        dos_hdr = dos_movie_lines[0]
        self.assertEqual(dos_hdr["type"], "header")
        self.assertEqual(dos_hdr["version"], 2)
        self.assertEqual(dos_hdr["system"], "dos")
        self.assertEqual(dos_hdr["total_frames"], dos_det["total_frames"])
        for fp_key in ("media_fingerprint", "firmware_fingerprint", "cheat_table_hash"):
            self.assertTrue(fetch_suites.is_valid_sha256(dos_hdr[fp_key]))

        dos_cursor = 0
        dos_pad_unions = [0, 0]
        dos_lx: list[list[int]] = [[], []]
        dos_ly: list[list[int]] = [[], []]
        dos_kbd_rows_hit = [0] * 16
        dos_mouse_dx: list[int] = []
        dos_mouse_dy: list[int] = []
        dos_mouse_btns = 0
        for entry in dos_movie_lines[1:]:
            self.assertEqual(entry["frame"], dos_cursor)
            rep = int(entry.get("repeat", 1))
            self.assertGreater(rep, 0)
            dos_cursor += rep
            for port_idx in range(2):
                dos_pad_unions[port_idx] |= int(entry.get(f"pad{port_idx}", 0))
                axes_key = f"pad{port_idx}_axes"
                if axes_key in entry:
                    axes = entry[axes_key]
                    self.assertEqual(len(axes), 6)
                    for val in axes:
                        self.assertIsInstance(val, int)
                        self.assertGreaterEqual(val, -32768)
                        self.assertLessEqual(val, 32767)
                    dos_lx[port_idx].append(axes[0])
                    dos_ly[port_idx].append(axes[1])
            if "keyboard_matrix" in entry:
                mat = entry["keyboard_matrix"]
                self.assertEqual(len(mat), 16)
                for row_idx in range(16):
                    dos_kbd_rows_hit[row_idx] |= int(mat[row_idx])
            if entry.get("pointer_flags", 0) & 0x03:
                dos_mouse_dx.append(int(entry.get("pointer_x", 0)))
                dos_mouse_dy.append(int(entry.get("pointer_y", 0)))
                dos_mouse_btns |= int(entry.get("pointer_buttons", 0))
        self.assertEqual(dos_cursor, dos_hdr["total_frames"])
        for row_idx, bits in enumerate(dos_kbd_rows_hit):
            self.assertNotEqual(bits, 0, f"DOS smoke movie must exercise keyboard row {row_idx}")
        for port_idx in range(2):
            self.assertEqual(
                dos_pad_unions[port_idx] & 0x3F,
                0x3F,
                f"DOS smoke movie gameport P{port_idx + 1} must exercise D-Pad + A/B (0x3F), got 0x{dos_pad_unions[port_idx]:02X}",
            )
            self.assertTrue(
                any(v > 0 for v in dos_lx[port_idx]) and any(v < 0 for v in dos_lx[port_idx]),
                f"DOS smoke movie gameport P{port_idx + 1} must exercise +/- LX analog axis",
            )
            self.assertTrue(
                any(v > 0 for v in dos_ly[port_idx]) and any(v < 0 for v in dos_ly[port_idx]),
                f"DOS smoke movie gameport P{port_idx + 1} must exercise +/- LY analog axis",
            )
        self.assertTrue(any(v > 0 for v in dos_mouse_dx) and any(v < 0 for v in dos_mouse_dx))
        self.assertTrue(any(v > 0 for v in dos_mouse_dy) and any(v < 0 for v in dos_mouse_dy))
        self.assertEqual(dos_mouse_btns & 0x07, 0x07)

        # Cross-validate Phase 19 tests/suites/fmtowns.toml and WMOV v2 JIS-kbd/Towns-Pad/mouse smoke movie.
        fmtowns_suite_path = repo_root / "tests" / "suites" / "fmtowns.toml"
        self.assertTrue(fmtowns_suite_path.is_file())
        fmtowns_suite_text = fmtowns_suite_path.read_text(encoding="utf-8")
        fmtowns_suite = fetch_suites.loads_toml(fmtowns_suite_text)
        self.assertEqual(fetch_suites._loads_toml_fallback(fmtowns_suite_text), fmtowns_suite)
        self.assertEqual(fmtowns_suite["schema_version"], 1)
        self.assertEqual(fmtowns_suite["system"], "fmtowns")
        self.assertEqual(fmtowns_suite["asset_root"], "local/test-suites")
        self.assertEqual(fmtowns_suite["fetch_manifest"], "tests/fetch-suites.toml")

        valid_fmtowns_profiles = {"fmtowns16", "fmtowns20", "fmtowns33"}
        valid_fmtowns_ram_mb = {2, 4, 6, 8, 10, 16, 32}
        valid_fmtowns_scanlines = {"off", "15khz", "31khz"}
        fmtowns_det = fmtowns_suite["determinism"]
        self.assertEqual(fmtowns_det["smoke_rom"], "")
        self.assertEqual(fmtowns_det["smoke_movie"], "tests/movies/fmtowns-smoke.wmov.jsonl")
        self.assertIn(fmtowns_det["profile"], valid_fmtowns_profiles)
        self.assertIn(fmtowns_det["fmtowns_ram_mb"], valid_fmtowns_ram_mb)
        self.assertIn(fmtowns_det["fmtowns_scanlines"], valid_fmtowns_scanlines)
        self.assertIs(fmtowns_det["fmtowns_wasm_jit"], False)
        self.assertEqual(fmtowns_det["total_frames"], 120)
        self.assertEqual(fmtowns_det["save_state_split_frame"], 60)
        self.assertEqual(fmtowns_det["rewind_frames"], 30)

        seen_fmtowns_cases: set[str] = set()
        required_fmtowns_cases = 0
        required_fmtowns_profiles: set[str] = set()
        required_fmtowns_scanlines: set[str] = set()
        required_fmtowns_categories: set[str] = set()
        optional_fmtowns_cases = 0
        for case in fmtowns_suite["cases"]:
            self.assertNotIn(case["name"], seen_fmtowns_cases)
            seen_fmtowns_cases.add(case["name"])
            self.assertIn(case.get("profile", ""), valid_fmtowns_profiles)
            self.assertIn(case.get("fmtowns_ram_mb", 16), valid_fmtowns_ram_mb)
            self.assertIn(case.get("fmtowns_scanlines", "off"), valid_fmtowns_scanlines)
            self.assertIs(case.get("fmtowns_wasm_jit", False), False)
            if case.get("required", True):
                required_fmtowns_cases += 1
                required_fmtowns_profiles.add(case["profile"])
                required_fmtowns_scanlines.add(case.get("fmtowns_scanlines", "off"))
                required_fmtowns_categories.add(case["category"])
                self.assertNotIn("rom", case)
            else:
                optional_fmtowns_cases += 1
                rom_rel = case.get("rom", "")
                self.assertTrue(
                    rom_rel.startswith("fmtowns/open-tests/")
                    and rom_rel.endswith((".iso", ".cue", ".fdi", ".hdi")),
                    f"Optional FM Towns case {case['name']} must target fmtowns/open-tests/*.iso|cue|fdi|hdi, got {rom_rel!r}",
                )
                self.assertIn(f"local/test-suites/{rom_rel}", fetch_manifest_text)
            self.assertEqual(case["pass"]["kind"], "framebuffer_hash")
            self.assertEqual(case["pass"]["hash_algo"], "xxhash64")
        self.assertGreaterEqual(required_fmtowns_cases, 5)
        self.assertEqual(required_fmtowns_profiles, valid_fmtowns_profiles)
        self.assertEqual(required_fmtowns_scanlines, valid_fmtowns_scanlines)
        self.assertIn("storage-cow", required_fmtowns_categories)
        self.assertGreaterEqual(optional_fmtowns_cases, 6)

        fmtowns_movie_path = repo_root / fmtowns_det["smoke_movie"]
        self.assertTrue(fmtowns_movie_path.is_file())
        fmtowns_movie_lines = [
            json.loads(line)
            for line in fmtowns_movie_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        fmtowns_hdr = fmtowns_movie_lines[0]
        self.assertEqual(fmtowns_hdr["type"], "header")
        self.assertEqual(fmtowns_hdr["version"], 2)
        self.assertEqual(fmtowns_hdr["system"], "fmtowns")
        self.assertEqual(fmtowns_hdr["total_frames"], fmtowns_det["total_frames"])
        for fp_key in ("media_fingerprint", "firmware_fingerprint", "cheat_table_hash"):
            self.assertTrue(fetch_suites.is_valid_sha256(fmtowns_hdr[fp_key]))

        fmtowns_cursor = 0
        fmtowns_pad_unions = [0, 0]
        fmtowns_kbd_rows_hit = [0] * 16
        fmtowns_kbd_layouts: set[int] = set()
        fmtowns_mouse_dx: list[int] = []
        fmtowns_mouse_dy: list[int] = []
        fmtowns_mouse_btns = 0
        for entry in fmtowns_movie_lines[1:]:
            self.assertEqual(entry["frame"], fmtowns_cursor)
            rep = int(entry.get("repeat", 1))
            self.assertGreater(rep, 0)
            fmtowns_cursor += rep
            for port_idx in range(2):
                fmtowns_pad_unions[port_idx] |= int(entry.get(f"pad{port_idx}", 0))
            if "keyboard_matrix" in entry:
                mat = entry["keyboard_matrix"]
                self.assertEqual(len(mat), 16)
                for row_idx in range(16):
                    fmtowns_kbd_rows_hit[row_idx] |= int(mat[row_idx])
                fmtowns_kbd_layouts.add(int(entry.get("keyboard_layout", 0)))
            if entry.get("pointer_flags", 0) & 0x03:
                fmtowns_mouse_dx.append(int(entry.get("pointer_x", 0)))
                fmtowns_mouse_dy.append(int(entry.get("pointer_y", 0)))
                fmtowns_mouse_btns |= int(entry.get("pointer_buttons", 0))
        self.assertEqual(fmtowns_cursor, fmtowns_hdr["total_frames"])
        for row_idx, bits in enumerate(fmtowns_kbd_rows_hit):
            self.assertNotEqual(bits, 0, f"FM Towns smoke movie must exercise keyboard row {row_idx}")
        self.assertEqual(fmtowns_kbd_layouts, {0, 1})
        # 2P 6-button Towns Pads (D-Pad + A/B/X/Y/L/R/Select/Run/Z = 0x0080_0FFF)
        expected_towns_pad = 0x0080_0FFF
        for port_idx in range(2):
            self.assertEqual(
                fmtowns_pad_unions[port_idx] & expected_towns_pad,
                expected_towns_pad,
                f"FM Towns smoke movie P{port_idx + 1} must exercise 6-button Towns Pad (0x{expected_towns_pad:08X}), got 0x{fmtowns_pad_unions[port_idx]:08X}",
            )
        self.assertTrue(any(v > 0 for v in fmtowns_mouse_dx) and any(v < 0 for v in fmtowns_mouse_dx))
        self.assertTrue(any(v > 0 for v in fmtowns_mouse_dy) and any(v < 0 for v in fmtowns_mouse_dy))
        self.assertEqual(fmtowns_mouse_btns & 0x03, 0x03)

        # Cross-validate Phase 19 tests/suites/mcd.toml and WMOV v2 4P 6-button smoke movie.
        mcd_suite_path = repo_root / "tests" / "suites" / "mcd.toml"
        self.assertTrue(mcd_suite_path.is_file())
        mcd_suite_text = mcd_suite_path.read_text(encoding="utf-8")
        mcd_suite = fetch_suites.loads_toml(mcd_suite_text)
        self.assertEqual(fetch_suites._loads_toml_fallback(mcd_suite_text), mcd_suite)
        self.assertEqual(mcd_suite["schema_version"], 1)
        self.assertEqual(mcd_suite["system"], "mcd")
        self.assertEqual(mcd_suite["asset_root"], "local/test-suites")
        self.assertEqual(mcd_suite["fetch_manifest"], "tests/fetch-suites.toml")

        valid_mcd_regions = {"auto", "us", "jp", "eu"}
        valid_mcd_pad_modes = {"3-button", "6-button"}
        valid_mcd_deinterlace = {"weave", "bob"}
        mcd_det = mcd_suite["determinism"]
        self.assertEqual(mcd_det["smoke_rom"], "")
        self.assertEqual(mcd_det["smoke_movie"], "tests/movies/mcd-smoke.wmov.jsonl")
        self.assertIn(mcd_det["region"], valid_mcd_regions)
        self.assertIn(mcd_det["mcd_pad_mode"], valid_mcd_pad_modes)
        self.assertIn(mcd_det["mcd_deinterlace"], valid_mcd_deinterlace)
        self.assertIsInstance(mcd_det["mcd_composite_blend"], bool)
        self.assertIsInstance(mcd_det["mcd_bram_cart"], bool)
        self.assertEqual(mcd_det["total_frames"], 120)
        self.assertEqual(mcd_det["save_state_split_frame"], 60)
        self.assertEqual(mcd_det["rewind_frames"], 30)

        seen_mcd_cases: set[str] = set()
        required_mcd_cases = 0
        required_mcd_regions: set[str] = set()
        required_mcd_pad_modes: set[str] = set()
        required_mcd_deinterlace: set[str] = set()
        required_mcd_composite: set[bool] = set()
        required_mcd_bram_cart: set[bool] = set()
        optional_mcd_cases = 0
        for case in mcd_suite["cases"]:
            self.assertNotIn(case["name"], seen_mcd_cases)
            seen_mcd_cases.add(case["name"])
            self.assertIn(case.get("region", "us"), valid_mcd_regions)
            self.assertIn(case.get("mcd_pad_mode", "6-button"), valid_mcd_pad_modes)
            self.assertIn(case.get("mcd_deinterlace", "weave"), valid_mcd_deinterlace)
            self.assertIsInstance(case.get("mcd_composite_blend", False), bool)
            self.assertIsInstance(case.get("mcd_bram_cart", True), bool)
            if case.get("required", True):
                required_mcd_cases += 1
                required_mcd_regions.add(case["region"])
                required_mcd_pad_modes.add(case["mcd_pad_mode"])
                required_mcd_deinterlace.add(case["mcd_deinterlace"])
                required_mcd_composite.add(bool(case["mcd_composite_blend"]))
                required_mcd_bram_cart.add(bool(case["mcd_bram_cart"]))
                self.assertNotIn("rom", case)
            else:
                optional_mcd_cases += 1
                rom_rel = case.get("rom", "")
                self.assertTrue(
                    rom_rel.startswith("mcd/open-tests/") and rom_rel.endswith((".cue", ".iso")),
                    f"Optional MCD case {case['name']} must target mcd/open-tests/*.cue|iso, got {rom_rel!r}",
                )
                self.assertIn(f"local/test-suites/{rom_rel}", fetch_manifest_text)
            self.assertEqual(case["pass"]["kind"], "framebuffer_hash")
            self.assertEqual(case["pass"]["hash_algo"], "xxhash64")
        self.assertGreaterEqual(required_mcd_cases, 5)
        self.assertEqual(required_mcd_regions, {"us", "jp", "eu"})
        self.assertEqual(required_mcd_pad_modes, {"3-button", "6-button"})
        self.assertEqual(required_mcd_deinterlace, {"weave", "bob"})
        self.assertEqual(required_mcd_composite, {False, True})
        self.assertEqual(required_mcd_bram_cart, {False, True})
        self.assertGreaterEqual(optional_mcd_cases, 6)

        mcd_movie_path = repo_root / mcd_det["smoke_movie"]
        self.assertTrue(mcd_movie_path.is_file())
        mcd_movie_lines = [
            json.loads(line)
            for line in mcd_movie_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        mcd_hdr = mcd_movie_lines[0]
        self.assertEqual(mcd_hdr["type"], "header")
        self.assertEqual(mcd_hdr["version"], 2)
        self.assertEqual(mcd_hdr["system"], "mcd")
        self.assertEqual(mcd_hdr["total_frames"], mcd_det["total_frames"])
        for fp_key in ("media_fingerprint", "firmware_fingerprint", "cheat_table_hash"):
            self.assertTrue(fetch_suites.is_valid_sha256(mcd_hdr[fp_key]))

        mcd_cursor = 0
        mcd_pad_unions = [0, 0, 0, 0]
        for entry in mcd_movie_lines[1:]:
            self.assertEqual(entry["frame"], mcd_cursor)
            rep = int(entry.get("repeat", 1))
            self.assertGreater(rep, 0)
            mcd_cursor += rep
            for port_idx in range(4):
                mcd_pad_unions[port_idx] |= int(entry.get(f"pad{port_idx}", 0))
        self.assertEqual(mcd_cursor, mcd_hdr["total_frames"])
        # All 12 Mega Drive / Mega-CD 6-button pad bits:
        # UP..RIGHT (0..3), A/B/X/Y (4..7), C -> R (9), START (11), Z (23), MODE (24)
        expected_mcd_buttons = 0x0180_0AFF
        for port_idx in range(2):
            self.assertEqual(
                mcd_pad_unions[port_idx],
                expected_mcd_buttons,
                f"MCD smoke movie port {port_idx} must exercise exact 12 buttons "
                f"(0x{expected_mcd_buttons:08X}), got 0x{mcd_pad_unions[port_idx]:08X}",
            )
        self.assertNotEqual(mcd_pad_unions[2], 0, "MCD smoke movie must exercise 4P multitap pad2")
        self.assertNotEqual(mcd_pad_unions[3], 0, "MCD smoke movie must exercise 4P multitap pad3")

        # Verify Phase 20 permissive metadata/audit notes exist in tests/fetch-suites.toml
        # without introducing any unverified/placeholder SHA-256 asset entries.
        self.assertIn("Phase 20", fetch_manifest_text)
        self.assertIn("cc65/cc65", fetch_manifest_text)
        self.assertIn("bitbarista/dramscope", fetch_manifest_text)
        self.assertIn("keirf/Amiga-Stuff", fetch_manifest_text)
        self.assertIn("png2amiga/png2amiga", fetch_manifest_text)
        self.assertIn("reasm/reasm-m68k", fetch_manifest_text)
        self.assertNotIn(f'"{fetch_suites.UNVERIFIED_SENTINEL}"', fetch_manifest_text)

        # Cross-validate Phase 20 tests/suites/c64.toml and WMOV v2 keyboard/2P-joystick/1351-mouse smoke movie.
        c64_suite_path = repo_root / "tests" / "suites" / "c64.toml"
        self.assertTrue(c64_suite_path.is_file())
        c64_suite_text = c64_suite_path.read_text(encoding="utf-8")
        c64_suite = fetch_suites.loads_toml(c64_suite_text)
        self.assertEqual(fetch_suites._loads_toml_fallback(c64_suite_text), c64_suite)
        self.assertEqual(c64_suite["schema_version"], 1)
        self.assertEqual(c64_suite["system"], "c64")
        self.assertEqual(c64_suite["asset_root"], "local/test-suites")
        self.assertEqual(c64_suite["fetch_manifest"], "tests/fetch-suites.toml")

        valid_c64_regions = {"pal", "ntsc"}
        valid_c64_sid_models = {"6581", "8580"}
        c64_det = c64_suite["determinism"]
        self.assertEqual(c64_det["smoke_rom"], "")
        self.assertEqual(c64_det["smoke_movie"], "tests/movies/c64-smoke.wmov.jsonl")
        self.assertEqual(c64_det["region"], "pal")
        self.assertEqual(c64_det["c64_sid_model"], "6581")
        self.assertIs(c64_det["c64_digi_boost"], False)
        self.assertIs(c64_det["c64_show_borders"], True)
        self.assertIs(c64_det["c64_joy_swap"], False)
        self.assertIs(c64_det["c64_mouse_1351"], False)
        self.assertIs(c64_det["c64_true_drive_1541"], False)
        self.assertEqual(c64_det["total_frames"], 120)
        self.assertEqual(c64_det["save_state_split_frame"], 60)
        self.assertEqual(c64_det["rewind_frames"], 30)

        expected_c64_required_names = {
            "c64-smoke-pal-6581-vic2-sprites-120f",
            "c64-smoke-ntsc-8580-digiboost-120f",
            "c64-smoke-pal-border-open-fli-120f",
            "c64-smoke-crt-easyflash-prg-120f",
            "c64-smoke-d64-iec-cia-timers-120f",
        }
        seen_c64_cases: set[str] = set()
        required_c64_names: set[str] = set()
        required_c64_regions: set[str] = set()
        required_c64_sid_models: set[str] = set()
        required_c64_digi_boost: set[bool] = set()
        required_c64_show_borders: set[bool] = set()
        required_c64_joy_swap: set[bool] = set()
        required_c64_mouse_1351: set[bool] = set()
        required_c64_true_drive_1541: set[bool] = set()
        optional_c64_cases = 0
        for case in c64_suite["cases"]:
            self.assertNotIn(case["name"], seen_c64_cases)
            seen_c64_cases.add(case["name"])
            self.assertIn(case.get("region", "pal"), valid_c64_regions)
            self.assertIn(case.get("c64_sid_model", "6581"), valid_c64_sid_models)
            for bool_key in (
                "c64_digi_boost",
                "c64_show_borders",
                "c64_joy_swap",
                "c64_mouse_1351",
                "c64_true_drive_1541",
            ):
                self.assertIsInstance(case.get(bool_key, False), bool)
            if case.get("required", True):
                required_c64_names.add(case["name"])
                required_c64_regions.add(case["region"])
                required_c64_sid_models.add(case["c64_sid_model"])
                required_c64_digi_boost.add(bool(case["c64_digi_boost"]))
                required_c64_show_borders.add(bool(case["c64_show_borders"]))
                required_c64_joy_swap.add(bool(case["c64_joy_swap"]))
                required_c64_mouse_1351.add(bool(case["c64_mouse_1351"]))
                required_c64_true_drive_1541.add(bool(case["c64_true_drive_1541"]))
                self.assertNotIn("rom", case)
            else:
                optional_c64_cases += 1
                rom_rel = case.get("rom", "")
                self.assertTrue(
                    rom_rel.startswith("c64/open-tests/")
                    and rom_rel.endswith((".prg", ".crt", ".d64", ".g64", ".t64", ".tap")),
                    f"Optional C64 case {case['name']} must target c64/open-tests/*.prg|crt|d64|g64|t64|tap, got {rom_rel!r}",
                )
                self.assertIn(f"local/test-suites/{rom_rel}", fetch_manifest_text)
            self.assertEqual(case["pass"]["kind"], "framebuffer_hash")
            self.assertEqual(case["pass"]["hash_algo"], "xxhash64")
        self.assertEqual(required_c64_names, expected_c64_required_names)
        self.assertEqual(required_c64_regions, valid_c64_regions)
        self.assertEqual(required_c64_sid_models, valid_c64_sid_models)
        self.assertEqual(required_c64_digi_boost, {False, True})
        self.assertEqual(required_c64_show_borders, {False, True})
        self.assertEqual(required_c64_joy_swap, {False, True})
        self.assertEqual(required_c64_mouse_1351, {False, True})
        self.assertEqual(required_c64_true_drive_1541, {False, True})
        self.assertGreaterEqual(optional_c64_cases, 6)

        c64_movie_path = repo_root / c64_det["smoke_movie"]
        self.assertTrue(c64_movie_path.is_file())
        c64_movie_lines = [
            json.loads(line)
            for line in c64_movie_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        c64_hdr = c64_movie_lines[0]
        self.assertEqual(c64_hdr["type"], "header")
        self.assertEqual(c64_hdr["version"], 2)
        self.assertEqual(c64_hdr["system"], "c64")
        self.assertEqual(c64_hdr["total_frames"], c64_det["total_frames"])
        for fp_key in ("media_fingerprint", "firmware_fingerprint", "cheat_table_hash"):
            self.assertTrue(fetch_suites.is_valid_sha256(c64_hdr[fp_key]))

        c64_cursor = 0
        c64_pad_unions = [0, 0]
        c64_lx: list[list[int]] = [[], []]
        c64_ly: list[list[int]] = [[], []]
        c64_kbd_rows_hit = [0] * 9
        c64_mouse_dx: list[int] = []
        c64_mouse_dy: list[int] = []
        c64_mouse_btns = 0
        for entry in c64_movie_lines[1:]:
            self.assertEqual(entry["frame"], c64_cursor)
            rep = int(entry.get("repeat", 1))
            self.assertGreater(rep, 0)
            c64_cursor += rep
            for port_idx in range(2):
                c64_pad_unions[port_idx] |= int(entry.get(f"pad{port_idx}", 0))
                axes_key = f"pad{port_idx}_axes"
                if axes_key in entry:
                    axes = entry[axes_key]
                    self.assertEqual(len(axes), 6)
                    for val in axes:
                        self.assertIsInstance(val, int)
                        self.assertGreaterEqual(val, -32768)
                        self.assertLessEqual(val, 32767)
                    c64_lx[port_idx].append(axes[0])
                    c64_ly[port_idx].append(axes[1])
            if "keyboard_matrix" in entry:
                mat = entry["keyboard_matrix"]
                self.assertEqual(len(mat), 16)
                for row_idx in range(9):
                    c64_kbd_rows_hit[row_idx] |= int(mat[row_idx])
            if entry.get("pointer_flags", 0) & 0x03:
                c64_mouse_dx.append(int(entry.get("pointer_x", 0)))
                c64_mouse_dy.append(int(entry.get("pointer_y", 0)))
                c64_mouse_btns |= int(entry.get("pointer_buttons", 0))
        self.assertEqual(c64_cursor, c64_hdr["total_frames"])
        for row_idx, bits in enumerate(c64_kbd_rows_hit):
            self.assertNotEqual(
                bits,
                0,
                f"C64 smoke movie must exercise keyboard row {row_idx} (0..7 CIA1 + 8 RESTORE)",
            )
        for port_idx in range(2):
            self.assertEqual(
                c64_pad_unions[port_idx] & 0x3F,
                0x3F,
                f"C64 smoke movie joystick P{port_idx + 1} must exercise D-Pad + Fire1/Fire2 (0x3F), got 0x{c64_pad_unions[port_idx]:02X}",
            )
            self.assertTrue(
                any(v > 0 for v in c64_lx[port_idx]) and any(v < 0 for v in c64_lx[port_idx]),
                f"C64 smoke movie paddle P{port_idx + 1} must exercise +/- LX axis",
            )
            self.assertTrue(
                any(v > 0 for v in c64_ly[port_idx]) and any(v < 0 for v in c64_ly[port_idx]),
                f"C64 smoke movie paddle P{port_idx + 1} must exercise +/- LY axis",
            )
        self.assertTrue(any(v > 0 for v in c64_mouse_dx) and any(v < 0 for v in c64_mouse_dx))
        self.assertTrue(any(v > 0 for v in c64_mouse_dy) and any(v < 0 for v in c64_mouse_dy))
        self.assertEqual(c64_mouse_btns & 0x03, 0x03)

        # Cross-validate Phase 20 tests/suites/amiga.toml and WMOV v2 keyboard/CD32/Bus-Mouse smoke movie.
        amiga_suite_path = repo_root / "tests" / "suites" / "amiga.toml"
        self.assertTrue(amiga_suite_path.is_file())
        amiga_suite_text = amiga_suite_path.read_text(encoding="utf-8")
        amiga_suite = fetch_suites.loads_toml(amiga_suite_text)
        self.assertEqual(fetch_suites._loads_toml_fallback(amiga_suite_text), amiga_suite)
        self.assertEqual(amiga_suite["schema_version"], 1)
        self.assertEqual(amiga_suite["system"], "amiga")
        self.assertEqual(amiga_suite["asset_root"], "local/test-suites")
        self.assertEqual(amiga_suite["fetch_manifest"], "tests/fetch-suites.toml")

        valid_amiga_profiles = {"a500", "a1200"}
        valid_amiga_regions = {"pal", "ntsc"}
        valid_amiga_chip_ram_kb = {512, 1024, 2048}
        valid_amiga_slow_ram_kb = {0, 512}
        valid_amiga_fast_ram_mb = {0, 2, 4, 8}
        valid_amiga_deinterlace = {"weave", "bob"}
        valid_amiga_audio_filter = {"auto", "on", "off"}
        amiga_det = amiga_suite["determinism"]
        self.assertEqual(amiga_det["smoke_rom"], "")
        self.assertEqual(amiga_det["smoke_movie"], "tests/movies/amiga-smoke.wmov.jsonl")
        self.assertEqual(amiga_det["profile"], "a500")
        self.assertEqual(amiga_det["region"], "pal")
        self.assertEqual(amiga_det["amiga_chip_ram_kb"], 512)
        self.assertEqual(amiga_det["amiga_slow_ram_kb"], 512)
        self.assertEqual(amiga_det["amiga_fast_ram_mb"], 0)
        self.assertEqual(amiga_det["amiga_deinterlace"], "weave")
        self.assertEqual(amiga_det["amiga_audio_filter"], "auto")
        self.assertEqual(amiga_det["amiga_stereo_sep"], 70)
        self.assertIs(amiga_det["amiga_floppy_turbo"], False)
        self.assertIs(amiga_det["amiga_cd32_pad"], False)
        self.assertEqual(amiga_det["total_frames"], 120)
        self.assertEqual(amiga_det["save_state_split_frame"], 60)
        self.assertEqual(amiga_det["rewind_frames"], 30)

        expected_amiga_required_names = {
            "amiga-smoke-a500-pal-copper-blitter-120f",
            "amiga-smoke-a500-ntsc-dpf-ehb-ham6-120f",
            "amiga-smoke-a1200-pal-aga-ham8-68020-120f",
            "amiga-smoke-paula-modulation-cia-180f",
            "amiga-smoke-adf-multidrive-cow-hdf-120f",
        }
        seen_amiga_cases: set[str] = set()
        required_amiga_names: set[str] = set()
        required_amiga_profiles: set[str] = set()
        required_amiga_regions: set[str] = set()
        required_amiga_chip_ram: set[int] = set()
        required_amiga_slow_ram: set[int] = set()
        required_amiga_fast_ram: set[int] = set()
        required_amiga_deinterlace: set[str] = set()
        required_amiga_audio_filter: set[str] = set()
        required_amiga_floppy_turbo: set[bool] = set()
        required_amiga_cd32_pad: set[bool] = set()
        required_amiga_categories: set[str] = set()
        optional_amiga_cases = 0
        for case in amiga_suite["cases"]:
            self.assertNotIn(case["name"], seen_amiga_cases)
            seen_amiga_cases.add(case["name"])
            self.assertIn(case.get("profile", "a500"), valid_amiga_profiles)
            self.assertIn(case.get("region", "pal"), valid_amiga_regions)
            self.assertIn(case.get("amiga_chip_ram_kb", 512), valid_amiga_chip_ram_kb)
            self.assertIn(case.get("amiga_slow_ram_kb", 512), valid_amiga_slow_ram_kb)
            self.assertIn(case.get("amiga_fast_ram_mb", 0), valid_amiga_fast_ram_mb)
            self.assertIn(case.get("amiga_deinterlace", "weave"), valid_amiga_deinterlace)
            self.assertIn(case.get("amiga_audio_filter", "auto"), valid_amiga_audio_filter)
            stereo_sep = case.get("amiga_stereo_sep", 70)
            self.assertIsInstance(stereo_sep, int)
            self.assertNotIsInstance(stereo_sep, bool)
            self.assertGreaterEqual(stereo_sep, 0)
            self.assertLessEqual(stereo_sep, 100)
            self.assertIsInstance(case.get("amiga_floppy_turbo", False), bool)
            self.assertIsInstance(case.get("amiga_cd32_pad", False), bool)
            if case.get("required", True):
                required_amiga_names.add(case["name"])
                required_amiga_profiles.add(case["profile"])
                required_amiga_regions.add(case["region"])
                required_amiga_chip_ram.add(case["amiga_chip_ram_kb"])
                required_amiga_slow_ram.add(case["amiga_slow_ram_kb"])
                required_amiga_fast_ram.add(case["amiga_fast_ram_mb"])
                required_amiga_deinterlace.add(case["amiga_deinterlace"])
                required_amiga_audio_filter.add(case["amiga_audio_filter"])
                required_amiga_floppy_turbo.add(bool(case["amiga_floppy_turbo"]))
                required_amiga_cd32_pad.add(bool(case["amiga_cd32_pad"]))
                required_amiga_categories.add(case["category"])
                self.assertNotIn("rom", case)
            else:
                optional_amiga_cases += 1
                rom_rel = case.get("rom", "")
                self.assertTrue(
                    rom_rel.startswith("amiga/open-tests/")
                    and rom_rel.endswith((".adf", ".hdf")),
                    f"Optional Amiga case {case['name']} must target amiga/open-tests/*.adf|hdf, got {rom_rel!r}",
                )
                self.assertIn(f"local/test-suites/{rom_rel}", fetch_manifest_text)
            self.assertEqual(case["pass"]["kind"], "framebuffer_hash")
            self.assertEqual(case["pass"]["hash_algo"], "xxhash64")
        self.assertEqual(required_amiga_names, expected_amiga_required_names)
        self.assertEqual(required_amiga_profiles, valid_amiga_profiles)
        self.assertEqual(required_amiga_regions, valid_amiga_regions)
        self.assertEqual(required_amiga_chip_ram, valid_amiga_chip_ram_kb)
        self.assertEqual(required_amiga_slow_ram, valid_amiga_slow_ram_kb)
        self.assertEqual(required_amiga_fast_ram, valid_amiga_fast_ram_mb)
        self.assertEqual(required_amiga_deinterlace, valid_amiga_deinterlace)
        self.assertEqual(required_amiga_audio_filter, valid_amiga_audio_filter)
        self.assertEqual(required_amiga_floppy_turbo, {False, True})
        self.assertEqual(required_amiga_cd32_pad, {False, True})
        self.assertIn("storage-cow", required_amiga_categories)
        self.assertGreaterEqual(optional_amiga_cases, 6)

        amiga_movie_path = repo_root / amiga_det["smoke_movie"]
        self.assertTrue(amiga_movie_path.is_file())
        amiga_movie_lines = [
            json.loads(line)
            for line in amiga_movie_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        amiga_hdr = amiga_movie_lines[0]
        self.assertEqual(amiga_hdr["type"], "header")
        self.assertEqual(amiga_hdr["version"], 2)
        self.assertEqual(amiga_hdr["system"], "amiga")
        self.assertEqual(amiga_hdr["total_frames"], amiga_det["total_frames"])
        for fp_key in ("media_fingerprint", "firmware_fingerprint", "cheat_table_hash"):
            self.assertTrue(fetch_suites.is_valid_sha256(amiga_hdr[fp_key]))

        amiga_cursor = 0
        amiga_pad_unions = [0, 0]
        amiga_kbd_rows_hit = [0] * 16
        amiga_mouse_dx: list[int] = []
        amiga_mouse_dy: list[int] = []
        amiga_mouse_btns = 0
        for entry in amiga_movie_lines[1:]:
            self.assertEqual(entry["frame"], amiga_cursor)
            rep = int(entry.get("repeat", 1))
            self.assertGreater(rep, 0)
            amiga_cursor += rep
            for port_idx in range(2):
                amiga_pad_unions[port_idx] |= int(entry.get(f"pad{port_idx}", 0))
            if "keyboard_matrix" in entry:
                mat = entry["keyboard_matrix"]
                self.assertEqual(len(mat), 16)
                for row_idx in range(16):
                    amiga_kbd_rows_hit[row_idx] |= int(mat[row_idx])
            if entry.get("pointer_flags", 0) & 0x03:
                amiga_mouse_dx.append(int(entry.get("pointer_x", 0)))
                amiga_mouse_dy.append(int(entry.get("pointer_y", 0)))
                amiga_mouse_btns |= int(entry.get("pointer_buttons", 0))
        self.assertEqual(amiga_cursor, amiga_hdr["total_frames"])
        # All 13 valid Amiga CIAA rawkey rows (0x00..=0x67) exercised; rows 13..15 remain 0.
        for row_idx in range(13):
            self.assertNotEqual(
                amiga_kbd_rows_hit[row_idx],
                0,
                f"Amiga smoke movie must exercise CIAA keyboard row {row_idx}",
            )
        for row_idx in range(13, 16):
            self.assertEqual(
                amiga_kbd_rows_hit[row_idx],
                0,
                f"Amiga smoke movie must not set invalid rawkey row {row_idx}",
            )
        # Specific special Amiga keys: Del (0x46), Help (0x5F), Left/Right Amiga (0x66/0x67)
        self.assertNotEqual(amiga_kbd_rows_hit[8] & (1 << 6), 0, "Amiga movie must exercise Del (0x46)")
        self.assertNotEqual(amiga_kbd_rows_hit[11] & (1 << 7), 0, "Amiga movie must exercise Help (0x5F)")
        self.assertEqual(
            amiga_kbd_rows_hit[12] & 0xC0,
            0xC0,
            "Amiga movie must exercise Left/Right Amiga (0x66/0x67)",
        )
        # 2P Atari/Amiga joysticks + CD32 7-button pad (D-Pad + A/B/X/Y/L/R/START = 0x0BFF)
        expected_amiga_cd32 = 0x0BFF
        for port_idx in range(2):
            self.assertEqual(
                amiga_pad_unions[port_idx] & expected_amiga_cd32,
                expected_amiga_cd32,
                f"Amiga smoke movie P{port_idx + 1} must exercise joystick + CD32 7-button pad "
                f"(0x{expected_amiga_cd32:04X}), got 0x{amiga_pad_unions[port_idx]:04X}",
            )
        self.assertTrue(any(v > 0 for v in amiga_mouse_dx) and any(v < 0 for v in amiga_mouse_dx))
        self.assertTrue(any(v > 0 for v in amiga_mouse_dy) and any(v < 0 for v in amiga_mouse_dy))
        self.assertEqual(amiga_mouse_btns & 0x03, 0x03)

        # Verify Phase 21 permissive metadata/audit notes exist in tests/fetch-suites.toml
        # without introducing any unverified/placeholder SHA-256 asset entries.
        self.assertIn("Phase 21", fetch_manifest_text)
        self.assertIn("alekmaul/pvcollib", fetch_manifest_text)
        self.assertIn("z00m128/sjasmplus", fetch_manifest_text)
        self.assertIn("stoatworks-labs/av-test-roms", fetch_manifest_text)
        self.assertIn("single-step-65x02-wdc65c02", fetch_manifest_text)
        self.assertNotIn(f'"{fetch_suites.UNVERIFIED_SENTINEL}"', fetch_manifest_text)

        # Cross-validate Phase 21 tests/suites/coleco.toml and WMOV v2 2P joystick + 12-key keypad + roller smoke movie.
        coleco_suite_path = repo_root / "tests" / "suites" / "coleco.toml"
        self.assertTrue(coleco_suite_path.is_file())
        coleco_suite_text = coleco_suite_path.read_text(encoding="utf-8")
        coleco_suite = fetch_suites.loads_toml(coleco_suite_text)
        self.assertEqual(fetch_suites._loads_toml_fallback(coleco_suite_text), coleco_suite)
        self.assertEqual(coleco_suite["schema_version"], 1)
        self.assertEqual(coleco_suite["system"], "coleco")
        self.assertEqual(coleco_suite["asset_root"], "local/test-suites")
        self.assertEqual(coleco_suite["fetch_manifest"], "tests/fetch-suites.toml")

        valid_coleco_regions = {"ntsc", "pal"}
        valid_coleco_bios_modes = {"auto", "hle", "bios"}
        valid_coleco_controllers = {"standard", "super-action", "roller"}
        coleco_det = coleco_suite["determinism"]
        self.assertEqual(coleco_det["smoke_rom"], "")
        self.assertEqual(coleco_det["smoke_movie"], "tests/movies/coleco-smoke.wmov.jsonl")
        self.assertEqual(coleco_det["region"], "ntsc")
        self.assertIs(coleco_det["coleco_sgm"], False)
        self.assertIs(coleco_det["coleco_sprite_limit"], True)
        self.assertIs(coleco_det["coleco_overscan_border"], False)
        self.assertEqual(coleco_det["coleco_bios_mode"], "hle")
        self.assertEqual(coleco_det["coleco_controller"], "standard")
        self.assertEqual(coleco_det["total_frames"], 120)
        self.assertEqual(coleco_det["save_state_split_frame"], 60)
        self.assertEqual(coleco_det["rewind_frames"], 30)

        expected_coleco_required_names = {
            "coleco-smoke-ntsc-tms9918a-modes-120f",
            "coleco-smoke-pal-sn76489-overscan-120f",
            "coleco-smoke-sgm-32k-ay8910-120f",
            "coleco-smoke-megacart-eeprom-120f",
            "coleco-smoke-keypad-roller-hle-os7-180f",
        }
        seen_coleco_cases: set[str] = set()
        required_coleco_names: set[str] = set()
        required_coleco_regions: set[str] = set()
        required_coleco_sgm: set[bool] = set()
        required_coleco_sprite_limit: set[bool] = set()
        required_coleco_overscan: set[bool] = set()
        required_coleco_bios_modes: set[str] = set()
        required_coleco_controllers: set[str] = set()
        optional_coleco_cases = 0
        for case in coleco_suite["cases"]:
            self.assertNotIn(case["name"], seen_coleco_cases)
            seen_coleco_cases.add(case["name"])
            self.assertIn(case.get("region", "ntsc"), valid_coleco_regions)
            self.assertIn(case.get("coleco_bios_mode", "hle"), valid_coleco_bios_modes)
            self.assertIn(case.get("coleco_controller", "standard"), valid_coleco_controllers)
            for bool_key in ("coleco_sgm", "coleco_sprite_limit", "coleco_overscan_border"):
                self.assertIsInstance(case.get(bool_key, False), bool)
            if case.get("required", True):
                required_coleco_names.add(case["name"])
                required_coleco_regions.add(case["region"])
                required_coleco_sgm.add(bool(case["coleco_sgm"]))
                required_coleco_sprite_limit.add(bool(case["coleco_sprite_limit"]))
                required_coleco_overscan.add(bool(case["coleco_overscan_border"]))
                required_coleco_bios_modes.add(case["coleco_bios_mode"])
                required_coleco_controllers.add(case["coleco_controller"])
                self.assertNotIn("rom", case)
            else:
                optional_coleco_cases += 1
                rom_rel = case.get("rom", "")
                self.assertTrue(
                    rom_rel.startswith("coleco/open-tests/") and rom_rel.endswith(".col"),
                    f"Optional ColecoVision case {case['name']} must target coleco/open-tests/*.col, got {rom_rel!r}",
                )
                self.assertIn(f"local/test-suites/{rom_rel}", fetch_manifest_text)
            self.assertEqual(case["pass"]["kind"], "framebuffer_hash")
            self.assertEqual(case["pass"]["hash_algo"], "xxhash64")
        self.assertEqual(required_coleco_names, expected_coleco_required_names)
        self.assertEqual(required_coleco_regions, valid_coleco_regions)
        self.assertEqual(required_coleco_sgm, {False, True})
        self.assertEqual(required_coleco_sprite_limit, {False, True})
        self.assertEqual(required_coleco_overscan, {False, True})
        self.assertEqual(required_coleco_bios_modes, {"hle", "auto"})
        self.assertEqual(required_coleco_controllers, valid_coleco_controllers)
        self.assertGreaterEqual(optional_coleco_cases, 6)

        coleco_movie_path = repo_root / coleco_det["smoke_movie"]
        self.assertTrue(coleco_movie_path.is_file())
        coleco_movie_lines = [
            json.loads(line)
            for line in coleco_movie_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        coleco_hdr = coleco_movie_lines[0]
        self.assertEqual(coleco_hdr["type"], "header")
        self.assertEqual(coleco_hdr["version"], 2)
        self.assertEqual(coleco_hdr["system"], "coleco")
        self.assertEqual(coleco_hdr["total_frames"], coleco_det["total_frames"])
        for fp_key in ("media_fingerprint", "firmware_fingerprint", "cheat_table_hash"):
            self.assertTrue(fetch_suites.is_valid_sha256(coleco_hdr[fp_key]))

        coleco_cursor = 0
        coleco_pad_unions = [0, 0]
        coleco_roller_dx: list[int] = []
        coleco_roller_dy: list[int] = []
        coleco_roller_btns = 0
        for entry in coleco_movie_lines[1:]:
            self.assertEqual(entry["frame"], coleco_cursor)
            rep = int(entry.get("repeat", 1))
            self.assertGreater(rep, 0)
            coleco_cursor += rep
            for port_idx in range(2):
                coleco_pad_unions[port_idx] |= int(entry.get(f"pad{port_idx}", 0))
            if entry.get("pointer_flags", 0) & 0x03:
                coleco_roller_dx.append(int(entry.get("pointer_x", 0)))
                coleco_roller_dy.append(int(entry.get("pointer_y", 0)))
                coleco_roller_btns |= int(entry.get("pointer_buttons", 0))
        self.assertEqual(coleco_cursor, coleco_hdr["total_frames"])
        # All 20 ColecoVision bits per player: UP..RIGHT (0..3), Fire L/R (4..5),
        # Super Action Purple/Blue (6..7), and 12-key Numeric Keypad 0-9/*/pound (8..19) = 0x000FFFFF
        expected_coleco_pad = 0x000F_FFFF
        for port_idx in range(2):
            self.assertEqual(
                coleco_pad_unions[port_idx],
                expected_coleco_pad,
                f"ColecoVision smoke movie P{port_idx + 1} must exercise all 20 joystick/fire/12-key keypad bits "
                f"(0x{expected_coleco_pad:05X}), got 0x{coleco_pad_unions[port_idx]:05X}",
            )
        self.assertTrue(any(v > 0 for v in coleco_roller_dx) and any(v < 0 for v in coleco_roller_dx))
        self.assertTrue(any(v > 0 for v in coleco_roller_dy) and any(v < 0 for v in coleco_roller_dy))
        self.assertEqual(coleco_roller_btns & 0x03, 0x03)

        # Cross-validate Phase 21 tests/suites/atari.toml and WMOV v2 2600/7800 joystick/ProLine/paddle/switch smoke movie.
        atari_suite_path = repo_root / "tests" / "suites" / "atari.toml"
        self.assertTrue(atari_suite_path.is_file())
        atari_suite_text = atari_suite_path.read_text(encoding="utf-8")
        atari_suite = fetch_suites.loads_toml(atari_suite_text)
        self.assertEqual(fetch_suites._loads_toml_fallback(atari_suite_text), atari_suite)
        self.assertEqual(atari_suite["schema_version"], 1)
        self.assertEqual(atari_suite["system"], "atari")
        self.assertEqual(atari_suite["asset_root"], "local/test-suites")
        self.assertEqual(atari_suite["fetch_manifest"], "tests/fetch-suites.toml")

        valid_atari_profiles = {"auto", "atari2600", "atari7800"}
        valid_atari_regions = {"ntsc", "pal"}
        valid_atari_controllers = {"joystick", "paddle", "proline"}
        valid_atari_pokey = {"auto", "off", "4000", "0450"}
        atari_det = atari_suite["determinism"]
        self.assertEqual(atari_det["smoke_rom"], "")
        self.assertEqual(atari_det["smoke_movie"], "tests/movies/atari-smoke.wmov.jsonl")
        self.assertEqual(atari_det["profile"], "atari2600")
        self.assertEqual(atari_det["region"], "ntsc")
        self.assertIs(atari_det["atari_phosphor_blend"], False)
        self.assertIs(atari_det["atari_artifact_colors"], False)
        self.assertEqual(atari_det["atari_controller"], "joystick")
        self.assertEqual(atari_det["atari_pokey"], "auto")
        self.assertIs(atari_det["atari_hsc"], True)
        self.assertEqual(atari_det["total_frames"], 120)
        self.assertEqual(atari_det["save_state_split_frame"], 60)
        self.assertEqual(atari_det["rewind_frames"], 30)

        expected_atari_required_names = {
            "atari-smoke-2600-ntsc-tia-hmove-vdel-120f",
            "atari-smoke-2600-pal-mappers-dpcplus-paddle-120f",
            "atari-smoke-7800-ntsc-maria-160ab-dli-dma-120f",
            "atari-smoke-7800-ntsc-maria-320abcd-artifact-120f",
            "atari-smoke-7800-pal-pokey-0450-hsc-nvram-180f",
        }
        seen_atari_cases: set[str] = set()
        required_atari_names: set[str] = set()
        required_atari_profiles: set[str] = set()
        required_atari_regions: set[str] = set()
        required_atari_phosphor: set[bool] = set()
        required_atari_artifact: set[bool] = set()
        required_atari_controllers: set[str] = set()
        required_atari_pokey: set[str] = set()
        required_atari_hsc: set[bool] = set()
        optional_atari_cases = 0
        for case in atari_suite["cases"]:
            self.assertNotIn(case["name"], seen_atari_cases)
            seen_atari_cases.add(case["name"])
            self.assertIn(case.get("profile", "atari2600"), valid_atari_profiles)
            self.assertIn(case.get("region", "ntsc"), valid_atari_regions)
            self.assertIn(case.get("atari_controller", "joystick"), valid_atari_controllers)
            self.assertIn(case.get("atari_pokey", "auto"), valid_atari_pokey)
            for bool_key in ("atari_phosphor_blend", "atari_artifact_colors", "atari_hsc"):
                self.assertIsInstance(case.get(bool_key, False), bool)
            if case.get("required", True):
                required_atari_names.add(case["name"])
                required_atari_profiles.add(case["profile"])
                required_atari_regions.add(case["region"])
                required_atari_phosphor.add(bool(case["atari_phosphor_blend"]))
                required_atari_artifact.add(bool(case["atari_artifact_colors"]))
                required_atari_controllers.add(case["atari_controller"])
                required_atari_pokey.add(case["atari_pokey"])
                required_atari_hsc.add(bool(case["atari_hsc"]))
                self.assertNotIn("rom", case)
            else:
                optional_atari_cases += 1
                rom_rel = case.get("rom", "")
                self.assertTrue(
                    rom_rel.startswith("atari/open-tests/")
                    and rom_rel.endswith((".a26", ".bin", ".a78")),
                    f"Optional Atari case {case['name']} must target atari/open-tests/*.a26|bin|a78, got {rom_rel!r}",
                )
                self.assertIn(f"local/test-suites/{rom_rel}", fetch_manifest_text)
            self.assertEqual(case["pass"]["kind"], "framebuffer_hash")
            self.assertEqual(case["pass"]["hash_algo"], "xxhash64")
        self.assertEqual(required_atari_names, expected_atari_required_names)
        self.assertEqual(required_atari_profiles, {"atari2600", "atari7800"})
        self.assertEqual(required_atari_regions, valid_atari_regions)
        self.assertEqual(required_atari_phosphor, {False, True})
        self.assertEqual(required_atari_artifact, {False, True})
        self.assertEqual(required_atari_controllers, valid_atari_controllers)
        self.assertEqual(required_atari_pokey, valid_atari_pokey)
        self.assertEqual(required_atari_hsc, {False, True})
        self.assertGreaterEqual(optional_atari_cases, 7)

        atari_movie_path = repo_root / atari_det["smoke_movie"]
        self.assertTrue(atari_movie_path.is_file())
        atari_movie_lines = [
            json.loads(line)
            for line in atari_movie_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        atari_hdr = atari_movie_lines[0]
        self.assertEqual(atari_hdr["type"], "header")
        self.assertEqual(atari_hdr["version"], 2)
        self.assertEqual(atari_hdr["system"], "atari")
        self.assertEqual(atari_hdr["total_frames"], atari_det["total_frames"])
        for fp_key in ("media_fingerprint", "firmware_fingerprint", "cheat_table_hash"):
            self.assertTrue(fetch_suites.is_valid_sha256(atari_hdr[fp_key]))

        atari_cursor = 0
        atari_pad_unions = [0, 0]
        atari_lx: list[list[int]] = [[], []]
        atari_ly: list[list[int]] = [[], []]
        atari_ptr_dx: list[int] = []
        atari_ptr_dy: list[int] = []
        atari_ptr_btns = 0
        atari_sys_flags = 0
        for entry in atari_movie_lines[1:]:
            self.assertEqual(entry["frame"], atari_cursor)
            rep = int(entry.get("repeat", 1))
            self.assertGreater(rep, 0)
            atari_cursor += rep
            atari_sys_flags |= int(entry.get("system_flags", 0))
            for port_idx in range(2):
                atari_pad_unions[port_idx] |= int(entry.get(f"pad{port_idx}", 0))
                axes_key = f"pad{port_idx}_axes"
                if axes_key in entry:
                    axes = entry[axes_key]
                    self.assertEqual(len(axes), 6)
                    for val in axes:
                        self.assertIsInstance(val, int)
                        self.assertGreaterEqual(val, -32768)
                        self.assertLessEqual(val, 32767)
                    atari_lx[port_idx].append(axes[0])
                    atari_ly[port_idx].append(axes[1])
            if entry.get("pointer_flags", 0) & 0x03:
                atari_ptr_dx.append(int(entry.get("pointer_x", 0)))
                atari_ptr_dy.append(int(entry.get("pointer_y", 0)))
                atari_ptr_btns |= int(entry.get("pointer_buttons", 0))
        self.assertEqual(atari_cursor, atari_hdr["total_frames"])
        # P1: UP..RIGHT + Fire L/R (A/B) + Select + Start/Reset/Pause (0x0C3F); P2: UP..RIGHT + Fire L/R (0x003F)
        self.assertEqual(
            atari_pad_unions[0] & 0x0C3F,
            0x0C3F,
            f"Atari smoke movie P1 must exercise joystick/ProLine/Select/Start (0x0C3F), got 0x{atari_pad_unions[0]:04X}",
        )
        self.assertEqual(
            atari_pad_unions[1] & 0x003F,
            0x003F,
            f"Atari smoke movie P2 must exercise joystick/ProLine (0x003F), got 0x{atari_pad_unions[1]:04X}",
        )
        # All 6 Atari 2600/7800 console hardware switches in system_flags (0x003F)
        self.assertEqual(
            atari_sys_flags & 0x003F,
            0x003F,
            f"Atari smoke movie must exercise all 6 console switch bits in system_flags (0x003F), got 0x{atari_sys_flags:04X}",
        )
        for port_idx in range(2):
            self.assertTrue(
                any(v > 0 for v in atari_lx[port_idx]) and any(v < 0 for v in atari_lx[port_idx]),
                f"Atari smoke movie paddle P{port_idx + 1} must exercise +/- LX axis",
            )
            self.assertTrue(
                any(v > 0 for v in atari_ly[port_idx]) and any(v < 0 for v in atari_ly[port_idx]),
                f"Atari smoke movie paddle P{port_idx + 1} must exercise +/- LY axis",
            )
        self.assertTrue(any(v > 0 for v in atari_ptr_dx) and any(v < 0 for v in atari_ptr_dx))
        self.assertTrue(any(v > 0 for v in atari_ptr_dy) and any(v < 0 for v in atari_ptr_dy))
        self.assertEqual(atari_ptr_btns & 0x03, 0x03)

        # Cross-validate Phase 21 tests/suites/lynx.toml and WMOV v2 9-button + screen-flip smoke movie.
        lynx_suite_path = repo_root / "tests" / "suites" / "lynx.toml"
        self.assertTrue(lynx_suite_path.is_file())
        lynx_suite_text = lynx_suite_path.read_text(encoding="utf-8")
        lynx_suite = fetch_suites.loads_toml(lynx_suite_text)
        self.assertEqual(fetch_suites._loads_toml_fallback(lynx_suite_text), lynx_suite)
        self.assertEqual(lynx_suite["schema_version"], 1)
        self.assertEqual(lynx_suite["system"], "lynx")
        self.assertEqual(lynx_suite["asset_root"], "local/test-suites")
        self.assertEqual(lynx_suite["fetch_manifest"], "tests/fetch-suites.toml")

        valid_lynx_profiles = {"lynx1", "lynx2"}
        valid_lynx_orientations = {"auto", "normal", "left-90", "right-90"}
        valid_lynx_bios_modes = {"auto", "hle", "bios"}
        lynx_det = lynx_suite["determinism"]
        self.assertEqual(lynx_det["smoke_rom"], "")
        self.assertEqual(lynx_det["smoke_movie"], "tests/movies/lynx-smoke.wmov.jsonl")
        self.assertEqual(lynx_det["profile"], "lynx2")
        self.assertEqual(lynx_det["lynx_orientation"], "normal")
        self.assertIs(lynx_det["lynx_auto_rotate_controls"], True)
        self.assertIs(lynx_det["lynx_lcd_color_correction"], True)
        self.assertIs(lynx_det["lynx_lcd_grid"], False)
        self.assertEqual(lynx_det["lynx_bios_mode"], "hle")
        self.assertEqual(lynx_det["total_frames"], 120)
        self.assertEqual(lynx_det["save_state_split_frame"], 60)
        self.assertEqual(lynx_det["rewind_frames"], 30)

        expected_lynx_required_names = {
            "lynx-smoke-lynx2-suzy-scb-math-120f",
            "lynx-smoke-lynx2-mikey-timers-hblank-stereo-120f",
            "lynx-smoke-tate-left90-remap-120f",
            "lynx-smoke-tate-right90-lynx1-mono-120f",
            "lynx-smoke-lnx-o-eeprom-93cxx-180f",
        }
        seen_lynx_cases: set[str] = set()
        required_lynx_names: set[str] = set()
        required_lynx_profiles: set[str] = set()
        required_lynx_orientations: set[str] = set()
        required_lynx_auto_rotate: set[bool] = set()
        required_lynx_lcd_cc: set[bool] = set()
        required_lynx_lcd_grid: set[bool] = set()
        required_lynx_bios_modes: set[str] = set()
        optional_lynx_cases = 0
        for case in lynx_suite["cases"]:
            self.assertNotIn(case["name"], seen_lynx_cases)
            seen_lynx_cases.add(case["name"])
            self.assertIn(case.get("profile", "lynx2"), valid_lynx_profiles)
            self.assertIn(case.get("lynx_orientation", "normal"), valid_lynx_orientations)
            self.assertIn(case.get("lynx_bios_mode", "hle"), valid_lynx_bios_modes)
            for bool_key in ("lynx_auto_rotate_controls", "lynx_lcd_color_correction", "lynx_lcd_grid"):
                self.assertIsInstance(case.get(bool_key, False), bool)
            if case.get("required", True):
                required_lynx_names.add(case["name"])
                required_lynx_profiles.add(case["profile"])
                required_lynx_orientations.add(case["lynx_orientation"])
                required_lynx_auto_rotate.add(bool(case["lynx_auto_rotate_controls"]))
                required_lynx_lcd_cc.add(bool(case["lynx_lcd_color_correction"]))
                required_lynx_lcd_grid.add(bool(case["lynx_lcd_grid"]))
                required_lynx_bios_modes.add(case["lynx_bios_mode"])
                self.assertNotIn("rom", case)
            else:
                optional_lynx_cases += 1
                rom_rel = case.get("rom", "")
                self.assertTrue(
                    rom_rel.startswith("lynx/open-tests/")
                    and rom_rel.endswith((".lnx", ".o", ".lyx")),
                    f"Optional Atari Lynx case {case['name']} must target lynx/open-tests/*.lnx|o|lyx, got {rom_rel!r}",
                )
                self.assertIn(f"local/test-suites/{rom_rel}", fetch_manifest_text)
            self.assertEqual(case["pass"]["kind"], "framebuffer_hash")
            self.assertEqual(case["pass"]["hash_algo"], "xxhash64")
        self.assertEqual(required_lynx_names, expected_lynx_required_names)
        self.assertEqual(required_lynx_profiles, valid_lynx_profiles)
        self.assertEqual(required_lynx_orientations, valid_lynx_orientations)
        self.assertEqual(required_lynx_auto_rotate, {False, True})
        self.assertEqual(required_lynx_lcd_cc, {False, True})
        self.assertEqual(required_lynx_lcd_grid, {False, True})
        self.assertEqual(required_lynx_bios_modes, {"hle", "auto"})
        self.assertGreaterEqual(optional_lynx_cases, 6)

        lynx_movie_path = repo_root / lynx_det["smoke_movie"]
        self.assertTrue(lynx_movie_path.is_file())
        lynx_movie_lines = [
            json.loads(line)
            for line in lynx_movie_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        lynx_hdr = lynx_movie_lines[0]
        self.assertEqual(lynx_hdr["type"], "header")
        self.assertEqual(lynx_hdr["version"], 2)
        self.assertEqual(lynx_hdr["system"], "lynx")
        self.assertEqual(lynx_hdr["total_frames"], lynx_det["total_frames"])
        for fp_key in ("media_fingerprint", "firmware_fingerprint", "cheat_table_hash"):
            self.assertTrue(fetch_suites.is_valid_sha256(lynx_hdr[fp_key]))

        lynx_cursor = 0
        lynx_pad0_union = 0
        lynx_flip_combo_seen = False
        for entry in lynx_movie_lines[1:]:
            self.assertEqual(entry["frame"], lynx_cursor)
            rep = int(entry.get("repeat", 1))
            self.assertGreater(rep, 0)
            lynx_cursor += rep
            pad0_val = int(entry.get("pad0", 0))
            lynx_pad0_union |= pad0_val
            if (pad0_val & 0x0180) == 0x0180:
                lynx_flip_combo_seen = True
        self.assertEqual(lynx_cursor, lynx_hdr["total_frames"])
        # All 9 locked Atari Lynx buttons (UP..RIGHT, A, B, OPT1, OPT2, PAUSE = 0x01FF)
        self.assertEqual(
            lynx_pad0_union,
            0x01FF,
            f"Atari Lynx smoke movie must exercise exact 9 hardware buttons (0x01FF), got 0x{lynx_pad0_union:04X}",
        )
        self.assertTrue(
            lynx_flip_combo_seen,
            "Atari Lynx smoke movie must exercise the hardware screen-flip combo (OPT2 | PAUSE = 0x0180)",
        )

    def test_fetch_file_and_tar_archive_end_to_end_with_verify_only(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_str:
            tmp = Path(tmp_str)
            serve_dir = tmp / "upstream"
            serve_dir.mkdir()
            out_dir = tmp / "local" / "test-suites"

            rom_bytes = b"NES\x1a\x01\x01\x00\x00" + (b"\xea" * 32)
            rom_file = serve_dir / "sample.nes"
            rom_file.write_bytes(rom_bytes)
            rom_sha = _sha256_bytes(rom_bytes)

            # Build a realistic tar.gz archive with a top-level prefix directory.
            archive_path = serve_dir / "vectors.tar.gz"
            vec_00 = b'[{"name":"00 brk","cycles":7}]\n'
            vec_ea = b'[{"name":"ea nop","cycles":2}]\n'
            ignored = b"should not be extracted\n"
            with tarfile.open(archive_path, "w:gz") as tf:
                for arcname, data in [
                    ("65x02-main/nes6502/v1/00.json", vec_00),
                    ("65x02-main/nes6502/v1/ea.json", vec_ea),
                    ("65x02-main/65c02/v1/00.json", ignored),
                ]:
                    info = tarfile.TarInfo(name=arcname)
                    info.size = len(data)
                    tf.addfile(info, io.BytesIO(data))
            archive_sha = _sha256_bytes(archive_path.read_bytes())

            manifest_path = tmp / "fetch-suites.toml"
            manifest_path.write_text(
                f"""# SPDX-License-Identifier: MIT
schema_version = 1
output_dir = "local/test-suites"
allowed_licenses = ["MIT", "Public-Domain"]

[[suites]]
id = "fixture-rom"
system = "nes"
tier = 2
license = "Public-Domain"

[[suites.assets]]
id = "sample-rom"
kind = "file"
url = "{rom_file.as_uri()}"
dest = "nes/sample.nes"
sha256 = "{rom_sha}"

[[suites]]
id = "fixture-vectors"
system = "nes"
tier = 1
license = "MIT"

[[suites.assets]]
id = "vectors-archive"
kind = "archive"
archive_format = "tar.gz"
url = "{archive_path.as_uri()}"
dest = "single-step-65x02"
strip_components = 1
extract_prefixes = ["nes6502/v1/"]
expected_files = ["nes6502/v1/00.json", "nes6502/v1/ea.json"]
sha256 = "{archive_sha}"
""",
                encoding="utf-8",
            )

            # Initial --verify-only must fail before fetching.
            self.assertEqual(
                fetch_suites.main(
                    [
                        "--manifest",
                        str(manifest_path),
                        "--output-dir",
                        str(out_dir),
                        "--allow-local-urls",
                        "--verify-only",
                    ]
                ),
                1,
            )

            # Fetch only one suite via --suite.
            self.assertEqual(
                fetch_suites.main(
                    [
                        "--manifest",
                        str(manifest_path),
                        "--output-dir",
                        str(out_dir),
                        "--allow-local-urls",
                        "--suite",
                        "fixture-rom",
                    ]
                ),
                0,
            )
            self.assertTrue((out_dir / "nes" / "sample.nes").is_file())
            self.assertFalse((out_dir / "single-step-65x02").exists())

            # Fetch all suites.
            self.assertEqual(
                fetch_suites.main(
                    [
                        "--manifest",
                        str(manifest_path),
                        "--output-dir",
                        str(out_dir),
                        "--allow-local-urls",
                    ]
                ),
                0,
            )
            self.assertEqual(
                (out_dir / "single-step-65x02" / "nes6502" / "v1" / "00.json").read_bytes(),
                vec_00,
            )
            self.assertFalse((out_dir / "single-step-65x02" / "65c02").exists())

            # --verify-only must now succeed.
            self.assertEqual(
                fetch_suites.main(
                    [
                        "--manifest",
                        str(manifest_path),
                        "--output-dir",
                        str(out_dir),
                        "--allow-local-urls",
                        "--verify-only",
                    ]
                ),
                0,
            )

            # Tampering with an extracted file must cause --verify-only to fail.
            (out_dir / "single-step-65x02" / "nes6502" / "v1" / "00.json").write_bytes(
                b"tampered"
            )
            self.assertEqual(
                fetch_suites.main(
                    [
                        "--manifest",
                        str(manifest_path),
                        "--output-dir",
                        str(out_dir),
                        "--allow-local-urls",
                        "--verify-only",
                    ]
                ),
                1,
            )

    def test_rejects_disallowed_license(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_str:
            tmp = Path(tmp_str)
            manifest_path = tmp / "bad-license.toml"
            manifest_path.write_text(
                f"""schema_version = 1
output_dir = "local/test-suites"
allowed_licenses = ["MIT"]

[[suites]]
id = "bad-suite"
system = "nes"
tier = 2
license = "Proprietary-Restricted"

[[suites.assets]]
id = "a"
kind = "file"
url = "https://example.com/test.bin"
dest = "nes/test.bin"
sha256 = "{_sha256_bytes(b'abc')}"
""",
                encoding="utf-8",
            )
            with self.assertRaises(fetch_suites.ManifestError):
                fetch_suites.load_and_validate_manifest(manifest_path, repo_root=tmp)

    def test_rejects_sha256_mismatch_without_writing_destination(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_str:
            tmp = Path(tmp_str)
            src = tmp / "payload.bin"
            src.write_bytes(b"actual payload bytes")
            wrong_sha = _sha256_bytes(b"different bytes")
            out_dir = tmp / "local" / "test-suites"
            manifest_path = tmp / "mismatch.toml"
            manifest_path.write_text(
                f"""schema_version = 1
output_dir = "local/test-suites"
allowed_licenses = ["MIT"]

[[suites]]
id = "mismatch-suite"
system = "nes"
tier = 2
license = "MIT"

[[suites.assets]]
id = "payload"
kind = "file"
url = "{src.as_uri()}"
dest = "nes/payload.bin"
sha256 = "{wrong_sha}"
""",
                encoding="utf-8",
            )
            rc = fetch_suites.main(
                [
                    "--manifest",
                    str(manifest_path),
                    "--output-dir",
                    str(out_dir),
                    "--allow-local-urls",
                ]
            )
            self.assertEqual(rc, 1)
            self.assertFalse((out_dir / "nes" / "payload.bin").exists())

    def test_rejects_unpinned_sentinel_in_fetch_and_verify_only(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_str:
            tmp = Path(tmp_str)
            out_dir = tmp / "local" / "test-suites"
            manifest_path = tmp / "unpinned.toml"
            manifest_path.write_text(
                """schema_version = 1
output_dir = "local/test-suites"
allowed_licenses = ["MIT"]

[[suites]]
id = "unpinned-suite"
system = "nes"
tier = 2
license = "MIT"

[[suites.assets]]
id = "pending"
kind = "file"
url = "https://example.com/file.bin"
dest = "nes/file.bin"
sha256 = "UNVERIFIED_PIN_REQUIRED"
""",
                encoding="utf-8",
            )
            self.assertEqual(
                fetch_suites.main(
                    ["--manifest", str(manifest_path), "--output-dir", str(out_dir), "--dry-run"]
                ),
                0,
            )
            self.assertEqual(
                fetch_suites.main(
                    ["--manifest", str(manifest_path), "--output-dir", str(out_dir), "--verify-only"]
                ),
                1,
            )
            self.assertEqual(
                fetch_suites.main(
                    ["--manifest", str(manifest_path), "--output-dir", str(out_dir)]
                ),
                1,
            )

    def test_rejects_path_traversal_in_manifest_and_zip_archive(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_str:
            tmp = Path(tmp_str)
            bad_manifest = tmp / "traversal.toml"
            bad_manifest.write_text(
                f"""schema_version = 1
output_dir = "local/test-suites"
allowed_licenses = ["MIT"]

[[suites]]
id = "escape"
system = "nes"
tier = 2
license = "MIT"

[[suites.assets]]
id = "evil"
kind = "file"
url = "https://example.com/evil.bin"
dest = "../outside.bin"
sha256 = "{_sha256_bytes(b'x')}"
""",
                encoding="utf-8",
            )
            with self.assertRaises(fetch_suites.ManifestError):
                fetch_suites.load_and_validate_manifest(bad_manifest, repo_root=tmp)

            # Zip-slip test
            zip_path = tmp / "slip.zip"
            with zipfile.ZipFile(zip_path, "w") as zf:
                zf.writestr("../../escape.txt", b"boom")
            with self.assertRaises(fetch_suites.FetchError):
                fetch_suites.safe_extract_archive(
                    zip_path,
                    archive_format="zip",
                    stage_dir=tmp / "stage",
                    strip_components=0,
                    extract_prefixes=[],
                    expected_files=[],
                )

    def test_fetch_zip_archive_strip_components_and_exact_file_prefixes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_str:
            tmp = Path(tmp_str)
            serve_dir = tmp / "upstream"
            serve_dir.mkdir()
            out_dir = tmp / "local" / "test-suites"

            cbios_zip = serve_dir / "cbios-0.38.zip"
            main_bytes = b"\xf3\xaf" + (b"\x00" * 30)
            sub_bytes = b"CD" + (b"\x01" * 30)
            with zipfile.ZipFile(cbios_zip, "w") as zf:
                zf.writestr("cbios-0.38/roms/cbios_main_msx2+.rom", main_bytes)
                zf.writestr("cbios-0.38/roms/cbios_sub_msx2+.rom", sub_bytes)
                zf.writestr("cbios-0.38/doc/cbios.txt", b"BSD-2-Clause")
                zf.writestr("cbios-0.38/configs/openMSX/roms/cbios_main_msx2+.rom", b"ignored")
            zip_sha = _sha256_bytes(cbios_zip.read_bytes())

            manifest_path = tmp / "fetch-cbios.toml"
            manifest_path.write_text(
                f"""# SPDX-License-Identifier: MIT
schema_version = 1
output_dir = "local/test-suites"
allowed_licenses = ["BSD-2-Clause"]

[[suites]]
id = "msx-cbios"
system = "msx"
tier = 2
license = "BSD-2-Clause"

[[suites.assets]]
id = "cbios-roms"
kind = "archive"
archive_format = "zip"
url = "{cbios_zip.as_uri()}"
dest = "msx/cbios"
strip_components = 2
extract_prefixes = ["cbios_main_msx2+.rom", "cbios_sub_msx2+.rom"]
expected_files = ["cbios_main_msx2+.rom", "cbios_sub_msx2+.rom"]
sha256 = "{zip_sha}"
""",
                encoding="utf-8",
            )

            self.assertEqual(
                fetch_suites.main(
                    [
                        "--manifest",
                        str(manifest_path),
                        "--output-dir",
                        str(out_dir),
                        "--allow-local-urls",
                    ]
                ),
                0,
            )
            self.assertEqual(
                (out_dir / "msx" / "cbios" / "cbios_main_msx2+.rom").read_bytes(),
                main_bytes,
            )
            self.assertEqual(
                (out_dir / "msx" / "cbios" / "cbios_sub_msx2+.rom").read_bytes(),
                sub_bytes,
            )
            self.assertFalse((out_dir / "msx" / "cbios" / "cbios.txt").exists())
            self.assertEqual(
                fetch_suites.main(
                    [
                        "--manifest",
                        str(manifest_path),
                        "--output-dir",
                        str(out_dir),
                        "--allow-local-urls",
                        "--verify-only",
                    ]
                ),
                0,
            )

    def test_archive_prefixes_and_keep_archive_false_extracted_sha256(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_str:
            tmp = Path(tmp_str)
            serve_dir = tmp / "upstream"
            serve_dir.mkdir()
            out_dir = tmp / "local" / "test-suites"

            bundle_zip = serve_dir / "multi-bundle.zip"
            rom_a = b"GB_TEST_A" + (b"\x00" * 24)
            rom_b = b"GB_TEST_B" + (b"\x01" * 24)
            with zipfile.ZipFile(bundle_zip, "w") as zf:
                zf.writestr("same-suite/dma/hdma.gb", rom_a)
                zf.writestr("same-suite/ppu/bgpi.gb", rom_b)
                zf.writestr("same-suite/extra.md", b"skip me")
                zf.writestr("other-suite/dma/hdma.gb", b"excluded third party")
            zip_sha = _sha256_bytes(bundle_zip.read_bytes())
            tree_sha = fetch_suites.compute_extracted_tree_sha256(
                {
                    "dma/hdma.gb": _sha256_bytes(rom_a),
                    "ppu/bgpi.gb": _sha256_bytes(rom_b),
                }
            )

            # keep_archive = false without extracted_sha256 must fail manifest validation.
            bad_manifest = tmp / "missing-tree-sha.toml"
            bad_manifest.write_text(
                f"""# SPDX-License-Identifier: MIT
schema_version = 1
output_dir = "local/test-suites"
allowed_licenses = ["MIT"]

[[suites]]
id = "gb-samesuite"
system = "gb"
tier = 2
license = "MIT"

[[suites.assets]]
id = "bundle"
kind = "archive"
archive_format = "zip"
url = "{bundle_zip.as_uri()}"
dest = "gb/samesuite"
archive_prefixes = ["same-suite/"]
strip_components = 1
extract_prefixes = ["dma/", "ppu/"]
keep_archive = false
sha256 = "{zip_sha}"
""",
                encoding="utf-8",
            )
            with self.assertRaises(fetch_suites.ManifestError):
                fetch_suites.load_and_validate_manifest(
                    bad_manifest, repo_root=tmp, allow_local_urls=True
                )

            manifest_path = tmp / "fetch-samesuite.toml"
            manifest_path.write_text(
                f"""# SPDX-License-Identifier: MIT
schema_version = 1
output_dir = "local/test-suites"
allowed_licenses = ["MIT"]

[[suites]]
id = "gb-samesuite"
system = "gb"
tier = 2
license = "MIT"

[[suites.assets]]
id = "bundle"
kind = "archive"
archive_format = "zip"
url = "{bundle_zip.as_uri()}"
dest = "gb/samesuite"
archive_prefixes = ["same-suite/"]
strip_components = 1
extract_prefixes = ["dma/", "ppu/"]
expected_files = ["dma/hdma.gb", "ppu/bgpi.gb"]
keep_archive = false
sha256 = "{zip_sha}"
extracted_sha256 = "{tree_sha}"
""",
                encoding="utf-8",
            )

            self.assertEqual(
                fetch_suites.main(
                    [
                        "--manifest",
                        str(manifest_path),
                        "--output-dir",
                        str(out_dir),
                        "--allow-local-urls",
                    ]
                ),
                0,
            )
            # Only the allowed subtree exists; source archive is not kept on disk.
            self.assertEqual((out_dir / "gb" / "samesuite" / "dma" / "hdma.gb").read_bytes(), rom_a)
            self.assertEqual((out_dir / "gb" / "samesuite" / "ppu" / "bgpi.gb").read_bytes(), rom_b)
            self.assertFalse((out_dir / "gb" / "samesuite" / "extra.md").exists())
            self.assertFalse((out_dir / ".archives" / "gb-samesuite" / "bundle.zip").exists())

            self.assertEqual(
                fetch_suites.main(
                    [
                        "--manifest",
                        str(manifest_path),
                        "--output-dir",
                        str(out_dir),
                        "--allow-local-urls",
                        "--verify-only",
                    ]
                ),
                0,
            )

            # Injecting an unexpected extra file must fail extracted_sha256 verification.
            rogue = out_dir / "gb" / "samesuite" / "rogue.gb"
            rogue.write_bytes(b"rogue")
            self.assertEqual(
                fetch_suites.main(
                    [
                        "--manifest",
                        str(manifest_path),
                        "--output-dir",
                        str(out_dir),
                        "--allow-local-urls",
                        "--verify-only",
                    ]
                ),
                1,
            )
            rogue.unlink()

            # Tampering with both a file and the stamp must still fail extracted_sha256 verification.
            tampered = b"TAMPERED"
            (out_dir / "gb" / "samesuite" / "dma" / "hdma.gb").write_bytes(tampered)
            stamp_path = out_dir / "gb" / "samesuite" / fetch_suites.ARCHIVE_STAMP_FILENAME
            stamp = json.loads(stamp_path.read_text(encoding="utf-8"))
            stamp["files"]["dma/hdma.gb"] = _sha256_bytes(tampered)
            stamp_path.write_text(json.dumps(stamp), encoding="utf-8")
            self.assertEqual(
                fetch_suites.main(
                    [
                        "--manifest",
                        str(manifest_path),
                        "--output-dir",
                        str(out_dir),
                        "--allow-local-urls",
                        "--verify-only",
                    ]
                ),
                1,
            )


if __name__ == "__main__":
    unittest.main()
