#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Offline unit tests for tools/test-fetch/fetch-suites.py using local fixtures."""

from __future__ import annotations

import hashlib
import importlib.util
import io
import json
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

        # Verify expected Phase 1 NES, Phase 2 MSX, and Phase 5 PSP suites are declared.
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


if __name__ == "__main__":
    unittest.main()
