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
        for suite in manifest["suites"]:
            for asset in suite["assets"]:
                self.assertTrue(
                    fetch_suites.is_valid_sha256(asset["sha256"]),
                    f"Asset {suite['id']}/{asset['id']} is missing a verified SHA-256 pin",
                )
                all_dests.add(asset["dest"])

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


if __name__ == "__main__":
    unittest.main()
