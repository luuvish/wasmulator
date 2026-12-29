#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Manifest-driven open-source test asset fetcher and SHA-256 verifier for wasmulator.

Uses strictly Python 3.11+ standard library modules (zero external dependencies).
Downloads permissively licensed test vectors and hardware test ROMs into
git-ignored `local/test-suites/`, verifying exact SHA-256 checksums before moving
any downloaded bytes into place.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import hmac
import json
import os
import re
import shutil
import stat
import sys
import tarfile
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
import zipfile
import zlib
from pathlib import Path, PurePosixPath
from typing import Any

try:
    import tomllib as _tomllib
except ModuleNotFoundError:  # Python 3.9 / 3.10 fallback (zero external deps)
    _tomllib = None


def _strip_toml_comment(line: str) -> str:
    in_str = False
    escaped = False
    for idx, ch in enumerate(line):
        if escaped:
            escaped = False
            continue
        if ch == "\\" and in_str:
            escaped = True
            continue
        if ch == '"':
            in_str = not in_str
            continue
        if ch == "#" and not in_str:
            return line[:idx]
    return line


def _parse_toml_scalar(raw: str) -> Any:
    val = raw.strip()
    if val.startswith('"') and val.endswith('"') and len(val) >= 2:
        return json.loads(val)
    if val == "true":
        return True
    if val == "false":
        return False
    if re.fullmatch(r"-?(?:0x[0-9a-fA-F_]+|[0-9][0-9_]*)", val):
        return int(val.replace("_", ""), 0)
    if val.startswith("[") and val.endswith("]"):
        inner = val[1:-1].strip()
        if not inner:
            return []
        items: list[Any] = []
        buf: list[str] = []
        in_str = False
        escaped = False
        for ch in inner:
            if escaped:
                buf.append(ch)
                escaped = False
            elif ch == "\\" and in_str:
                buf.append(ch)
                escaped = True
            elif ch == '"':
                in_str = not in_str
                buf.append(ch)
            elif ch == "," and not in_str:
                token = "".join(buf).strip()
                if token:
                    items.append(_parse_toml_scalar(token))
                buf = []
            else:
                buf.append(ch)
        tail = "".join(buf).strip()
        if tail:
            items.append(_parse_toml_scalar(tail))
        return items
    raise ManifestError(f"Unsupported TOML value in fallback parser: {raw!r}")


def _loads_toml_fallback(text: str) -> dict[str, Any]:
    root: dict[str, Any] = {}
    current: dict[str, Any] = root
    lines = text.splitlines()
    idx = 0
    while idx < len(lines):
        line = _strip_toml_comment(lines[idx]).strip()
        idx += 1
        if not line:
            continue
        if line.startswith("[[") and line.endswith("]]"):
            keys = [k.strip() for k in line[2:-2].split(".")]
            target: dict[str, Any] = root
            for key in keys[:-1]:
                node = target.setdefault(key, {})
                if isinstance(node, list):
                    node = node[-1]
                target = node
            arr = target.setdefault(keys[-1], [])
            if not isinstance(arr, list):
                raise ManifestError(f"Expected array table at {line!r}")
            entry: dict[str, Any] = {}
            arr.append(entry)
            current = entry
            continue
        if line.startswith("[") and line.endswith("]"):
            keys = [k.strip() for k in line[1:-1].split(".")]
            target = root
            for key in keys:
                node = target.setdefault(key, {})
                if isinstance(node, list):
                    node = node[-1]
                target = node
            current = target
            continue
        if "=" not in line:
            raise ManifestError(f"Invalid TOML line: {line!r}")
        key_raw, val_raw = line.split("=", 1)
        key = key_raw.strip()
        val_buf = val_raw.strip()
        if val_buf.startswith("[") and not val_buf.endswith("]"):
            while idx < len(lines):
                chunk = _strip_toml_comment(lines[idx]).strip()
                idx += 1
                if chunk:
                    val_buf += " " + chunk
                    if chunk.endswith("]"):
                        break
        current[key] = _parse_toml_scalar(val_buf)
    return root


def loads_toml(text: str) -> dict[str, Any]:
    if _tomllib is not None:
        try:
            return _tomllib.loads(text)
        except _tomllib.TOMLDecodeError as exc:
            raise ManifestError(f"Invalid TOML: {exc}") from exc
    return _loads_toml_fallback(text)

# Hardcoded permissive license allowlist enforced unconditionally before any I/O.
ALLOWED_LICENSES: frozenset[str] = frozenset(
    {
        "MIT",
        "BSD-2-Clause",
        "BSD-3-Clause",
        "Zlib",
        "CC0-1.0",
        "Unlicense",
        "Public-Domain",
    }
)

SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
UNVERIFIED_SENTINEL = "UNVERIFIED_PIN_REQUIRED"
ARCHIVE_STAMP_FILENAME = ".wasmulator-verified.json"
CHUNK_SIZE = 64 * 1024
RETRYABLE_HTTP_CODES = frozenset({408, 429, 500, 502, 503, 504})
LOCAL_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})


class ManifestError(ValueError):
    """Raised when the manifest fails schema, license, or path validation."""


class FetchError(RuntimeError):
    """Raised when downloading, verifying, or extracting an asset fails."""


def default_repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def is_valid_sha256(value: str) -> bool:
    return isinstance(value, str) and bool(SHA256_RE.match(value))


def validate_relative_subpath(raw: str, label: str) -> PurePosixPath:
    if not isinstance(raw, str) or not raw.strip():
        raise ManifestError(f"{label} must be a non-empty relative path string")
    if "\\" in raw:
        raise ManifestError(f"{label} must use POSIX forward slashes: {raw!r}")
    path = PurePosixPath(raw)
    if path.is_absolute():
        raise ManifestError(f"{label} must not be absolute: {raw!r}")
    if any(part in ("", ".", "..") for part in path.parts):
        raise ManifestError(f"{label} contains unsafe path component: {raw!r}")
    return path


def resolve_confined(root: Path, rel: PurePosixPath, label: str) -> Path:
    resolved_root = root.resolve()
    target = (resolved_root / Path(*rel.parts)).resolve()
    try:
        target.relative_to(resolved_root)
    except ValueError as exc:
        raise ManifestError(f"{label} escapes output root {resolved_root}: {rel}") from exc
    return target


def validate_url(url: str, *, allow_local_urls: bool, label: str) -> None:
    if not isinstance(url, str) or not url.strip():
        raise ManifestError(f"{label} must be a non-empty URL")
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme == "https":
        if not parsed.netloc:
            raise ManifestError(f"{label} missing host in https URL: {url!r}")
        return
    if allow_local_urls:
        if parsed.scheme == "file" and parsed.path:
            return
        if parsed.scheme == "http" and parsed.hostname in LOCAL_HOSTS:
            return
    raise ManifestError(
        f"{label} uses disallowed URL scheme/host {url!r} (only https:// is permitted)"
    )


def load_and_validate_manifest(
    manifest_path: Path,
    *,
    repo_root: Path,
    output_dir_override: Path | None = None,
    allow_local_urls: bool = False,
) -> tuple[dict[str, Any], Path]:
    if not manifest_path.is_file():
        raise ManifestError(f"Manifest file not found: {manifest_path}")
    data = loads_toml(manifest_path.read_text(encoding="utf-8"))

    if data.get("schema_version") != 1:
        raise ManifestError(f"Unsupported schema_version: {data.get('schema_version')!r}")

    raw_allowed = data.get("allowed_licenses")
    if not isinstance(raw_allowed, list) or not raw_allowed:
        raise ManifestError("Manifest must declare a non-empty allowed_licenses list")
    manifest_allowed: set[str] = set()
    for lic in raw_allowed:
        if not isinstance(lic, str) or lic not in ALLOWED_LICENSES:
            raise ManifestError(
                f"Disallowed license {lic!r} in manifest allowed_licenses; "
                f"permitted: {sorted(ALLOWED_LICENSES)}"
            )
        manifest_allowed.add(lic)

    if output_dir_override is not None:
        output_root = output_dir_override.resolve()
    else:
        rel_out = validate_relative_subpath(data.get("output_dir", ""), "output_dir")
        if rel_out.parts[0] != "local":
            raise ManifestError(
                f"Manifest output_dir must be inside git-ignored 'local/', got: {rel_out}"
            )
        output_root = resolve_confined(repo_root, rel_out, "output_dir")

    suites = data.get("suites")
    if not isinstance(suites, list) or not suites:
        raise ManifestError("Manifest must contain at least one [[suites]] entry")

    seen_suite_ids: set[str] = set()
    seen_dests: set[str] = set()
    for suite in suites:
        if not isinstance(suite, dict):
            raise ManifestError("Each [[suites]] entry must be a TOML table")
        suite_id = suite.get("id")
        if not isinstance(suite_id, str) or not suite_id.strip():
            raise ManifestError("Each suite must define a non-empty string 'id'")
        if suite_id in seen_suite_ids:
            raise ManifestError(f"Duplicate suite id: {suite_id!r}")
        seen_suite_ids.add(suite_id)

        suite_license = suite.get("license")
        if not isinstance(suite_license, str) or suite_license not in manifest_allowed:
            raise ManifestError(
                f"Suite {suite_id!r} has disallowed or missing license {suite_license!r}; "
                f"allowed: {sorted(manifest_allowed)}"
            )

        assets = suite.get("assets")
        if not isinstance(assets, list) or not assets:
            raise ManifestError(f"Suite {suite_id!r} must contain at least one asset")

        seen_asset_ids: set[str] = set()
        for asset in assets:
            if not isinstance(asset, dict):
                raise ManifestError(f"Suite {suite_id!r} contains non-table asset entry")
            asset_id = asset.get("id")
            if not isinstance(asset_id, str) or not asset_id.strip():
                raise ManifestError(f"Suite {suite_id!r} has asset with missing id")
            if asset_id in seen_asset_ids:
                raise ManifestError(f"Duplicate asset id {asset_id!r} in suite {suite_id!r}")
            seen_asset_ids.add(asset_id)

            effective_license = asset.get("license", suite_license)
            if effective_license not in manifest_allowed or effective_license not in ALLOWED_LICENSES:
                raise ManifestError(
                    f"Asset {suite_id}/{asset_id} has disallowed license {effective_license!r}"
                )

            kind = asset.get("kind", "file")
            if kind not in ("file", "archive"):
                raise ManifestError(f"Asset {suite_id}/{asset_id} has invalid kind {kind!r}")

            validate_url(
                asset.get("url", ""),
                allow_local_urls=allow_local_urls,
                label=f"{suite_id}/{asset_id}.url",
            )
            rel_dest = validate_relative_subpath(
                asset.get("dest", ""), f"{suite_id}/{asset_id}.dest"
            )
            resolve_confined(output_root, rel_dest, f"{suite_id}/{asset_id}.dest")
            dest_key = rel_dest.as_posix()
            if dest_key in seen_dests:
                raise ManifestError(f"Duplicate destination path {dest_key!r} in manifest")
            seen_dests.add(dest_key)

            sha = asset.get("sha256")
            if not isinstance(sha, str) or not sha.strip():
                raise ManifestError(f"Asset {suite_id}/{asset_id} missing 'sha256' field")
            if sha != UNVERIFIED_SENTINEL and not is_valid_sha256(sha):
                raise ManifestError(
                    f"Asset {suite_id}/{asset_id} has invalid sha256 {sha!r} "
                    f"(expected 64 lowercase hex chars or {UNVERIFIED_SENTINEL!r})"
                )

            if kind == "archive":
                fmt = asset.get("archive_format")
                if fmt not in ("tar.gz", "zip"):
                    raise ManifestError(
                        f"Archive asset {suite_id}/{asset_id} must set archive_format "
                        f"to 'tar.gz' or 'zip', got {fmt!r}"
                    )
                strip_n = asset.get("strip_components", 0)
                if not isinstance(strip_n, int) or isinstance(strip_n, bool) or strip_n < 0:
                    raise ManifestError(
                        f"Archive asset {suite_id}/{asset_id} has invalid strip_components {strip_n!r}"
                    )
                for prefix in asset.get("archive_prefixes", []):
                    validate_relative_subpath(
                        prefix.rstrip("/"), f"{suite_id}/{asset_id}.archive_prefixes"
                    )
                for prefix in asset.get("extract_prefixes", []):
                    validate_relative_subpath(
                        prefix.rstrip("/"), f"{suite_id}/{asset_id}.extract_prefixes"
                    )
                for expected in asset.get("expected_files", []):
                    validate_relative_subpath(expected, f"{suite_id}/{asset_id}.expected_files")
                keep_archive = asset.get("keep_archive", True)
                if not isinstance(keep_archive, bool):
                    raise ManifestError(
                        f"Archive asset {suite_id}/{asset_id} has non-boolean keep_archive {keep_archive!r}"
                    )
                extracted_sha = asset.get("extracted_sha256")
                if extracted_sha is not None:
                    if not isinstance(extracted_sha, str) or (
                        extracted_sha != UNVERIFIED_SENTINEL and not is_valid_sha256(extracted_sha)
                    ):
                        raise ManifestError(
                            f"Archive asset {suite_id}/{asset_id} has invalid extracted_sha256 "
                            f"{extracted_sha!r} (expected 64 lowercase hex chars or {UNVERIFIED_SENTINEL!r})"
                        )
                elif not keep_archive:
                    raise ManifestError(
                        f"Archive asset {suite_id}/{asset_id} sets keep_archive = false and "
                        f"must also pin 'extracted_sha256' for tamper-evident verification"
                    )

    return data, output_root


def filter_suites(
    manifest: dict[str, Any],
    *,
    suite_names: list[str] | None,
    system: str | None,
    tier: int | None,
) -> list[dict[str, Any]]:
    suites = list(manifest["suites"])
    if suite_names:
        requested: list[str] = []
        for item in suite_names:
            requested.extend(part.strip() for part in item.split(",") if part.strip())
        known = {s["id"] for s in suites}
        unknown = [name for name in requested if name not in known]
        if unknown:
            raise ManifestError(
                f"Unknown suite(s): {', '.join(unknown)}. Available: {', '.join(sorted(known))}"
            )
        req_set = set(requested)
        suites = [s for s in suites if s["id"] in req_set]
    if system:
        suites = [s for s in suites if s.get("system") == system]
    if tier is not None:
        suites = [s for s in suites if s.get("tier") == tier]
    return suites


def sha256_file(path: Path) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(CHUNK_SIZE)
            if not chunk:
                break
            hasher.update(chunk)
    return hasher.hexdigest()


def cached_archive_path(output_root: Path, suite_id: str, asset: dict[str, Any]) -> Path:
    fmt = asset["archive_format"]
    return output_root / ".archives" / suite_id / f"{asset['id']}.{fmt}"


def compute_extracted_tree_sha256(files_map: dict[str, str]) -> str:
    hasher = hashlib.sha256()
    for rel_path in sorted(files_map):
        hasher.update(f"{rel_path}\0{files_map[rel_path]}\n".encode("utf-8"))
    return hasher.hexdigest()


def verify_asset_on_disk(
    suite_id: str,
    asset: dict[str, Any],
    output_root: Path,
) -> tuple[bool, str]:
    expected_sha = asset["sha256"]
    if not is_valid_sha256(expected_sha):
        return (
            False,
            f"unpinned checksum ({expected_sha}); run with --print-sha256 and pin exact SHA-256",
        )

    rel_dest = PurePosixPath(asset["dest"])
    dest_path = resolve_confined(output_root, rel_dest, f"{suite_id}/{asset['id']}.dest")
    kind = asset.get("kind", "file")

    if kind == "file":
        if not dest_path.is_file():
            return False, f"missing file {dest_path}"
        actual = sha256_file(dest_path)
        if not hmac.compare_digest(actual, expected_sha):
            return False, f"SHA-256 mismatch for {dest_path}: expected {expected_sha}, got {actual}"
        return True, f"verified file {rel_dest} ({actual[:12]}...)"

    # kind == "archive"
    keep_archive = asset.get("keep_archive", True)
    expected_tree_sha = asset.get("extracted_sha256")
    if expected_tree_sha is not None and not is_valid_sha256(expected_tree_sha):
        return (
            False,
            f"unpinned extracted_sha256 ({expected_tree_sha}); pin exact 64-hex SHA-256",
        )

    actual_archive_sha = expected_sha
    if keep_archive:
        archive_file = cached_archive_path(output_root, suite_id, asset)
        if not archive_file.is_file():
            return False, f"missing cached verified archive {archive_file}"
        actual_archive_sha = sha256_file(archive_file)
        if not hmac.compare_digest(actual_archive_sha, expected_sha):
            return (
                False,
                f"archive SHA-256 mismatch for {archive_file}: "
                f"expected {expected_sha}, got {actual_archive_sha}",
            )

    if not dest_path.is_dir():
        return False, f"missing extracted directory {dest_path}"
    stamp_path = dest_path / ARCHIVE_STAMP_FILENAME
    if not stamp_path.is_file():
        return False, f"missing verification stamp {stamp_path}"

    try:
        stamp = json.loads(stamp_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return False, f"corrupt verification stamp {stamp_path}: {exc}"

    if stamp.get("archive_sha256") != expected_sha:
        return False, f"verification stamp archive_sha256 mismatch in {stamp_path}"

    files_map = stamp.get("files")
    if not isinstance(files_map, dict) or not files_map:
        return False, f"verification stamp contains no verified files in {stamp_path}"

    for rel_str, file_sha in files_map.items():
        rel_member = validate_relative_subpath(rel_str, f"{suite_id}/{asset['id']} stamp member")
        member_path = resolve_confined(dest_path, rel_member, f"{suite_id}/{asset['id']} member")
        if not member_path.is_file():
            return False, f"missing extracted file {member_path}"
        actual_file_sha = sha256_file(member_path)
        if not hmac.compare_digest(actual_file_sha, file_sha):
            return (
                False,
                f"extracted file tampered ({member_path}): expected {file_sha}, got {actual_file_sha}",
            )

    if expected_tree_sha is not None:
        disk_files: dict[str, str] = {}
        for item in dest_path.rglob("*"):
            if item.is_symlink():
                return False, f"unexpected symlink in extracted directory: {item}"
            if item.is_file():
                rel_posix = PurePosixPath(*item.relative_to(dest_path).parts).as_posix()
                if rel_posix == ARCHIVE_STAMP_FILENAME:
                    continue
                disk_files[rel_posix] = sha256_file(item)
        actual_tree_sha = compute_extracted_tree_sha256(disk_files)
        if not hmac.compare_digest(actual_tree_sha, expected_tree_sha):
            return (
                False,
                f"extracted tree SHA-256 mismatch for {dest_path}: "
                f"expected {expected_tree_sha}, got {actual_tree_sha}",
            )

    for expected_rel in asset.get("expected_files", []):
        if expected_rel not in files_map:
            return False, f"expected file {expected_rel!r} missing from verified extraction"

    digest_label = (
        f"tree={expected_tree_sha[:12]}..."
        if not keep_archive and expected_tree_sha is not None
        else f"{actual_archive_sha[:12]}..."
    )
    return True, f"verified archive {rel_dest} ({len(files_map)} files, {digest_label})"


def download_to_path(
    url: str,
    target_path: Path,
    *,
    timeout: int,
    retries: int,
    allow_local_urls: bool,
) -> tuple[str, int]:
    validate_url(url, allow_local_urls=allow_local_urls, label="download url")
    parsed = urllib.parse.urlparse(url)
    last_err: Exception | None = None

    for attempt in range(1, retries + 1):
        try:
            if parsed.scheme == "file":
                req: Any = url
            else:
                headers = {
                    "User-Agent": "wasmulator-test-fetch/1.0 (+https://github.com/wasmulator)"
                }
                if not parsed.path.lower().endswith((".gz", ".tgz", ".zip")):
                    headers["Accept-Encoding"] = "gzip"
                req = urllib.request.Request(url, headers=headers)
            hasher = hashlib.sha256()
            total_bytes = 0
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                content_encoding = ""
                if hasattr(resp, "headers") and resp.headers is not None:
                    content_encoding = (resp.headers.get("Content-Encoding") or "").strip().lower()
                decompressor = (
                    zlib.decompressobj(16 + zlib.MAX_WBITS) if content_encoding == "gzip" else None
                )
                with target_path.open("wb") as out:
                    while True:
                        chunk = resp.read(CHUNK_SIZE)
                        if not chunk:
                            break
                        data = decompressor.decompress(chunk) if decompressor is not None else chunk
                        if data:
                            out.write(data)
                            hasher.update(data)
                            total_bytes += len(data)
                    if decompressor is not None:
                        tail = decompressor.flush()
                        if tail:
                            out.write(tail)
                            hasher.update(tail)
                            total_bytes += len(tail)
            return hasher.hexdigest(), total_bytes
        except urllib.error.HTTPError as exc:
            last_err = exc
            if exc.code not in RETRYABLE_HTTP_CODES or attempt == retries:
                break
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            last_err = exc
            if attempt == retries:
                break
        backoff = min(0.5 * (2 ** (attempt - 1)), 8.0)
        time.sleep(backoff)

    raise FetchError(f"Failed downloading {url}: {last_err}")


def _normalize_archive_member(
    raw_name: str,
    *,
    strip_components: int,
    extract_prefixes: list[str],
    archive_prefixes: list[str] | None = None,
) -> PurePosixPath | None:
    cleaned = raw_name.replace("\\", "/")
    if cleaned.startswith("/") or re.match(r"^[A-Za-z]:", cleaned):
        raise FetchError(f"Unsafe absolute path in archive: {raw_name!r}")
    parts = [p for p in cleaned.split("/") if p not in ("", ".")]
    if any(p == ".." for p in parts):
        raise FetchError(f"Path traversal detected in archive member: {raw_name!r}")
    if archive_prefixes:
        raw_posix = PurePosixPath(*parts).as_posix() if parts else ""
        matched_raw = False
        for prefix in archive_prefixes:
            norm_prefix = prefix.rstrip("/")
            if raw_posix == norm_prefix or raw_posix.startswith(norm_prefix + "/"):
                matched_raw = True
                break
        if not matched_raw:
            return None
    if len(parts) <= strip_components:
        return None
    stripped = PurePosixPath(*parts[strip_components:])
    if extract_prefixes:
        rel_str = stripped.as_posix()
        matched = False
        for prefix in extract_prefixes:
            norm_prefix = prefix.rstrip("/")
            if rel_str == norm_prefix or rel_str.startswith(norm_prefix + "/"):
                matched = True
                break
        if not matched:
            return None
    return stripped


def safe_extract_archive(
    archive_path: Path,
    *,
    archive_format: str,
    stage_dir: Path,
    strip_components: int,
    extract_prefixes: list[str],
    expected_files: list[str],
    archive_prefixes: list[str] | None = None,
) -> dict[str, str]:
    extracted_hashes: dict[str, str] = {}
    stage_dir.mkdir(parents=True, exist_ok=True)

    if archive_format == "tar.gz":
        with tarfile.open(archive_path, "r:gz") as tf:
            for member in tf.getmembers():
                if member.issym() or member.islnk() or member.isdev() or member.isfifo():
                    raise FetchError(f"Unsafe special archive entry rejected: {member.name!r}")
                if member.isdir():
                    # Still validate member path against traversal.
                    _normalize_archive_member(
                        member.name,
                        strip_components=strip_components,
                        extract_prefixes=[],
                    )
                    continue
                if not member.isreg():
                    raise FetchError(f"Unsupported tar entry type rejected: {member.name!r}")

                rel = _normalize_archive_member(
                    member.name,
                    strip_components=strip_components,
                    extract_prefixes=extract_prefixes,
                    archive_prefixes=archive_prefixes,
                )
                if rel is None:
                    continue

                out_file = resolve_confined(stage_dir, rel, f"archive member {member.name}")
                out_file.parent.mkdir(parents=True, exist_ok=True)
                stream = tf.extractfile(member)
                if stream is None:
                    raise FetchError(f"Failed reading archive member stream: {member.name!r}")
                hasher = hashlib.sha256()
                with stream, out_file.open("wb") as handle:
                    while True:
                        chunk = stream.read(CHUNK_SIZE)
                        if not chunk:
                            break
                        handle.write(chunk)
                        hasher.update(chunk)
                extracted_hashes[rel.as_posix()] = hasher.hexdigest()

    elif archive_format == "zip":
        with zipfile.ZipFile(archive_path, "r") as zf:
            for info in zf.infolist():
                unix_mode = (info.external_attr >> 16) & 0o170000
                if unix_mode == stat.S_IFLNK:
                    raise FetchError(f"Unsafe symlink in zip archive rejected: {info.filename!r}")
                if info.is_dir():
                    _normalize_archive_member(
                        info.filename,
                        strip_components=strip_components,
                        extract_prefixes=[],
                    )
                    continue

                rel = _normalize_archive_member(
                    info.filename,
                    strip_components=strip_components,
                    extract_prefixes=extract_prefixes,
                    archive_prefixes=archive_prefixes,
                )
                if rel is None:
                    continue

                out_file = resolve_confined(stage_dir, rel, f"zip member {info.filename}")
                out_file.parent.mkdir(parents=True, exist_ok=True)
                hasher = hashlib.sha256()
                with zf.open(info, "r") as stream, out_file.open("wb") as handle:
                    while True:
                        chunk = stream.read(CHUNK_SIZE)
                        if not chunk:
                            break
                        handle.write(chunk)
                        hasher.update(chunk)
                extracted_hashes[rel.as_posix()] = hasher.hexdigest()
    else:
        raise FetchError(f"Unsupported archive format: {archive_format!r}")

    if not extracted_hashes:
        raise FetchError(
            f"Archive {archive_path.name} yielded zero extracted files "
            f"(archive_prefixes={archive_prefixes!r}, extract_prefixes={extract_prefixes!r})"
        )

    for expected_rel in expected_files:
        if expected_rel not in extracted_hashes:
            raise FetchError(
                f"Expected file {expected_rel!r} was not found in extracted archive {archive_path.name}"
            )

    return extracted_hashes


def atomic_swap_directory(stage_dir: Path, dest_dir: Path) -> None:
    dest_dir.parent.mkdir(parents=True, exist_ok=True)
    backup_dir: Path | None = None
    if dest_dir.exists():
        backup_dir = dest_dir.parent / f".{dest_dir.name}.backup-{os.getpid()}"
        if backup_dir.exists():
            shutil.rmtree(backup_dir)
        os.replace(dest_dir, backup_dir)
    try:
        os.replace(stage_dir, dest_dir)
    except Exception:
        if backup_dir is not None and backup_dir.exists() and not dest_dir.exists():
            os.replace(backup_dir, dest_dir)
        raise
    else:
        if backup_dir is not None and backup_dir.exists():
            shutil.rmtree(backup_dir)


def fetch_and_verify_asset(
    suite: dict[str, Any],
    asset: dict[str, Any],
    *,
    output_root: Path,
    timeout: int,
    retries: int,
    allow_local_urls: bool,
) -> str:
    suite_id = suite["id"]
    asset_id = asset["id"]
    expected_sha = asset["sha256"]

    if not is_valid_sha256(expected_sha):
        raise FetchError(
            f"Asset {suite_id}/{asset_id} does not have a pinned 64-hex SHA-256 "
            f"(current value: {expected_sha!r}). Refusing to install unverified bytes. "
            f"Run with --print-sha256 to inspect upstream checksums and pin them in the manifest."
        )

    ok, detail = verify_asset_on_disk(suite_id, asset, output_root)
    if ok:
        return f"[cached] {suite_id}/{asset_id}: {detail}"

    rel_dest = PurePosixPath(asset["dest"])
    dest_path = resolve_confined(output_root, rel_dest, f"{suite_id}/{asset_id}.dest")
    kind = asset.get("kind", "file")

    staging_root = output_root / ".staging"
    staging_root.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(dir=staging_root, prefix=f"{suite_id}-{asset_id}-") as tmp_str:
        tmp_dir = Path(tmp_str)
        download_tmp = tmp_dir / "payload.download"

        actual_sha, size_bytes = download_to_path(
            asset["url"],
            download_tmp,
            timeout=timeout,
            retries=retries,
            allow_local_urls=allow_local_urls,
        )

        if not hmac.compare_digest(actual_sha, expected_sha):
            raise FetchError(
                f"SHA-256 mismatch for {suite_id}/{asset_id} ({asset['url']}):\n"
                f"  expected: {expected_sha}\n"
                f"  actual:   {actual_sha}\n"
                f"Downloaded temporary file was discarded without modifying {dest_path}."
            )

        if kind == "file":
            dest_path.parent.mkdir(parents=True, exist_ok=True)
            os.replace(download_tmp, dest_path)
            return (
                f"[fetched] {suite_id}/{asset_id} -> {rel_dest} "
                f"({size_bytes} bytes, sha256={actual_sha[:12]}...)"
            )

        # kind == "archive"
        expected_tree_sha = asset.get("extracted_sha256")
        if expected_tree_sha is not None and not is_valid_sha256(expected_tree_sha):
            raise FetchError(
                f"Asset {suite_id}/{asset_id} does not have a pinned 64-hex extracted_sha256 "
                f"(current value: {expected_tree_sha!r})."
            )
        extract_stage = tmp_dir / "extracted"
        extracted_hashes = safe_extract_archive(
            download_tmp,
            archive_format=asset["archive_format"],
            stage_dir=extract_stage,
            strip_components=asset.get("strip_components", 0),
            extract_prefixes=asset.get("extract_prefixes", []),
            expected_files=asset.get("expected_files", []),
            archive_prefixes=asset.get("archive_prefixes", []),
        )
        actual_tree_sha = compute_extracted_tree_sha256(extracted_hashes)
        if expected_tree_sha is not None and not hmac.compare_digest(
            actual_tree_sha, expected_tree_sha
        ):
            raise FetchError(
                f"extracted_sha256 mismatch for {suite_id}/{asset_id}:\n"
                f"  expected: {expected_tree_sha}\n"
                f"  actual:   {actual_tree_sha}\n"
                f"Staged extraction was discarded without modifying {dest_path}."
            )
        stamp_payload = {
            "schema_version": 1,
            "suite": suite_id,
            "asset": asset_id,
            "archive_sha256": actual_sha,
            "extracted_sha256": actual_tree_sha,
            "files": dict(sorted(extracted_hashes.items())),
        }
        (extract_stage / ARCHIVE_STAMP_FILENAME).write_text(
            json.dumps(stamp_payload, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )

        archive_cache = cached_archive_path(output_root, suite_id, asset)
        if asset.get("keep_archive", True):
            archive_cache.parent.mkdir(parents=True, exist_ok=True)
            os.replace(download_tmp, archive_cache)
        elif archive_cache.exists():
            archive_cache.unlink()
        atomic_swap_directory(extract_stage, dest_path)
        return (
            f"[extracted] {suite_id}/{asset_id} -> {rel_dest} "
            f"({len(extracted_hashes)} files, archive {size_bytes} bytes, sha256={actual_sha[:12]}...)"
        )


def print_upstream_sha256(
    suites: list[dict[str, Any]],
    *,
    timeout: int,
    retries: int,
    allow_local_urls: bool,
    jobs: int = 8,
) -> int:
    tasks = [(suite, asset) for suite in suites for asset in suite["assets"]]
    failures = 0

    def _probe(item: tuple[dict[str, Any], dict[str, Any]]) -> tuple[str, str | None, str | None]:
        suite, asset = item
        label = f"{suite['id']}/{asset['id']}"
        with tempfile.TemporaryDirectory(prefix="wasmulator-pin-") as tmp_str:
            tmp_file = Path(tmp_str) / "probe.bin"
            try:
                digest, size_bytes = download_to_path(
                    asset["url"],
                    tmp_file,
                    timeout=timeout,
                    retries=retries,
                    allow_local_urls=allow_local_urls,
                )
                return (
                    label,
                    f"{label}  sha256={digest}  bytes={size_bytes}  url={asset['url']}",
                    None,
                )
            except FetchError as exc:
                return label, None, str(exc)

    workers = max(1, min(jobs, len(tasks)))
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        for label, line, err in pool.map(_probe, tasks):
            if err is not None:
                failures += 1
                print(f"[ERROR] {label}: {err}", file=sys.stderr, flush=True)
            else:
                print(line, flush=True)
    return 1 if failures else 0


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Fetch and SHA-256 verify permissively licensed test suites into local/test-suites/."
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=None,
        help="Path to fetch-suites.toml (default: <repo>/tests/fetch-suites.toml)",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Override output directory (default: output_dir from manifest under repo root)",
    )
    parser.add_argument(
        "--suite",
        action="append",
        dest="suites",
        help="Filter by suite id (repeatable or comma-separated)",
    )
    parser.add_argument(
        "--system",
        type=str,
        default=None,
        help="Filter suites by system id (e.g. nes, msx, snes, nds, psp)",
    )
    parser.add_argument(
        "--tier",
        type=int,
        choices=(1, 2, 3),
        default=None,
        help="Filter suites by verification tier (1=CPU vectors, 2=open ROMs)",
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--verify-only",
        action="store_true",
        help="Verify existing files on disk against pinned SHA-256 without network access",
    )
    mode.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate manifest schema, licenses, and paths and print planned actions without I/O",
    )
    mode.add_argument(
        "--list",
        action="store_true",
        help="List suites defined in the manifest with license and pin status",
    )
    mode.add_argument(
        "--print-sha256",
        action="store_true",
        help="Maintainer helper: fetch upstream URLs into temp dir and print exact SHA-256 digests",
    )
    parser.add_argument(
        "--timeout",
        type=int,
        default=60,
        help="HTTP request timeout in seconds (default: 60)",
    )
    parser.add_argument(
        "--retries",
        type=int,
        default=3,
        help="Download retry attempts on transient errors (default: 3)",
    )
    parser.add_argument(
        "--jobs",
        type=int,
        default=8,
        help="Concurrent download workers (default: 8)",
    )
    parser.add_argument(
        "--allow-local-urls",
        action="store_true",
        help="Allow file:// and http://127.0.0.1 URLs for offline local fixture testing",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    repo_root = default_repo_root()
    manifest_path = args.manifest or (repo_root / "tests" / "fetch-suites.toml")

    try:
        manifest, output_root = load_and_validate_manifest(
            manifest_path,
            repo_root=repo_root,
            output_dir_override=args.output_dir,
            allow_local_urls=args.allow_local_urls,
        )
        selected = filter_suites(
            manifest,
            suite_names=args.suites,
            system=args.system,
            tier=args.tier,
        )
    except ManifestError as exc:
        print(f"[MANIFEST ERROR] {exc}", file=sys.stderr)
        return 2

    if not selected:
        print("[ERROR] No suites matched the requested filters.", file=sys.stderr)
        return 2

    if args.list:
        for suite in selected:
            total = len(suite["assets"])
            pinned = sum(1 for a in suite["assets"] if is_valid_sha256(a["sha256"]))
            print(
                f"{suite['id']:24s} system={suite.get('system', '-'):5s} "
                f"tier={suite.get('tier', '-')} license={suite['license']:14s} "
                f"assets={total:2d} pinned={pinned}/{total}"
            )
        return 0

    if args.dry_run:
        print(f"[dry-run] Manifest valid: {manifest_path}")
        print(f"[dry-run] Output root:    {output_root}")
        unpinned_count = 0
        for suite in selected:
            print(
                f"[dry-run] Suite {suite['id']} "
                f"(system={suite.get('system')}, tier={suite.get('tier')}, license={suite['license']})"
            )
            for asset in suite["assets"]:
                sha = asset["sha256"]
                if not is_valid_sha256(sha):
                    unpinned_count += 1
                    status = f"UNPINNED ({sha})"
                else:
                    ok, detail = verify_asset_on_disk(suite["id"], asset, output_root)
                    status = "CACHED_OK" if ok else f"WOULD_FETCH ({detail})"
                print(
                    f"  - {asset['id']} [{asset.get('kind', 'file')}] "
                    f"{asset['url']} -> {asset['dest']} :: {status}"
                )
        if unpinned_count:
            print(
                f"[dry-run] WARNING: {unpinned_count} asset(s) require verified SHA-256 pins "
                f"before fetching (run --print-sha256 once network is available)."
            )
        return 0

    if args.print_sha256:
        return print_upstream_sha256(
            selected,
            timeout=args.timeout,
            retries=args.retries,
            allow_local_urls=args.allow_local_urls,
            jobs=args.jobs,
        )

    if args.verify_only:
        failures = 0
        verified = 0
        for suite in selected:
            for asset in suite["assets"]:
                ok, detail = verify_asset_on_disk(suite["id"], asset, output_root)
                if ok:
                    verified += 1
                    print(f"[ok] {suite['id']}/{asset['id']}: {detail}")
                else:
                    failures += 1
                    print(f"[FAIL] {suite['id']}/{asset['id']}: {detail}", file=sys.stderr)
        if failures:
            print(
                f"[verify-only] Failed: {failures} failed, {verified} verified.",
                file=sys.stderr,
            )
            return 1
        print(f"[verify-only] OK: verified {verified} asset(s) in {output_root}.")
        return 0

    # Default mode: fetch missing/stale assets and verify exact SHA-256.
    tasks = [(suite, asset) for suite in selected for asset in suite["assets"]]
    failures = 0

    def _run_one(item: tuple[dict[str, Any], dict[str, Any]]) -> tuple[str | None, str | None]:
        suite, asset = item
        try:
            msg = fetch_and_verify_asset(
                suite,
                asset,
                output_root=output_root,
                timeout=args.timeout,
                retries=args.retries,
                allow_local_urls=args.allow_local_urls,
            )
            return msg, None
        except FetchError as exc:
            return None, str(exc)

    workers = max(1, min(args.jobs, len(tasks)))
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        for msg, err in pool.map(_run_one, tasks):
            if err is not None:
                failures += 1
                print(f"[FETCH ERROR] {err}", file=sys.stderr, flush=True)
            else:
                print(msg, flush=True)

    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
