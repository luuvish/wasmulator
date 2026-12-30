#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# wasmulator repository compliance gate:
#   1. Blocks forbidden binary/ROM/BIOS/disc/archive extensions
#   2. Enforces maximum file size limit (512 KiB)
#   3. Enforces SPDX-License-Identifier: MIT on all source/script/config files
#   4. Scans for accidental copyleft license leakage or local absolute paths
#   5. Blocks commercial dump naming tags in repository filenames

set -euo pipefail

MODE="${1:---all}"
REPO_ROOT="$(git rev-parse --show-toplevel)"
cd "$REPO_ROOT"

MAX_FILE_BYTES=$((512 * 1024))
FAILURES=0

fail() {
  echo "[COMPLIANCE FAIL] $*" >&2
  FAILURES=$((FAILURES + 1))
}

# Collect target files
FILES=()
if [[ "$MODE" == "--staged" ]]; then
  while IFS= read -r -d '' f; do
    FILES+=("$f")
  done < <(git diff --cached --name-only --diff-filter=ACM -z)
elif [[ "$MODE" == "--all" ]]; then
  while IFS= read -r -d '' f; do
    FILES+=("$f")
  done < <(git ls-files --cached --others --exclude-standard -z)
else
  echo "Usage: $0 [--all|--staged]" >&2
  exit 2
fi

if [[ ${#FILES[@]} -eq 0 ]]; then
  echo "[COMPLIANCE OK] No files to check (mode=$MODE)."
  exit 0
fi

# Forbidden binary / ROM / BIOS / disc / archive extensions (lowercase)
FORBIDDEN_EXT_RE='\.(nes|unf|fds|sfc|smc|swc|fig|rom|mx1|mx2|dsk|cas|gba|gb|gbc|nds|dsi|srl|iso|cso|chd|pbp|prx|elf|d88|fdi|hdi|nhd|xdf|dim|bios|fw|pal|sav|srm|eep|fla|state|wstate|wmov|zip|7z|rar|tar|gz|bz2|xz|exe|dll|so|dylib|wasm|node)$'

# Extensions requiring an SPDX-License-Identifier: MIT header within the first 5 lines
SPDX_REQUIRED_RE='(\.(rs|ts|tsx|js|mjs|cjs|sh|wgsl|glsl|py|css|html|yml|yaml)$|^deny\.toml$|^\.githooks/)'

# Commercial dump filename conventions (No-Intro / GoodTools / Redump / TOSEC)
DUMP_TAG_RE='(\[(U|J|E|K|!|b[0-9]*|h[0-9]*|o[0-9]*)\]|\((USA|Japan|Europe|Korea)\))'

for file in "${FILES[@]}"; do
  [[ -f "$file" ]] || continue

  lower_file="$(printf '%s' "$file" | tr '[:upper:]' '[:lower:]')"

  # 1. Forbidden extension check
  if [[ "$lower_file" =~ $FORBIDDEN_EXT_RE ]]; then
    fail "Forbidden ROM/BIOS/media/binary extension: $file"
    continue
  fi

  # 2. Commercial dump filename pattern check
  if [[ "$file" =~ $DUMP_TAG_RE ]]; then
    fail "Filename resembles a commercial ROM/disc dump tag: $file"
  fi

  # 3. File size check
  size="$(wc -c < "$file" | tr -d '[:space:]')"
  if (( size > MAX_FILE_BYTES )); then
    fail "File exceeds ${MAX_FILE_BYTES}-byte limit ($size bytes): $file"
  fi

  # 4. Mandatory SPDX header check
  if [[ "$file" =~ $SPDX_REQUIRED_RE ]]; then
    if ! head -n 5 "$file" | grep -Fq "SPDX-License-Identifier: MIT"; then
      fail "Missing 'SPDX-License-Identifier: MIT' in first 5 lines: $file"
    fi
  fi

  # 5. Text leakage checks (skip compliance policy docs & this checker itself)
  if [[ "$file" != docs/compliance/* && "$file" != tools/compliance/* && "$file" != .github/workflows/compliance.yml && "$file" != .github/PULL_REQUEST_TEMPLATE.md && "$file" != CONTRIBUTING.md ]]; then
    if grep -Eq 'GNU General Public License|SPDX-License-Identifier:[[:space:]]*(A?L?GPL)' "$file"; then
      fail "Potential copyleft license text detected in: $file"
    fi
    if grep -Eq '/Users/[A-Za-z0-9._-]+/|/home/[A-Za-z0-9._-]+/|C:\\Users\\' "$file"; then
      fail "Local absolute user path detected in: $file"
    fi
  fi
done

if (( FAILURES > 0 )); then
  echo "[COMPLIANCE] Failed with $FAILURES violation(s)." >&2
  exit 1
fi

echo "[COMPLIANCE OK] Verified ${#FILES[@]} file(s) with zero violations (mode=$MODE)."
