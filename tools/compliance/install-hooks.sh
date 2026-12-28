#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# Configure Git to use wasmulator's tracked compliance hooks.

set -euo pipefail

REPO_ROOT="$(git rev-parse --show-toplevel)"
chmod +x "$REPO_ROOT/.githooks/pre-commit" \
         "$REPO_ROOT/tools/compliance/check-repo.sh" \
         "$REPO_ROOT/tools/compliance/install-hooks.sh"

git -C "$REPO_ROOT" config core.hooksPath .githooks
echo "Installed wasmulator Git hooks (core.hooksPath = .githooks)."
