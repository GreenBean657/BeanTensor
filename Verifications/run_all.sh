#!/usr/bin/env bash
# Runs every verification script against the given tree. Lives in a file
# because the previous inline `bash -c "shopt ..."` one-liner could not
# survive CMake's VERBATIM escaping through cmd.exe on Windows.
# Contract: $1 = repo root, $2 = build dir. Exit non-zero = violation.

set -euo pipefail
ROOT="${1:-.}"
BUILD="${2:-.}"

shopt -s nullglob
for f in "$ROOT"/Verifications/*.sh; do
    base="$(basename "$f")"
    [[ "$base" == "run_all.sh" ]] && continue
    echo "[verify] $base"
    bash "$f" "$ROOT" "$BUILD"
done
