#!/usr/bin/env bash
# CUDA toolkit vs glibc >= 2.41 C23 math-prototype compatibility invariant.
# glibc 2.41+ declares the C23 math functions (cospi/sinpi/rsqrt + f variants)
# noexcept; a CUDA toolkit header that redeclares them without a noexcept form
# is a hard compile error under _GNU_SOURCE. The fix on 12.x is a 6-line
# noexcept(true) patch to the toolkit header (needs sudo, once per toolkit
# install); CUDA 13 carries the fix upstream via specifier macros (rsqrt only
# from a later 13.x than 13.0). With glibc < 2.41 no clash is possible and the
# check passes. Otherwise it resolves the configured toolkit from the build
# cache and FAILS LOUD with the exact command when the header carries no
# noexcept form.
# Contract: $1 = repo root, $2 = build dir. Exit non-zero = violation.

set -euo pipefail
# shellcheck disable=SC2034
ROOT="${1:-.}"
BUILD="${2:-}"

# The glibc/CUDA-12.x header collision is Linux-specific; the MSVC-built
# toolkit carries no crt/math_functions.h redeclaration problem.
if [[ "$(uname -s)" != Linux* ]]; then
    exit 0
fi

# Only applies when the CUDA backend is actually selected.
CACHE="$BUILD/CMakeCache.txt"
if [[ -z "$BUILD" || ! -f "$CACHE" ]]; then
    echo "cuda_glibc_noexcept_sh ERROR: cannot read '$CACHE' - a check that can't run is a failure." >&2
    exit 2
fi
if ! grep -q '^BEANTENSOR_BACKEND:STRING=CUDA$' "$CACHE"; then
    exit 0
fi

# The collision needs glibc >= 2.41's C23 prototypes; older glibc declares no
# cospi/sinpi/rsqrt at all, so no toolkit header can clash with it.
GLIBC="$(ldd --version 2>/dev/null | sed -n '1s/.* \([0-9][0-9.]*\)$/\1/p')"
if [[ -z "$GLIBC" ]]; then
    echo "cuda_glibc_noexcept_sh ERROR: could not read the glibc version - a check that can't run is a failure." >&2
    exit 2
fi
if [[ "$GLIBC" != 2.41 && "$(printf '%s\n' "$GLIBC" 2.41 | sort -V | head -1)" == "$GLIBC" ]]; then
    exit 0
fi

# Resolve the configured toolkit from the cache rather than assuming an
# install path, so any CUDA version checks the header it actually uses.
# Candidates in preference order: the toolkit's own bin dir, the compiler's
# prefix, the canonical /usr/local/cuda. A GPU simulator can shadow nvcc on
# PATH with a drop-in that has no headers, so the first candidate whose
# header actually exists wins; none found is a loud failure, not a pass.
ROOTS=()
BIN_DIR="$(sed -n 's/^CUDAToolkit_BIN_DIR:[A-Z]*=//p' "$CACHE")"
if [[ -n "$BIN_DIR" && -d "$BIN_DIR" ]]; then
    ROOTS+=("$(cd "$BIN_DIR/.." && pwd)")
fi
COMPILER="$(sed -n 's/^CMAKE_CUDA_COMPILER:[A-Z]*=//p' "$CACHE")"
if [[ -n "$COMPILER" ]]; then
    ROOTS+=("$(cd "$(dirname "$COMPILER")/.." 2>/dev/null && pwd)")
fi
ROOTS+=(/usr/local/cuda)

HEADER=""
for ROOT in "${ROOTS[@]}"; do
    if [[ -n "$ROOT" && -f "$ROOT/targets/x86_64-linux/include/crt/math_functions.h" ]]; then
        HEADER="$ROOT/targets/x86_64-linux/include/crt/math_functions.h"
        break
    fi
done
if [[ -z "$HEADER" ]]; then
    echo "cuda_glibc_noexcept_sh ERROR: BEANTENSOR_BACKEND=CUDA but no toolkit header found under: ${ROOTS[*]} - a check that can't run is a failure." >&2
    exit 2
fi

MISSING=0
for fn in cospi cospif sinpi sinpif rsqrt rsqrtf; do
    # Two good forms: the documented 12.x patch (literal noexcept(true)), or
    # the upstream 13.x fix (a specifier macro that expands to noexcept(true)
    # where glibc needs it).
    if ! grep -Eq " $fn\((double|float) x\) (noexcept\(true\)|__THROW|_NV_RSQRT_SPECIFIER|__NV_IEC_60559_FUNCS_EXCEPTION_SPECIFIER);" "$HEADER"; then
        echo "cuda_glibc_noexcept_sh ERROR: '$fn' in $HEADER lacks noexcept(true)." >&2
        MISSING=1
    fi
done

if [[ "$MISSING" -ne 0 ]]; then
    cat >&2 <<EOF
cuda_glibc_noexcept_sh ERROR: CUDA toolkit header conflicts with glibc >= 2.41 C23 math prototypes.
Apply the documented one-time toolkit patch (see the project build notes; CUDA 13+ needs no patch):

  sudo sed -i -E 's/^(extern __DEVICE_FUNCTIONS_DECL__ __device_builtin__ +(double|float) +(cospi|cospif|sinpi|sinpif|rsqrt|rsqrtf)\((double|float) x\));/\1 noexcept(true);/' $HEADER
EOF
    exit 1
fi
exit 0
