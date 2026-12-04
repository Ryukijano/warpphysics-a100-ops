#!/usr/bin/env bash
# Build the XPBD C99 sweep kernel for the current host.
#
# Writes src/warpphysics/physics/_libxpbd.<machine>.so (for example _libxpbd.aarch64.so on
# Isambard-AI GH200). cloth_solver.py tries that file before the committed x86-64 _libxpbd.so.
#
# -ffp-contract=off: GCC on aarch64 fuses a*b+c into FMA instructions by default, while the
# committed x86-64 build (plain -O3, no -march) cannot emit FMA. Turning contraction off keeps
# the aarch64 arithmetic closer to the original build. Bit-for-bit equality with the x86-64
# datasets is still not guaranteed (libm sqrtf and compiler scheduling may differ); compare a
# regenerated split against the original manifest before relying on it.
#
# Usage: bash scripts/build_xpbd.sh   (from the repository root; needs gcc or cc)
set -euo pipefail
cd "$(dirname "$0")/.."
src=src/warpphysics/physics/_xpbd_c.c
out=src/warpphysics/physics/_libxpbd.$(uname -m).so
cc_bin=${CC:-gcc}
"$cc_bin" -O3 -shared -fPIC -ffp-contract=off "$src" -lm -o "$out"
echo "built $out with $("$cc_bin" --version | head -1)"
PYTHONPATH=src python -c "from warpphysics.physics.cloth_solver import _load_xpbd_clib; assert _load_xpbd_clib(), 'kernel did not load'; print('kernel loads')"
