#!/bin/bash
# The Linux wheel of eca-neighbors for one Python (default 3.12, the ECA compute image's), built in the official
# python:<version>-trixie image for x86-64-v3 (AVX2 + FMA, the kernel's floor); auditwheel vendors libgomp.
# usage: OUT=<dir> bash build-wheel.sh [python version]   (from a checkout; builds the committed HEAD)
set -euo pipefail
PY=${1:-3.12}; OUT=${OUT:?OUT=<dir for the wheel>}; mkdir -p "$OUT"
SRC=$(cd "$(dirname "$0")" && pwd); SHA=$(git -C "$SRC" rev-parse --short=7 HEAD)
T=$(mktemp -d "${L_SCRATCH:-${TMPDIR:-/tmp}}/eca-neighbors-build.XXXXXX")
git -C "$SRC" archive --prefix=src/ HEAD | tar x -C "$T"
IMG=${BUILD_IMG:-$OUT/python$PY-trixie.sif}
[ -f "$IMG" ] || apptainer pull "$IMG" "docker://python:$PY-trixie"
apptainer exec --cleanenv --bind "$T,$OUT" "$IMG" bash -euo pipefail -c "
  python -m venv $T/venv && $T/venv/bin/pip install -q build auditwheel patchelf
  cd $T/src && $T/venv/bin/python -m build --wheel --outdir $T/dist . > $T/build.log 2>&1 || { tail -40 $T/build.log; exit 1; }
  PATH=$T/venv/bin:\$PATH auditwheel repair -w $OUT $T/dist/*.whl
"
echo "built from $SHA:"; sha256sum "$OUT"/eca_neighbors-*cp${PY/./}*.whl
