#!/bin/bash
# PyPI wheels of a commit (owner 2026-12-06: eca-neighbors on PyPI), built with apptainer from a clean export:
#   OUT=<dir> bash tools/build-wheels.sh [commit]
# CPython 3.10 to 3.13 for Linux x86-64, built in quay.io/pypa/manylinux_2_28_x86_64 (GCC 14). The extension is C
# only, so the wheels need glibc 2.17 and nothing newer (CentOS 7 included; auditwheel tags them manylinux2014 too)
# and carry libgomp. MANYLINUX_IMG names the image (.sif; pulled when missing). The build dependencies come from PyPI.
# build-wheel.sh still builds one wheel of HEAD in python:<version>-trixie.
set -euo pipefail
REF=${1:-HEAD}
SRC=$(cd "$(dirname "$0")/.." && pwd)
OUT=${OUT:?OUT=<dir for the wheels>}; mkdir -p "$OUT"; OUT=$(cd "$OUT" && pwd)
SHA=$(git -C "$SRC" rev-parse --verify "$REF^{commit}")
T=$(mktemp -d "${TMPDIR:-/tmp}/eca-neighbors-wheels.XXXXXX"); echo "building wheels of $SHA in $T"
git -C "$SRC" archive --prefix=src/ "$SHA" | tar x -C "$T"
IMG=${MANYLINUX_IMG:-$T/manylinux_2_28_x86_64.sif}
[ -f "$IMG" ] || apptainer pull "$IMG" docker://quay.io/pypa/manylinux_2_28_x86_64
# --cleanenv: the host's compiler settings must not reach the image's compiler.
apptainer exec --cleanenv --bind "$T,$OUT" --pwd "$T" "$IMG" bash -euo pipefail -c '
  gcc --version | sed -n 1p
  for py in cp310-cp310 cp311-cp311 cp312-cp312 cp313-cp313; do
    /opt/python/$py/bin/python -m pip wheel -q --no-deps -w dist ./src
  done
  for w in dist/*.whl; do auditwheel repair -w "'"$OUT"'" "$w"; done'
ls -la "$OUT"; sha256sum "$OUT"/*.whl
