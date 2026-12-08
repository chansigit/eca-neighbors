#!/bin/bash
# PyPI wheels of a commit (owner 2026-12-06: eca-neighbors on PyPI), built with apptainer from a clean export:
#   OUT=<dir> [CUDA=<toolkit>] bash tools/build-wheels.sh general|manylinux2014 [commit]
# general  CPython 3.10 to 3.13 for Linux x86-64, built in quay.io/pypa/manylinux_2_28_x86_64 (GCC 14). Without CUDA
#          the extensions are C only: the wheels need glibc 2.17 and nothing newer (auditwheel tags them manylinux2014
#          too). With CUDA the GPU module is C++ and needs libstdc++'s GLIBCXX_3.4.22: tagged manylinux_2_24.
# manylinux2014  the same for glibc 2.17 (CentOS 7) with CUDA, built in quay.io/pypa/manylinux2014_x86_64 by the GCC
#          at GCC=<prefix> (bin/gcc, bin/g++, lib64/libgomp.so; 13 or newer, its libraries needing glibc 2.17 at most,
#          as Sherlock's gcc/14.2.0 module: the image's own GCC 10 knows no x86-64-v4). libstdc++ and libgcc are linked
#          in and their symbols hidden (--exclude-libs: a static libstdc++'s GNU-unique symbols would merge with
#          CentOS 7's libstdc++ when scipy loads it later, and crash). pip prefers the general wheels wherever glibc
#          is 2.28 or newer, so only older systems get these.
# CUDA=<toolkit> (optional): the wheels carry the GPU search (device="cuda"), the CUDA runtime linked in. Its object is
# compiled once, in the kind's image (nvcc's host compiler that image's GCC), and linked into every wheel.
# auditwheel puts libgomp into each wheel. MANYLINUX_IMG and MANYLINUX2014_IMG name the images (.sif; pulled when
# missing). The build dependencies come from PyPI. The export stays in $TMPDIR (printed).
# build-wheel.sh still builds one wheel of HEAD in python:<version>-trixie.
set -euo pipefail
KIND=${1:?general or manylinux2014}; REF=${2:-HEAD}
SRC=$(cd "$(dirname "$0")/.." && pwd)
OUT=${OUT:?OUT=<dir for the wheels>}; mkdir -p "$OUT"; OUT=$(cd "$OUT" && pwd)
SHA=$(git -C "$SRC" rev-parse --verify "$REF^{commit}")
T=$(mktemp -d "${TMPDIR:-/tmp}/eca-neighbors-wheels.XXXXXX"); echo "building $KIND wheels of $SHA in $T"
git -C "$SRC" archive --prefix=src/ "$SHA" | tar x -C "$T"
BIND="$T,$OUT"; ENVS=(--env "OUT=$OUT")
case $KIND in
  general)
    IMG=${MANYLINUX_IMG:-$T/manylinux_2_28_x86_64.sif}
    [ -f "$IMG" ] || apptainer pull "$IMG" docker://quay.io/pypa/manylinux_2_28_x86_64 ;;
  manylinux2014)
    IMG=${MANYLINUX2014_IMG:-$T/manylinux2014_x86_64.sif}
    [ -f "$IMG" ] || apptainer pull "$IMG" docker://quay.io/pypa/manylinux2014_x86_64
    GCC=${GCC:?GCC=<prefix of a GCC 13+ built for glibc 2.17>}
    BIND="$BIND,$GCC"
    # the image's devtoolset binutils: CentOS 7's assembler (2.27) knows no AVX-512 VNNI (_core_v4)
    ENVS+=(--env "PATH=$GCC/bin:/opt/rh/devtoolset-10/root/usr/bin:/usr/local/bin:/usr/bin:/bin"
           --env "LD_LIBRARY_PATH=$GCC/lib64" --env CC=gcc --env CXX=g++
           --env "LDFLAGS=-static-libstdc++ -static-libgcc -Wl,--exclude-libs,ALL"
           --env "PLAT=--plat manylinux2014_x86_64" --env PIP_PREFER_BINARY=1) ;;  # numpy 2.3+: no 2014 wheels
  *) echo "general or manylinux2014" >&2; exit 2 ;;
esac
if [ -n "${CUDA:-}" ]; then
  BIND="$BIND,$CUDA"; ENVS+=(--env "ECA_NEIGHBORS_CUDA=$CUDA" --env "ECA_NEIGHBORS_CUDA_OBJ=$T/_gpu.o")
  # setup.py writes the object while building one throwaway wheel; every wheel below links it
  apptainer exec --cleanenv --bind "$BIND" --pwd "$T" "${ENVS[@]}" "$IMG" \
    /opt/python/cp312-cp312/bin/python -m pip wheel -q --no-deps -w "$T/cuda-only" ./src
  ls -la "$T/_gpu.o"
fi
# --cleanenv: the host's compiler settings must not reach the image's compiler.
apptainer exec --cleanenv --bind "$BIND" --pwd "$T" "${ENVS[@]}" "$IMG" bash -euo pipefail -c '
  gcc --version | sed -n 1p
  for py in cp310-cp310 cp311-cp311 cp312-cp312 cp313-cp313; do
    /opt/python/$py/bin/python -m pip wheel -q --no-deps -w dist ./src
  done
  for w in dist/*.whl; do auditwheel repair ${PLAT:-} -w "$OUT" "$w"; done'
ls -la "$OUT"; sha256sum "$OUT"/*.whl
