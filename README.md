# eca-neighbors

Exact or approximate k-nearest neighbours and Seurat's shared-nearest-neighbour graph for cells x dimensions
embeddings (PCA, Harmony), on the CPU, in C (AVX2 or AVX-512, OpenMP); since 0.0.4 the approximate search on NVIDIA
GPUs too (CUDA), with the same result bit for bit.

```python
from eca_neighbors import knn, knn_counts, snn

idx, dist = knn(X, 15)              # rows x k, int64 and float64, nearest first, ties by index
idx, dist = knn(X, 15, approx=True, compact=True)  # 95 % of the true neighbours on average; int32 and float32
idx, dist = knn(X, 15, approx=True, device="cuda")  # the same, bit for bit, on the GPU (devices=4: on four)
graph = snn(idx)                    # Jaccard of the neighbour sets (each with the cell itself), pruned below 1/15
counts = knn_counts(X, 212, marked) # int32: how many of each row's 212 nearest other rows are marked (bool per row)
```

- **Exact** (the default): nearest by the squared distance summed in double over the float32 values, ties to the
  lower row; the distances are its square roots. Rows far from the origin widen the float32 error bounds: still
  exact, slower.
- **Approximate** (`approx=True`, since 0.0.3): each row searches only the k-means cells nearest to it until they
  hold a row budget; the budget is calibrated on 4,000 sampled rows so that on average a fraction `recall` (default
  0.95) of their true k nearest is found. The neighbours it returns are ranked and their distances computed exactly,
  as in the exact search. All of Tahoe-100M (95.6M cells x 50 PCs, k 15) in 314 s on one 24-core EPYC 8224P, recall
  0.949, 39.7 GB peak. `recall` is a sample's mean: some rows get fewer of their true neighbours.
- **compact=True** returns int32 indices and float32 distances (half the memory of int64 and float64).
- **The same result for any number of threads** and any `cell` size: `num_threads` defaults to the CPUs of the
  process's affinity mask.
- **Method** (since 0.0.2, the search of eca-doublet): k-means cells; the cells and, within a cell, the rows the bounds
  from the cell centres and the triangle inequality cannot rule out are compared in float32 AVX2 tiles (6 rows x 16
  candidates) with an error bound per pair; the candidates the bounds cannot separate are ranked in double.
- **Numbers:** against brisc's IVF search and 0.0.1 (numba) in [docs/experiments.md](docs/experiments.md).
- **knn_counts(X, k, marked)** equals `marked[knn(X, k)[0]].sum(axis=1)` (Scrublet's simulated-doublet neighbours)
  without the indices: candidates certainly among the k nearest are counted without their double distance.
- **Needs** an x86-64 CPU with AVX2 and FMA (x86-64-v3). Since 0.0.3 a second build for AVX-512 with VNNI
  (Cascade Lake, Ice Lake, Sapphire Rapids, Zen 4 and newer) is chosen when the CPU has it: the same results, the
  approximate search a third faster on Zen 4 (it bounds distances from int8 values). `ECA_NEIGHBORS_ARCH=v3|v4`
  forces one.

## GPUs (since 0.0.4)

`knn(X, k, approx=True, device="cuda")` runs the approximate search on NVIDIA GPUs and returns the CPU's neighbours
and distances bit for bit: the GPU's float32 (or TF32) estimates only filter, with error bounds, and the neighbours
are ranked by the same double distances. The index and the 4,000 calibration rows' exact neighbours are computed on
the (first) GPU, the row budget from them on the CPU, then the rows are searched on the GPUs.

- `devices`: None the current device, an int n the first n, a list the devices named. Each holds all of X and
  searches its share of the rows; the result does not depend on them. X is read once and copied to every device
  while the index is built (since 0.0.6): one knn() call on 10M x 50 rows (k 15) took 2.18 s on one L40S and 1.39 s
  on four (0.0.5: 3.54 / 2.62 s).
- Volta (sm_70) and newer; on Ampere (sm_80) and newer on the tensor cores in TF32 (`ECA_NEIGHBORS_CUDA_TF32=0`
  turns that off: the same result, slower). The CUDA runtime is linked in: only the driver is needed.
- Device memory: X and the rows' differences from their cells' centres, each rows x dimensions (rounded up to 8) x
  4 bytes, plus buffers: all of Tahoe-100M (95.6M x 50) needs about 43 GB on each device (it ran on an 80 GB H100).
- The exact search (`approx=False`) and `knn_counts` run on the CPU only.
- Speed, Tahoe subsets, 50 PCs, k 15, recall 0.95, end to end (index, calibration, search, results back): 1.07M
  rows 0.69 s on a quarter of an A30 (a MIG slice of 14 SMs; 0.96 s at recall 0.99) against 3.1 s on 4 Zen 3
  cores; 10.0M rows 12.2 s against 76.5 s. On the same slice cuVS 26.10 took 8.9 s for recall 0.985 with IVF-Flat
  and 22 s for 0.979 with NN-descent (1.07M rows; docs/experiments.md). On one H100: 10.0M rows 1.8 s; all of
  Tahoe-100M (95.6M rows) 39.8 s against 377 s on 16 Sapphire Rapids cores of the same node (314 s on 24 Zen 4).

## C interface (since 0.0.5)

For callers without Python (eca-olap): `eca_neighbors/eca_neighbors.h` and two shared libraries in the wheel's
`eca_neighbors/` directory, `libeca_neighbors.so` (x86-64-v3) and `libeca_neighbors_v4.so` (x86-64-v4 + AVX-512
VNNI), with libgomp from `eca_neighbors.libs/` (their RUNPATH). `eca_neighbors_abi()` (= `ECA_NEIGHBORS_ABI`, 1),
`eca_neighbors_version()`, `eca_neighbors_init()` (NULL when the build runs on this CPU), `eca_neighbors_knn` (int32
indices, float32 distances: `knn(..., compact=True)`) and `eca_neighbors_knn_counts` (`knn_counts`), each with
`approx` and `recall`. The same results as the Python functions of the same version, bit for bit, for any number of
threads and from either library; reentrant, no environment variables; the header has the contract.
Memory beyond X and the outputs (int32 + float32, 8 k bytes a row), measured on Tahoe 1M on Zen 4: about 4 d + 50
bytes a row with `libeca_neighbors.so` (it keeps X in its cells' order), d + 70 with `libeca_neighbors_v4.so` (int8
residuals instead); 254 / 117 bytes at d 50, approximate (exact 244 / 107).

Install: `pip install eca-neighbors`. PyPI has wheels for Linux on x86-64, CPython 3.10 to 3.13, glibc 2.17 or newer
(CentOS 7 included: 0.0.2 checked there 2026-12-06, the same neighbours as scipy's cKDTree; numpy 2.3 and later have
no wheels for glibc 2.17, so there `pip install --prefer-binary eca-neighbors` lets pip pick a numpy and scipy that
have wheels); the GitHub [releases](https://github.com/chansigit/eca-neighbors/releases) carry the same. Since 0.0.4
the wheels carry the GPU search; they come from `OUT=<dir> CUDA=<toolkit> bash tools/build-wheels.sh general <commit>`
(apptainer, the manylinux_2_28 image) and, for glibc 2.17, `... GCC=<GCC 13+ prefix> ... manylinux2014 <commit>`;
`OUT=<dir> bash build-wheel.sh 3.12` builds one CPU wheel of HEAD in python:3.12-trixie. From source: `pip install .`
(a C compiler with OpenMP, Cython >= 3, numpy); `ECA_NEIGHBORS_CUDA=<CUDA toolkit> pip install .` adds the GPU search
(nvcc 12; `ECA_NEIGHBORS_CUDA_ARCHS`, default `70,75,80,86,89,90`, lists the GPU generations compiled).

Tests: `python -m pytest tests` (numpy, scipy).
