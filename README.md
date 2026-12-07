# eca-neighbors

Exact or approximate k-nearest neighbours and Seurat's shared-nearest-neighbour graph for cells x dimensions
embeddings (PCA, Harmony), on the CPU, in C (AVX2 or AVX-512, OpenMP).

```python
from eca_neighbors import knn, knn_counts, snn

idx, dist = knn(X, 15)              # rows x k, int64 and float64, nearest first, ties by index
idx, dist = knn(X, 15, approx=True, compact=True)  # 95 % of the true neighbours on average; int32 and float32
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

Install: `pip install eca-neighbors`. PyPI has wheels for Linux on x86-64, CPython 3.10 to 3.13, glibc 2.17 or newer
(CentOS 7 included: 0.0.2 checked there 2026-12-06, the same neighbours as scipy's cKDTree; numpy 2.3 and later have
no wheels for glibc 2.17, so there `pip install --prefer-binary eca-neighbors` lets pip pick a numpy and scipy that
have wheels); the GitHub [releases](https://github.com/chansigit/eca-neighbors/releases) carry the same. They come from
`OUT=<dir> bash tools/build-wheels.sh <commit>` (apptainer, the manylinux_2_28 image); `OUT=<dir> bash build-wheel.sh
3.12` builds one wheel of HEAD in python:3.12-trixie. From source: `pip install .` (a C compiler with OpenMP,
Cython >= 3, numpy).

Tests: `python -m pytest tests` (numpy, scipy).
