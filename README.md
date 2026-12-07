# eca-neighbors

Exact k-nearest neighbours and Seurat's shared-nearest-neighbour graph for cells x dimensions embeddings (PCA,
Harmony), on the CPU, in C (AVX2, OpenMP).

```python
from eca_neighbors import knn, knn_counts, snn

idx, dist = knn(X, 15)              # rows x k, int64 and float64, nearest first, ties by index
graph = snn(idx)                    # Jaccard of the neighbour sets (each with the cell itself), pruned below 1/15
counts = knn_counts(X, 212, marked) # int32: how many of each row's 212 nearest other rows are marked (bool per row)
```

- **Exact:** nearest by the squared distance summed in double over the float32 values, ties to the lower row; the
  distances are its square roots. Rows far from the origin widen the float32 error bounds: still exact, slower.
- **The same result for any number of threads** and any `cell` size: `num_threads` defaults to the CPUs of the
  process's affinity mask.
- **Method** (since 0.0.2, the search of eca-doublet): k-means cells; the cells and, within a cell, the rows the bounds
  from the cell centres and the triangle inequality cannot rule out are compared in float32 AVX2 tiles (6 rows x 16
  candidates) with an error bound per pair; the candidates the bounds cannot separate are ranked in double.
- **Numbers:** against brisc's IVF search and 0.0.1 (numba) in [docs/experiments.md](docs/experiments.md).
- **knn_counts(X, k, marked)** equals `marked[knn(X, k)[0]].sum(axis=1)` (Scrublet's simulated-doublet neighbours)
  without the indices: candidates certainly among the k nearest are counted without their double distance.
- **Needs** an x86-64 CPU with AVX2 and FMA (x86-64-v3).

Install a wheel from the [releases](https://github.com/chansigit/eca-neighbors/releases), or build one:
`OUT=<dir> bash build-wheel.sh 3.12` (apptainer, python:3.12-trixie). From source: `pip install .` (a C compiler
with OpenMP, Cython >= 3, numpy).
The wheels need glibc 2.17 or newer, so they install on CentOS 7 too (0.0.2 checked there 2026-12-06, the same
neighbours as scipy's cKDTree); numpy 2.3 and later have no wheels for glibc 2.17, so there install with
`pip install --prefer-binary eca-neighbors`.

Tests: `python -m pytest tests` (numpy, scipy).
