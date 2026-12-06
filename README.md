# eca-neighbors

Exact k-nearest neighbours and Seurat's shared-nearest-neighbour graph for cells x dimensions embeddings (PCA,
Harmony), on the CPU, in numba.

```python
from eca_neighbors import knn, snn

idx, dist = knn(X, 15)              # exact; rows x k int64 and float64, sorted, ties by index
idx, dist = knn(X, 15, slack=1.5)   # approximate, faster
graph = snn(idx)                    # Jaccard of the neighbour sets (each with the cell itself), pruned below 1/15
```

- **Exact at `slack=1`** (the default), up to float32 rounding of distances within ~1e-5 of each other.
- **The same result for any number of threads**: `num_threads` defaults to the CPUs of the process's affinity mask.
- **Method:** a k-means inverted-file index, pruned by the Voronoi half-space bound between cells and the triangle bound within a cell.
- **Numbers:** measured against brisc's IVF search in [docs/experiments.md](docs/experiments.md).

Tests: `python -m pytest tests` (needs numpy, scipy, numba).
