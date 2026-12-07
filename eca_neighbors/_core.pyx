# distutils: language = c
"""C part of eca-neighbors: the exact and the approximate search (_knn.h). Arguments are checked by knn() in
__init__.py."""
import numpy as np

cimport numpy as cnp

cnp.import_array()
from libc.stdint cimport int32_t, int64_t, uint8_t


cdef extern from "_knn.h" nogil:
    int EN_NSTATS
    int en_knn(const float *X, int n, int d, int k, int threads, int cell, int approx, double recall,
               int64_t budget, int M, int64_t *idx, double *dist, int32_t *idx32, float *dist32,
               const uint8_t *marked, int32_t *counts, int64_t *stats)


def knn(const float[:, ::1] X, int k, int threads, int cell, bint compact=False, bint approx=False,
        double recall=0.95, int64_t budget=0, int ncells=64):
    """(indices int64, distances float64, search statistics int64[EN_NSTATS]); compact: int32 and float32.
    approx: the approximate search over each cell's ncells nearest cells, the row budget `budget` when > 0, else
    calibrated to `recall`. See eca_neighbors.knn and en_knn in _knn.h."""
    cdef int n = X.shape[0], d = X.shape[1], ret
    idx = np.empty((n, k), dtype=np.int32 if compact else np.int64)
    dist = np.empty((n, k), dtype=np.float32 if compact else np.float64)
    stats = np.zeros(EN_NSTATS, dtype=np.int64)
    cdef int64_t[:, ::1] ix
    cdef double[:, ::1] dd
    cdef int32_t[:, ::1] ix32
    cdef float[:, ::1] dd32
    cdef int64_t[::1] s = stats
    if compact:
        ix32 = idx
        dd32 = dist
        with nogil:
            ret = en_knn(&X[0, 0], n, d, k, threads, cell, approx, recall, budget, ncells, NULL, NULL, &ix32[0, 0],
                         &dd32[0, 0], NULL, NULL, &s[0])
    else:
        ix = idx
        dd = dist
        with nogil:
            ret = en_knn(&X[0, 0], n, d, k, threads, cell, approx, recall, budget, ncells, &ix[0, 0], &dd[0, 0], NULL,
                         NULL, NULL, NULL, &s[0])
    if ret:
        raise MemoryError("eca_neighbors: out of memory in the neighbour search")
    return idx, dist, stats


def knn_counts(const float[:, ::1] X, int k, const uint8_t[::1] marked, int threads, int cell, bint approx=False,
               double recall=0.95, int64_t budget=0, int ncells=64):
    """(counts int32, search statistics int64[EN_NSTATS]); see eca_neighbors.knn_counts and knn above."""
    cdef int n = X.shape[0], d = X.shape[1], ret
    counts = np.empty(n, dtype=np.int32)
    stats = np.zeros(EN_NSTATS, dtype=np.int64)
    cdef int32_t[::1] c = counts
    cdef int64_t[::1] s = stats
    with nogil:
        ret = en_knn(&X[0, 0], n, d, k, threads, cell, approx, recall, budget, ncells, NULL, NULL, NULL, NULL,
                     &marked[0], &c[0], &s[0])
    if ret:
        raise MemoryError("eca_neighbors: out of memory in the neighbour search")
    return counts, stats
