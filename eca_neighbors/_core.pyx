# distutils: language = c
"""C part of eca-neighbors: the exact search (_knn.h). Arguments are checked by knn() in __init__.py."""
import numpy as np

cimport numpy as cnp

cnp.import_array()
from libc.stdint cimport int32_t, int64_t, uint8_t


cdef extern from "_knn.h" nogil:
    int en_knn(const float *X, int n, int d, int k, int threads, int cell, int64_t *idx, double *dist,
               int32_t *idx32, float *dist32, const uint8_t *marked, int32_t *counts, int64_t *stats)


def knn(const float[:, ::1] X, int k, int threads, int cell, bint compact=False):
    """(indices int64, distances float64, search statistics int64[9]); compact: int32 and float32. See
    eca_neighbors.knn."""
    cdef int n = X.shape[0], d = X.shape[1], ret
    idx = np.empty((n, k), dtype=np.int32 if compact else np.int64)
    dist = np.empty((n, k), dtype=np.float32 if compact else np.float64)
    stats = np.zeros(9, dtype=np.int64)
    cdef int64_t[:, ::1] ix
    cdef double[:, ::1] dd
    cdef int32_t[:, ::1] ix32
    cdef float[:, ::1] dd32
    cdef int64_t[::1] s = stats
    if compact:
        ix32 = idx
        dd32 = dist
        with nogil:
            ret = en_knn(&X[0, 0], n, d, k, threads, cell, NULL, NULL, &ix32[0, 0], &dd32[0, 0], NULL, NULL, &s[0])
    else:
        ix = idx
        dd = dist
        with nogil:
            ret = en_knn(&X[0, 0], n, d, k, threads, cell, &ix[0, 0], &dd[0, 0], NULL, NULL, NULL, NULL, &s[0])
    if ret:
        raise MemoryError("eca_neighbors: out of memory in the neighbour search")
    return idx, dist, stats


def knn_counts(const float[:, ::1] X, int k, const uint8_t[::1] marked, int threads, int cell):
    """(counts int32, search statistics int64[9]); see eca_neighbors.knn_counts."""
    cdef int n = X.shape[0], d = X.shape[1], ret
    counts = np.empty(n, dtype=np.int32)
    stats = np.zeros(9, dtype=np.int64)
    cdef int32_t[::1] c = counts
    cdef int64_t[::1] s = stats
    with nogil:
        ret = en_knn(&X[0, 0], n, d, k, threads, cell, NULL, NULL, NULL, NULL, &marked[0], &c[0], &s[0])
    if ret:
        raise MemoryError("eca_neighbors: out of memory in the neighbour search")
    return counts, stats
