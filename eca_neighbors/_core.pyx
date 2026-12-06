# distutils: language = c
"""C part of eca-neighbors: the exact search (_knn.h). Arguments are checked by knn() in __init__.py."""
import numpy as np

cimport numpy as cnp

cnp.import_array()
from libc.stdint cimport int64_t


cdef extern from "_knn.h" nogil:
    int en_knn(const float *X, int n, int d, int k, int threads, int cell, int64_t *idx, double *dist,
               int64_t *stats)


def knn(const float[:, ::1] X, int k, int threads, int cell):
    """(indices int64, distances float64, search statistics int64[9]); see eca_neighbors.knn."""
    cdef int n = X.shape[0], d = X.shape[1], ret
    idx = np.empty((n, k), dtype=np.int64)
    dist = np.empty((n, k), dtype=np.float64)
    stats = np.zeros(9, dtype=np.int64)
    cdef int64_t[:, ::1] ix = idx
    cdef double[:, ::1] dd = dist
    cdef int64_t[::1] s = stats
    with nogil:
        ret = en_knn(&X[0, 0], n, d, k, threads, cell, &ix[0, 0], &dd[0, 0], &s[0])
    if ret:
        raise MemoryError("eca_neighbors: out of memory in the neighbour search")
    return idx, dist, stats
