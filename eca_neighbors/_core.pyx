# distutils: language = c
"""C part of eca-neighbors: the exact and the approximate search (_knn.h). Arguments are checked by knn() in
__init__.py."""
import numpy as np

cimport numpy as cnp

cnp.import_array()
from libc.stdint cimport int32_t, int64_t, uint8_t
from libc.stdlib cimport free


cdef extern from "_knn.h" nogil:
    int EN_NSTATS
    int en_knn(const float *X, int n, int d, int k, int threads, int cell, int approx, double recall,
               int64_t budget, int M, int64_t *idx, double *dist, int32_t *idx32, float *dist32,
               const uint8_t *marked, int32_t *counts, int64_t *stats)
    int en_calib(const float *X, int n, int d, int k, int threads, const int32_t *qid, const int32_t *rc,
                 const int32_t *co, int C, const float *cen, const int32_t *ti, int S, double recall, int64_t budget,
                 int M, int32_t **nbrp, int *Mp, int64_t *Rp, int64_t *stats)
    int en_plan(const float *X, int n, int d, int k, int threads, int cell, double recall, int64_t budget, int M,
                int32_t *qid, int *Cp, int32_t **cop, float **cenp, int32_t **nbrp, int *Mp, int64_t *Rp,
                int64_t *stats)
    int64_t en_unbounded(const float *X, int64_t m, int threads)


def unbounded(const float[:, ::1] X, int threads):
    """How many values of X are NaN, infinite or beyond 1e15 in magnitude (en_unbounded in _knn.h)."""
    cdef int64_t r
    if X.shape[0] == 0:
        return 0
    with nogil:
        r = en_unbounded(&X[0, 0], X.shape[0] * X.shape[1], threads)
    return r


def plan(const float[:, ::1] X, int k, int threads, int cell, double recall=0.95, int64_t budget=0, int ncells=64):
    """The approximate search's plan for the GPU (en_plan in _knn.h): (qid int32 n: the row at each sorted position,
    co int32 C + 1: the cell offsets, cen float32 C x d: the centres, nbr int32 C x M: each cell's neighbour cells,
    R: the row budget, stats). R 0: the exact search, nbr None."""
    cdef int n = X.shape[0], d = X.shape[1], C = 0, M = 0, ret
    cdef int64_t R = 0
    cdef int32_t *co = NULL
    cdef int32_t *nbr = NULL
    cdef float *cen = NULL
    qid = np.empty(n, dtype=np.int32)
    stats = np.zeros(EN_NSTATS, dtype=np.int64)
    cdef int32_t[::1] q = qid
    cdef int64_t[::1] s = stats
    with nogil:
        ret = en_plan(&X[0, 0], n, d, k, threads, cell, recall, budget, ncells, &q[0], &C, &co, &cen, &nbr, &M, &R,
                      &s[0])
    if ret:
        raise MemoryError("eca_neighbors: out of memory in the neighbour search")
    try:
        coa = np.asarray(<int32_t[:C + 1]> co).copy()
        cena = np.asarray(<float[:C, :d]> cen).copy()
        nbra = np.asarray(<int32_t[:C, :M]> nbr).copy() if nbr != NULL else None
    finally:
        free(co)
        free(cen)
        free(nbr)
    return qid, coa, cena, nbra, R, stats


def calibrate(const float[:, ::1] X, int k, int threads, const int32_t[::1] qid, const int32_t[::1] rc,
              const int32_t[::1] co, const float[:, ::1] cen, const int32_t[:, ::1] ti, double recall=0.95,
              int64_t budget=0, int ncells=64):
    """(nbr int32 C x M, R, stats): the approximate search's neighbour cells and row budget (en_calib in _knn.h)
    from an index built elsewhere and its calibration rows' exact neighbours (_gpu.index); the same as plan()'s. R 0:
    the exact search, nbr None."""
    cdef int n = X.shape[0], d = X.shape[1], C = cen.shape[0], S = ti.shape[0], M = 0, ret
    if qid.shape[0] != n or rc.shape[0] != n or co.shape[0] != C + 1 or cen.shape[1] != d:
        raise ValueError("calibrate: an index of another shape")
    if S and ti.shape[1] != k:
        raise ValueError("calibrate: ti must hold k rows per calibration row")
    cdef int64_t R = 0
    cdef int32_t *nbr = NULL
    stats = np.zeros(EN_NSTATS, dtype=np.int64)
    cdef int64_t[::1] s = stats
    cdef const int32_t *tp = &ti[0, 0] if S else NULL
    with nogil:
        ret = en_calib(&X[0, 0], n, d, k, threads, &qid[0], &rc[0], &co[0], C, &cen[0, 0], tp, S, recall, budget,
                       ncells, &nbr, &M, &R, &s[0])
    if ret:
        raise MemoryError("eca_neighbors: out of memory in the calibration (or ti not of the calibration's rows)")
    try:
        nbra = np.asarray(<int32_t[:C, :M]> nbr).copy() if nbr != NULL else None
    finally:
        free(nbr)
    return nbra, R, stats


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
