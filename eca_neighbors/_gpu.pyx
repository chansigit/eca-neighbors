# distutils: language = c++
"""GPU part of eca-neighbors (_gpu.cu) on NVIDIA GPUs: the index and the calibration rows' exact neighbours (index),
then, with the row budget the CPU computes from them (_core.calibrate), the approximate search (search).
Built only with ECA_NEIGHBORS_CUDA (setup.py); arguments are checked by knn() in __init__.py."""
import numpy as np

cimport numpy as cnp

cnp.import_array()
from libc.stdint cimport int32_t, int64_t
from libc.stdlib cimport free


cdef extern from *:
    """
    #include <stdint.h>
    extern "C" int eng_device_count(void);
    extern "C" int eng_index(const float *X, int64_t n, int d, int k, int cell, int threads, const int *devs,
                             int ndev, int32_t *qid, int32_t *rc, int *Cp, int32_t **cop, float **cenp, int *Sp,
                             int32_t **tip, void **keptp, int64_t *stats, char *err, int errlen);
    extern "C" void eng_kept_free(void *kept);
    extern "C" int eng_search(const float *X, int64_t n, int d, int k, const int32_t *qid, const int32_t *co, int C,
                              const float *cen, const int32_t *nbr, int M, int64_t R, int threads, const int *devs,
                              int ndev, void *kept, int64_t *idx64, double *dist64, int32_t *idx32, float *dist32,
                              int64_t *stats, char *err, int errlen);
    """
    int eng_device_count() nogil
    int eng_index(const float *X, int64_t n, int d, int k, int cell, int threads, const int *devs, int ndev,
                  int32_t *qid, int32_t *rc, int *Cp, int32_t **cop, float **cenp, int *Sp, int32_t **tip,
                  void **keptp, int64_t *stats, char *err, int errlen) nogil
    void eng_kept_free(void *kept) nogil
    int eng_search(const float *X, int64_t n, int d, int k, const int32_t *qid, const int32_t *co, int C,
                   const float *cen, const int32_t *nbr, int M, int64_t R, int threads, const int *devs, int ndev,
                   void *kept, int64_t *idx64, double *dist64, int32_t *idx32, float *dist32, int64_t *stats,
                   char *err, int errlen) nogil

NSTATS = 13


def device_count():
    """The number of CUDA devices this process sees (0 without a driver)."""
    return eng_device_count()


cdef class Kept:
    """The rows index() left on its devices for search() (freed by the search there, or with this object)."""
    cdef void *p

    def __dealloc__(self):
        eng_kept_free(self.p)


def index(const float[:, ::1] X, int k, int cell, int threads, devices=(), bint keep=False):
    """(qid int32 n, rc int32 n, co int32 C + 1, cen float32 C x d, ti int32 S x k, stats int64[4]: ns upload,
    k-means, the rest of the index, the calibration rows' search, kept): the approximate search's index on the first of
    the devices (empty: the current one), the same as the CPU's (en_index_build): the row at each sorted position, each
    row's cell, the cells' first sorted positions and their centres; and the exact k nearest rows of the calibration's
    S rows (en_calibrate's; k 0: none), for _core.calibrate. keep: the rows stay on every device for search(kept=)
    (kept, else None), X read once for all of them."""
    cdef int64_t n = X.shape[0]
    cdef int d = X.shape[1], C = 0, S = 0, ret
    cdef char err[512]
    cdef int32_t *cop = NULL
    cdef int32_t *tip = NULL
    cdef float *cenp = NULL
    cdef void *kp = NULL
    cdef void **kpp = &kp if keep else NULL
    qid = np.empty(n, dtype=np.int32)
    rc = np.empty(n, dtype=np.int32)
    stats = np.zeros(4, dtype=np.int64)
    dv = np.ascontiguousarray(list(devices) or [0], dtype=np.intc)
    cdef int[::1] dvv = dv
    cdef int ndev = len(devices)
    cdef int32_t[::1] q = qid, r = rc
    cdef int64_t[::1] s = stats
    with nogil:
        ret = eng_index(&X[0, 0], n, d, k, max(cell, 16), threads, &dvv[0], ndev, &q[0], &r[0], &C, &cop, &cenp, &S,
                        &tip, kpp, &s[0], err, 512)
    if ret:
        raise RuntimeError(err.decode(errors="replace"))
    try:
        co = np.asarray(<int32_t[:C + 1]>cop).copy()
        cen = np.asarray(<float[:C, :d]>cenp).copy() if C else np.empty((0, d), np.float32)
        ti = np.asarray(<int32_t[:S, :k]>tip).copy() if S and k else np.empty((0, max(k, 0)), np.int32)
    finally:
        free(cop)
        free(cenp)
        free(tip)
    kept = None
    if keep:
        kept = Kept()
        kept.p = kp
    return qid, rc, co, cen, ti, stats, kept


def search(const float[:, ::1] X, int k, const int32_t[::1] qid, const int32_t[::1] co, const float[:, ::1] cen,
           const int32_t[:, ::1] nbr, int64_t R, int threads, bint compact=False, devices=(), Kept kept=None):
    """(indices, distances, stats int64[NSTATS]) of the approximate search on the devices (empty: the current one);
    see eng_search. kept: index(keep=True)'s rows, used (and freed) on their device."""
    cdef int64_t n = X.shape[0]
    cdef int d = X.shape[1], C = cen.shape[0], M = nbr.shape[1], ret
    cdef char err[512]
    dv = np.ascontiguousarray(list(devices) or [0], dtype=np.intc)
    cdef int[::1] dvv = dv
    cdef int ndev = len(devices)
    idx = np.empty((n, k), dtype=np.int32 if compact else np.int64)
    dist = np.empty((n, k), dtype=np.float32 if compact else np.float64)
    stats = np.zeros(NSTATS, dtype=np.int64)
    cdef int64_t[:, ::1] i64
    cdef double[:, ::1] d64
    cdef int32_t[:, ::1] i32
    cdef float[:, ::1] d32
    cdef int64_t[::1] s = stats
    cdef int64_t *pi64 = NULL
    cdef double *pd64 = NULL
    cdef int32_t *pi32 = NULL
    cdef float *pd32 = NULL
    cdef void *kp = kept.p if kept is not None else NULL
    if compact:
        i32 = idx
        d32 = dist
        pi32 = &i32[0, 0]
        pd32 = &d32[0, 0]
    else:
        i64 = idx
        d64 = dist
        pi64 = &i64[0, 0]
        pd64 = &d64[0, 0]
    with nogil:
        ret = eng_search(&X[0, 0], n, d, k, &qid[0], &co[0], C, &cen[0, 0], &nbr[0, 0], M, R, threads, &dvv[0], ndev,
                         kp, pi64, pd64, pi32, pd32, &s[0], err, 512)
    if ret:
        raise RuntimeError(err.decode(errors="replace"))
    return idx, dist, stats
