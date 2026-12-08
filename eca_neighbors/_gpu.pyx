# distutils: language = c++
"""GPU part of eca-neighbors: the approximate search on an NVIDIA GPU (_gpu.cu), after the CPU's plan (_core.plan).
Built only with ECA_NEIGHBORS_CUDA (setup.py); arguments are checked by knn() in __init__.py."""
import numpy as np

cimport numpy as cnp

cnp.import_array()
from libc.stdint cimport int32_t, int64_t


cdef extern from *:
    """
    #include <stdint.h>
    extern "C" int eng_device_count(void);
    extern "C" int eng_cells(const float *X, int64_t n, int d, int cell, int threads, int dev, int32_t *asg, int *Cp,
                             int64_t *stats, char *err, int errlen);
    extern "C" int eng_search(const float *X, int64_t n, int d, int k, const int32_t *qid, const int32_t *co, int C,
                              const float *cen, const int32_t *nbr, int M, int64_t R, int threads, const int *devs,
                              int ndev, int64_t *idx64, double *dist64, int32_t *idx32, float *dist32, int64_t *stats,
                              char *err, int errlen);
    """
    int eng_device_count() nogil
    int eng_cells(const float *X, int64_t n, int d, int cell, int threads, int dev, int32_t *asg, int *Cp,
                  int64_t *stats, char *err, int errlen) nogil
    int eng_search(const float *X, int64_t n, int d, int k, const int32_t *qid, const int32_t *co, int C,
                   const float *cen, const int32_t *nbr, int M, int64_t R, int threads, const int *devs, int ndev,
                   int64_t *idx64, double *dist64, int32_t *idx32, float *dist32, int64_t *stats, char *err,
                   int errlen) nogil

NSTATS = 13


def device_count():
    """The number of CUDA devices this process sees (0 without a driver)."""
    return eng_device_count()


def cells(const float[:, ::1] X, int cell, int threads, int dev=-1):
    """(asg int32 n, C, stats int64[2]: ns upload, ns k-means): the approximate search's k-means cells on device dev
    (-1: the current one), the same as the CPU's (en_index_build), for _core.plan(asg=, ncell=)."""
    cdef int64_t n = X.shape[0]
    cdef int d = X.shape[1], C = 0, ret
    cdef char err[512]
    asg = np.empty(n, dtype=np.int32)
    stats = np.zeros(2, dtype=np.int64)
    cdef int32_t[::1] a = asg
    cdef int64_t[::1] s = stats
    with nogil:
        ret = eng_cells(&X[0, 0], n, d, max(cell, 16), threads, dev, &a[0], &C, &s[0], err, 512)
    if ret:
        raise RuntimeError(err.decode(errors="replace"))
    return asg, C, stats


def search(const float[:, ::1] X, int k, const int32_t[::1] qid, const int32_t[::1] co, const float[:, ::1] cen,
           const int32_t[:, ::1] nbr, int64_t R, int threads, bint compact=False, devices=()):
    """(indices, distances, stats int64[NSTATS]) of the approximate search on the devices (empty: the current one);
    see eng_search."""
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
                         pi64, pd64, pi32, pd32, &s[0], err, 512)
    if ret:
        raise RuntimeError(err.decode(errors="replace"))
    return idx, dist, stats
