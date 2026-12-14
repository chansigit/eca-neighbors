"""k-nearest neighbours and the shared-nearest-neighbour graph of a cells x dimensions embedding, on the CPU
(the approximate search on NVIDIA GPUs too).

knn(X, k) finds each row's k nearest other rows (Euclidean), exactly: nearest by the squared distance summed in
double over the float32 values, ties to the lower row. The search (C, AVX2 or AVX-512 VNNI, OpenMP; _knn.h, from eca-doublet's) groups
the rows into k-means cells and computes float32 distances only where the bounds from the cell centres and the
triangle inequality cannot rule a row out, keeps every candidate the float32 error bound cannot rule out, and ranks
those in double. Every block of rows is searched by one thread in a fixed order: the result does not depend on the
number of threads or on the cell size. snn(indices) is Seurat's shared-nearest-neighbour graph of such neighbours."""

import os

import numpy as np
import scipy.sparse as sp

__version__ = "0.0.6"
__all__ = ["knn", "knn_counts", "snn"]

# target rows per k-means cell (the result does not depend on it, only the time): 512 is at most 5 % above the
# best cell size on every input measured (docs/experiments.md, 0.0.2)
CELL = 512


_LIB = None


def _lib():
    """The C module for this CPU: _core_v4 (AVX-512, the distances on int8 residuals by VNNI) when the CPU and the
    kernel support AVX-512 F/BW/CD/DQ/VL and VNNI, else _core (AVX2 + FMA, float32); ECA_NEIGHBORS_ARCH=v3 or v4
    forces one. Both give the same results: the bounds only filter, the ranking is exact in double."""
    global _LIB
    if _LIB is None:
        arch = os.environ.get("ECA_NEIGHBORS_ARCH", "")
        if arch not in ("", "v3", "v4"):
            raise ValueError("ECA_NEIGHBORS_ARCH must be v3 or v4")
        if not arch:
            try:
                with open("/proc/cpuinfo") as f:
                    flags = next((ln.split(":", 1)[1].split() for ln in f if ln.startswith("flags")), [])
            except OSError:
                flags = []
            v4 = {"avx512f", "avx512bw", "avx512cd", "avx512dq", "avx512vl", "avx512_vnni"}
            arch = "v4" if v4 <= set(flags) else "v3"
        # Under OMP_PROC_BIND libgomp, loaded with the module, binds the loading thread to its first place (one CPU):
        # the caller's CPU set would shrink to it, and the default num_threads with it. Give the set back.
        mask = os.sched_getaffinity(0)
        if arch == "v4":
            from . import _core_v4 as m
        else:
            from . import _core as m
        if os.sched_getaffinity(0) != mask:
            os.sched_setaffinity(0, mask)
        _LIB = m
    return _LIB


def _threads(num_threads):
    return max(1, len(os.sched_getaffinity(0)) if num_threads is None else int(num_threads))


def knn(X, k, num_threads=None, cell=CELL, approx=False, recall=0.95, compact=False, device="cpu", devices=None):
    """Each row's k nearest other rows of X by Euclidean distance.

    X: rows x dimensions (1 to 1024), searched as float32. k: 1 <= k < rows. num_threads: default the CPUs of the
    process's affinity mask. cell: target rows per k-means cell of the search.
    Returns (indices int64 rows x k, distances float64 rows x k): nearest first by the squared distance summed in
    double over the float32 values, ties by index; the distances are its square roots. The same for any num_threads
    and any cell. Inputs far from the origin widen the float32 error bounds: still exact, slower (centre them).
    compact: int32 indices and float32 distances (half the memory; the same neighbours).
    approx: an approximate search, much faster on large inputs: each row searches only the k-means cells nearest to
    it (among its cell's 64 nearest, doubled while too few reach `recall`) until they hold a row budget, calibrated on
    4,000 sampled rows so that on average a fraction `recall` of their true k nearest is found (the calibration is
    exact for the sample). Distances are exact and nearest first, ties
    by index; the result is still the same for any num_threads (not for any cell). The exact search when no budget
    reaches `recall` or the input is small.
    device: "cuda" runs the approximate search on CUDA devices (the index and the calibration rows' exact neighbours
    on the first, the row budget from them on the CPU): the same result as on the CPU, bit for bit. Needs approx=True
    and a build with CUDA (the PyPI wheels have it).
    devices (device "cuda"): None the current device, an int n the first n, or a list of device numbers; each holds
    all of X and searches its share of the rows. The result does not depend on them."""
    X = _checked(X, k, _threads(num_threads))
    if device == "cuda":
        return _gpu_knn(X, int(k), _threads(num_threads), int(cell), bool(approx), _recall(recall), bool(compact),
                        devices)
    if device != "cpu":
        raise ValueError(f"device must be 'cpu' or 'cuda', not {device!r}")
    if devices is not None:
        raise ValueError("devices is for device='cuda'")
    idx, dist, _ = _lib().knn(X, int(k), _threads(num_threads), int(cell), bool(compact), bool(approx), _recall(recall))
    return idx, dist


def _gpu_knn(X, k, threads, cell, approx, recall, compact, devices):
    """knn(device="cuda"): the index and the calibration rows' exact neighbours on the GPU, the CPU's bit for bit, the
    row budget from them on the CPU, then the search on the CUDA devices."""
    if not approx:
        raise ValueError("device='cuda' runs the approximate search only: pass approx=True")
    try:
        from . import _gpu
    except ImportError as e:
        raise RuntimeError("this eca-neighbors was built without CUDA") from e
    nd = _gpu.device_count()
    if nd < 1:
        raise RuntimeError("eca-neighbors: no CUDA device")
    if devices is None:
        devs = []
    elif isinstance(devices, (int, np.integer)) and not isinstance(devices, bool):
        if not 1 <= devices <= nd:
            raise ValueError(f"devices={devices}: this process sees {nd} CUDA device(s)")
        devs = list(range(int(devices)))
    else:
        devs = [int(i) for i in devices]
        if not devs or len(set(devs)) != len(devs) or not all(0 <= i < nd for i in devs):
            raise ValueError(f"devices must be distinct device numbers below {nd}, not {devices!r}")
    # the index and the calibration rows' exact neighbours on the GPU (the CPU's, bit for bit), the budget on the CPU
    qid, rc, co, cen, ti, _, kept = _gpu.index(X, k, cell, threads, devs, keep=True)
    nbr, R, _ = _lib().calibrate(X, k, threads, qid, rc, co, cen, ti, recall)
    if R == 0:  # a small input: the exact search, as on the CPU
        return _lib().knn(X, k, threads, cell, compact, True, recall)[:2]
    return _gpu.search(X, k, qid, co, cen, nbr, R, threads, compact, devs, kept)[:2]


def knn_counts(X, k, marked, num_threads=None, cell=CELL, approx=False, recall=0.95):
    """For each row of X, how many of its k nearest other rows (as knn() finds them) are marked; marked: bool, one
    per row (Scrublet: the simulated doublets). Returns int32 counts, the same for any num_threads and cell. Faster
    than counting knn()'s indices: neighbours the bounds already place among the k nearest need no double distance.
    approx, recall: as for knn(), the same neighbours as knn(approx=True) counted."""
    X = _checked(X, k, _threads(num_threads))
    marked = np.ascontiguousarray(marked, dtype=bool)
    if marked.shape != (X.shape[0],):
        raise ValueError("marked must hold one value per row of X")
    counts, _ = _lib().knn_counts(
        X, int(k), marked.view(np.uint8), _threads(num_threads), int(cell), bool(approx), _recall(recall)
    )
    return counts


def _recall(recall):
    recall = float(recall)
    if not 0 < recall <= 1:
        raise ValueError(f"recall is {recall}, but must be > 0 and <= 1")
    return recall


def _checked(X, k, threads):
    """X as the search takes it (C-contiguous float32), refused when k or X do not fit."""
    X = np.ascontiguousarray(X, dtype=np.float32)
    if X.ndim != 2 or not 1 <= X.shape[1] <= 1024:
        raise ValueError("X must be 2-dimensional with 1 to 1024 columns")
    n = X.shape[0]
    k = int(k)
    if not 1 <= k < n:
        raise ValueError(f"k is {k}, but must be >= 1 and < the number of rows ({n})")
    if n > 2**31 - 1:
        raise ValueError("too many rows")
    if _lib().unbounded(X, threads):
        raise ValueError("X has NaN or infinite values, or values beyond 1e15 in magnitude")
    return X


def snn(indices, prune=1 / 15):
    """Seurat's shared-nearest-neighbour graph (FindNeighbors, ComputeSNN) of knn()'s indices: each cell's set is
    itself and its k neighbours, as Seurat counts them; two cells sharing s of their k + 1 are joined with the
    Jaccard index s / (2(k + 1) - s), and an index below `prune` is dropped. Returns a symmetric scipy CSR matrix
    (float64, the diagonal 1).
    ponytail: one scipy sparse product on one thread; numba per row if it shows in a profile."""
    indices = np.asarray(indices)
    if indices.ndim != 2:
        raise ValueError("indices must be cells x neighbours")
    n, k = indices.shape
    members = np.column_stack([np.arange(n), indices])
    if members.min() < 0 or members.max() >= n:
        raise ValueError("indices must name rows 0 .. cells - 1")
    m = k + 1
    a = sp.csr_matrix((np.ones(n * m, np.int32), members.ravel(), np.arange(0, n * m + 1, m)), shape=(n, n))
    a.sum_duplicates()
    if a.nnz != n * m:
        raise ValueError("a cell is listed twice among its neighbours (or as its own)")
    shared = (a @ a.T).tocsr()
    shared.data = shared.data / (2.0 * m - shared.data)
    shared.data[shared.data < prune] = 0
    shared.eliminate_zeros()
    shared.sort_indices()
    return shared
