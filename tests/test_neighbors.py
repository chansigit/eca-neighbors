"""eca_neighbors against an exact reference: the same neighbours and distances, bit for bit, for any number of
threads and any cell size; duplicates and ties; Seurat's SNN."""

import os
import subprocess
import sys

import numpy as np
import pytest
import scipy.sparse as sp

from eca_neighbors import knn, knn_counts, snn


def reference(X, k):
    """Each row's k nearest other rows by the squared distance summed in double over the dimensions in order, ties
    by index; the distances are its square roots."""
    X64 = np.asarray(X, np.float32).astype(np.float64)
    n = len(X64)
    idx = np.empty((n, k), np.int64)
    dist = np.empty((n, k))
    for i in range(n):
        s = np.zeros(n)
        for t in range(X64.shape[1]):
            s = s + (X64[i, t] - X64[:, t]) ** 2
        s[i] = np.inf
        o = np.lexsort((np.arange(n), s))[:k]
        idx[i], dist[i] = o, np.sqrt(s[o])
    return idx, dist


def blobs(n, d, seed=0, dup=0):
    rng = np.random.default_rng(seed)
    centres = rng.normal(scale=6, size=(12, d))
    X = centres[rng.integers(12, size=n)] + rng.normal(size=(n, d)) * rng.uniform(
        0.3, 2, size=(n, 1)
    )
    X = X.astype(np.float32)
    if dup:  # exact duplicates and points on a grid: ties at the k-th distance
        X[rng.integers(0, n, dup)] = X[rng.integers(0, n, dup)]
        X[:dup] = np.round(X[:dup])
    return X


@pytest.mark.parametrize(
    "d,k,dup",
    [
        (1, 1, 0),
        (1, 10, 40),
        (7, 5, 0),
        (7, 29, 60),
        (30, 1, 0),
        (30, 29, 40),
        (50, 212, 0),
        (3, 1499, 0),
    ],
)
def test_exact_for_any_threads_and_cell_size(d, k, dup):
    X = blobs(1500, d, seed=d + k, dup=dup)
    want_idx, want_dist = reference(X, k)
    for threads, cell in [(1, 256), (4, 64), (3, 16), (2, 100000)]:
        idx, dist = knn(X, k, num_threads=threads, cell=cell)
        assert (
            idx.dtype == np.int64
            and dist.dtype == np.float64
            and idx.shape == (len(X), k)
        )
        assert np.array_equal(idx, want_idx), (threads, cell)
        assert np.array_equal(dist, want_dist), (threads, cell)


@pytest.mark.parametrize("d,k,dup", [(30, 29, 0), (7, 10, 60), (30, 212, 0), (3, 1499, 0)])
def test_counts_of_marked_neighbours(d, k, dup):
    """knn_counts = the marked rows among knn()'s neighbours (Scrublet: rows from n_obs on are simulated)."""
    X = blobs(1500, d, seed=d + k + 1, dup=dup)
    marked = np.arange(len(X)) >= 500
    want = marked[reference(X, k)[0]].sum(axis=1)
    for threads, cell in [(1, 256), (4, 64), (3, 16), (2, 100000)]:
        got = knn_counts(X, k, marked, num_threads=threads, cell=cell)
        assert got.dtype == np.int32 and np.array_equal(got, want), (threads, cell)
    X[::2] = X[0]  # 750 duplicates
    want = marked[reference(X, k)[0]].sum(axis=1)
    assert np.array_equal(knn_counts(X, k, marked, num_threads=4, cell=64), want)
    with pytest.raises(ValueError):
        knn_counts(X, k, marked[:-1])


def test_far_from_the_origin_still_exact():
    X = blobs(800, 10, seed=9) + np.float32(3000)
    assert all(np.array_equal(a, b) for a, b in zip(knn(X, 15), reference(X, 15)))


def test_many_duplicates_beyond_the_candidate_buffer():
    """1,000 copies of one row (cells with no counts in the selected genes project onto one point) among 1,000 others:
    more ties than the candidate buffer holds."""
    X = blobs(2000, 8, seed=11)
    X[::2] = X[0]
    for k in (1, 10, 100):
        want = reference(X, k)
        for threads, cell in [(1, 256), (4, 32)]:
            got = knn(X, k, num_threads=threads, cell=cell)
            assert np.array_equal(got[0], want[0]) and np.array_equal(got[1], want[1]), (k, threads, cell)


def test_duplicates_tie_by_index_and_bad_input():
    X = np.repeat(blobs(50, 4), 3, axis=0)  # every row three times
    idx, dist = knn(X, 2)
    assert (dist == 0).all()
    copies = (np.arange(150) // 3)[:, None] * 3 + np.arange(3)
    assert all(set(i) == set(c) - {r} for r, (i, c) in enumerate(zip(idx, copies)))
    assert knn(X[:2], 1)[0].tolist() == [[1], [0]]
    idx, _ = knn(np.zeros((50, 3), np.float32), 7)
    assert np.array_equal(idx[0], np.arange(1, 8)) and np.array_equal(
        idx[30], np.arange(7)
    )
    for bad in [
        (X[:5], 5),
        (X[:5], 0),
        (np.full((5, 2), np.nan), 2),
        (np.zeros((5, 1025)), 2),
        (np.zeros(5), 2),
    ]:
        with pytest.raises(ValueError):
            knn(*bad)
    E = np.zeros((300, 4), np.float32)
    E[-1, -1] = -999999986991104.0  # the largest float <= 1e15 passes
    knn(E, 3, num_threads=3)
    for v in [1000000054099968.0, -np.inf, np.nan]:  # the next float, and in the last value
        E[-1, -1] = v
        with pytest.raises(ValueError):
            knn(E, 3, num_threads=3)


def test_compact_is_the_same_in_32_bits():
    X = blobs(3000, 13, dup=200)
    i, d = knn(X, 9, num_threads=3, cell=64)
    ic, dc = knn(X, 9, num_threads=2, cell=64, compact=True)
    assert ic.dtype == np.int32 and dc.dtype == np.float32
    assert np.array_equal(ic, i) and np.array_equal(dc, d.astype(np.float32))


def found(idx, want):
    """per row, how many of its true neighbours (want) idx holds"""
    return np.array([len(np.intersect1d(a, b)) for a, b in zip(idx, want)])


def test_approximate_search():
    """approx: the same for any number of threads; with every cell a candidate and a budget of all the rows, the
    exact result; a larger budget never loses a true neighbour; the calibrated recall close to the target; exact
    distances in order; the neighbour cells doubled until the target is reachable; knn_counts the same neighbours
    counted."""
    from eca_neighbors import _core

    X = blobs(20000, 10, seed=5, dup=300)
    k = 12
    exact, edist = knn(X, k, num_threads=4)
    got = [_core.knn(X, k, t, 64, False, True, 0.9) for t in (1, 2, 3, 4)]
    assert all(np.array_equal(g[0], got[0][0]) and np.array_equal(g[1], got[0][1]) for g in got)
    idx, dist, st = got[0]
    assert st[9] > 0 and 0.9 <= st[10] / 1e6 < 0.91  # a budget, and the recall it reaches on the sample
    assert abs(found(idx, exact).mean() / k - 0.9) < 0.02
    d64 = np.zeros(idx.shape)  # summed over the dimensions in order, as the search does
    for t in range(X.shape[1]):
        d64 += (X[idx, t].astype(np.float64) - X[:, None, t].astype(np.float64)) ** 2
    d64 = np.sqrt(d64)
    assert np.array_equal(dist, d64) and (np.diff(dist, axis=1) >= 0).all() and (idx != np.arange(len(X))[:, None]).all()
    prev = None
    for R in (100, 400, 1600, 6400):
        f = found(_core.knn(X, k, 3, 64, False, True, 0.9, R)[0], exact)
        assert prev is None or (f >= prev).all()
        prev = f
    full = _core.knn(X, k, 2, 64, False, True, 0.9, len(X) - 1, 100000)
    assert full[2][9] == len(X) - 1 and np.array_equal(full[0], exact) and np.array_equal(full[1], edist)
    dbl = _core.knn(X, k, 2, 64, False, True, 0.99, 0, 1)  # one neighbour cell cannot reach 0.99: M doubled
    M = int(dbl[2][12])
    assert M > 1 and dbl[2][9] > 0 and dbl[2][10] / 1e6 >= 0.99 and found(dbl[0], exact).mean() / k > 0.98
    same = _core.knn(X, k, 3, 64, False, True, 0.99, 0, M)
    assert same[2][12] == M and np.array_equal(same[0], dbl[0]) and np.array_equal(same[1], dbl[1])
    marked = np.arange(len(X)) % 3 == 0
    c = knn_counts(X, k, marked, num_threads=2, cell=64, approx=True, recall=0.9)
    assert np.array_equal(c, marked[idx].sum(1))
    i2, d2 = knn(X, k, num_threads=3, cell=64, approx=True, recall=0.9, compact=True)
    assert np.array_equal(i2, idx) and np.array_equal(d2, dist.astype(np.float32))
    small = blobs(300, 5)  # too small for the approximate search: exact
    assert np.array_equal(knn(small, 5, approx=True)[0], knn(small, 5)[0])
    with pytest.raises(ValueError):
        knn(X, k, approx=True, recall=0)


def _has_v4():
    try:
        with open("/proc/cpuinfo") as f:
            flags = set(next(ln for ln in f if ln.startswith("flags")).split(":", 1)[1].split())
    except (OSError, StopIteration):
        return False
    return {"avx512f", "avx512bw", "avx512cd", "avx512dq", "avx512vl", "avx512_vnni"} <= flags


@pytest.mark.skipif(not _has_v4(), reason="no AVX-512 VNNI on this CPU")
def test_avx512_build_same_as_avx2():
    """the x86-64-v4 build (int8 residuals, vpdpbusd) gives the AVX2 build's results, exact and approximate, and the
    package picks it on this CPU unless ECA_NEIGHBORS_ARCH says otherwise"""
    from eca_neighbors import _core, _core_v4, _lib

    X = blobs(20000, 37, seed=9, dup=200)  # 37 dimensions: a remainder past every vector width
    marked = (np.arange(len(X)) % 5 == 0).view(np.uint8)
    for approx in (False, True):
        a, b = _core.knn(X, 9, 3, 128, False, approx, 0.9), _core_v4.knn(X, 9, 2, 128, False, approx, 0.9)
        assert np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1]) and np.array_equal(a[2][9:11], b[2][9:11])
        ca = _core.knn_counts(X, 9, marked, 4, 128, approx, 0.9)[0]
        assert np.array_equal(ca, _core_v4.knn_counts(X, 9, marked, 1, 128, approx, 0.9)[0])
    # inputs that stress the v4 build's int8 bounds: one dimension, scales 1e-4 to 1e4 with a constant column, one far
    # row stretching its cell's scales, rows far from the origin
    rng = np.random.default_rng(3)
    hard = [
        rng.normal(size=(3000, 1)),
        rng.normal(size=(3000, 6)) * np.array([1e-4, 1, 1e4, 0, 1, 1]),
        np.vstack([rng.normal(size=(2999, 8)), np.full((1, 8), 1e4)]),
        rng.normal(size=(3000, 33)) + 1e3,
    ]
    for Y in hard:
        Y = np.ascontiguousarray(Y, dtype=np.float32)
        for approx in (False, True):
            a, b = _core.knn(Y, 5, 2, 64, False, approx, 0.9), _core_v4.knn(Y, 5, 3, 64, False, approx, 0.9)
            assert np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1])
    assert _lib() is (_core if os.environ.get("ECA_NEIGHBORS_ARCH") == "v3" else _core_v4)


def test_threads_pinned_for_the_call_only():
    """one thread per CPU of the caller's set: pinned during the call (en_pin), the caller's set back after it, the
    same result as one thread"""
    cpus = os.sched_getaffinity(0)
    X = blobs(5000, 8, seed=4)
    got = knn(X, 7, num_threads=len(cpus), approx=True, cell=64)
    assert os.sched_getaffinity(0) == cpus
    one = knn(X, 7, num_threads=1, approx=True, cell=64)
    assert np.array_equal(got[0], one[0]) and np.array_equal(got[1], one[1])


def test_snn_is_seurats_jaccard():
    rng = np.random.default_rng(2)
    n, k = 60, 6
    idx = np.array(
        [rng.choice(np.delete(np.arange(n), i), k, replace=False) for i in range(n)]
    )
    g = snn(idx, prune=1 / 15)
    sets = [set(r) | {i} for i, r in enumerate(idx)]
    want = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            s = len(sets[i] & sets[j])
            want[i, j] = s / (2 * (k + 1) - s)
    want[want < 1 / 15] = 0
    assert (
        sp.isspmatrix_csr(g)
        and np.allclose(g.toarray(), want)
        and (g.diagonal() == 1).all()
    )
    assert (g != g.T).nnz == 0 and g.nnz == np.count_nonzero(want)
    with pytest.raises(ValueError):
        snn(np.array([[0, 1], [0, 2], [0, 1]]))


def test_omp_proc_bind_keeps_the_cpu_set():
    """OMP_PROC_BIND makes libgomp bind the thread that loads it to one CPU; loading the module gives the set back,
    so the default num_threads is still every CPU of the set"""
    code = (
        "import os, numpy as np; a = os.sched_getaffinity(0); import eca_neighbors as e;"
        "e.knn(np.random.default_rng(0).standard_normal((300, 4)).astype(np.float32), 3);"
        "assert os.sched_getaffinity(0) == a and e._threads(None) == len(a), (len(a), len(os.sched_getaffinity(0)))"
    )
    env = dict(os.environ, OMP_PROC_BIND="close", PYTHONPATH=os.pathsep.join(sys.path))
    subprocess.run([sys.executable, "-c", code], env=env, check=True)


def _gpu_ok():
    try:
        from eca_neighbors import _gpu
    except ImportError:
        return False
    return _gpu.device_count() > 0


def test_device_checked():
    X = blobs(500, 5)
    with pytest.raises(ValueError):
        knn(X, 5, device="tpu")
    with pytest.raises(ValueError):
        knn(X, 5, device="cuda")  # the exact search runs on the CPU only
    with pytest.raises(ValueError):
        knn(X, 5, approx=True, devices=1)  # devices is for device="cuda"
    if _gpu_ok():
        for bad in (0, 99, [0, 0], [], [-1]):
            with pytest.raises(ValueError):
                knn(X, 5, approx=True, device="cuda", devices=bad)


def _calib_rows(n, S=4000):
    """en_calib_rows: one sorted position drawn in each of min(n, S) equal ranges (splitmix64 from 0xCA11B8A7E)"""
    S, m, s, out = min(n, S), (1 << 64) - 1, 0xCA11B8A7E, []
    for j in range(S):
        s = (s + 0x9E3779B97F4A7C15) & m
        z = ((s ^ (s >> 30)) * 0xBF58476D1CE4E5B9) & m
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & m
        lo, hi = n * j // S, n * (j + 1) // S
        out.append(lo + ((z ^ (z >> 31)) % (hi - lo)))
    return np.array(out)


@pytest.mark.skipif(not _gpu_ok(), reason="built without CUDA, or no CUDA device")
def test_gpu_index_same_as_cpu():
    """The GPU's index (_gpu.index) is the CPU's bit for bit, its calibration rows' neighbours the exact ones, and the
    budget from them (_core.calibrate) the CPU's: two levels with several cell sizes, one level (fewer than 4 cells),
    one cell; duplicates, far from the origin, half the rows one point."""
    from eca_neighbors import _core, _gpu

    Y = blobs(4000, 8, seed=11)
    Y[::2] = Y[0]
    cases = [
        (blobs(20000, 10, seed=5, dup=300), (16, 64, 512)),
        (blobs(12000, 37, seed=7, dup=200) + np.float32(40), (128,)),
        (Y, (64,)),
        (blobs(1500, 6, seed=3), (512,)),
        (blobs(600, 6, seed=4), (512,)),
    ]
    for X, cell_sizes in cases:
        for cell in cell_sizes:
            want = _core.plan(X, 12, 3, cell, 0.95)
            qid, rc, co, cen, ti, _, _ = _gpu.index(X, 12, cell, 3)
            for w, g in zip(want[:3], (qid, co, cen)):
                assert np.array_equal(w, g), (X.shape, cell)
            assert np.array_equal(rc[qid], np.repeat(np.arange(len(co) - 1), np.diff(co))), (X.shape, cell)
            exact = _core.knn(X, 12, 3, cell)[0]
            assert np.array_equal(ti, exact[qid[_calib_rows(len(X))]]), (X.shape, cell)
            nbr, R, _ = _core.calibrate(X, 12, 3, qid, rc, co, cen, ti, 0.95)
            assert (nbr is None and want[3] is None) or np.array_equal(nbr, want[3]), (X.shape, cell)
            assert R == want[4], (X.shape, cell)


@pytest.mark.skipif(not _gpu_ok(), reason="built without CUDA, or no CUDA device")
@pytest.mark.parametrize("tf32,cells_sh", [("1", "0"), ("0", "1")])
def test_gpu_same_as_cpu(tf32, cells_sh, monkeypatch):
    """device="cuda": the approximate search's result of the CPU, bit for bit: blobs with duplicates and ties, several
    cell sizes and targets, both output types; 2,000 copies of one row (the candidate buffer's last resort); an input
    too small for the approximate search (the exact search, on the CPU). With the tensor cores where there are and
    without; the cells chosen in registers and (ENG_CELLS_SH, as past 543 neighbour cells) in shared memory."""
    monkeypatch.setenv("ECA_NEIGHBORS_CUDA_TF32", tf32)
    monkeypatch.setenv("ENG_CELLS_SH", cells_sh)
    from eca_neighbors import _core, _gpu

    X = blobs(20000, 10, seed=5, dup=300)
    for k, cell, recall, compact in [(12, 64, 0.9, False), (12, 512, 0.95, True), (30, 128, 0.99, False), (1, 64, 0.9, True)]:
        want = knn(X, k, num_threads=3, cell=cell, approx=True, recall=recall, compact=compact)
        got = knn(X, k, num_threads=3, cell=cell, approx=True, recall=recall, compact=compact, device="cuda")
        assert got[0].dtype == want[0].dtype and got[1].dtype == want[1].dtype
        assert np.array_equal(got[0], want[0]) and np.array_equal(got[1], want[1]), (k, cell, recall)
    qid, co, cen, nbr, R, st = _core.plan(X, 12, 2, 64, 0.9)
    assert R == _core.knn(X, 12, 2, 64, False, True, 0.9)[2][9] and nbr.shape == (len(cen), st[12])
    assert np.array_equal(np.sort(qid), np.arange(len(X))) and co[0] == 0 and co[-1] == len(X)
    for R in (50, 700, 5000):  # budgets set by hand
        want = _core.knn(X, 12, 2, 64, False, True, 0.9, R)
        qid, co, cen, nbr, R2, _ = _core.plan(X, 12, 2, 64, 0.9, R)
        got = _gpu.search(X, 12, qid, co, cen, nbr, R2, 2)
        assert np.array_equal(got[0], want[0]) and np.array_equal(got[1], want[1]), R
        got = _gpu.search(X, 12, qid, co, cen, nbr, R2, 2, False, [0, 0, 0])  # three shares (one device here)
        assert np.array_equal(got[0], want[0]) and np.array_equal(got[1], want[1]), R
    want = knn(X, 12, approx=True)
    for devices in (1, [0]):
        got = knn(X, 12, approx=True, device="cuda", devices=devices)
        assert np.array_equal(got[0], want[0]) and np.array_equal(got[1], want[1]), devices
    Y = blobs(4000, 8, seed=11)
    Y[::2] = Y[0]
    for k in (10, 100):
        want = knn(Y, k, cell=64, approx=True, recall=0.95)
        got = knn(Y, k, cell=64, approx=True, recall=0.95, device="cuda")
        assert np.array_equal(got[0], want[0]) and np.array_equal(got[1], want[1]), k
    Z = blobs(12000, 37, seed=7, dup=200) + np.float32(40)  # several tile steps; far from the origin
    for k, recall in ((15, 0.95), (7, 0.99)):
        want = knn(Z, k, cell=128, approx=True, recall=recall)
        got = knn(Z, k, cell=128, approx=True, recall=recall, device="cuda")
        assert np.array_equal(got[0], want[0]) and np.array_equal(got[1], want[1]), k
    small = blobs(300, 5)
    assert np.array_equal(knn(small, 5, approx=True, device="cuda")[0], knn(small, 5)[0])
