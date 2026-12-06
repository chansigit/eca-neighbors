"""k-nearest neighbours and the shared-nearest-neighbour graph of a cells x dimensions embedding, on the CPU.

knn(X, k) finds each row's k nearest other rows (Euclidean) with an inverted-file index: k-means cells, the rows
sorted by cell, and a search of the other cells ordered and pruned by the Voronoi half-space bound (no point of cell b
is closer to q than (|q - c_b|^2 - |q - c_a|^2) / (2 |c_a - c_b|), c_a the centroid of q's own cell). With
`slack=1` the bound is used as it is and the search is exact; a larger slack visits a cell only while slack x bound
is below the k-th distance found so far, which trades a little recall for much less work. Within a cell the rows
are sorted by their distance rho to the centroid, largest first, and only the prefix with rho >= |q - c_b| - r can
hold a point within r of q (triangle inequality). Distances are dot
products in numba kernels (no BLAS), every query block is searched by one thread in a fixed order, so the result
does not depend on the number of threads. snn(indices) is Seurat's shared-nearest-neighbour graph of such
neighbours."""

import os
import time

import numba as nb
import numpy as np
import scipy.sparse as sp

__version__ = "0.0.1"
__all__ = ["knn", "snn"]

# queries searched together (the rows of one k-means cell, or part of a large one)
_BLOCK = 256
# heap slots beyond k: candidates are ranked by float32 dot products, the k kept by float64 distances
_EXTRA = 2
# queries scanned together within a block, grouped by how far into a cell they need to go
_SUB = 32
# blocks per parallel task (scratch arrays allocated once per task)
_GROUP = 8
# centroids per pass of the assignment
_CHUNK = 128
# k-means is trained on at most this many rows per cell (a random sample), then every row is assigned once
_TRAIN = 64


def _threads(num_threads):
    n = len(os.sched_getaffinity(0)) if num_threads is None else int(num_threads)
    return max(1, min(n, nb.config.NUMBA_NUM_THREADS))


@nb.njit(cache=True, fastmath=True)
def _dots(Q, nq, XT, s, e, out):
    """out[i * p + j] = Q[i] . XT[:, s + j] for i < nq rounded up to 4 (Q has that many rows), j < p = e - s.
    Four queries share each load of the points (transposed, d x n, d a multiple of 3)."""
    p = e - s
    d = Q.shape[1]
    for i in range(0, nq, 4):
        o0 = out[i * p : (i + 1) * p]
        o1 = out[(i + 1) * p : (i + 2) * p]
        o2 = out[(i + 2) * p : (i + 3) * p]
        o3 = out[(i + 3) * p : (i + 4) * p]
        for j in range(p):
            o0[j] = 0
            o1[j] = 0
            o2[j] = 0
            o3[j] = 0
        for t in range(0, d, 3):
            a0, a1, a2 = Q[i, t], Q[i, t + 1], Q[i, t + 2]
            b0, b1, b2 = Q[i + 1, t], Q[i + 1, t + 1], Q[i + 1, t + 2]
            c0, c1, c2 = Q[i + 2, t], Q[i + 2, t + 1], Q[i + 2, t + 2]
            e0, e1, e2 = Q[i + 3, t], Q[i + 3, t + 1], Q[i + 3, t + 2]
            r0 = XT[t, s:e]
            r1 = XT[t + 1, s:e]
            r2 = XT[t + 2, s:e]
            for j in range(p):
                x0 = r0[j]
                x1 = r1[j]
                x2 = r2[j]
                o0[j] += x0 * a0 + x1 * a1 + x2 * a2
                o1[j] += x0 * b0 + x1 * b1 + x2 * b2
                o2[j] += x0 * c0 + x1 * c1 + x2 * c2
                o3[j] += x0 * e0 + x1 * e1 + x2 * e2


@nb.njit(parallel=True, cache=True, fastmath=True)
def _assign(Xs, centT, labels):
    """Nearest centroid of each row (ties: the lower index); rows in fixed blocks, the same for any thread count.
    Centroids in chunks of _CHUNK, so the four output rows _dots updates stay in the L1 cache."""
    n, d = Xs.shape
    C = centT.shape[1]
    cn = np.zeros(C, np.float32)
    for t in range(d):
        for c in range(C):
            cn[c] += centT[t, c] * centT[t, c]
    nblocks = (n + _BLOCK - 1) // _BLOCK
    for g in nb.prange((nblocks + _GROUP - 1) // _GROUP):
        Q = np.zeros((_BLOCK, d), np.float32)
        G = np.empty(_BLOCK * _CHUNK, np.float32)
        for b in range(g * _GROUP, min(nblocks, (g + 1) * _GROUP)):
            s0 = b * _BLOCK
            m = min(n, s0 + _BLOCK) - s0
            Q[:m] = Xs[s0 : s0 + m]
            best = np.full(m, np.inf, np.float32)
            for c0 in range(0, C, _CHUNK):
                p = min(C, c0 + _CHUNK) - c0
                _dots(Q, m, centT, c0, c0 + p, G)
                for i in range(m):
                    row = G[i * p : (i + 1) * p]
                    for c in range(p):
                        row[c] = cn[c0 + c] - 2 * row[c]
                    v = _min(row)
                    if v < best[i]:
                        best[i] = v
                        c = 0
                        while row[c] != v:
                            c += 1
                        labels[s0 + i] = c0 + c


@nb.njit(cache=True)
def _update(X, labels, cent):
    """Centroids as float64 means in row order (one thread: deterministic); an empty cell keeps its centroid."""
    C, d = cent.shape
    sums = np.zeros((C, d), np.float64)
    cnt = np.zeros(C, np.int64)
    for i in range(X.shape[0]):
        c = labels[i]
        cnt[c] += 1
        for j in range(d):
            sums[c, j] += X[i, j]
    for c in range(C):
        if cnt[c] > 0:
            for j in range(d):
                cent[c, j] = sums[c, j] / cnt[c]


@nb.njit(cache=True, inline="always")
def _after(d1, i1, d2, i2):
    """(d1, i1) comes after (d2, i2): larger distance, ties by index."""
    return d1 > d2 or (d1 == d2 and i1 > i2)


@nb.njit(cache=True)
def _heap_replace(hd, hi, d, i):
    """Replace the top (last in (distance, index) order) of the max-heap hd/hi by (d, i) and sift down."""
    k = hd.shape[0]
    p = 0
    while True:
        c = 2 * p + 1
        if c >= k:
            break
        if c + 1 < k and _after(hd[c + 1], hi[c + 1], hd[c], hi[c]):
            c += 1
        if not _after(hd[c], hi[c], d, i):
            break
        hd[p] = hd[c]
        hi[p] = hi[c]
        p = c
    hd[p] = d
    hi[p] = i


@nb.njit(cache=True, fastmath=True)
def _scan(Qg, qrows, cnt, q0, XT, xn, order, s, e, G, hd, hi):
    """Squared distances |q|^2 + |x|^2 - 2 q.x (float32) of the cnt gathered queries, rows qrows of the block starting
    at sorted row q0, to the points s..e (sorted numbering) into the queries' heaps, which hold input indices. A
    query's row is first counted for values that can enter its heap (a vectorised count; numba does not vectorise
    minima), and only such rows are walked."""
    p = e - s
    _dots(Qg, cnt, XT, s, e, G)
    xs = xn[s:e]
    walked = 0
    inserted = 0
    for t in range(cnt):
        row = qrows[t]
        qn = xn[q0 + row]
        top = hd[row, 0]
        gt = G[t * p : (t + 1) * p]
        c = 0
        for j in range(p):
            c += qn + (xs[j] - 2 * gt[j]) <= top
        if c == 0:
            continue
        walked += p
        me = q0 + row - s
        for j in range(p):
            v = qn + (xs[j] - 2 * gt[j])
            if v <= top and j != me:
                i = order[s + j]
                if v < top or i < hi[row, 0]:
                    _heap_replace(hd[row], hi[row], v, i)
                    top = hd[row, 0]
                    inserted += 1
    return walked, inserted


@nb.njit(cache=True, fastmath=True)
def _min(a):
    """Minimum of a float32 array in eight running lanes (numba's min() reduction is not vectorised)."""
    n = a.shape[0]
    m0 = m1 = m2 = m3 = m4 = m5 = m6 = m7 = np.float32(np.inf)
    j = 0
    while j + 8 <= n:
        m0 = a[j] if a[j] < m0 else m0
        m1 = a[j + 1] if a[j + 1] < m1 else m1
        m2 = a[j + 2] if a[j + 2] < m2 else m2
        m3 = a[j + 3] if a[j + 3] < m3 else m3
        m4 = a[j + 4] if a[j + 4] < m4 else m4
        m5 = a[j + 5] if a[j + 5] < m5 else m5
        m6 = a[j + 6] if a[j + 6] < m6 else m6
        m7 = a[j + 7] if a[j + 7] < m7 else m7
        j += 8
    while j < n:
        m0 = a[j] if a[j] < m0 else m0
        j += 1
    m0 = m1 if m1 < m0 else m0
    m2 = m3 if m3 < m2 else m2
    m4 = m5 if m5 < m4 else m4
    m6 = m7 if m7 < m6 else m6
    m0 = m2 if m2 < m0 else m0
    m4 = m6 if m6 < m4 else m4
    return m4 if m4 < m0 else m0


@nb.njit(parallel=True, cache=True, fastmath=True)
def _search(Xs, XT, xn, nrho, order, starts, xmax, cent, blocks, h, slack, nbr, work):
    """For each block of queries (rows of one cell): its own cell, then the other cells in increasing order of the
    block's smallest bound, each cell only for the queries it can still improve; h nearest kept per query. A cell's
    points are sorted by their distance rho to its centroid, largest first (nrho = -rho), and only the ones with
    rho >= |q - c_b| - r can be within r of q (triangle inequality): a prefix, the longest any query needs."""
    C, d = cent.shape
    cn = np.zeros(C, np.float32)
    for c in range(C):
        for j in range(d):
            cn[c] += cent[c, j] * cent[c, j]
    Cp = (C + 3) // 4 * 4
    centP = np.zeros((Cp, d), np.float32)
    centP[:C] = cent
    maxsize = 0
    for c in range(C):
        maxsize = max(maxsize, starts[c + 1] - starts[c])
    # scratch once per group of blocks: large arrays allocated per block were mapped and faulted in each time, and
    # the page faults of all threads queue on one lock (numba's thread id would do, but stops the cache)
    nblocks = blocks.shape[0]
    for g in nb.prange((nblocks + _GROUP - 1) // _GROUP):
        HD = np.empty((_BLOCK, h), np.float32)
        HI = np.empty((_BLOCK, h), np.int64)
        Qg = np.zeros((_BLOCK, d), np.float32)
        G = np.empty(_BLOCK * maxsize, np.float32)
        LH = np.empty(Cp * _BLOCK, np.float32)
        for bi in range(g * _GROUP, min(nblocks, (g + 1) * _GROUP)):
            A = blocks[bi, 0]
            q0 = blocks[bi, 1]
            m = blocks[bi, 2] - q0
            hd = HD[:m]
            hi = HI[:m]
            hd[:] = np.inf
            hi[:] = -1
            qrows = np.arange(m)
            cq = np.empty(m, np.int64)
            pq = np.empty(m, np.int64)
            # own cell
            Qg[:m] = Xs[q0 : q0 + m]
            wk, ins = _scan(Qg, qrows, m, q0, XT, xn, order, starts[A], starts[A + 1], G, hd, hi)
            w = m * (starts[A + 1] - starts[A])
            calls = 1
            padded = (m + 3) // 4 * 4 * (starts[A + 1] - starts[A])
            # bounds: lhs[b, t] = |q_t - c_b|^2 - |q_t - c_A|^2 (less a float32 margin); cell b is >= lhs / (2|c_A - c_b|)
            lhs = LH[: Cp * m]
            _dots(centP, C, XT, q0, q0 + m, lhs)
            cc = np.empty(C, np.float32)
            for b in range(C):
                t2 = np.float32(0)
                for j in range(d):
                    x = cent[A, j] - cent[b, j]
                    t2 += x * x
                cc[b] = 2 * np.sqrt(t2)
            la = np.empty(m, np.float32)
            qs = np.empty(m, np.float32)
            for t in range(m):
                la[t] = cn[A] - 2 * lhs[A * m + t]
                qs[t] = xn[q0 + t] + cn[A]
            bmin = np.empty(C, np.float32)
            for b in range(C):
                sb = cn[b] + xmax[b]
                lb = lhs[b * m : (b + 1) * m]
                for t in range(m):
                    lb[t] = cn[b] - 2 * lb[t] - la[t] - np.float32(1e-5) * (qs[t] + sb)
                lo = _min(lb)
                bmin[b] = slack * lo / cc[b] if cc[b] > 0 else np.float32(-np.inf)
            r = np.empty(m, np.float32)
            rmax = np.float32(0)
            for t in range(m):
                r[t] = np.sqrt(max(hd[t, 0], np.float32(0)))
                rmax = max(rmax, r[t])
            cand = np.empty(C, np.int64)
            nc = 0
            for b in range(C):
                if b != A and bmin[b] < rmax:
                    cand[nc] = b
                    nc += 1
            cand = cand[:nc]
            seq = np.argsort(bmin[cand], kind="mergesort")
            for o in range(nc):
                b = cand[seq[o]]
                if bmin[b] >= rmax:
                    break
                cnt = 0
                lb = lhs[b * m : (b + 1) * m]
                ccb = cc[b] / slack
                s_b = starts[b]
                cell = nrho[s_b : starts[b + 1]]
                for t in range(m):
                    if lb[t] < ccb * r[t]:
                        # |q - c_b| from below (lb + la is |c_b|^2 - 2 q.c_b less the float32 margin); the points with
                        # rho >= |q - c_b| - r, a prefix of the cell
                        dq = np.sqrt(max(xn[q0 + t] + lb[t] + la[t], np.float32(0)))
                        need = np.searchsorted(cell, -(dq - r[t] * np.float32(1.00001) - np.float32(1e-5) * dq), side="right")
                        if need > 0:
                            cq[cnt] = t
                            pq[cnt] = need
                            cnt += 1
                if cnt == 0:
                    continue
                # longest prefix first, in groups of _SUB queries each scanned as far as its first needs
                by = np.argsort(-pq[:cnt], kind="mergesort")
                for g0 in range(0, cnt, _SUB):
                    g1 = min(cnt, g0 + _SUB)
                    for u in range(g0, g1):
                        t = cq[by[u]]
                        qrows[u - g0] = t
                        Qg[u - g0] = Xs[q0 + t]
                    p = pq[by[g0]]
                    _scan(Qg, qrows, g1 - g0, q0, XT, xn, order, s_b, s_b + p, G, hd, hi)
                    w += (g1 - g0) * p
                    padded += (g1 - g0 + 3) // 4 * 4 * p
                calls += 1
                rmax = np.float32(0)
                for t in range(m):
                    r[t] = np.sqrt(max(hd[t, 0], np.float32(0)))
                    rmax = max(rmax, r[t])
            work[bi, 0] = w
            work[bi, 1] = calls
            work[bi, 2] = padded
            work[bi, 3] = wk
            work[bi, 4] = ins
            nbr[q0 : q0 + m] = hi


@nb.njit(parallel=True, cache=True)
def _finish(X, order, nbr, k, out_i, out_d):
    """The k nearest of each row's candidates by float64 distance from the input, sorted by (distance, index), in
    input numbering (candidates already are)."""
    n, h = nbr.shape
    d = X.shape[1]
    for r in nb.prange(n):
        i = order[r]
        ids = np.sort(nbr[r])
        dd = np.empty(h, np.float64)
        for j in range(h):
            s = 0.0
            if ids[j] < 0:
                s = np.inf
            else:
                for t in range(d):
                    x = np.float64(X[i, t]) - np.float64(X[ids[j], t])
                    s += x * x
            dd[j] = np.sqrt(s)
        o = np.argsort(dd, kind="mergesort")
        for j in range(k):
            out_i[i, j] = ids[o[j]]
            out_d[i, j] = dd[o[j]]


def knn(X, k, num_threads=None, slack=1.0, cells=None, iterations=4, seed=0):
    """Each row's k nearest other rows of X by Euclidean distance.

    X: rows x dimensions (searched in float32; distances returned in float64 from X as given). k: 1 <= k < rows.
    num_threads: default the CPUs of the process's affinity mask, which is never changed. slack: 1 is exact (up to
    float32 rounding of distances within ~1e-5 of each other); above 1 approximate, faster. cells, iterations, seed:
    the k-means index (default n / 600 cells, 4 iterations).
    Returns (indices int64 rows x k, distances float64 rows x k), each row sorted by distance, ties by index. The
    same for any num_threads."""
    X = np.ascontiguousarray(X, dtype=np.float32)
    if X.ndim != 2:
        raise ValueError("X must be 2-dimensional")
    n, d = X.shape
    k = int(k)
    if not 1 <= k < n:
        raise ValueError(f"k is {k}, but must be >= 1 and < the number of rows ({n})")
    if not np.isfinite(X).all():
        raise ValueError("X has NaN or infinite values")
    if slack < 1:
        raise ValueError("slack must be >= 1")
    h = min(k + _EXTRA, n - 1)
    # ponytail: n / 600 measured best at 60k-412k rows (docs/experiments.md); re-measure at millions
    C = int(cells) if cells is not None else max(1, n // 600)
    C = min(max(C, 1), n)
    before = nb.get_num_threads()
    nb.set_num_threads(_threads(num_threads))
    try:
        # centred, dimensions padded with zeros to a multiple of 3
        dp = (d + 2) // 3 * 3
        Xc = np.zeros((n, dp), np.float32)
        Xc[:, :d] = X - X.mean(axis=0, dtype=np.float64).astype(np.float32)
        t0 = time.perf_counter()
        rng = np.random.default_rng(seed)
        train = Xc if _TRAIN * C >= n else Xc[np.sort(rng.choice(n, _TRAIN * C, replace=False))]
        cent = np.ascontiguousarray(train[np.sort(rng.choice(len(train), C, replace=False))])
        labels = np.empty(len(train), np.int64)
        for it in range(iterations):
            _assign(train, np.ascontiguousarray(cent.T), labels)
            _update(train, labels, cent)
        del train
        labels = np.empty(n, np.int64)
        _assign(Xc, np.ascontiguousarray(cent.T), labels)
        cnt = np.bincount(labels, minlength=C)
        keep = cnt > 0
        cent = np.ascontiguousarray(cent[keep])
        labels = (np.cumsum(keep) - 1)[labels]
        cnt = cnt[keep]
        C = cent.shape[0]
        # by cell, and within a cell by the distance to its centroid, largest first (ties by row)
        rho = np.sqrt(np.einsum("ij,ij->i", Xc - cent[labels], Xc - cent[labels])).astype(np.float32)
        order = np.lexsort((-rho, labels))
        nrho = np.ascontiguousarray(-rho[order])
        Xs = np.ascontiguousarray(Xc[order])
        del Xc
        XT = np.ascontiguousarray(Xs.T)
        xn = np.einsum("ij,ij->i", Xs, Xs).astype(np.float32)
        starts = np.zeros(C + 1, np.int64)
        np.cumsum(cnt, out=starts[1:])
        xmax = np.maximum.reduceat(xn, starts[:-1]).astype(np.float32)
        blocks = np.array(
            [
                (c, s, min(s + _BLOCK, starts[c + 1]))
                for c in range(C)
                for s in range(starts[c], starts[c + 1], _BLOCK)
            ],
            np.int64,
        )
        t1 = time.perf_counter()
        nbr = np.empty((n, h), np.int64)
        work = np.zeros((len(blocks), 5), np.int64)
        with nb.parallel_chunksize(1):
            _search(
                Xs,
                XT,
                xn,
                nrho,
                order,
                starts,
                xmax,
                cent,
                blocks,
                h,
                np.float32(slack),
                nbr,
                work,
            )
        t2 = time.perf_counter()
        out_i = np.empty((n, k), np.int64)
        out_d = np.empty((n, k), np.float64)
        _finish(X, order, nbr, k, out_i, out_d)
    finally:
        nb.set_num_threads(before)
    knn.last_work = work.sum(axis=0)
    knn.last_seconds = (t1 - t0, t2 - t1, time.perf_counter() - t2)
    return out_i, out_d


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
