"""eca_neighbors against brute force: exact at slack 1, the same result on any number of threads, Seurat's SNN."""

import numpy as np
import pytest
import scipy.sparse as sp

from eca_neighbors import knn, snn


def brute(X, k):
    from scipy.spatial.distance import cdist

    d = cdist(np.asarray(X, np.float64), np.asarray(X, np.float64))
    np.fill_diagonal(d, np.inf)
    order = np.lexsort((np.broadcast_to(np.arange(len(X)), d.shape), d), axis=1)[:, :k]
    return order, np.take_along_axis(d, order, 1)


def blobs(n, d, seed=0):
    rng = np.random.default_rng(seed)
    centres = rng.normal(scale=6, size=(12, d))
    X = centres[rng.integers(12, size=n)] + rng.normal(size=(n, d)) * rng.uniform(
        0.3, 2, size=(n, 1)
    )
    return X.astype(np.float32)


@pytest.mark.parametrize("d", [1, 7, 30])
@pytest.mark.parametrize("k", [1, 5, 29])
def test_exact_against_brute_force(d, k):
    X = blobs(1500, d, seed=d + k)
    idx, dist = knn(X, k, cells=12)
    want_idx, want_dist = brute(X, k)
    assert (
        idx.dtype == np.int64 and dist.dtype == np.float64 and idx.shape == (len(X), k)
    )
    np.testing.assert_allclose(dist, want_dist, rtol=1e-5, atol=1e-6)
    # the same neighbours wherever the k-th distance is not tied within float32 rounding
    clear = (
        want_dist[:, -1] * (1 + 1e-5)
        < np.sort(brute(X, min(k + 1, len(X) - 1))[1], 1)[:, -1]
    )
    assert clear.mean() > 0.9
    assert all(set(a) == set(b) for a, b in zip(idx[clear], want_idx[clear]))
    assert (np.diff(dist, axis=1) >= 0).all() and not (
        idx == np.arange(len(X))[:, None]
    ).any()


def test_the_same_for_any_number_of_threads():
    X = blobs(4000, 30, seed=3)
    one = knn(X, 15, num_threads=1)
    for t in (2, 3, 4):
        other = knn(X, 15, num_threads=t)
        assert np.array_equal(one[0], other[0]) and np.array_equal(one[1], other[1])


def test_slack_trades_a_little_recall():
    X = blobs(3000, 30, seed=5)
    want = brute(X, 10)[1][:, -1:]
    _, dist = knn(X, 10, slack=2.0)
    assert (dist <= want * (1 + 1e-5)).mean() > 0.99


def test_duplicates_tie_by_index_and_bad_input():
    X = np.repeat(blobs(50, 4), 3, axis=0)  # every row three times
    idx, dist = knn(X, 2)
    assert (dist == 0).all()
    copies = (np.arange(150) // 3)[:, None] * 3 + np.arange(3)
    assert all(set(i) == set(c) - {r} for r, (i, c) in enumerate(zip(idx, copies)))
    assert knn(X[:2], 1)[0].tolist() == [[1], [0]]
    with pytest.raises(ValueError):
        knn(X[:5], 5)
    with pytest.raises(ValueError):
        knn(np.full((5, 2), np.nan), 2)
    with pytest.raises(ValueError):
        knn(X, 2, slack=0.5)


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
