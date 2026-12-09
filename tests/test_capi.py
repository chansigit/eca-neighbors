"""The C interface (eca_neighbors.h) through ctypes: knn and knn_counts the same as the Python package's, bit for bit,
for any number of threads and from both builds (v4 where the CPU has it); its argument checks."""

import ctypes
import os

import numpy as np
import pytest

import eca_neighbors
from eca_neighbors import knn, knn_counts

D = os.path.dirname(eca_neighbors.__file__)
F32 = np.ctypeslib.ndpointer(np.float32, flags="C")
I32 = np.ctypeslib.ndpointer(np.int32, flags="C")
U8 = np.ctypeslib.ndpointer(np.uint8, flags="C")
ARGS = [
    F32,
    ctypes.c_int64,
    ctypes.c_int,
    ctypes.c_int,
    ctypes.c_int,
    ctypes.c_double,
    ctypes.c_int,
]


def load(name):
    lib = ctypes.CDLL(os.path.join(D, name))
    lib.eca_neighbors_version.restype = ctypes.c_char_p
    lib.eca_neighbors_init.restype = ctypes.c_char_p
    lib.eca_neighbors_knn.argtypes = ARGS + [I32, F32, ctypes.c_char_p, ctypes.c_int]
    lib.eca_neighbors_knn_counts.argtypes = ARGS + [
        U8,
        I32,
        ctypes.c_char_p,
        ctypes.c_int,
    ]
    return lib


LIBS = [load("libeca_neighbors.so"), load("libeca_neighbors_v4.so")]
RUNS = [lib for lib in LIBS if lib.eca_neighbors_init() is None]


def c_knn(lib, X, k, approx, recall, threads):
    n, d = X.shape
    idx, dist, err = (
        np.empty((n, k), np.int32),
        np.empty((n, k), np.float32),
        ctypes.create_string_buffer(256),
    )
    assert (
        lib.eca_neighbors_knn(X, n, d, k, approx, recall, threads, idx, dist, err, 256)
        == 0
    ), err.value
    return idx, dist


def c_counts(lib, X, k, marked, approx, recall, threads):
    counts, err = np.empty(len(X), np.int32), ctypes.create_string_buffer(256)
    ret = lib.eca_neighbors_knn_counts(
        X, len(X), X.shape[1], k, approx, recall, threads, marked, counts, err, 256
    )
    assert ret == 0, err.value
    return counts


def data(n=6000, d=20, seed=0):
    g = np.random.default_rng(seed)
    return (g.normal(size=(n, d)) + 4 * g.integers(0, 6, size=(n, 1))).astype(
        np.float32
    )


def test_identity():
    for lib in LIBS:
        assert lib.eca_neighbors_abi() == 1
        assert (
            lib.eca_neighbors_version().decode().split("+")[0]
            == eca_neighbors.__version__
        )
    assert (
        LIBS[0].eca_neighbors_init() is None
    )  # the v3 build runs wherever the package does
    assert len({lib.eca_neighbors_version() for lib in LIBS}) == 1


@pytest.mark.parametrize("approx", [0, 1])
def test_knn_same_as_python(approx):
    X = data()
    ref = knn(X, 15, 4, approx=bool(approx), recall=0.9, compact=True)
    for lib in RUNS:
        for t in (1, 3, 4):
            idx, dist = c_knn(lib, X, 15, approx, 0.9, t)
            assert np.array_equal(idx, ref[0]) and np.array_equal(dist, ref[1])


@pytest.mark.parametrize("approx", [0, 1])
def test_counts_same_as_python(approx):
    X = data(seed=1)
    marked = (np.random.default_rng(2).random(len(X)) < 0.3).astype(np.uint8)
    ref = knn_counts(X, 15, marked.astype(bool), 4, approx=bool(approx), recall=0.9)
    for lib in RUNS:
        for t in (1, 4):
            assert np.array_equal(c_counts(lib, X, 15, marked, approx, 0.9, t), ref)


def test_bad_arguments():
    X = data(100, 5)
    idx, dist, err = (
        np.empty((100, 99), np.int32),
        np.empty((100, 99), np.float32),
        ctypes.create_string_buffer(256),
    )
    lib = LIBS[0]
    for n, d, k, approx, recall, t in [
        (100, 5, 100, 0, 0.9, 1),
        (100, 5, 0, 0, 0.9, 1),
        (100, 0, 5, 0, 0.9, 1),
        (100, 5, 5, 1, 0.0, 1),
        (100, 5, 5, 1, 1.5, 1),
        (100, 5, 5, 0, 0.9, 0),
        (2**31, 5, 5, 0, 0.9, 1),
    ]:
        err.value = b""
        assert (
            lib.eca_neighbors_knn(X, n, d, k, approx, recall, t, idx, dist, err, 256)
            == 1
        )
        assert err.value.startswith(b"eca_neighbors: ")
