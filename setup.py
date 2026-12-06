import os

import numpy as np
from Cython.Build import cythonize
from setuptools import Extension, setup

# AVX2 + FMA (x86-64-v3) is the floor: the distance kernel is written with its intrinsics. No -ffast-math and no FMA
# contraction in C: the error bounds and the double distances assume IEEE rounding as written.
march = os.environ.get("ECA_NEIGHBORS_MARCH", "-march=x86-64-v3")
args = ["-O3", "-fopenmp", "-ffp-contract=off", "-fno-math-errno"] + (
    [march] if march else []
)
ext = Extension(
    "eca_neighbors._core",
    ["eca_neighbors/_core.pyx"],
    include_dirs=[np.get_include(), "eca_neighbors"],
    depends=["eca_neighbors/_knn.h"],
    define_macros=[("NPY_NO_DEPRECATED_API", "NPY_1_17_API_VERSION")],
    extra_compile_args=args,
    extra_link_args=["-fopenmp"],
)
setup(
    ext_modules=cythonize(
        [ext],
        compiler_directives={
            "language_level": "3",
            "boundscheck": False,
            "wraparound": False,
            "cdivision": True,
        },
    )
)
