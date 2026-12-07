import os

import numpy as np
from Cython.Build import cythonize
from setuptools import Extension, setup

# Two builds of the same C: _core for x86-64-v3 (AVX2 + FMA, the floor: the kernel is written with its intrinsics)
# and _core_v4 for x86-64-v4 + VNNI (the distance bounds from int8 residuals by vpdpbusd); __init__.py picks one at
# run time, the same results from both. No -ffast-math and no FMA contraction in C: the error bounds and the double
# distances assume IEEE rounding as written.
base = ["-O3", "-fopenmp", "-ffp-contract=off", "-fno-math-errno"]
march = os.environ.get("ECA_NEIGHBORS_MARCH", "-march=x86-64-v3")


def ext(name, flags):
    return Extension(
        f"eca_neighbors.{name}",
        [f"eca_neighbors/{name}.pyx"],
        include_dirs=[np.get_include(), "eca_neighbors"],
        depends=["eca_neighbors/_knn.h", "eca_neighbors/_core.pyx"],
        define_macros=[("NPY_NO_DEPRECATED_API", "NPY_1_17_API_VERSION")],
        extra_compile_args=base + flags,
        extra_link_args=["-fopenmp"],
    )


setup(
    ext_modules=cythonize(
        [ext("_core", [march] if march else []), ext("_core_v4", ["-march=x86-64-v4", "-mavx512vnni"])],
        compiler_directives={
            "language_level": "3",
            "boundscheck": False,
            "wraparound": False,
            "cdivision": True,
        },
    )
)
