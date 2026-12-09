import os

import numpy as np
from Cython.Build import cythonize
from setuptools import Extension, setup
from setuptools.command.build_ext import build_ext

# Two builds of the same C: _core for x86-64-v3 (AVX2 + FMA, the floor: the kernel is written with its intrinsics)
# and _core_v4 for x86-64-v4 + VNNI (the distance bounds from int8 residuals by vpdpbusd); __init__.py picks one at
# run time, the same results from both. No -ffast-math and no FMA contraction in C: the error bounds and the double
# distances assume IEEE rounding as written.
base = ["-O3", "-fopenmp", "-ffp-contract=off", "-fno-math-errno"]
march = os.environ.get("ECA_NEIGHBORS_MARCH", "-march=x86-64-v3")

# ECA_NEIGHBORS_CUDA=<CUDA toolkit>: build _gpu too, the approximate search on NVIDIA GPUs (device="cuda"), its CUDA
# runtime linked statically (the module needs only the driver). ECA_NEIGHBORS_CUDA_OBJ=<object>: _gpu.cu compiled
# already (used when the file exists, else compiled there): CUDA 12.8's headers do not compile against glibc 2.41's.
CUDA = os.environ.get("ECA_NEIGHBORS_CUDA", "")
CUDA_OBJ = os.environ.get("ECA_NEIGHBORS_CUDA_OBJ", "")
CUDA_ARCHS = os.environ.get("ECA_NEIGHBORS_CUDA_ARCHS", "70,75,80,86,89,90").split(",")


# The C interface (eca_neighbors.h, capi.c): libeca_neighbors.so and libeca_neighbors_v4.so next to the modules,
# compiled as _core and _core_v4 are (the same flags, symbols hidden but the interface's). Their version string is the
# package's plus ECA_NEIGHBORS_LOCAL when set (a build from an unreleased commit: "+g<commit>").
V4 = ["-march=x86-64-v4", "-mavx512vnni"]
LIBS = [("libeca_neighbors", [march] if march else []), ("libeca_neighbors_v4", V4)]


class BuildExt(build_ext):
    def run(self):
        super().run()
        out = os.path.dirname(self.get_ext_fullpath("eca_neighbors._core"))
        version = self.distribution.get_version() + os.environ.get("ECA_NEIGHBORS_LOCAL", "")
        for name, flags in LIBS:
            objs = self.compiler.compile(
                ["eca_neighbors/capi.c"],
                output_dir=os.path.join(self.build_temp, name),
                include_dirs=["eca_neighbors"],
                macros=[("ECA_NEIGHBORS_VERSION", f'"{version}"')],
                extra_postargs=base + flags + ["-fvisibility=hidden"],
                depends=["eca_neighbors/_knn.h", "eca_neighbors/eca_neighbors.h"],
            )
            self.compiler.link_shared_object(
                objs, os.path.join(out, f"{name}.so"), extra_postargs=["-fopenmp", f"-Wl,-soname,{name}.so"]
            )

    def build_extension(self, ext):
        if ext.name == "eca_neighbors._gpu":
            obj = CUDA_OBJ
            if not (obj and os.path.exists(obj)):
                # every GPU generation from Volta on, PTX for later ones
                obj = obj or os.path.join(self.build_temp, "_gpu.o")
                os.makedirs(os.path.dirname(obj) or ".", exist_ok=True)
                gencode = [f"-gencode=arch=compute_{a},code=sm_{a}" for a in CUDA_ARCHS]
                gencode.append(f"-gencode=arch=compute_{CUDA_ARCHS[-1]},code=compute_{CUDA_ARCHS[-1]}")
                self.spawn([os.path.join(CUDA, "bin", "nvcc"), "-O3", "-std=c++17", "-Xcompiler",
                            "-fPIC,-fvisibility=hidden,-fopenmp", *gencode, "-c", "eca_neighbors/_gpu.cu", "-o", obj])
            ext.extra_objects = [obj]
        super().build_extension(ext)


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


exts = [ext("_core", [march] if march else []), ext("_core_v4", V4)]
if CUDA:
    exts.append(Extension(
        "eca_neighbors._gpu",
        ["eca_neighbors/_gpu.pyx"],
        include_dirs=[np.get_include()],
        depends=["eca_neighbors/_gpu.cu"],
        define_macros=[("NPY_NO_DEPRECATED_API", "NPY_1_17_API_VERSION")],
        language="c++",
        extra_compile_args=["-O2"],
        extra_link_args=["-fopenmp", f"-L{CUDA}/lib64", "-lcudart_static", "-ldl", "-lrt", "-lpthread"],
    ))

setup(
    ext_modules=cythonize(
        exts,
        compiler_directives={
            "language_level": "3",
            "boundscheck": False,
            "wraparound": False,
            "cdivision": True,
        },
    ),
    cmdclass={"build_ext": BuildExt},
)
