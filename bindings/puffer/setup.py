"""Build the viper_binding extension:  python setup.py build_ext --inplace   (from bindings/puffer)."""
import glob
import os
import sys
from setuptools import setup, Extension

root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
core_src = sorted(glob.glob(os.path.join(root, "core", "src", "*.c")))
if sys.platform == "win32":
    cargs = ["/O2", "/GL", "/arch:AVX2", "/fp:precise", "/std:c11", "/D_CRT_SECURE_NO_WARNINGS"]   # /GL: cross-module inlining
    largs = ["/LTCG"]
else:
    # VIPER_MARCH: target CPU (default: this machine's).  -ffp-contract=off keeps the physics matching the MSVC and GPU builds.
    cargs = ["-O3", "-march=" + os.environ.get("VIPER_MARCH", "native"), "-ffp-contract=off", "-funroll-loops", "-fno-math-errno",
             "-std=c11"]
    largs = ["-lm", "-lpthread"]

setup(
    name="viper_binding",
    version="0.1",
    ext_modules=[Extension(
        "viper_binding",
        sources=[os.path.join(os.path.dirname(__file__), "binding.c")] + core_src,
        include_dirs=[os.path.join(root, "core", "include")],
        extra_compile_args=cargs,
        extra_link_args=largs,
    )],
)
