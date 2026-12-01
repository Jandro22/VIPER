"""c99lib.py - builds libviper as a shared library for the parity tests and returns it with the C99 brain's argument types set."""
import ctypes
import os
import subprocess
import tempfile

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def build_nn_library():
    windows = os.name == "nt"
    out = os.path.join(ROOT, "build", "viper_nn.dll" if windows else "libviper_nn.so")
    os.makedirs(os.path.join(ROOT, "build", "o_nn"), exist_ok=True)
    names = [n for n in sorted(os.listdir(os.path.join(ROOT, "core", "src"))) if n.endswith(".c")]
    if windows:
        bat = os.path.join(tempfile.mkdtemp(prefix="vnnlib_"), "b.bat")
        with open(bat, "w") as f:
            f.write(f'@echo off\ncall "{os.path.join(ROOT, "tools", "vcvars.bat")}" || exit /b 1\n')
            srcs = " ".join(f"core\\src\\{n}" for n in names)
            f.write(f'cl /nologo /LD /std:c11 /O2 /fp:precise /arch:AVX2 /D_CRT_SECURE_NO_WARNINGS /Icore\\include {srcs} '
                    '/Fobuild\\o_nn\\ /Fe:build\\viper_nn.dll '
                    '/link /EXPORT:viper_nn_load /EXPORT:viper_nn_step /EXPORT:viper_nn_free /EXPORT:viper_nn_hidden\n')
        r = subprocess.run(["cmd", "/c", bat], cwd=ROOT, capture_output=True, text=True, timeout=85)
        log = r.stdout
    else:                                                     # Linux (ARC): the same library with the system C compiler
        r = subprocess.run([os.environ.get("CC", "cc"), "-O2", "-std=c11", "-mavx2", "-mfma", "-shared", "-fPIC", "-I",
                            os.path.join(ROOT, "core", "include")] + [os.path.join(ROOT, "core", "src", n) for n in names]
                           + ["-lm", "-o", out], capture_output=True, text=True, timeout=600)
        log = r.stderr
    if r.returncode != 0:
        print(log[-3000:]); raise SystemExit("shared library build failed")
    C = ctypes.CDLL(out)
    C.viper_nn_load.restype = ctypes.c_void_p; C.viper_nn_load.argtypes = [ctypes.c_char_p]
    C.viper_nn_step.argtypes = [ctypes.c_void_p] * 6
    C.viper_nn_step_traced.argtypes = [ctypes.c_void_p] * 7
    C.viper_nn_step_layers.argtypes = [ctypes.c_void_p] * 7
    return C
