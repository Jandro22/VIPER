"""gpu_war.py - the war environment (core/include/viper_war.h) on the GPU through bindings/cuda/viper_cuda_war.dll (.so).
Sprint B1: creation with a mixed starting force, ticks, timing, and the equivalence and determinism checks; observations
and actions come with the sensors and policies of later sprints."""
import ctypes
import os

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
VMAP = os.path.join(ROOT, "core", "data", "isle_of_man.vmap")
PROFILES = {"train": 0, "theater": 1}
_dll = None


def library():
    global _dll
    if _dll is None:
        d = ctypes.CDLL(os.path.join(ROOT, "bindings", "cuda", "viper_cuda_war.dll" if os.name == "nt" else "viper_cuda_war.so"))
        P, I = ctypes.c_void_p, ctypes.c_int
        d.viper_cuda_war_create.restype = P
        d.viper_cuda_war_create.argtypes = [ctypes.c_char_p, I, I, I, ctypes.c_uint, ctypes.POINTER(I)]
        d.viper_cuda_war_destroy.argtypes = [P]
        d.viper_cuda_war_info.argtypes = [P, P]
        d.viper_cuda_war_run.restype = ctypes.c_double
        d.viper_cuda_war_run.argtypes = [P, I, I]
        d.viper_cuda_war_compare.argtypes = [P, I, ctypes.c_float, P, P]
        d.viper_cuda_war_determinism.restype = ctypes.c_longlong
        d.viper_cuda_war_determinism.argtypes = [P, I]
        d.viper_cuda_war_positions.argtypes = [P, I, I, P, P]
        _dll = d
    return _dll


class War:
    def __init__(self, profile="train", envs=64, units=150, seed=1):
        d = library()
        error = ctypes.c_int(0)
        self._h = d.viper_cuda_war_create(VMAP.encode(), PROFILES[profile], int(envs), int(units), int(seed), ctypes.byref(error))
        if not self._h:
            raise RuntimeError(f"viper_cuda_war_create failed at step {error.value} (2: the map did not load, 6: out of GPU memory)")
        info = np.zeros(4, np.int64)
        d.viper_cuda_war_info(self._h, info.ctypes.data)
        self.envs, self.units = int(envs), int(units)
        self.entities, self.grid_n, self.state_bytes, self.map_bytes = (int(x) for x in info)

    def run(self, ticks, on_host=False):
        """seconds taken"""
        s = library().viper_cuda_war_run(self._h, int(ticks), int(on_host))
        if s < 0:
            raise RuntimeError("CUDA error in the war environment")
        return s

    def profile(self, ticks):
        """milliseconds per tick of each stage: world, entities, munitions, grid"""
        out = np.zeros(4, np.float64)
        library().viper_cuda_war_profile.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p]
        if library().viper_cuda_war_profile(self._h, int(ticks), out.ctypes.data):
            raise RuntimeError("viper_cuda_war_profile failed")
        return 1000.0 * out / ticks

    def compare(self, ticks, tol):
        """same-state check: (values compared, floats apart by more than tol, integers differing, largest float difference)"""
        out = np.zeros(3, np.int64)
        worst = np.zeros(1, np.float32)
        rc = library().viper_cuda_war_compare(self._h, int(ticks), float(tol), out.ctypes.data, worst.ctypes.data)
        if rc:
            raise RuntimeError(f"viper_cuda_war_compare failed ({rc})")
        return int(out[0]), int(out[1]), int(out[2]), float(worst[0])

    def determinism(self, ticks):
        """bytes that differ between two runs of `ticks` ticks from the same device state"""
        n = library().viper_cuda_war_determinism(self._h, int(ticks))
        if n < 0:
            raise RuntimeError("viper_cuda_war_determinism failed")
        return int(n)

    def positions(self, env=0, on_host=False):
        """(x, y, z, posture) per entity [entities, 4] and which slots are in use, from the device or the host copy"""
        out = np.zeros((self.entities, 4), np.float32)
        used = np.zeros(self.entities, np.uint8)
        if library().viper_cuda_war_positions(self._h, int(env), int(on_host), out.ctypes.data, used.ctypes.data):
            raise RuntimeError("viper_cuda_war_positions failed")
        return out, used.astype(bool)

    def close(self):
        if self._h:
            library().viper_cuda_war_destroy(self._h)
            self._h = None
