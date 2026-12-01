"""gpu_helo.py - HeloGpuEnv: N helicopter missions (core/include/viper_helo_env.h) living in VRAM
(bindings/cuda/viper_cuda_helo.dll, Linux .so).  A finished episode restarts itself; all buffers are torch CUDA tensors."""
import ctypes
import os
import sys

import numpy as np
import torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "train"))
from iface import HELO_OBS_DIM, HELO_MASK_DIM, HELO_ACT_BINS, HELO_SCHEMA_HASH  # noqa: E402
from models.helo_policy import HELO_PRIV_DIM  # noqa: E402
from gpu_env import aligned_envs  # noqa: E402

BRANCHES = len(HELO_ACT_BINS)
RESULT_N = 11                      # viper_helo_env.h HeloResult, in this order:
RESULTS = ("time_s", "ret", "min_range", "exposed_s", "end", "armour", "teams", "fired", "hits", "seekers", "success")
VMAP = os.path.join(ROOT, "core", "data", "isle_of_man.vmap")
_dll = None


def library():
    global _dll
    if _dll is None:
        d = ctypes.CDLL(os.path.join(ROOT, "bindings", "cuda", "viper_cuda_helo.dll" if os.name == "nt" else "viper_cuda_helo.so"))
        P, I, U = ctypes.c_void_p, ctypes.c_int, ctypes.c_uint
        sig = {"viper_cuda_helo_setup": [ctypes.c_char_p], "viper_cuda_helo_init_host": [P, I, U, I, I] + [P] * 6,
               "viper_cuda_helo_bind": [P, I] + [P] * 7, "viper_cuda_helo_step": [P, I, P],
               "viper_cuda_helo_script": [P, I, I, P, P], "viper_cuda_helo_privileged": [P, I, P, P],
               "viper_cuda_helo_results": [P, I, P, P, P], "viper_cuda_helo_step_host": [P, I] + [P] * 6}
        for name, args in sig.items():
            getattr(d, name).argtypes = args
        d.viper_cuda_helo_schema.restype = ctypes.c_uint
        if d.viper_cuda_helo_schema() != HELO_SCHEMA_HASH:
            raise RuntimeError(f"HELO SCHEMA MISMATCH: library {d.viper_cuda_helo_schema():08x} python {HELO_SCHEMA_HASH:08x} - "
                               "rebuild bindings/cuda/build_helo.ps1 (Linux: build_env.sh)")
        rc = d.viper_cuda_helo_setup(VMAP.encode())
        if rc != 0:
            raise RuntimeError(f"viper_cuda_helo_setup failed ({rc}); -2: core/data/isle_of_man.vmap did not load")
        _dll = d
    return _dll


class HeloGpuEnv:
    def __init__(self, num_envs=4096, level=2, island=True, seed=1):
        d = library()
        n = self.n = int(num_envs)
        self.size = d.viper_cuda_helo_sizeof()
        host = aligned_envs(n, self.size)
        scratch = [np.zeros((n, HELO_OBS_DIM), np.float32), np.zeros((n, HELO_MASK_DIM), np.uint8), np.zeros((n, BRANCHES), np.int32),
                   np.zeros(n, np.float32), np.zeros(n, np.uint8), np.zeros(n, np.uint8)]
        d.viper_cuda_helo_init_host(host.ctypes.data, n, int(seed) & 0xFFFFFFFF, int(level), int(bool(island)),
                                    *[x.ctypes.data for x in scratch])
        dev = "cuda"
        self.envs = torch.from_numpy(host).to(dev)
        del host
        self.obs = torch.zeros(n, HELO_OBS_DIM, device=dev)
        self.mask = torch.zeros(n, HELO_MASK_DIM, dtype=torch.uint8, device=dev)
        self.act = torch.zeros(n, BRANCHES, dtype=torch.int32, device=dev)
        self.rew = torch.zeros(n, device=dev)
        self.term = torch.zeros(n, dtype=torch.uint8, device=dev)
        self.trunc = torch.zeros(n, dtype=torch.uint8, device=dev)
        self.priv = torch.zeros(n, HELO_PRIV_DIM, device=dev)
        self._results = torch.zeros(n, RESULT_N, device=dev)
        self._episodes = torch.zeros(n, dtype=torch.int32, device=dev)
        self._script = torch.zeros(n, BRANCHES, dtype=torch.int32, device=dev)
        self._chk(d.viper_cuda_helo_bind(self._ptr(), n, *[t.data_ptr() for t in
                  (self.obs, self.mask, self.act, self.rew, self.term, self.trunc)], self._stream()))

    @staticmethod
    def _stream():
        return ctypes.c_void_p(torch.cuda.current_stream().cuda_stream)

    @staticmethod
    def _chk(e):
        if e != 0:
            raise RuntimeError(f"CUDA error {e} in the helicopter environment")

    def _ptr(self):
        return self.envs.data_ptr()

    def step(self):
        """one decision (0.2 s) of every env with the actions in self.act"""
        self._chk(library().viper_cuda_helo_step(self._ptr(), self.n, self._stream()))

    def script(self, kind):
        """a scripted baseline's actions (0 idle, 1 fly in high, 2 pop-up); advances the script's memory, so call once a step"""
        self._chk(library().viper_cuda_helo_script(self._ptr(), self.n, int(kind), self._script.data_ptr(), self._stream()))
        return self._script

    def privileged(self):
        self._chk(library().viper_cuda_helo_privileged(self._ptr(), self.n, self.priv.data_ptr(), self._stream()))
        return self.priv

    def results(self):
        """(the last finished episode of every env [n, 11] in RESULTS order, how many it has finished [n])"""
        self._chk(library().viper_cuda_helo_results(self._ptr(), self.n, self._results.data_ptr(), self._episodes.data_ptr(),
                                                    self._stream()))
        return self._results, self._episodes
