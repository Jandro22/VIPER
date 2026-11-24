"""test_cuda_env_equivalence.py - full-env GPU port vs the ORIGINAL untouched C99 ViperVecEnv.
Same seeds, same action sequence, per scenario; reports max |dobs| / |drew| per step and the first divergent step.
usage: python tests/test_cuda_env_equivalence.py [n_envs] [steps]"""
import ctypes
import os
import sys

import numpy as np
import torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "bindings", "puffer"))
from viper_puffer import ViperVecEnv, ACT_BINS, OBS_DIM, PRIV_DIM, SCENARIOS  # noqa: E402

dll = ctypes.CDLL(os.path.join(ROOT, "bindings", "cuda", "viper_cuda_env.dll"))
SZ = dll.viper_cuda_env_sizeof()
dll.viper_cuda_env_init_host.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_uint, ctypes.c_int, ctypes.c_int, ctypes.c_int]
dll.viper_cuda_env_bind.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int] + [ctypes.c_void_p] * 7
dll.viper_cuda_env_step.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p]
assert dll.viper_cuda_env_setup() == 0
N = int(sys.argv[1]) if len(sys.argv) > 1 else 64
STEPS = int(sys.argv[2]) if len(sys.argv) > 2 else 40
print(f"sizeof(ViperEnv)={SZ} bytes -> {SZ * 8192 / 1e6:.0f} MB for 8192 envs")


def run(scn, level, seed=11):
    name = scn
    cpu = ViperVecEnv(N, 1, SCENARIOS[name], level, seed=seed, num_threads=1)
    host = np.zeros((N, SZ), dtype=np.uint8)
    dll.viper_cuda_env_init_host(host.ctypes.data, N, seed, 1, SCENARIOS[name], level)
    envs = torch.from_numpy(host).cuda()
    obs = torch.zeros(N, OBS_DIM, device="cuda"); act = torch.zeros(N, 7, dtype=torch.int32, device="cuda")
    rew = torch.zeros(N, device="cuda"); term = torch.zeros(N, dtype=torch.uint8, device="cuda"); trunc = torch.zeros_like(term)
    fobs = torch.zeros(N, OBS_DIM, device="cuda"); fpriv = torch.zeros(N, PRIV_DIM, device="cuda")
    err = dll.viper_cuda_env_bind(envs.data_ptr(), N, 1, obs.data_ptr(), act.data_ptr(), rew.data_ptr(), term.data_ptr(),
                                  trunc.data_ptr(), fobs.data_ptr(), fpriv.data_ptr(), None)
    torch.cuda.synchronize(); assert err == 0, err
    rng = np.random.default_rng(3)
    first_bad, worst_obs, worst_rew, d0 = None, 0.0, 0.0, None
    for s in range(STEPS):
        a = np.stack([rng.integers(0, b, N, dtype=np.int32) for b in ACT_BINS], 1)
        cpu.step(a)
        act.copy_(torch.from_numpy(a).cuda())
        assert dll.viper_cuda_env_step(envs.data_ptr(), N, None) == 0
        torch.cuda.synchronize()
        d_obs = float(np.abs(cpu.observations - obs.cpu().numpy()).max())
        d_rew = float(np.abs(cpu.rewards - rew.cpu().numpy()).max())
        if s == 0: d0 = (d_obs, d_rew)
        if first_bad is None and (d_obs > 1e-3 or d_rew > 1e-3): first_bad = s
        if first_bad is None: worst_obs, worst_rew = max(worst_obs, d_obs), max(worst_rew, d_rew)
    cpu.close()
    return d0, first_bad, worst_obs, worst_rew


for scn in ("traffic", "bvr", "wvr", "sead", "cas"):
    d0, fb, wo, wr = run(scn, 1)
    print(f"{scn:8s} step0 |dobs|={d0[0]:.2e} |drew|={d0[1]:.2e} | before first >1e-3 divergence (step {fb}): max|dobs|={wo:.2e} max|drew|={wr:.2e}")
