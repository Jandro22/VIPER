"""bench_cuda_env.py - raw full-env GPU throughput (random actions, zero PCIe traffic inside the loop).
usage: python tests/bench_cuda_env.py [scenario] [n_envs...]"""
import ctypes, os, sys, time
import numpy as np, torch
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "bindings", "puffer"))
from viper_puffer import ACT_BINS, OBS_DIM, PRIV_DIM, SCENARIOS
dll = ctypes.CDLL(os.environ.get("VIPER_CUDA_DLL", os.path.join(ROOT, "bindings", "cuda", "viper_cuda_env.dll")))
SZ = dll.viper_cuda_env_sizeof()
dll.viper_cuda_env_init_host.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_uint, ctypes.c_int, ctypes.c_int, ctypes.c_int]
dll.viper_cuda_env_bind.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int] + [ctypes.c_void_p] * 7
dll.viper_cuda_env_step.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p]
assert dll.viper_cuda_env_setup() == 0
scn = sys.argv[1] if len(sys.argv) > 1 else "mixed"
sizes = [int(x) for x in sys.argv[2:]] or [2048, 4096, 8192]
bins = torch.tensor(ACT_BINS, device="cuda")
for N in sizes:
    host = np.zeros((N, SZ), dtype=np.uint8)
    dll.viper_cuda_env_init_host(host.ctypes.data, N, 5, 1, SCENARIOS[scn], 3)
    envs = torch.from_numpy(host).cuda()
    obs = torch.zeros(N, OBS_DIM, device="cuda"); act = torch.zeros(N, 7, dtype=torch.int32, device="cuda")
    rew = torch.zeros(N, device="cuda"); term = torch.zeros(N, dtype=torch.uint8, device="cuda"); trunc = torch.zeros_like(term)
    fobs = torch.zeros(N, OBS_DIM, device="cuda"); fpriv = torch.zeros(N, PRIV_DIM, device="cuda")
    assert dll.viper_cuda_env_bind(envs.data_ptr(), N, 1, *[t.data_ptr() for t in (obs, act, rew, term, trunc, fobs, fpriv)], None) == 0
    def step():
        act.copy_((torch.rand(N, 7, device="cuda") * bins).int())
        assert dll.viper_cuda_env_step(envs.data_ptr(), N, None) == 0
    for _ in range(3): step()
    torch.cuda.synchronize(); t0 = time.perf_counter(); R = 30
    for _ in range(R): step()
    torch.cuda.synchronize(); dt = time.perf_counter() - t0
    print(f"{scn}: N={N}: {N*R/dt/1e6:.3f} M env-steps/s ({dt/R*1e3:.1f} ms per step of {N} envs); finite obs: {bool(torch.isfinite(obs).all())}, max|obs|={obs.abs().max().item():.2f}")
