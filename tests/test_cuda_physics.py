"""test_cuda_physics.py - GPU vs CPU equivalence and raw throughput of the CUDA physics port (jets only).
usage: python tests/test_cuda_physics.py [n_jets]"""
import ctypes
import os
import sys
import time

import numpy as np
import torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
dll = ctypes.CDLL(os.path.join(ROOT, "bindings", "cuda", "viper_cuda.dll"))
SZ_J, SZ_C = dll.viper_cuda_sizeof_jet(), dll.viper_cuda_sizeof_cmd()
N = int(sys.argv[1]) if len(sys.argv) > 1 else 4096
dll.viper_cuda_step_jets.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_float, ctypes.c_void_p]
dll.viper_cuda_spawn_air.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_float, ctypes.c_float, ctypes.c_uint]
dll.viper_cuda_step_jets_cpu.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_float]

def make_cmds(n, rng):
    raw = np.zeros((n, SZ_C), dtype=np.uint8)
    f = raw[:, :36].view(np.float32).reshape(n, 9)       # pitch roll nws rudder throttle ab brake_l brake_r speedbrake
    f[:, 0] = rng.uniform(0.7, 1.6, n)                   # Nz command
    f[:, 1] = rng.uniform(-0.6, 0.6, n)                  # roll rate
    f[:, 4] = rng.uniform(0.4, 1.0, n)                   # throttle
    return raw

rng = np.random.default_rng(1)
jets_cpu = np.zeros((N, SZ_J), dtype=np.uint8)
dll.viper_cuda_spawn_air(jets_cpu.ctypes.data, N, 3000.0, 220.0, 7)
cmds = make_cmds(N, rng)
jets_gpu = torch.from_numpy(jets_cpu.copy()).cuda()
cmds_gpu = torch.from_numpy(cmds).cuda()

def fview(a):  # JetState starts with ViperRB: pos(3) vel(3) q(4) omega(3) floats
    return a[:, :52].view(np.float32).reshape(len(a), 13)

print(f"sizeof JetState={SZ_J} ViperCmd={SZ_C}, N={N}")
worst = {}
for chunk in range(5):                                     # 5 x (10 env steps = 100 ticks)
    dll.viper_cuda_step_jets_cpu(jets_cpu.ctypes.data, cmds.ctypes.data, N, 100, 9.0)
    err = dll.viper_cuda_step_jets(jets_gpu.data_ptr(), cmds_gpu.data_ptr(), N, 100, ctypes.c_float(9.0), None)
    assert err == 0, f"cuda error {err}"
    torch.cuda.synchronize()
    a, b = fview(jets_cpu), fview(jets_gpu.cpu().numpy())
    d = np.abs(a - b)
    worst[chunk] = (d[:, 0:3].max(), d[:, 3:6].max(), d[:, 6:10].max(), d[:, 10:13].max())
    print(f"after {(chunk+1)*100:4d} ticks: max|dpos|={worst[chunk][0]:.4f} m  |dvel|={worst[chunk][1]:.4f} m/s  |dquat|={worst[chunk][2]:.2e}  |domega|={worst[chunk][3]:.2e}")
ok_short = worst[0][0] < 0.05 and worst[0][2] < 1e-3
print("EQUIVALENCE (100 ticks):", "PASS" if ok_short else "FAIL")

# throughput: one env step = 10 physics ticks
for n in (N, 8192):
    jg = torch.from_numpy(np.repeat(jets_cpu[:1], n, axis=0)).cuda() if n != N else jets_gpu
    cg = torch.from_numpy(make_cmds(n, rng)).cuda()
    for _ in range(3):
        dll.viper_cuda_step_jets(jg.data_ptr(), cg.data_ptr(), n, 10, ctypes.c_float(9.0), None)
    torch.cuda.synchronize(); t0 = time.perf_counter(); reps = 50
    for _ in range(reps):
        dll.viper_cuda_step_jets(jg.data_ptr(), cg.data_ptr(), n, 10, ctypes.c_float(9.0), None)
    torch.cuda.synchronize(); dt = time.perf_counter() - t0
    print(f"GPU physics: N={n}: {n*reps/dt/1e6:.2f} M jet-steps/s ({dt/reps*1e3:.2f} ms per 10-tick env step)")
sys.exit(0 if ok_short else 1)
