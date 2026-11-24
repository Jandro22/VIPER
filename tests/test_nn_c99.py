"""C99 forward vs PyTorch actor: 500 recurrent steps on real env observations; also timing."""
import ctypes
import os
import subprocess
import sys
import time

import numpy as np
import torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "train"))
sys.path.insert(0, os.path.join(ROOT, "bindings", "puffer"))
from common import load_net, ViperVecEnv
from export_c99 import export
from models.entity_attention import sample_actions

ck = os.path.join(ROOT, "train", "checkpoints", sys.argv[1] if len(sys.argv) > 1 else "unified_gpu_v6.pt")
dll = os.path.join(ROOT, "build", "viper_nn.dll")
vc = r'"C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat"'
cmd = (f'call {vc} >nul 2>&1 && cl /nologo /O2 /arch:AVX2 /LD /I"{ROOT}\\core\\include" "{ROOT}\\core\\src\\viper_nn.c" '
       f'/Fe"{dll}" /Fo"{ROOT}\\build\\\\" >nul')
subprocess.run(cmd, shell=True, check=True)
path = export(ck, os.path.join(ROOT, "train", "checkpoints", "viper_pilot.vnn"))
L = ctypes.CDLL(dll)
L.viper_nn_load.restype = ctypes.c_void_p
L.viper_nn_load.argtypes = [ctypes.c_char_p]
L.viper_nn_step.argtypes = [ctypes.c_void_p] + [ctypes.c_void_p] * 4
nn_c = L.viper_nn_load(path.encode())
assert nn_c, "viper_nn_load failed"
net = load_net(ck, torch.device("cpu")).eval()
env = ViperVecEnv(1, 1, "mixed", 3, seed=5, num_threads=1)
env.reset()
h = net.initial_state(1, torch.device("cpu"))
hc = np.zeros(net.hidden, np.float32)
maxerr, agree, n, tc = 0.0, 0, 500, 0.0
for t in range(n):
    obs = np.ascontiguousarray(env.observations[0], dtype=np.float32)
    with torch.no_grad():
        lg, h = net.step(torch.from_numpy(obs)[None], h)
    lc = np.zeros(45, np.float32)
    ac = np.zeros(7, np.int32)
    t0 = time.perf_counter()
    L.viper_nn_step(nn_c, obs.ctypes.data, hc.ctypes.data, lc.ctypes.data, ac.ctypes.data)
    tc += time.perf_counter() - t0
    maxerr = max(maxerr, float(np.abs(lc - lg[0].numpy()).max()), float(np.abs(hc - h[0].numpy()).max()))
    a = sample_actions(lg, True)[0][0].numpy().astype(np.int32)
    agree += int((a == ac).all())
    _, _, d, tr = env.step(a[None])
    if d[0] or tr[0]:
        h.zero_()
        hc[:] = 0
print(f"C99 vs torch: max|logit/state err| {maxerr:.2e}, action agreement {agree}/{n}, C99 step {tc / n * 1e3:.4f} ms (incl. ctypes)")
assert maxerr < 1e-3
print("C99 PARITY: PASS")
