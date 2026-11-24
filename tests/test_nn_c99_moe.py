"""C99 parity for the Soft-MoE (VNN2) net and the learned soft gate router vs PyTorch, plus p50 latency.
usage: python tests/test_nn_c99_moe.py"""
import ctypes
import os
import subprocess
import sys
import tempfile
import time

import numpy as np
import torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "train"))
sys.path.insert(0, os.path.join(ROOT, "bindings", "puffer"))
import viper_binding as vb
from common import ViperVecEnv
from export_c99 import export
from export_gate_c99 import export as export_gate
from models.entity_attention import ViperNet, sample_actions
from train_gate import GateNet

dll = os.path.join(ROOT, "build", "viper_nn.dll")
vc = r'"C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat"'
subprocess.run(f'call {vc} >nul 2>&1 && cl /nologo /O2 /arch:AVX2 /LD /I"{ROOT}\\core\\include" "{ROOT}\\core\\src\\viper_nn.c" /Fe"{dll}" /Fo"{ROOT}\\build\\\\" >nul',
               shell=True, check=True)
L = ctypes.CDLL(dll)
L.viper_nn_load.restype = ctypes.c_void_p
L.viper_nn_load.argtypes = [ctypes.c_char_p]
L.viper_nn_step.argtypes = [ctypes.c_void_p] * 5
tmp = tempfile.mkdtemp(prefix="vnn_")
fails = 0


def collect_obs(n, scen="mixed", level=3):
    env = ViperVecEnv(1, 1, scen, level, seed=11, num_threads=1)
    env.reset()
    obs = []
    rng = np.random.default_rng(1)
    for _ in range(n):
        obs.append(np.array(env.observations[0], dtype=np.float32))
        env.step(np.array([[5, 5, 6, 4, 0, 0, 0]], np.int32) + (rng.random((1, 7)) < 0.2).astype(np.int32) * 0)
    env.close()
    return np.stack(obs)


def check_net(name, net, obs):
    global fails
    path = os.path.join(tmp, name + ".bin")
    pt = os.path.join(tmp, name + ".pt")
    torch.save({"model": net.state_dict()}, pt)
    export(pt, path)
    nn_c = L.viper_nn_load(path.encode())
    assert nn_c, f"{name}: viper_nn_load failed"
    net.eval()
    h = net.initial_state(1, torch.device("cpu"))
    hc = np.zeros(net.hidden, np.float32)
    maxerr, agree, tc = 0.0, 0, []
    for o in obs:
        with torch.no_grad():
            lg, h = net.step(torch.from_numpy(o)[None], h)
        lc = np.zeros(45, np.float32); ac = np.zeros(7, np.int32)
        t0 = time.perf_counter()
        L.viper_nn_step(nn_c, o.ctypes.data, hc.ctypes.data, lc.ctypes.data, ac.ctypes.data)
        tc.append(time.perf_counter() - t0)
        maxerr = max(maxerr, float(np.abs(lc - lg[0].numpy()).max()), float(np.abs(hc - h[0].numpy()).max()))
        agree += int((sample_actions(lg, True)[0][0].numpy().astype(np.int32) == ac).all())
    ok = maxerr < 1e-4 and agree == len(obs)
    fails += 0 if ok else 1
    print(f"[{'PASS' if ok else 'FAIL'}] {name}: max|logit/state err| {maxerr:.2e}, greedy agreement {agree}/{len(obs)}, C99 p50 {np.percentile(tc, 50) * 1e3:.4f} ms (incl. ctypes)")


obs = collect_obs(300)
torch.manual_seed(0)
moe = ViperNet(hidden=64, d=32, ctx=64, trunk=128, priv=64)                    # fresh Soft-MoE (token MoE + soft task MoE), GRU
for p in moe.parameters():
    p.data += 0.05 * torch.randn_like(p)                                       # make every expert/router matter
assert moe.architecture == "token_moe"
check_net("soft_moe_random", moe, obs)
sd = torch.load(os.path.join(ROOT, "train", "checkpoints", "unified_gpu_v6.pt"), map_location="cpu", weights_only=False)
sd = sd["model"] if "model" in sd else sd
check_net("soft_moe_upgraded_v6", ViperNet.upgrade_from_state_dict(sd), obs)
mlp = ViperNet(hidden=64, d=32, ctx=64, trunk=128, priv=64, use_gru=False)
for p in mlp.parameters():
    p.data += 0.05 * torch.randn_like(p)
check_net("soft_moe_nogru", mlp, obs)

# ---- learned gate through the C99 router vs torch ----
spec_dir = os.path.join(ROOT, "train", "checkpoints", "c99_specialists")
names = ["traffic", "bvr", "wvr", "sead", "cas"]
ck = {"traffic": "unified_gpu_v4.pt", "bvr": "stage2_bvr_clean.pt", "wvr": "unified_gpu_v6.pt", "sead": "unified_gpu_v6.pt", "cas": "stage2_cas_v4b.pt"}
nets = []
for n in names:
    s = torch.load(os.path.join(ROOT, "train", "checkpoints", ck[n]), map_location="cpu", weights_only=False)
    s = s["model"] if "model" in s else s
    nets.append(ViperNet.from_state_dict(s)); nets[-1].load_state_dict(s); nets[-1].eval()
gate = GateNet(hidden=96)
for p in gate.parameters():
    p.data += 0.3 * torch.randn_like(p)
gpt = os.path.join(tmp, "gate.pt"); torch.save({"model": gate.state_dict()}, gpt)
rdir = os.path.join(tmp, "router"); os.makedirs(rdir)
for n in names:
    export(os.path.join(ROOT, "train", "checkpoints", ck[n]), os.path.join(rdir, n + ".bin"))
export_gate(gpt, os.path.join(rdir, "gate.vgt"))
env = ViperVecEnv(1, 1, "mixed", 3, seed=21, num_threads=1); env.reset()
router = vb.router_load(rdir, 1)
hs = [n.initial_state(1, torch.device("cpu")) for n in nets]
act = np.zeros((1, 7), np.int32); used = np.zeros(1, np.uint8)
agree, steps, ts, maxd = 0, 240, [], 0.0
for t in range(steps):
    o = torch.from_numpy(np.array(env.observations[0], dtype=np.float32))[None]
    with torch.no_grad():
        w = torch.softmax(gate(o)[0], -1)
        outs = []
        for k, n in enumerate(nets):
            lg, hs[k] = n.step(o, hs[k]); outs.append(lg)
        merged = sum(w[0, k] * outs[k] for k in range(5))
    ref = sample_actions(merged, True)[0][0].numpy().astype(np.int32)
    t0 = time.perf_counter(); vb.router_step(env._h, router, act, used); ts.append(time.perf_counter() - t0)
    agree += int((ref == act[0]).all())
    _, _, d, tr = env.step(act)
    if d[0] or tr[0]:
        hs = [n.initial_state(1, torch.device("cpu")) for n in nets]
ok = agree == steps
fails += 0 if ok else 1
print(f"[{'PASS' if ok else 'FAIL'}] learned gate router: greedy agreement {agree}/{steps}, router(5 experts + gate) p50 {np.percentile(ts, 50) * 1e3:.4f} ms (incl. python call)")
print("C99 MoE/GATE PARITY:", "PASS" if fails == 0 else f"FAIL ({fails})")
sys.exit(1 if fails else 0)
