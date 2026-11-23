"""test_onnx_parity.py - ONNX actor vs PyTorch over 500 recurrent steps (with hidden-state resets) + CPU latency gate.
usage: python tests/test_onnx_parity.py [--ckpt path.pt] [--onnx path.onnx]"""
import argparse
import os
import sys
import time

import numpy as np
import torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "train"))
sys.path.insert(0, os.path.join(ROOT, "bindings", "puffer"))
from models.entity_attention import ViperNet, ACT_BINS, OBS_DIM  # noqa: E402
from models.export_onnx import export  # noqa: E402
import onnxruntime as ort  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--ckpt", default=None)
ap.add_argument("--onnx", default=os.path.join(ROOT, "train", "checkpoints", "viper_pilot.onnx"))
a = ap.parse_args()

net, path = export(a.ckpt, a.onnx)
net.eval()
so = ort.SessionOptions()
so.intra_op_num_threads = 1
sess = ort.InferenceSession(path, so, providers=["CPUExecutionProvider"])

# realistic observations: roll out a real env so entity slots / masks are exercised
try:
    from viper_puffer import ViperVecEnv
    env = ViperVecEnv(1, 1, "mixed", 4, seed=5, num_threads=1)
    env.reset()
    rng = np.random.default_rng(0)
    obs_seq = []
    for _ in range(500):
        obs_seq.append(env.observations[0].copy())
        env.step(np.stack([rng.integers(0, b, 1, dtype=np.int32) for b in ACT_BINS], 1))
    env.close()
except Exception as e:  # fall back to synthetic obs
    print("env unavailable, synthetic obs:", e)
    obs_seq = [np.random.uniform(-1, 1, OBS_DIM).astype(np.float32) for _ in range(500)]

h_t = torch.zeros(1, net.hidden)
h_o = np.zeros((1, net.hidden), np.float32)
max_err = 0.0
for t, o in enumerate(obs_seq):
    if t % 97 == 96:                      # episode boundary: reset recurrent state
        h_t.zero_(); h_o[:] = 0
    with torch.no_grad():
        lt, h_t = net.step(torch.from_numpy(o)[None], h_t)
    outs = sess.run(None, {"obs": o[None].astype(np.float32), "h_in": h_o})
    lo = np.concatenate(outs[:-1], axis=-1)
    h_o = outs[-1]
    max_err = max(max_err, float(np.abs(lo - lt.numpy()).max()), float(np.abs(h_o - h_t.numpy()).max()))
print(f"max |logit/state error| over 500 recurrent steps: {max_err:.2e}")

o = obs_seq[0][None].astype(np.float32)
h = np.zeros((1, net.hidden), np.float32)
for _ in range(50):
    sess.run(None, {"obs": o, "h_in": h})
ts = []
for _ in range(500):
    t0 = time.perf_counter()
    sess.run(None, {"obs": o, "h_in": h})
    ts.append((time.perf_counter() - t0) * 1000)
p50, p99 = np.percentile(ts, 50), np.percentile(ts, 99)
print(f"single-jet CPU latency (1 thread): p50 {p50:.3f} ms  p99 {p99:.3f} ms")
ok = max_err < 1e-4 and p50 < 1.0
print("ONNX PARITY:", "PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
