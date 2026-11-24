"""Terrain height + terrain-masked SAM line-of-sight: CPU (libviper) vs GPU (viper_cuda_env.dll) on the shared terrain pool.
1. random queries over several pool slots / offsets / scales: heights and LOS flags must agree (heights < 1e-2 m, LOS identical)
2. explicit ridge geometry: a low jet and a SAM with a mountain ridge between them -> masked on BOTH backends; the jet climbing above the ridge -> clear.
usage: python tests/test_terrain_los.py"""
import os, sys
import numpy as np
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "train")); sys.path.insert(0, os.path.join(ROOT, "bindings", "puffer"))
import viper_binding as vb
import gpu_env


def both(slot, x0, y0, sc, q):
    q = np.ascontiguousarray(q, dtype=np.float32); out = np.zeros((len(q), 2), np.float32)
    vb.terrain_query(slot, x0, y0, sc, q, out)
    return out, gpu_env.terrain_query(slot, x0, y0, sc, __import__("torch").from_numpy(q))


rng = np.random.default_rng(5); fails = 0
nh = nl = 0; dmax = 0.0
for slot in (1, 7, 23, 42, 63):
    for x0, y0, sc in ((-64000, -64000, 1.0), (-52000, -77000, 0.7), (-90000, -40000, 1.2)):
        q = np.zeros((4000, 8), np.float32)
        a = rng.uniform(-60000, 60000, (4000, 2)); b = a + rng.uniform(-30000, 30000, (4000, 2))
        q[:, 0:2] = a; q[:, 2] = -rng.uniform(100, 4000, 4000); q[:, 3:5] = b; q[:, 5] = -rng.uniform(50, 300, 4000); q[:, 6:8] = rng.uniform(-70000, 70000, (4000, 2))
        c, g = both(slot, x0, y0, sc, q)
        dmax = max(dmax, float(np.abs(c[:, 0] - g[:, 0]).max())); nh += len(q)
        mism = int((c[:, 1] != g[:, 1]).sum()); nl += len(q)
        if mism: fails += 1; print(f"  FAIL slot {slot}: {mism}/{len(q)} LOS flags differ")
print(f"random queries: {nh} heights (max |CPU-GPU| {dmax:.2e} m), {nl} LOS flags; masked fraction {float((c[:, 1] == 0).mean()):.2f}")
if dmax > 1e-2: fails += 1; print("  FAIL height mismatch")

# ---- explicit ridge between a low jet and a SAM (CPU search for a clean ridge, then both backends must agree) ----
found = None
for slot in range(1, 64):
    for _ in range(400):
        ax, ay = rng.uniform(-40000, 40000, 2); ang = rng.uniform(0, 2 * np.pi); L = 24000.0
        bx, by = ax + L * np.cos(ang), ay + L * np.sin(ang)
        ts = np.linspace(0, 1, 64); px, py = ax + (bx - ax) * ts, ay + (by - ay) * ts
        q = np.zeros((66, 8), np.float32); q[:64, 6] = px; q[:64, 7] = py
        o = np.zeros((66, 2), np.float32); vb.terrain_query(slot, -64000.0, -64000.0, 1.0, q, o)
        h = o[:64, 0]
        if h[0] < 600 and h[-1] < 600 and h[8:56].max() > max(h[0], h[-1]) + 450:
            found = (slot, ax, ay, bx, by, h); break
    if found: break
assert found, "no ridge found in the pool"
slot, ax, ay, bx, by, h = found
ridge = float(h[8:56].max()); gA, gB = float(h[0]), float(h[-1])
# jet: just above ground at A; SAM: 6 m above ground at B.  altitude = -z (NED)
low = np.array([[ax, ay, -(gA + 120), bx, by, -(gB + 6), ax, ay]], np.float32)
# a jet high enough that the straight line to the SAM clears the whole ridge (+60 m margin): solve for altitude at A with SAM on the ground at B
tmax = float(np.argmax(h[8:56]) + 8) / 63.0
need_a = ((ridge + 60.0) - (gB + 6.0) * tmax) / (1.0 - tmax)
high = np.array([[ax, ay, -max(need_a, gA + 120) - 100, bx, by, -(gB + 6), ax, ay]], np.float32)
res = {}
for name, qq in (("low", low), ("high", high)):
    c, g = both(slot, -64000.0, -64000.0, 1.0, qq)
    res[name] = (int(c[0, 1]), int(g[0, 1]))
print(f"ridge test: slot {slot}, ends {gA:.0f}/{gB:.0f} m, ridge {ridge:.0f} m -> low jet clear? CPU {res['low'][0]} GPU {res['low'][1]} | climbed jet clear? CPU {res['high'][0]} GPU {res['high'][1]}")
if res["low"] != (0, 0): fails += 1; print("  FAIL: low jet must be terrain-masked (clear == 0) on CPU and GPU")
if res["high"] != (1, 1): fails += 1; print("  FAIL: climbed jet must have a clear line of sight on CPU and GPU")
print("TERRAIN / LOS EQUIVALENCE:", "PASS" if fails == 0 else f"FAIL ({fails})")
sys.exit(1 if fails else 0)
