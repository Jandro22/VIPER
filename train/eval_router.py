"""eval_router.py - 240-episode deterministic CPU C99 evaluation of the pure-C99 5-specialist router (no torch in the loop).
usage: python train/eval_router.py [dir] [episodes]"""
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "bindings", "puffer"))
import viper_binding as vb
from common import ViperVecEnv, ROOT, OWN_DIM, MODE_NAMES

d = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "train", "checkpoints", "c99_specialists")
EPS = int(sys.argv[2]) if len(sys.argv) > 2 else 240
LEGACY = len(sys.argv) > 3 and sys.argv[3] == 'flat'      # flat ground, no domain randomisation (the 200c57d baseline world)
SPEC = ["traffic", "bvr", "wvr", "sead", "cas"]
rt = vb.router_load(d, 96)
for sc, lv in (("traffic", 3), ("bvr", 2), ("wvr", 2), ("sead", 2), ("cas", 2), ("mixed", 3)):
    N = 96
    env = ViperVecEnv(N, 1, sc, lv, seed=int(os.environ.get("SEED", 123)))
    env.reset()
    vb.set_dr_scale(env._h, float(os.environ.get('DR', 0.0 if LEGACY else 1.0)), 1)
    vb.router_load  # (router state resets itself when the env tick goes backwards)
    router = vb.router_load(d, N)
    act = np.zeros((N, 7), np.int32); used = np.zeros(N, np.uint8)
    res = {}; done_total = 0; spec_cnt = np.zeros(5, int)
    mode_prev = env.observations[:, OWN_DIM:OWN_DIM + 7].argmax(1).copy()
    t0 = time.time()
    while done_total < EPS:
        vb.router_step(env._h, router, act, used)
        spec_cnt += np.bincount(used, minlength=5)
        o, r, t, tr = env.step(act)
        done = (t | tr).astype(bool)
        for i in np.nonzero(done)[0]:
            m = MODE_NAMES[int(mode_prev[i])]
            kind = "timeout" if tr[i] else ("success" if r[i] > 0.5 else "crash")
            dd = res.setdefault(m, {"success": 0, "crash": 0, "timeout": 0}); dd[kind] += 1; done_total += 1
        mode_prev = np.where(done, env.observations[:, OWN_DIM:OWN_DIM + 7].argmax(1), mode_prev)
    env.close()
    tot = sum(sum(v.values()) for v in res.values()); win = sum(v["success"] for v in res.values())
    print(f"router {sc:8s} L{lv}: " + " ".join(f"{m}={v['success']/max(1,sum(v.values())):.3f}" for m, v in res.items()) + f" | overall {win/tot:.3f} | specialist use " + " ".join(f"{n}:{c/spec_cnt.sum():.0%}" for n, c in zip(SPEC, spec_cnt)) + f" [{time.time()-t0:.0f}s]")
# single-step latency (one env, python call overhead included)
env = ViperVecEnv(1, 1, "bvr", 2, seed=7); env.reset(); router = vb.router_load(d, 1)
act = np.zeros((1, 7), np.int32); used = np.zeros(1, np.uint8); ts = []
for _ in range(3000):
    t0 = time.perf_counter(); vb.router_step(env._h, router, act, used); ts.append(time.perf_counter() - t0); env.step(act)
print(f"router step latency: p50 {np.percentile(ts, 50)*1e3:.4f} ms  p99 {np.percentile(ts, 99)*1e3:.4f} ms (includes python call)")
