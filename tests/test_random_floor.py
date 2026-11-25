"""Regression: a uniform-random-action policy must NOT win combat scenarios (cycle 4: it used to win BVR 85% / WVR 60% / SEAD 47%).
Launch rules (ripple interval, off-boresight cone, track/emitter requirement, 0.4 s launch-consent dwell) + a red pilot that really notches incoming
missiles are what keep the floor low. Uses the first-episode protocol of train/eval_matrix.py. usage: python tests/test_random_floor.py"""
import os, sys
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "bindings", "puffer")); sys.path.insert(0, os.path.join(ROOT, "train"))
import numpy as np
import eval_matrix as em

LIMIT = 0.15
fails = 0
for scenario in ("bvr", "wvr", "sead", "cas"):
    for dr in (0.0, 1.0):
        rate = float(np.mean([em.run_cell("random", scenario, dr, 1000 + 17 * s, 120) for s in range(3)]))
        ok = rate <= LIMIT; fails += 0 if ok else 1
        print(f"[{'PASS' if ok else 'FAIL'}] random policy {scenario:5s} dr {dr:.1f}: {rate:5.1%} (limit {LIMIT:.0%})")
print("RANDOM FLOOR:", "PASS" if not fails else f"FAIL ({fails})")
sys.exit(1 if fails else 0)
