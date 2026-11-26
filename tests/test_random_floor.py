"""test_random_floor.py - random-masked floor gate (design doc 9.1): a uniform policy over the LEGAL actions must not win
more than 10 % of any cell.  Uses the first-episode protocol of train/eval_matrix.py on the GPU environment.
usage: python tests/test_random_floor.py [n=500] [seed base=5000011]"""
import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "train"))
from eval_matrix import evaluate_arm  # noqa: E402

LIMIT = 0.10
n = int(sys.argv[1]) if len(sys.argv) > 1 else 500
seed = int(sys.argv[2]) if len(sys.argv) > 2 else 5000011
cells = evaluate_arm("random", ["traffic", "bvr", "wvr", "sead", "cas", "mixed"], [0.0, 1.0], n, seed, 5, 1, verbose=False)[0]
fails = 0
for name, s in cells.items():
    ok = s["win"] <= LIMIT
    fails += not ok
    print(f"[{'PASS' if ok else 'FAIL'}] random masked policy {name:12s}: {100 * s['win']:5.1f}% [{100 * s['lo']:.1f}, {100 * s['hi']:.1f}] (limit {LIMIT:.0%})")
print("RANDOM FLOOR:", "PASS" if not fails else f"FAIL ({fails} cells)")
sys.exit(1 if fails else 0)
