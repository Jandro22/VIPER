"""test_random_floor.py - random-masked floor gate, as amended (train/prereg.yaml, amendment 1 and s1_random_floor_*).

The v2 interface automates enough that uniform random legal actions win many SEAD episodes, and the interface is not
weakened to hide that.  The requirement is instead that the floor never swallows a gate: for every cell and metric the
ladder scores, the scripted tactician must lead the random policy by at least protocol_min_headroom * max(1, |script|).
Raw floor win rates are printed for the record.
usage: python tests/test_random_floor.py [n=500] [seed base = protocol_eval_seed_base]"""
import os
import re
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "train"))
from common import load_config  # noqa: E402
from eval_matrix import evaluate_arm, normalised  # noqa: E402

cfg = load_config(os.path.join(ROOT, "train", "prereg.yaml"))
n = int(sys.argv[1]) if len(sys.argv) > 1 else 500
seed = int(sys.argv[2]) if len(sys.argv) > 2 else int(cfg["protocol_eval_seed_base"])
# every cell.metric the ladder's gate rules score
scored = sorted({(c, m) for k, v in cfg.items() if re.match(r"rung\d\w*_(primary|and|nonregression)", k) and isinstance(v, str)
                 for c, m in re.findall(r"S\((\w+_dr\d)\.(\w+)\)", v)})
scenarios = ["traffic", "bvr", "wvr", "sead", "cas", "mixed"]
floor = evaluate_arm("random", scenarios, [0.0, 1.0], n, seed, 5, 1, verbose=False)[0]
script = evaluate_arm("scripted", scenarios, [0.0, 1.0], n, seed, 5, 1, verbose=False)[0]
print(f"seed base {seed}, {n} episodes per cell")
for cell in floor:
    print(f"  info: win rate {cell:12s} random {100 * floor[cell]['win']:5.1f}%   script {100 * script[cell]['win']:5.1f}%")
fails = 0
head = float(cfg["protocol_min_headroom"])
for cell, metric in scored:
    f, s = floor[cell].get(metric), script[cell].get(metric)
    ok = f is not None and s is not None and s > f and normalised(s, f, s, head) is not None
    fails += not ok
    print(f"[{'PASS' if ok else 'FAIL'}] scored metric {cell + '.' + metric:34s} random {f:.3f}  script {s:.3f}  headroom {s - f:.3f} "
          f"(need {head * max(1.0, abs(s)):.3f})")
print("RANDOM FLOOR:", "PASS" if not fails and scored else f"FAIL ({fails} scored metrics without headroom)")
sys.exit(1 if fails or not scored else 0)
